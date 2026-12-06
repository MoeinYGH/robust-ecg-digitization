"""Detect rhythm strips and resolve their identities using the main-lead waveforms."""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import numpy.typing as npt
import torch
from scipy.optimize import linear_sum_assignment

LEAD_CHANNEL_ORDER: tuple[str, ...] = (
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)

LEAD_TO_INDEX: dict[str, int] = {lead: index for index, lead in enumerate(LEAD_CHANNEL_ORDER)}


@dataclass(frozen=True)
class RhythmCandidate:
    """
    Similarity information between one rhythm row and one canonical lead.
    """

    lead: str

    # Raw NaN-aware locally-centered waveform correlation.
    correlation: float

    # Score used for wildcard assignment after the legacy II/V1/V5 prior.
    # For non-preferred leads this equals ``correlation``.
    assignment_score: float

    overlap_samples: int
    overlap_fraction: float
    valid: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RhythmMatch:
    """
    Final identity decision for one rhythm row.

    ``assigned`` indicates whether downstream code should actually use this
    rhythm row as the selected canonical lead.

    ``confident`` is stricter: it means the waveform evidence satisfied the
    configured correlation, margin, and overlap requirements.

    With ``assign_ambiguous=True``, an unconfident best match may still be
    assigned while remaining explicitly marked as not confident.
    """

    rhythm_index: int

    # Selected/declared lead.  None means no usable assignment.
    lead: str | None

    # Raw waveform statistics.
    correlation: float
    second_best_correlation: float
    margin: float

    # Legacy-prior-adjusted statistics used to choose wildcard identities.
    assignment_score: float
    second_best_assignment_score: float
    assignment_margin: float

    overlap_samples: int
    overlap_fraction: float

    confident: bool
    assigned: bool

    # "waveform" for inferred Any rows, "layout_declared" for an explicit
    # rhythm lead in the layout, or "unresolved".
    source: str

    # Best raw waveform candidate irrespective of an explicit layout label.
    raw_best_lead: str | None
    raw_best_correlation: float

    # Full diagnostic table for this row.
    candidates: tuple[RhythmCandidate, ...]

    reason: str

    def to_dict(self) -> dict[str, Any]:
        output = asdict(self)
        output["candidates"] = [candidate.to_dict() for candidate in self.candidates]
        return output


@dataclass(frozen=True)
class RhythmIdentificationResult:
    """
    Result returned by RhythmIdentifier.
    """

    matches: tuple[RhythmMatch, ...]
    resolved_leads: tuple[str, ...]

    # Shape [num_rhythm_rows, 12].
    correlation_matrix: npt.NDArray[np.float32]

    # Number of non-NaN paired samples for every matrix entry.
    overlap_matrix: npt.NDArray[np.int32]

    def to_dict(self) -> dict[str, Any]:
        return {
            "matches": [match.to_dict() for match in self.matches],
            "resolved_leads": list(self.resolved_leads),
            "correlation_matrix": self.correlation_matrix.tolist(),
            "overlap_matrix": self.overlap_matrix.tolist(),
        }


@dataclass(frozen=True)
class RhythmExistenceCandidate:
    """
    Validation result for one extra extracted waveform row.
    """

    row_index: int
    exists: bool

    coverage_fraction: float
    support_span_fraction: float
    support_occupancy_fraction: float
    support_start_fraction: float | None
    support_end_fraction: float | None
    spacing_ratio: float | None
    activity_ratio: float

    best_lead: str | None
    raw_correlation: float
    morphology_score: float
    overlap_samples: int
    overlap_fraction: float

    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RhythmDetectionResult:
    """
    Combined rhythm-existence + rhythm-identity result.

    ``row_indices`` are indices into the oriented processed waveform-row tensor.
    """

    row_indices: tuple[int, ...]
    candidates: tuple[RhythmExistenceCandidate, ...]
    identification: RhythmIdentificationResult

    @property
    def detected_count(self) -> int:
        return len(self.row_indices)

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected_count": self.detected_count,
            "row_indices": list(self.row_indices),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "identification": self.identification.to_dict(),
        }


class RhythmIdentifier:
    """
    Identify ECG rhythm strips using waveform similarity.

    Parameters
    ----------
    min_correlation:
        Minimum centered-cosine/Pearson-like correlation for an inferred
        waveform match to be considered confident.

    min_margin:
        Minimum difference between the chosen lead and the strongest alternative.

    min_overlap_samples:
        Minimum number of paired finite samples required for a valid comparison.

    min_overlap_fraction:
        Minimum paired-overlap fraction, measured relative to the finite support
        of the canonical lead.  This prevents very tiny accidental overlaps from
        generating high correlations.

    enforce_unique:
        If True, multiple wildcard rhythm rows are assigned to distinct
        canonical leads using the Hungarian algorithm, matching the conceptual
        behavior of the original OpenECG rhythm logic.

        If False, each rhythm row independently chooses its best lead.  This
        allows two rhythm rows to resolve to the same lead.

    assign_ambiguous:
        Retained for configuration compatibility.  Wildcard rhythm assignment
        now follows the legacy OpenECG behavior exactly: a valid selected
        waveform match is applied even when the raw confidence margin is small.
        ``confident`` still reports the configured raw-correlation thresholds.

    legacy_prior_factor:
        Exact legacy rhythm prior factor.  The historical implementation used
        0.75 in ``1 - factor + factor * correlation``.  Leave this at 0.75 to
        reproduce the old behavior.

    absolute_correlation:
        Normally False.  ECG polarity matters; a waveform that is inverted
        should not be treated as the same lead.  Set True only for debugging or
        very specific upstream conventions.

    debug:
        Print a compact correlation report.
    """

    LEAD_CHANNEL_ORDER: tuple[str, ...] = LEAD_CHANNEL_ORDER

    def __init__(
        self,
        *,
        min_correlation: float = 0.60,
        min_margin: float = 0.03,
        min_overlap_samples: int = 20,
        min_overlap_fraction: float = 0.05,
        enforce_unique: bool = True,
        assign_ambiguous: bool = False,
        legacy_prior_factor: float = 0.75,
        max_lag_samples: int = 50,
        derivative_weight: float = 0.40,
        lag_overlap_retention: float = 0.80,
        existence_min_morphology_score: float = 0.80,
        existence_min_row_coverage: float = 0.45,
        existence_min_support_span_fraction: float = 0.70,
        existence_min_support_occupancy: float = 0.12,
        existence_min_spacing_ratio: float = 0.45,
        existence_max_spacing_ratio: float = 1.45,
        existence_min_activity_ratio: float = 0.08,
        existence_max_activity_ratio: float = 8.0,
        existence_min_legacy_correlation: float = 0.12,
        existence_min_legacy_overlap_fraction: float = 0.08,
        existence_min_overlap_fraction: float = 0.20,
        absolute_correlation: bool = False,
        debug: bool = False,
        deep_debug: bool = False,
    ) -> None:
        if not -1.0 <= min_correlation <= 1.0:
            raise ValueError(f"min_correlation must be in [-1, 1], got {min_correlation}")

        if min_margin < 0:
            raise ValueError(f"min_margin must be non-negative, got {min_margin}")

        if min_overlap_samples < 2:
            raise ValueError("min_overlap_samples must be at least 2")

        if not 0.0 <= min_overlap_fraction <= 1.0:
            raise ValueError("min_overlap_fraction must be in [0, 1]")

        self.min_correlation = float(min_correlation)
        self.min_margin = float(min_margin)
        self.min_overlap_samples = int(min_overlap_samples)
        self.min_overlap_fraction = float(min_overlap_fraction)
        self.enforce_unique = bool(enforce_unique)
        self.assign_ambiguous = bool(assign_ambiguous)

        if not 0.0 <= legacy_prior_factor <= 1.0:
            raise ValueError("legacy_prior_factor must be in [0, 1], " f"got {legacy_prior_factor}")

        self.legacy_prior_factor = float(legacy_prior_factor)

        if max_lag_samples < 0:
            raise ValueError(f"max_lag_samples must be non-negative, got {max_lag_samples}")
        if not 0.0 <= derivative_weight <= 1.0:
            raise ValueError("derivative_weight must be in [0, 1], " f"got {derivative_weight}")
        if not 0.0 < lag_overlap_retention <= 1.0:
            raise ValueError("lag_overlap_retention must be in (0, 1], " f"got {lag_overlap_retention}")

        self.max_lag_samples = int(max_lag_samples)
        self.derivative_weight = float(derivative_weight)
        self.lag_overlap_retention = float(lag_overlap_retention)

        if not -1.0 <= existence_min_morphology_score <= 1.0:
            raise ValueError("existence_min_morphology_score must be in [-1, 1]")
        if not 0.0 <= existence_min_row_coverage <= 1.0:
            raise ValueError("existence_min_row_coverage must be in [0, 1]")
        if not 0.0 <= existence_min_support_span_fraction <= 1.0:
            raise ValueError("existence_min_support_span_fraction must be in [0, 1]")
        if not 0.0 <= existence_min_support_occupancy <= 1.0:
            raise ValueError("existence_min_support_occupancy must be in [0, 1]")
        if existence_min_spacing_ratio < 0:
            raise ValueError("existence_min_spacing_ratio must be non-negative")
        if existence_max_spacing_ratio <= existence_min_spacing_ratio:
            raise ValueError("existence_max_spacing_ratio must be greater than " "existence_min_spacing_ratio")
        if existence_min_activity_ratio < 0:
            raise ValueError("existence_min_activity_ratio must be non-negative")
        if existence_max_activity_ratio <= existence_min_activity_ratio:
            raise ValueError("existence_max_activity_ratio must be greater than " "existence_min_activity_ratio")
        if not -1.0 <= existence_min_legacy_correlation <= 1.0:
            raise ValueError("existence_min_legacy_correlation must be in [-1, 1]")
        if not 0.0 <= existence_min_legacy_overlap_fraction <= 1.0:
            raise ValueError("existence_min_legacy_overlap_fraction must be in [0, 1]")
        if not 0.0 <= existence_min_overlap_fraction <= 1.0:
            raise ValueError("existence_min_overlap_fraction must be in [0, 1]")

        # Structural row evidence determines rhythm existence. These thresholds are retained for compatibility.
        self.existence_min_morphology_score = float(existence_min_morphology_score)
        # Retain the older coverage setting for existing YAML files.
        self.existence_min_row_coverage = float(existence_min_row_coverage)
        self.existence_min_support_span_fraction = float(existence_min_support_span_fraction)
        self.existence_min_support_occupancy = float(existence_min_support_occupancy)
        self.existence_min_spacing_ratio = float(existence_min_spacing_ratio)
        self.existence_max_spacing_ratio = float(existence_max_spacing_ratio)
        self.existence_min_activity_ratio = float(existence_min_activity_ratio)
        self.existence_max_activity_ratio = float(existence_max_activity_ratio)
        self.existence_min_legacy_correlation = float(existence_min_legacy_correlation)
        self.existence_min_legacy_overlap_fraction = float(existence_min_legacy_overlap_fraction)
        self.existence_min_overlap_fraction = float(existence_min_overlap_fraction)

        self.absolute_correlation = bool(absolute_correlation)
        self.debug = bool(debug)
        self.deep_debug = bool(deep_debug)

    @staticmethod
    def _debug_row_stats(
        row: torch.Tensor,
    ) -> dict[str, float | int | None]:
        """
        Summarize one extracted row without changing it.
        """
        finite_mask = torch.isfinite(row)

        finite_count = int(finite_mask.sum().item())

        length = max(
            1,
            int(row.numel()),
        )

        if finite_count == 0:
            return {
                "finite_count": 0,
                "finite_fraction": 0.0,
                "first": None,
                "last": None,
                "span_fraction": 0.0,
                "occupancy": 0.0,
                "mean": None,
                "std": 0.0,
                "min": None,
                "max": None,
            }

        indices = torch.nonzero(
            finite_mask,
            as_tuple=False,
        ).flatten()

        first = int(indices[0].item())
        last = int(indices[-1].item())

        span_samples = last - first + 1

        finite_values = row[finite_mask].float()

        return {
            "finite_count": finite_count,
            "finite_fraction": float(finite_count / length),
            "first": first,
            "last": last,
            "span_fraction": float(span_samples / length),
            "occupancy": float(
                finite_count
                / max(
                    1,
                    span_samples,
                )
            ),
            "mean": float(finite_values.mean().item()),
            "std": float(finite_values.std(unbiased=False).item()),
            "min": float(finite_values.min().item()),
            "max": float(finite_values.max().item()),
        }

    def _deep_debug_row_table(
        self,
        *,
        label: str,
        rows: torch.Tensor,
    ) -> None:
        if not self.deep_debug:
            return

        print()
        print(f"[RhythmIdentifier:DEEP] {label} " f"shape={tuple(rows.shape)}")

        for index in range(int(rows.shape[0])):
            stats = self._debug_row_stats(rows[index])

            mean_text = f"{stats['mean']:.2f}" if stats["mean"] is not None else "n/a"

            min_text = f"{stats['min']:.2f}" if stats["min"] is not None else "n/a"

            max_text = f"{stats['max']:.2f}" if stats["max"] is not None else "n/a"

            print(
                "    "
                f"row={index:02d} "
                f"finite={stats['finite_count']:5d} "
                f"frac={stats['finite_fraction']:.3f} "
                f"first={str(stats['first']):>5} "
                f"last={str(stats['last']):>5} "
                f"span={stats['span_fraction']:.3f} "
                f"occ={stats['occupancy']:.3f} "
                f"mean={mean_text:>9} "
                f"std={stats['std']:.3f} "
                f"range=[{min_text}, {max_text}]"
            )

    @staticmethod
    def _row_support_geometry(
        row: torch.Tensor,
    ) -> tuple[
        float,
        float,
    ]:
        """
        Return (support_span_fraction, occupancy_inside_span).
        """
        finite = torch.isfinite(row)

        finite_count = int(finite.sum().item())

        length = max(
            1,
            int(row.numel()),
        )

        if finite_count <= 0:
            return (
                0.0,
                0.0,
            )

        indices = torch.nonzero(
            finite,
            as_tuple=False,
        ).flatten()

        first = int(indices[0].item())

        last = int(indices[-1].item())

        span_samples = last - first + 1

        return (
            float(span_samples / length),
            float(
                finite_count
                / max(
                    1,
                    span_samples,
                )
            ),
        )

    def _select_main_row_indices(
        self,
        *,
        row_centers: Sequence[float],
        oriented_processed: torch.Tensor,
        main_row_count: int,
    ) -> tuple[
        tuple[int, ...],
        dict[str, Any],
    ]:
        """
        Select the physical rows that actually form the MAIN ECG grid.

        Previous rhythm-existence code assumed:
            first ``main_row_count`` sorted rows == main grid
            every later row == possible rhythm

        The debug cases disproved that assumption:

        * 00061:
          one main row was split into two overlapping extractor fragments at
          essentially the same y coordinate.  The first-N rule consumed both
          fragments as separate main rows and pushed the true third main row
          into the "rhythm candidate" set.

        * output.jpg:
          SignalExtractor returned a short spurious fragment ABOVE the real
          6-row grid.  The first-N rule consumed that fragment as main row 0
          and pushed the genuine sixth main row into the "rhythm candidate"
          set, producing a false rhythm.

        Main ECG rows form an approximately regular vertical sequence.  We
        therefore choose the ``main_row_count``-row subset with the strongest
        regular-spacing fit, while mildly preferring rows with useful horizontal
        support.  This uses waveform-row geometry only; no OCR/rhythm identity
        assumptions are introduced.
        """
        total_rows = len(row_centers)

        if total_rows < main_row_count:
            raise ValueError(f"Cannot select {main_row_count} main rows from " f"{total_rows} extracted rows.")

        if total_rows == main_row_count:
            indices = tuple(range(total_rows))

            return (
                indices,
                {
                    "score": 0.0,
                    "regularity": 0.0,
                    "spacing_cv": 0.0,
                    "span_penalty": 0.0,
                    "occupancy_penalty": 0.0,
                    "nominal_spacing": (
                        float(
                            np.median(
                                np.diff([row_centers[index] for index in indices if np.isfinite(row_centers[index])])
                            )
                        )
                        if main_row_count > 1
                        else float("nan")
                    ),
                },
            )

        support = [self._row_support_geometry(oriented_processed[index]) for index in range(total_rows)]

        valid_indices = [index for index, center in enumerate(row_centers) if np.isfinite(center)]

        if len(valid_indices) < main_row_count:
            raise ValueError("Not enough extracted rows have finite physical centers " "to identify the main ECG grid.")

        best_indices: tuple[int, ...] | None = None

        best_details: dict[str, Any] | None = None

        for combination in itertools.combinations(
            valid_indices,
            main_row_count,
        ):
            centers = np.asarray(
                [float(row_centers[index]) for index in combination],
                dtype=np.float64,
            )

            if main_row_count > 1:
                diffs = np.diff(centers)

                if np.any(diffs <= 1e-6):
                    continue

                # Fit center ~= intercept + spacing * row_number.
                row_numbers = np.arange(
                    main_row_count,
                    dtype=np.float64,
                )

                design = np.column_stack(
                    [
                        np.ones(
                            main_row_count,
                            dtype=np.float64,
                        ),
                        row_numbers,
                    ]
                )

                coefficients, *_ = np.linalg.lstsq(
                    design,
                    centers,
                    rcond=None,
                )

                fitted = design @ coefficients

                nominal_spacing = float(coefficients[1])

                if not np.isfinite(nominal_spacing) or nominal_spacing <= 1e-6:
                    continue

                regularity = float(np.sqrt(np.mean((centers - fitted) ** 2)) / nominal_spacing)

                spacing_cv = (
                    float(
                        np.std(diffs)
                        / max(
                            np.mean(diffs),
                            1e-8,
                        )
                    )
                    if diffs.size > 1
                    else 0.0
                )
            else:
                nominal_spacing = float("nan")
                regularity = 0.0
                spacing_cv = 0.0

            # Mild quality terms only.  Vertical regularity remains dominant.
            span_penalty = float(
                np.mean(
                    [
                        max(
                            0.0,
                            0.65 - support[index][0],
                        )
                        / 0.65
                        for index in combination
                    ]
                )
            )

            occupancy_penalty = float(
                np.mean(
                    [
                        max(
                            0.0,
                            0.60 - support[index][1],
                        )
                        / 0.60
                        for index in combination
                    ]
                )
            )

            # Prefer the upper sequence when two row subsets fit equally well.
            upper_tie_break = 1e-5 * float(combination[0])

            score = float(
                regularity + 0.25 * spacing_cv + 0.20 * span_penalty + 0.05 * occupancy_penalty + upper_tie_break
            )

            details = {
                "score": score,
                "regularity": regularity,
                "spacing_cv": spacing_cv,
                "span_penalty": span_penalty,
                "occupancy_penalty": occupancy_penalty,
                "nominal_spacing": nominal_spacing,
                "centers": centers.tolist(),
            }

            if best_details is None or score < float(best_details["score"]):
                best_indices = tuple(int(index) for index in combination)
                best_details = details

        if best_indices is None or best_details is None:
            best_indices = tuple(valid_indices[:main_row_count])

            best_details = {
                "score": float("inf"),
                "regularity": float("inf"),
                "spacing_cv": float("inf"),
                "span_penalty": float("nan"),
                "occupancy_penalty": float("nan"),
                "nominal_spacing": float("nan"),
                "centers": [float(row_centers[index]) for index in best_indices],
            }

        return (
            best_indices,
            best_details,
        )

    def _fuse_main_row_fragments(
        self,
        *,
        oriented_processed: torch.Tensor,
        row_centers: Sequence[float],
        main_indices: Sequence[int],
        typical_spacing: float,
    ) -> tuple[
        torch.Tensor,
        tuple[tuple[int, ...], ...],
    ]:
        """
        Fuse split extractor fragments that belong to the same physical main row.

        We keep original row indices unchanged for rhythm-candidate reporting.
        Fusion is used ONLY to construct better canonical MAIN references.

        A non-selected fragment is fused into a selected main row only when its
        physical y-center is very close relative to normal row spacing.
        """
        selected_set = {int(index) for index in main_indices}

        duplicate_threshold = max(
            3.0,
            (0.12 * typical_spacing if (np.isfinite(typical_spacing) and typical_spacing > 1e-8) else 8.0),
        )

        fused_rows: list[torch.Tensor] = []

        groups: list[tuple[int, ...]] = []

        for main_index in main_indices:
            main_center = float(row_centers[main_index])

            group = [int(main_index)]

            for candidate_index, candidate_center in enumerate(row_centers):
                if candidate_index in selected_set:
                    continue

                if not np.isfinite(candidate_center):
                    continue

                if abs(float(candidate_center) - main_center) <= duplicate_threshold:
                    group.append(int(candidate_index))

            group = sorted(set(group))

            stack = oriented_processed[
                group,
                :,
            ]

            finite = torch.isfinite(stack)

            counts = finite.sum(dim=0)

            summed = torch.where(
                finite,
                stack,
                torch.zeros_like(stack),
            ).sum(dim=0)

            fused = torch.full_like(
                stack[0],
                float("nan"),
            )

            valid = counts > 0

            fused[valid] = summed[valid] / counts[valid].to(summed.dtype)

            fused_rows.append(fused)

            groups.append(tuple(group))

        return (
            torch.stack(fused_rows),
            tuple(groups),
        )

    def _identify_legacy_from_selected_processed(
        self,
        *,
        canonical: torch.Tensor,
        rhythm_lines: torch.Tensor,
    ) -> RhythmIdentificationResult:
        """
        Apply the exact historical identity scoring to already-selected rows.

        Main-row selection/fusion happens before this helper.  Identity itself
        remains:
            corrected zero-lag overlap-local cosine
            + exact old II/V1/V5 prior
            + Hungarian assignment.
        """
        num_rhythm = int(rhythm_lines.shape[0])

        if num_rhythm <= 0:
            return self._empty_result()

        num_leads = len(LEAD_CHANNEL_ORDER)

        correlations = np.full(
            (
                num_rhythm,
                num_leads,
            ),
            -1.0,
            dtype=np.float32,
        )

        overlaps = np.zeros(
            (
                num_rhythm,
                num_leads,
            ),
            dtype=np.int32,
        )

        overlap_fractions = np.zeros(
            (
                num_rhythm,
                num_leads,
            ),
            dtype=np.float32,
        )

        valid_matrix = np.zeros(
            (
                num_rhythm,
                num_leads,
            ),
            dtype=np.bool_,
        )

        for rhythm_index in range(num_rhythm):
            rhythm = rhythm_lines[rhythm_index]

            for lead_index in range(num_leads):
                (
                    corr,
                    overlap,
                    overlap_fraction,
                    is_valid,
                ) = self._legacy_nan_cossim(
                    rhythm,
                    canonical[lead_index],
                )

                correlations[
                    rhythm_index,
                    lead_index,
                ] = corr

                overlaps[
                    rhythm_index,
                    lead_index,
                ] = overlap

                overlap_fractions[
                    rhythm_index,
                    lead_index,
                ] = overlap_fraction

                valid_matrix[
                    rhythm_index,
                    lead_index,
                ] = is_valid

        scores = correlations.astype(
            np.float64,
            copy=True,
        )

        preferred = self._legacy_preferred_lead_indices(num_rhythm)

        for lead_index in preferred:
            scores[
                :,
                lead_index,
            ] = self._inflate_correlation(
                scores[
                    :,
                    lead_index,
                ]
            )

        try:
            assignment_rows, assignment_cols = linear_sum_assignment(-scores)
        except ValueError:
            return self._empty_result()

        selected_by_row = {
            int(row): int(col)
            for row, col in zip(
                assignment_rows,
                assignment_cols,
            )
        }

        matches: list[RhythmMatch] = []

        for rhythm_index in range(num_rhythm):
            lead_index = selected_by_row.get(rhythm_index)

            if lead_index is None:
                matches.append(
                    self._unresolved_match(
                        rhythm_index,
                        correlations,
                        overlaps,
                        overlap_fractions,
                        valid_matrix,
                        reason=("Legacy Hungarian assignment returned no lead."),
                    )
                )
                continue

            selected_corr = float(
                correlations[
                    rhythm_index,
                    lead_index,
                ]
            )

            selected_score = float(
                scores[
                    rhythm_index,
                    lead_index,
                ]
            )

            raw_alternatives = [
                float(
                    correlations[
                        rhythm_index,
                        j,
                    ]
                )
                for j in range(num_leads)
                if j != lead_index
            ]

            second_raw = max(raw_alternatives) if raw_alternatives else -1.0

            raw_margin = selected_corr - second_raw

            score_alternatives = [
                float(
                    scores[
                        rhythm_index,
                        j,
                    ]
                )
                for j in range(num_leads)
                if j != lead_index
            ]

            second_score = max(score_alternatives) if score_alternatives else -1.0

            score_margin = selected_score - second_score

            raw_best_index = int(np.argmax(correlations[rhythm_index]))

            selected_valid = bool(
                valid_matrix[
                    rhythm_index,
                    lead_index,
                ]
            )

            confident = selected_valid and selected_corr >= self.min_correlation and raw_margin >= self.min_margin

            candidates = tuple(
                sorted(
                    (
                        RhythmCandidate(
                            lead=lead,
                            correlation=float(
                                correlations[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                            assignment_score=float(
                                scores[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                            overlap_samples=int(
                                overlaps[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                            overlap_fraction=float(
                                overlap_fractions[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                            valid=bool(
                                valid_matrix[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                        )
                        for j, lead in enumerate(LEAD_CHANNEL_ORDER)
                    ),
                    key=lambda candidate: (
                        candidate.valid,
                        candidate.assignment_score,
                    ),
                    reverse=True,
                )
            )

            matches.append(
                RhythmMatch(
                    rhythm_index=rhythm_index,
                    lead=LEAD_CHANNEL_ORDER[lead_index],
                    correlation=selected_corr,
                    second_best_correlation=float(second_raw),
                    margin=float(raw_margin),
                    assignment_score=selected_score,
                    second_best_assignment_score=float(second_score),
                    assignment_margin=float(score_margin),
                    overlap_samples=int(
                        overlaps[
                            rhythm_index,
                            lead_index,
                        ]
                    ),
                    overlap_fraction=float(
                        overlap_fractions[
                            rhythm_index,
                            lead_index,
                        ]
                    ),
                    confident=bool(confident),
                    assigned=bool(selected_valid),
                    source="waveform",
                    raw_best_lead=LEAD_CHANNEL_ORDER[raw_best_index],
                    raw_best_correlation=float(
                        correlations[
                            rhythm_index,
                            raw_best_index,
                        ]
                    ),
                    candidates=candidates,
                    reason=(
                        "Main rows selected from physical row geometry; "
                        "identity uses exact legacy zero-lag correlation "
                        "+ old II/V1/V5 prior + Hungarian assignment."
                    ),
                )
            )

        matches.sort(key=lambda match: match.rhythm_index)

        return RhythmIdentificationResult(
            matches=tuple(matches),
            resolved_leads=tuple(match.lead for match in matches if (match.assigned and match.lead is not None)),
            correlation_matrix=correlations,
            overlap_matrix=overlaps,
        )

    # Public API

    def __call__(
        self,
        rhythm_lines: torch.Tensor,
        canonical_lines: torch.Tensor,
        expected_rhythm_leads: Sequence[str] | None = None,
    ) -> RhythmIdentificationResult:
        return self.identify(
            rhythm_lines=rhythm_lines,
            canonical_lines=canonical_lines,
            expected_rhythm_leads=expected_rhythm_leads,
        )

    def identify(
        self,
        *,
        rhythm_lines: torch.Tensor,
        canonical_lines: torch.Tensor,
        expected_rhythm_leads: Sequence[str] | None = None,
    ) -> RhythmIdentificationResult:
        """
        Identify one or more rhythm rows.

        ``expected_rhythm_leads`` normally comes from the selected layout's
        ``rhythm_leads`` field.  For the current OpenECG layouts this is usually
        one or more "Any" entries.
        """

        rhythm_lines = self._normalize_rhythm_shape(rhythm_lines)
        self._validate_inputs(rhythm_lines, canonical_lines)

        num_rhythm = int(rhythm_lines.shape[0])

        if expected_rhythm_leads is None:
            expected = ["Any"] * num_rhythm
        else:
            expected = [self._normalize_expected_lead(value) for value in expected_rhythm_leads]

            if len(expected) != num_rhythm:
                raise ValueError(
                    "expected_rhythm_leads length must equal number of rhythm "
                    f"rows: got {len(expected)} expected labels for "
                    f"{num_rhythm} rhythm rows"
                )

        (
            correlation_matrix,
            overlap_matrix,
            overlap_fraction_matrix,
            valid_matrix,
        ) = self._build_similarity_matrices(
            rhythm_lines,
            canonical_lines,
        )

        matches = self._assign(
            expected=expected,
            correlation_matrix=correlation_matrix,
            overlap_matrix=overlap_matrix,
            overlap_fraction_matrix=overlap_fraction_matrix,
            valid_matrix=valid_matrix,
        )

        resolved = tuple(match.lead for match in matches if match.assigned and match.lead is not None)

        result = RhythmIdentificationResult(
            matches=tuple(matches),
            resolved_leads=resolved,
            correlation_matrix=correlation_matrix,
            overlap_matrix=overlap_matrix,
        )

        if self.debug:
            self._print_report(result)

        return result

    def identify_from_layout(
        self,
        *,
        lines: torch.Tensor,
        canonical_lines: torch.Tensor,
        layout_def: Mapping[str, Any],
        main_row_count: int | None = None,
    ) -> RhythmIdentificationResult:
        """
        Convenience method for use after layout identification.

        It extracts the rhythm rows from ``lines`` using the selected layout
        definition and then calls ``identify``.

        ``lines`` should already be in the orientation/polarity used for
        canonicalization.  If the selected layout was flipped, perform that
        correction before calling this method.
        """

        if lines.ndim != 2:
            raise ValueError(f"lines must have shape [rows, width], got {tuple(lines.shape)}")

        rhythm_specs = list(
            layout_def.get(
                "rhythm_leads",
                [],
            )
        )

        rhythm_count = len(rhythm_specs)

        if rhythm_count == 0:
            return self._empty_result()

        if main_row_count is None:
            layout_meta = layout_def.get(
                "layout",
                {},
            )
            main_row_count = int(
                layout_meta.get(
                    "rows",
                    0,
                )
            )

        if main_row_count < 0:
            raise ValueError(f"main_row_count cannot be negative, got {main_row_count}")

        required_rows = main_row_count + rhythm_count

        if lines.shape[0] < required_rows:
            raise ValueError(
                "Not enough extracted waveform rows for selected layout: "
                f"layout expects at least {required_rows} rows "
                f"({main_row_count} main + {rhythm_count} rhythm), "
                f"but lines has {lines.shape[0]}"
            )

        # Use the declared rows immediately below the main grid.
        rhythm_lines = lines[
            main_row_count : main_row_count + rhythm_count,
            :,
        ]

        return self.identify(
            rhythm_lines=rhythm_lines,
            canonical_lines=canonical_lines,
            expected_rhythm_leads=rhythm_specs,
        )

    def apply_matches(
        self,
        canonical_lines: torch.Tensor,
        rhythm_lines: torch.Tensor,
        matches: Sequence[RhythmMatch],
        *,
        clone: bool = True,
    ) -> torch.Tensor:
        """
        Replace matched canonical lead rows with their full-width rhythm traces.

        Only matches with ``assigned=True`` are applied.

        This mirrors the useful behavior of the original OpenECG identifier:
        once a full-width rhythm strip is confidently identified, it provides
        more samples for that canonical lead than the short main-grid segment.
        """

        rhythm_lines = self._normalize_rhythm_shape(rhythm_lines)
        self._validate_inputs(rhythm_lines, canonical_lines)

        output = canonical_lines.clone() if clone else canonical_lines

        for match in matches:
            if not match.assigned or match.lead is None:
                continue

            if not 0 <= match.rhythm_index < rhythm_lines.shape[0]:
                raise IndexError(
                    f"Rhythm match index {match.rhythm_index} is outside "
                    f"rhythm_lines with {rhythm_lines.shape[0]} rows"
                )

            lead_index = LEAD_TO_INDEX[match.lead]

            output[
                lead_index,
                :,
            ] = rhythm_lines[
                match.rhythm_index,
                :,
            ]

        return output

    def identify_and_apply(
        self,
        *,
        rhythm_lines: torch.Tensor,
        canonical_lines: torch.Tensor,
        expected_rhythm_leads: Sequence[str] | None = None,
        clone: bool = True,
    ) -> tuple[torch.Tensor, RhythmIdentificationResult]:
        """
        Convenience wrapper returning:
            (canonical_lines_with_rhythm, identification_result)
        """

        result = self.identify(
            rhythm_lines=rhythm_lines,
            canonical_lines=canonical_lines,
            expected_rhythm_leads=expected_rhythm_leads,
        )

        updated = self.apply_matches(
            canonical_lines,
            rhythm_lines,
            result.matches,
            clone=clone,
        )

        return updated, result

    def save_debug(
        self,
        result: RhythmIdentificationResult,
        output_dir: str | Path,
    ) -> None:
        """Save a JSON representation and correlation CSV."""

        output_dir = Path(output_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        with (output_dir / "rhythm_identification.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                result.to_dict(),
                file,
                indent=2,
                ensure_ascii=False,
            )

        header = ",".join(LEAD_CHANNEL_ORDER)

        np.savetxt(
            output_dir / "rhythm_correlations.csv",
            result.correlation_matrix,
            delimiter=",",
            header=header,
            comments="",
            fmt="%.7f",
        )

    # Legacy waveform matching

    @staticmethod
    def _legacy_merge_nonoverlapping_lines(
        lines: torch.Tensor,
    ) -> torch.Tensor:
        """Exact row-merging logic from the original LeadIdentifier."""
        if lines.ndim != 2:
            raise ValueError(f"Expected [rows, width], got {tuple(lines.shape)}")

        lines = lines.clone()

        if lines.shape[0] > 1:
            means = torch.nanmean(lines, dim=1)
            lines = lines[torch.argsort(means)]

        changed = True
        while changed and lines.shape[0] > 1:
            changed = False
            new_lines: list[torch.Tensor] = []
            i = 0

            while i < lines.shape[0]:
                if i < lines.shape[0] - 1:
                    row1 = lines[i]
                    row2 = lines[i + 1]
                    overlap = ~(torch.isnan(row1) | torch.isnan(row2))

                    if not torch.any(overlap):
                        new_lines.append(
                            torch.where(
                                torch.isnan(row1),
                                row2,
                                row1,
                            )
                        )
                        i += 2
                        changed = True
                        continue

                new_lines.append(lines[i])
                i += 1

            lines = torch.stack(new_lines)

        return lines

    @staticmethod
    def _legacy_interpolate_lines(
        lines: torch.Tensor,
        target_num_samples: int,
    ) -> torch.Tensor:
        """
        Exact interpolation behavior from the old LeadIdentifier:
        np.interp is given the entire row, including any NaNs.
        """
        if lines.shape[1] == target_num_samples:
            return lines

        x = np.linspace(
            0.0,
            1.0,
            num=lines.shape[1],
        )
        x_new = np.linspace(
            0.0,
            1.0,
            num=target_num_samples,
        )

        output: list[torch.Tensor] = []

        for row in lines:
            row_np = row.detach().cpu().numpy().astype(np.float64, copy=False)

            interpolated = np.interp(
                x_new,
                x,
                row_np,
            )

            output.append(
                torch.tensor(
                    interpolated,
                    dtype=lines.dtype,
                    device=lines.device,
                )
            )

        if not output:
            return torch.empty(
                (0, target_num_samples),
                dtype=lines.dtype,
                device=lines.device,
            )

        return torch.stack(output)

    def _legacy_preprocess_raw_lines(
        self,
        raw_lines: torch.Tensor,
        *,
        avg_pixel_per_mm: float,
        mv_per_mm: float = 0.1,
        target_num_samples: int = 5000,
        required_valid_samples: int = 3,
    ) -> torch.Tensor:
        """
        Reproduce the old:
            merge -> normalize -> crop -> interpolate -> negate
        sequence from LeadIdentifier.__call__.
        """
        if avg_pixel_per_mm <= 0:
            raise ValueError(f"avg_pixel_per_mm must be positive, got {avg_pixel_per_mm}")

        lines = self._legacy_merge_nonoverlapping_lines(raw_lines)

        lines = lines - torch.nanmean(
            lines,
            dim=1,
            keepdim=True,
        )

        lines = lines * (mv_per_mm / avg_pixel_per_mm) * 1000

        counts = (
            torch.sum(
                ~torch.isnan(lines),
                dim=0,
            )
            .detach()
            .cpu()
            .numpy()
        )

        valid = counts >= required_valid_samples

        if np.any(valid):
            first_valid = int(np.argmax(valid))
            last_valid = lines.shape[1] - int(np.argmax(valid[::-1])) - 1

            if first_valid <= last_valid:
                lines = lines[
                    :,
                    first_valid : last_valid + 1,
                ]

        lines = self._legacy_interpolate_lines(
            lines,
            target_num_samples,
        )

        return -lines

    @staticmethod
    def _legacy_layout_rows(
        layout_def: Mapping[str, Any],
    ) -> list[list[str]]:
        leads = layout_def.get(
            "leads",
            [],
        )

        rows: list[list[str]] = []

        for row in leads:
            if isinstance(row, list):
                rows.append([str(lead) for lead in row])
            else:
                rows.append([str(row)])

        return rows

    @staticmethod
    def _legacy_orient_processed_lines(
        processed_lines: torch.Tensor,
        *,
        flip: bool,
    ) -> torch.Tensor:
        """
        Orientation used by the historical LeadIdentifier canonicalizer.
        """
        lines = processed_lines.clone()

        if not flip:
            return lines

        lines = torch.flip(
            lines,
            dims=[0, 1],
        )

        valid_values = lines[~torch.isnan(lines)]

        lines_max = (
            valid_values.max()
            if valid_values.numel() > 0
            else torch.tensor(
                1.0,
                dtype=lines.dtype,
                device=lines.device,
            )
        )

        return lines_max - lines

    def _legacy_build_references(
        self,
        processed_lines: torch.Tensor,
        *,
        layout_def: Mapping[str, Any],
        flip: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Recreate the exact main-lead reference tensor and rhythm rows used by
        the original LeadIdentifier._canonicalize_lines().
        """
        lines = self._legacy_orient_processed_lines(
            processed_lines,
            flip=flip,
        )

        width = int(lines.shape[1])
        canonical = torch.full(
            (
                len(LEAD_CHANNEL_ORDER),
                width,
            ),
            float("nan"),
            dtype=lines.dtype,
            device=lines.device,
        )

        cols = int(
            layout_def.get(
                "layout",
                {},
            ).get(
                "cols",
                1,
            )
        )
        chunk_width = width // cols

        for row_index, layout_row in enumerate(self._legacy_layout_rows(layout_def)):
            if row_index >= lines.shape[0]:
                continue

            for col_index, raw_lead in enumerate(layout_row):
                start = col_index * chunk_width
                end = (col_index + 1) * chunk_width if col_index < cols - 1 else width

                lead = str(raw_lead)
                sign = 1

                if lead.startswith("-"):
                    lead = lead[1:]
                    sign = -1

                if lead not in LEAD_TO_INDEX:
                    continue

                canonical[
                    LEAD_TO_INDEX[lead],
                    start:end,
                ] = (
                    sign
                    * lines[
                        row_index,
                        start:end,
                    ]
                )

        num_rhythm = len(
            layout_def.get(
                "rhythm_leads",
                [],
            )
        )

        if num_rhythm <= 0:
            rhythm_lines = torch.empty(
                (0, width),
                dtype=lines.dtype,
                device=lines.device,
            )
        else:
            if lines.shape[0] < num_rhythm:
                raise ValueError("Not enough rows for declared rhythm leads.")

            rhythm_lines = lines[
                -num_rhythm:,
                :,
            ]

        return canonical, rhythm_lines

    def _legacy_nan_cossim(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> tuple[
        float,
        int,
        float,
        bool,
    ]:
        """
        Corrected old cosine implementation:
        apply the common finite mask BEFORE calculating either mean.
        """
        mask = ~(torch.isnan(x) | torch.isnan(y))

        overlap_samples = int(mask.sum().item())
        reference_support = int(torch.isfinite(y).sum().item())
        overlap_fraction = overlap_samples / reference_support if reference_support > 0 else 0.0

        if not torch.any(mask):
            return (
                -1.0,
                overlap_samples,
                float(overlap_fraction),
                False,
            )

        x_overlap = x[mask].float()
        y_overlap = y[mask].float()

        if x_overlap.numel() <= 1 or y_overlap.numel() <= 1:
            return (
                -1.0,
                overlap_samples,
                float(overlap_fraction),
                False,
            )

        x_norm = x_overlap - x_overlap.mean()
        y_norm = y_overlap - y_overlap.mean()

        x_len = torch.linalg.norm(x_norm)
        y_len = torch.linalg.norm(y_norm)

        if (
            not torch.isfinite(x_len)
            or not torch.isfinite(y_len)
            or float(x_len.item()) <= 1e-8
            or float(y_len.item()) <= 1e-8
        ):
            return (
                -1.0,
                overlap_samples,
                float(overlap_fraction),
                False,
            )

        corr = float(
            torch.dot(
                x_norm / x_len,
                y_norm / y_len,
            ).item()
        )

        corr = float(
            np.clip(
                corr,
                -1.0,
                1.0,
            )
        )

        if self.absolute_correlation:
            corr = abs(corr)

        return (
            corr,
            overlap_samples,
            float(overlap_fraction),
            True,
        )

    @staticmethod
    def _centered_corr_from_vectors(
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> float:
        """Centered cosine/Pearson correlation for already paired vectors."""
        if x.numel() <= 1 or y.numel() <= 1:
            return -1.0

        x = x.float()
        y = y.float()

        x = x - x.mean()
        y = y - y.mean()

        x_norm = torch.linalg.norm(x)
        y_norm = torch.linalg.norm(y)

        if (
            not torch.isfinite(x_norm)
            or not torch.isfinite(y_norm)
            or float(x_norm.item()) <= 1e-8
            or float(y_norm.item()) <= 1e-8
        ):
            return -1.0

        return float(
            torch.dot(
                x / x_norm,
                y / y_norm,
            ).item()
        )

    def _robust_pair_score(
        self,
        rhythm: torch.Tensor,
        reference: torch.Tensor,
    ) -> tuple[
        float,
        float,
        int,
        float,
        bool,
    ]:
        """
        Robust morphology comparison with overlap-safe lag selection.

        The previous implementation could choose a lag because a very small
        surviving overlap happened to correlate extremely well.  For example,
        a candidate with 688 usable samples could be reduced to only 240
        samples and then win on that cherry-picked fragment.

        This implementation uses two passes:

        1. Measure the finite paired overlap at every allowed lag.
        2. Find the maximum achievable overlap for this rhythm/reference pair.
        3. Reject any lag that retains less than ``lag_overlap_retention`` of
           that maximum overlap.
        4. Only then compare waveform + derivative morphology scores.

        With the default ``lag_overlap_retention=0.80``, if a lead can provide
        688 paired samples, a lag must keep at least ceil(0.80 * 688) = 551
        samples.  A 240-sample cherry-picked match is therefore impossible.

        Returns
        -------
        direct_corr:
            Zero-lag locally-centered waveform correlation, for diagnostics.

        robust_score:
            Best eligible small-lag composite of waveform correlation and
            first-derivative correlation.  This is used for assignment before
            the legacy II/V1/V5 prior.

        overlap_samples:
            Paired finite samples at the selected lag.

        overlap_fraction:
            Selected overlap relative to finite reference support.

        valid:
            Whether a usable comparison existed.
        """
        (
            direct_corr,
            _direct_overlap,
            _direct_fraction,
            _direct_valid,
        ) = self._legacy_nan_cossim(
            rhythm,
            reference,
        )

        reference_support = int(torch.isfinite(reference).sum().item())

        if reference_support <= 1:
            return (
                direct_corr,
                -1.0,
                0,
                0.0,
                False,
            )

        length = int(
            min(
                rhythm.numel(),
                reference.numel(),
            )
        )

        if length <= 1:
            return (
                direct_corr,
                -1.0,
                0,
                0.0,
                False,
            )

        rhythm = rhythm[:length]
        reference = reference[:length]

        # Do not let the lag range become disproportionate on short signals.
        max_lag = min(
            self.max_lag_samples,
            max(
                0,
                length // 20,
            ),
        )

        # Measure the available overlap at each lag.
        lag_data: list[
            tuple[
                int,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                int,
            ]
        ] = []

        max_achievable_overlap = 0

        for lag in range(
            -max_lag,
            max_lag + 1,
        ):
            if lag < 0:
                r = rhythm[: length + lag]
                c = reference[-lag:]
            elif lag > 0:
                r = rhythm[lag:]
                c = reference[: length - lag]
            else:
                r = rhythm
                c = reference

            if r.numel() <= 2 or c.numel() <= 2:
                continue

            finite = torch.isfinite(r) & torch.isfinite(c)

            overlap = int(finite.sum().item())

            lag_data.append(
                (
                    lag,
                    r,
                    c,
                    finite,
                    overlap,
                )
            )

            if overlap > max_achievable_overlap:
                max_achievable_overlap = overlap

        if max_achievable_overlap <= 1:
            return (
                direct_corr,
                -1.0,
                0,
                0.0,
                False,
            )

        absolute_min_required = max(
            20,
            min(
                self.min_overlap_samples,
                reference_support,
            ),
        )

        retained_overlap_required = int(np.ceil(self.lag_overlap_retention * max_achievable_overlap))

        min_required = max(
            absolute_min_required,
            retained_overlap_required,
        )

        # Score lags that preserve enough of the available data.
        best_score = -1.0
        best_overlap = 0
        best_fraction = 0.0
        best_lag_abs = None
        found = False

        for (
            lag,
            r,
            c,
            finite,
            overlap,
        ) in lag_data:
            if overlap < min_required:
                continue

            r_values = r[finite]

            c_values = c[finite]

            wave_corr = self._centered_corr_from_vectors(
                r_values,
                c_values,
            )

            # Require finite endpoints so derivative correlation skips NaN gaps.
            derivative_finite = (
                torch.isfinite(r[:-1]) & torch.isfinite(r[1:]) & torch.isfinite(c[:-1]) & torch.isfinite(c[1:])
            )

            derivative_count = int(derivative_finite.sum().item())

            if derivative_count >= max(
                10,
                min_required // 2,
            ):
                dr = (r[1:] - r[:-1])[derivative_finite]

                dc = (c[1:] - c[:-1])[derivative_finite]

                derivative_corr = self._centered_corr_from_vectors(
                    dr,
                    dc,
                )
            else:
                # Use amplitude correlation when too few adjacent samples are available.
                derivative_corr = wave_corr

            if self.absolute_correlation:
                wave_corr = abs(wave_corr)
                derivative_corr = abs(derivative_corr)

            robust_score = (1.0 - self.derivative_weight) * wave_corr + self.derivative_weight * derivative_corr

            overlap_fraction = overlap / reference_support

            # Rank by morphology score, overlap, then smallest absolute lag.
            is_better = False

            if not found:
                is_better = True
            elif robust_score > best_score + 1e-6:
                is_better = True
            elif abs(robust_score - best_score) <= 1e-6:
                if overlap > best_overlap:
                    is_better = True
                elif overlap == best_overlap and (best_lag_abs is None or abs(lag) < best_lag_abs):
                    is_better = True

            if is_better:
                best_score = float(robust_score)
                best_overlap = int(overlap)
                best_fraction = float(overlap_fraction)
                best_lag_abs = abs(lag)
                found = True

        if not found:
            return (
                direct_corr,
                -1.0,
                0,
                0.0,
                False,
            )

        if best_overlap < retained_overlap_required:
            raise RuntimeError(
                "Internal rhythm overlap-selection error: selected lag kept "
                f"{best_overlap} samples but required at least "
                f"{retained_overlap_required} of max "
                f"{max_achievable_overlap}."
            )

        return (
            float(direct_corr),
            float(
                np.clip(
                    best_score,
                    -1.0,
                    1.0,
                )
            ),
            int(best_overlap),
            float(best_fraction),
            True,
        )

    @staticmethod
    def _finite_std(
        row: torch.Tensor,
    ) -> float:
        finite = row[torch.isfinite(row)]

        if finite.numel() <= 1:
            return 0.0

        value = torch.std(
            finite.float(),
            unbiased=False,
        )

        if not torch.isfinite(value):
            return 0.0

        return float(value.item())

    def detect_and_identify_from_raw_lines(
        self,
        *,
        raw_lines: torch.Tensor,
        main_layout_def: Mapping[str, Any],
        avg_pixel_per_mm: float,
        max_rhythm_rows: int,
        flip: bool = False,
        mv_per_mm: float = 0.1,
        target_num_samples: int = 5000,
        required_valid_samples: int = 3,
    ) -> RhythmDetectionResult:
        """
        Detect rhythm strips without assuming that the first N extracted rows
        are automatically the MAIN grid.

        The main-row selection step is the key correction for two opposite
        production failures:
          - split/duplicate main rows causing missed real rhythms;
          - spurious rows above the grid causing a real main row to be called
            rhythm.

        Returned ``row_indices`` remain indices into the same oriented processed
        row tensor used by the wrapper; row count/order is NOT changed.
        """
        if self.deep_debug:
            print()
            print("=" * 110)
            print("RHYTHM ROW SELECTION")
            print("=" * 110)
            print(
                "[RhythmIdentifier:DEEP] "
                f"main_layout_rows="
                f"{main_layout_def.get('layout', {}).get('rows')} "
                f"main_layout_cols="
                f"{main_layout_def.get('layout', {}).get('cols')} "
                f"max_rhythm_rows={max_rhythm_rows} "
                f"flip={flip} "
                f"raw_lines_shape={tuple(raw_lines.shape)} "
                f"target_num_samples={target_num_samples}"
            )

            self._deep_debug_row_table(
                label="RAW SignalExtractor rows BEFORE legacy merge",
                rows=raw_lines,
            )

        if max_rhythm_rows <= 0:
            return RhythmDetectionResult(
                row_indices=(),
                candidates=(),
                identification=self._empty_result(),
            )

        main_row_count = int(
            main_layout_def.get(
                "layout",
                {},
            ).get(
                "rows",
                0,
            )
        )

        if main_row_count <= 0:
            raise ValueError("main_layout_def must declare a positive layout.rows")

        merged_raw = self._legacy_merge_nonoverlapping_lines(raw_lines)

        processed = self._legacy_preprocess_raw_lines(
            raw_lines,
            avg_pixel_per_mm=avg_pixel_per_mm,
            mv_per_mm=mv_per_mm,
            target_num_samples=target_num_samples,
            required_valid_samples=required_valid_samples,
        )

        if merged_raw.shape[0] != processed.shape[0]:
            raise RuntimeError(
                "Rhythm row alignment failed: merged_raw has "
                f"{merged_raw.shape[0]} rows while processed has "
                f"{processed.shape[0]}."
            )

        oriented_processed = self._legacy_orient_processed_lines(
            processed,
            flip=flip,
        )

        if flip:
            oriented_raw = torch.flip(
                merged_raw,
                dims=[
                    0,
                    1,
                ],
            )
        else:
            oriented_raw = merged_raw

        total_rows = int(oriented_processed.shape[0])

        if self.deep_debug:
            print(
                "[RhythmIdentifier:DEEP] row-count transition: "
                f"raw={raw_lines.shape[0]} -> "
                f"legacy_merged={merged_raw.shape[0]} -> "
                f"processed={processed.shape[0]}"
            )

            self._deep_debug_row_table(
                label="ROWS AFTER _legacy_merge_nonoverlapping_lines",
                rows=merged_raw,
            )

            self._deep_debug_row_table(
                label="ROWS AFTER legacy normalize/interpolate",
                rows=processed,
            )

        if total_rows < main_row_count:
            if self.debug or self.deep_debug:
                print(
                    "[RhythmIdentifier] RHYTHM_EXISTENCE: fewer extracted "
                    f"rows ({total_rows}) than main layout rows "
                    f"({main_row_count}); no rhythm can be established."
                )

            return RhythmDetectionResult(
                row_indices=(),
                candidates=(),
                identification=self._empty_result(),
            )

        raw_centers: list[float] = []

        for row in oriented_raw:
            finite = row[torch.isfinite(row)]

            raw_centers.append((float(finite.float().mean().item()) if finite.numel() > 0 else float("nan")))

        # Negate row centers after a 180-degree flip to preserve their top-to-bottom ordering.
        geometry_centers = [(-center if (flip and np.isfinite(center)) else center) for center in raw_centers]

        (
            main_indices,
            main_selection_details,
        ) = self._select_main_row_indices(
            row_centers=geometry_centers,
            oriented_processed=oriented_processed,
            main_row_count=main_row_count,
        )

        main_centers = [float(geometry_centers[index]) for index in main_indices]

        main_spacings = [
            main_centers[index + 1] - main_centers[index]
            for index in range(len(main_centers) - 1)
            if (main_centers[index + 1] - main_centers[index]) > 1e-6
        ]

        typical_spacing = float(np.median(main_spacings)) if main_spacings else float("nan")

        (
            fused_main_processed,
            fusion_groups,
        ) = self._fuse_main_row_fragments(
            oriented_processed=oriented_processed,
            row_centers=geometry_centers,
            main_indices=main_indices,
            typical_spacing=typical_spacing,
        )

        layout_without_rhythm = dict(main_layout_def)

        layout_without_rhythm["rhythm_leads"] = []

        # fused_main_processed is already in final orientation.
        canonical, _ = self._legacy_build_references(
            fused_main_processed,
            layout_def=layout_without_rhythm,
            flip=False,
        )

        main_activities = [
            self._finite_std(fused_main_processed[index]) for index in range(fused_main_processed.shape[0])
        ]

        positive_main_activities = [value for value in main_activities if (np.isfinite(value) and value > 1e-8)]

        typical_activity = float(np.median(positive_main_activities)) if positive_main_activities else 0.0

        last_main_index = max(main_indices)

        # Only rows below the selected main grid are candidates for rhythm strips.
        candidate_indices = [
            index
            for index in range(
                last_main_index + 1,
                total_rows,
            )
            if np.isfinite(geometry_centers[index])
        ]

        # Bound the rhythm-row search while allowing for artifacts below the main grid.
        candidate_indices = candidate_indices[: (max(1, max_rhythm_rows) + 3)]

        if self.deep_debug:
            print()
            print("[RhythmIdentifier:DEEP] MAIN ROW SELECTION")
            print(
                "    all_geometry_centers=",
                geometry_centers,
            )
            print(
                "    selected_main_indices=",
                list(main_indices),
            )
            print(
                "    selected_main_centers=",
                main_centers,
            )
            print(
                "    selection_details=",
                main_selection_details,
            )
            print(
                "    typical_spacing=",
                typical_spacing,
            )
            print(
                "    fusion_groups=",
                fusion_groups,
            )
            print(
                "    main_activities=",
                main_activities,
            )
            print(
                "    typical_activity=",
                typical_activity,
            )
            print(
                "    rhythm_candidate_indices_after_main=",
                candidate_indices,
            )

        if not candidate_indices:
            if self.debug or self.deep_debug:
                print("[RhythmIdentifier] RHYTHM_EXISTENCE: no rows remain " "below the selected MAIN row sequence.")

            return RhythmDetectionResult(
                row_indices=(),
                candidates=(),
                identification=self._empty_result(),
            )

        candidates: list[RhythmExistenceCandidate] = []

        accepted_indices: list[int] = []

        for row_index in candidate_indices:
            candidate = oriented_processed[row_index]

            finite_mask = torch.isfinite(candidate)

            finite_count = int(finite_mask.sum().item())

            finite_fraction = float(finite_mask.float().mean().item())

            support_span_fraction = 0.0
            support_occupancy_fraction = 0.0
            support_start_fraction: float | None = None
            support_end_fraction: float | None = None

            if finite_count > 0:
                finite_indices = torch.nonzero(
                    finite_mask,
                    as_tuple=False,
                ).flatten()

                first_index = int(finite_indices[0].item())

                last_index = int(finite_indices[-1].item())

                signal_length = max(
                    1,
                    int(candidate.numel()),
                )

                span_samples = last_index - first_index + 1

                support_span_fraction = float(span_samples / signal_length)

                support_occupancy_fraction = float(
                    finite_count
                    / max(
                        1,
                        span_samples,
                    )
                )

                support_start_fraction = float(first_index / signal_length)

                support_end_fraction = float((last_index + 1) / signal_length)

            candidate_activity = self._finite_std(candidate)

            activity_ratio = candidate_activity / typical_activity if typical_activity > 1e-8 else 0.0

            previous_reference_center = (
                main_centers[-1] if not accepted_indices else float(geometry_centers[accepted_indices[-1]])
            )

            spacing_ratio: float | None = None

            candidate_center = float(geometry_centers[row_index])

            if (
                np.isfinite(candidate_center)
                and np.isfinite(previous_reference_center)
                and np.isfinite(typical_spacing)
                and typical_spacing > 1e-8
            ):
                spacing_ratio = (candidate_center - previous_reference_center) / typical_spacing

            best_lead: str | None = None
            best_raw_corr = -1.0
            best_overlap = 0
            best_overlap_fraction = 0.0
            best_morphology = -1.0

            legacy_debug_rows = []
            robust_debug_rows = []

            for lead_index, lead in enumerate(LEAD_CHANNEL_ORDER):
                (
                    legacy_corr,
                    legacy_overlap,
                    legacy_overlap_fraction,
                    legacy_valid,
                ) = self._legacy_nan_cossim(
                    candidate,
                    canonical[lead_index],
                )

                legacy_debug_rows.append(
                    (
                        lead,
                        float(legacy_corr),
                        int(legacy_overlap),
                        float(legacy_overlap_fraction),
                        bool(legacy_valid),
                    )
                )

                if legacy_valid and legacy_corr > best_raw_corr:
                    best_lead = lead
                    best_raw_corr = float(legacy_corr)
                    best_overlap = int(legacy_overlap)
                    best_overlap_fraction = float(legacy_overlap_fraction)

                (
                    _raw_diag,
                    morphology_score,
                    morphology_overlap,
                    morphology_overlap_fraction,
                    morphology_valid,
                ) = self._robust_pair_score(
                    candidate,
                    canonical[lead_index],
                )

                robust_debug_rows.append(
                    (
                        lead,
                        float(morphology_score),
                        int(morphology_overlap),
                        float(morphology_overlap_fraction),
                        bool(morphology_valid),
                    )
                )

                if morphology_valid and morphology_score > best_morphology:
                    best_morphology = float(morphology_score)

            failures: list[str] = []

            if support_span_fraction < self.existence_min_support_span_fraction:
                failures.append("row does not span enough of the ECG width")

            if support_occupancy_fraction < self.existence_min_support_occupancy:
                failures.append("too little waveform occupancy inside horizontal span")

            if spacing_ratio is None:
                failures.append("could not establish continuation row spacing")
            elif spacing_ratio < self.existence_min_spacing_ratio or spacing_ratio > self.existence_max_spacing_ratio:
                failures.append("implausible continuation row spacing")

            if activity_ratio < self.existence_min_activity_ratio:
                failures.append("too little ECG-like signal activity")
            elif activity_ratio > self.existence_max_activity_ratio:
                failures.append("excessive activity consistent with extraction/page artifact")

            if best_lead is None or best_raw_corr < self.existence_min_legacy_correlation:
                failures.append("no minimal legacy waveform agreement with any main lead")

            if best_overlap_fraction < self.existence_min_legacy_overlap_fraction:
                failures.append("too little overlap for legacy waveform sanity check")

            exists = len(failures) == 0

            reason = (
                (
                    "Accepted after robust main-row selection "
                    f"(legacy_sanity_lead={best_lead}, "
                    f"legacy_corr={best_raw_corr:.4f}, "
                    f"legacy_overlap={best_overlap_fraction:.3f})."
                )
                if exists
                else ("Rejected: " + "; ".join(failures) + ".")
            )

            candidate_result = RhythmExistenceCandidate(
                row_index=int(row_index),
                exists=bool(exists),
                coverage_fraction=float(finite_fraction),
                support_span_fraction=float(support_span_fraction),
                support_occupancy_fraction=float(support_occupancy_fraction),
                support_start_fraction=(float(support_start_fraction) if support_start_fraction is not None else None),
                support_end_fraction=(float(support_end_fraction) if support_end_fraction is not None else None),
                spacing_ratio=(float(spacing_ratio) if spacing_ratio is not None else None),
                activity_ratio=float(activity_ratio),
                best_lead=best_lead,
                raw_correlation=float(best_raw_corr),
                morphology_score=float(best_morphology),
                overlap_samples=int(best_overlap),
                overlap_fraction=float(best_overlap_fraction),
                reason=reason,
            )

            candidates.append(candidate_result)

            if self.deep_debug:
                print()
                print("-" * 110)
                print(
                    "[RhythmIdentifier:DEEP] RHYTHM CANDIDATE "
                    f"row_index={row_index} "
                    f"center={candidate_center:.3f}"
                )
                print(
                    "    "
                    f"finite={finite_fraction:.3f} "
                    f"span={support_span_fraction:.3f} "
                    f"occupancy={support_occupancy_fraction:.3f} "
                    f"spacing_ratio={spacing_ratio} "
                    f"activity_ratio={activity_ratio:.3f}"
                )
                print(
                    "    "
                    f"best_legacy={best_lead} "
                    f"corr={best_raw_corr:.5f} "
                    f"overlap={best_overlap_fraction:.3f} "
                    f"robust_diag={best_morphology:.5f}"
                )
                print(
                    "    FINAL:",
                    "ACCEPT RHYTHM" if exists else "REJECT",
                    reason,
                )
                print("    LEGACY CORRELATIONS:")

                for (
                    lead,
                    corr,
                    overlap,
                    overlap_fraction,
                    valid,
                ) in sorted(
                    legacy_debug_rows,
                    key=lambda item: (
                        item[4],
                        item[1],
                    ),
                    reverse=True,
                ):
                    print(
                        "        "
                        f"{lead:4} "
                        f"corr={corr:+.5f} "
                        f"overlap={overlap:4d} "
                        f"frac={overlap_fraction:.3f} "
                        f"valid={valid}"
                    )

            if exists:
                accepted_indices.append(int(row_index))

                if len(accepted_indices) >= max_rhythm_rows:
                    break

            # A genuine rhythm row can follow an artifact that was rejected.

        if not accepted_indices:
            if self.debug or self.deep_debug:
                print(
                    "[RhythmIdentifier] RHYTHM_EXISTENCE: no genuine " "rhythm rows detected after main-row selection."
                )

            return RhythmDetectionResult(
                row_indices=(),
                candidates=tuple(candidates),
                identification=self._empty_result(),
            )

        rhythm_lines = oriented_processed[
            accepted_indices,
            :,
        ]

        identification = self._identify_legacy_from_selected_processed(
            canonical=canonical,
            rhythm_lines=rhythm_lines,
        )

        if self.debug:
            print(
                "[RhythmIdentifier] "
                "MODE=MAIN_ROW_SELECTION_EXACT_LEGACY_IDENTITY "
                "(main rows=regular physical sequence + split-fragment fusion; "
                "existence=span+spacing+activity+weak old correlation; "
                "identity=exact old correlation + II/V1/V5 prior + Hungarian)"
            )
            self._print_report(identification)

        if self.deep_debug:
            print()
            print(
                "[RhythmIdentifier:DEEP] FINAL accepted_row_indices=",
                accepted_indices,
            )
            print(
                "[RhythmIdentifier:DEEP] FINAL resolved_leads=",
                identification.resolved_leads,
            )

        return RhythmDetectionResult(
            row_indices=tuple(accepted_indices),
            candidates=tuple(candidates),
            identification=identification,
        )

    def identify_from_raw_lines_robust(
        self,
        *,
        raw_lines: torch.Tensor,
        layout_def: Mapping[str, Any],
        avg_pixel_per_mm: float,
        flip: bool = False,
        mv_per_mm: float = 0.1,
        target_num_samples: int = 5000,
        required_valid_samples: int = 3,
        rhythm_row_indices: Sequence[int] | None = None,
    ) -> RhythmIdentificationResult:
        """
        Production rhythm identity path.

        It intentionally keeps the old high-accuracy OpenECG structure:
            raw rows
            -> old merge/normalize/interpolate
            -> old canonical chunks
            -> II/V1/V5 legacy prior
            -> Hungarian assignment

        The only change to the old waveform score is a more robust morphology
        comparison: small-lag centered correlation blended with derivative
        correlation. This specifically addresses cases where the true II chunk
        is partially missing or slightly shifted and a similar lead such as V5
        wins the zero-lag score.
        """
        processed = self._legacy_preprocess_raw_lines(
            raw_lines,
            avg_pixel_per_mm=avg_pixel_per_mm,
            mv_per_mm=mv_per_mm,
            target_num_samples=target_num_samples,
            required_valid_samples=required_valid_samples,
        )

        if rhythm_row_indices is None:
            canonical, rhythm_lines = self._legacy_build_references(
                processed,
                layout_def=layout_def,
                flip=flip,
            )
        else:
            layout_without_rhythm = dict(layout_def)
            layout_without_rhythm["rhythm_leads"] = []

            canonical, _ = self._legacy_build_references(
                processed,
                layout_def=layout_without_rhythm,
                flip=flip,
            )

            oriented_processed = self._legacy_orient_processed_lines(
                processed,
                flip=flip,
            )

            indices = [int(index) for index in rhythm_row_indices]

            for index in indices:
                if index < 0 or index >= oriented_processed.shape[0]:
                    raise IndexError(
                        f"Rhythm row index {index} is outside processed rows "
                        f"with size {oriented_processed.shape[0]}"
                    )

            rhythm_lines = oriented_processed[
                indices,
                :,
            ]

        num_rhythm = int(rhythm_lines.shape[0])

        if num_rhythm == 0:
            return self._empty_result()

        num_leads = len(LEAD_CHANNEL_ORDER)

        # Raw zero-lag waveform correlations are preserved for diagnostics.
        raw_correlations = np.full(
            (
                num_rhythm,
                num_leads,
            ),
            -1.0,
            dtype=np.float32,
        )

        morphology_scores = np.full(
            (
                num_rhythm,
                num_leads,
            ),
            -1.0,
            dtype=np.float64,
        )

        overlaps = np.zeros(
            (
                num_rhythm,
                num_leads,
            ),
            dtype=np.int32,
        )

        overlap_fractions = np.zeros(
            (
                num_rhythm,
                num_leads,
            ),
            dtype=np.float32,
        )

        valid_matrix = np.zeros(
            (
                num_rhythm,
                num_leads,
            ),
            dtype=np.bool_,
        )

        for rhythm_index in range(num_rhythm):
            rhythm = rhythm_lines[rhythm_index]

            for lead_index in range(num_leads):
                (
                    raw_corr,
                    morphology_score,
                    overlap,
                    overlap_fraction,
                    is_valid,
                ) = self._robust_pair_score(
                    rhythm,
                    canonical[lead_index],
                )

                raw_correlations[
                    rhythm_index,
                    lead_index,
                ] = raw_corr

                morphology_scores[
                    rhythm_index,
                    lead_index,
                ] = morphology_score

                overlaps[
                    rhythm_index,
                    lead_index,
                ] = overlap

                overlap_fractions[
                    rhythm_index,
                    lead_index,
                ] = overlap_fraction

                valid_matrix[
                    rhythm_index,
                    lead_index,
                ] = is_valid

        # Apply the Open ECG Digitizer rhythm prior to the morphology scores.
        assignment_scores = morphology_scores.copy()

        preferred = self._legacy_preferred_lead_indices(num_rhythm)

        for lead_index in preferred:
            valid_rows = valid_matrix[
                :,
                lead_index,
            ]

            assignment_scores[
                valid_rows,
                lead_index,
            ] = self._inflate_correlation(
                assignment_scores[
                    valid_rows,
                    lead_index,
                ]
            )

        assignment_scores[~valid_matrix] = -2.0

        try:
            row_indices, col_indices = linear_sum_assignment(-assignment_scores)
        except ValueError:
            return self._empty_result()

        selected_by_row = {
            int(row): int(col)
            for row, col in zip(
                row_indices,
                col_indices,
            )
        }

        matches: list[RhythmMatch] = []

        for rhythm_index in range(num_rhythm):
            selected_index = selected_by_row.get(rhythm_index)

            if selected_index is None:
                matches.append(
                    self._unresolved_match(
                        rhythm_index,
                        raw_correlations,
                        overlaps,
                        overlap_fractions,
                        valid_matrix,
                        reason=("Robust rhythm assignment returned no lead."),
                    )
                )
                continue

            selected_raw_corr = float(
                raw_correlations[
                    rhythm_index,
                    selected_index,
                ]
            )

            selected_morphology_score = float(
                morphology_scores[
                    rhythm_index,
                    selected_index,
                ]
            )

            selected_assignment_score = float(
                assignment_scores[
                    rhythm_index,
                    selected_index,
                ]
            )

            raw_alternatives = [
                float(
                    raw_correlations[
                        rhythm_index,
                        j,
                    ]
                )
                for j in range(num_leads)
                if j != selected_index
            ]

            second_raw = max(raw_alternatives) if raw_alternatives else -1.0

            raw_margin = selected_raw_corr - second_raw

            score_alternatives = [
                float(
                    assignment_scores[
                        rhythm_index,
                        j,
                    ]
                )
                for j in range(num_leads)
                if j != selected_index
            ]

            second_assignment = max(score_alternatives) if score_alternatives else -2.0

            assignment_margin = selected_assignment_score - second_assignment

            raw_best_index = int(np.argmax(raw_correlations[rhythm_index]))

            selected_valid = bool(
                valid_matrix[
                    rhythm_index,
                    selected_index,
                ]
            )

            # Measure confidence before applying the II/V1/V5 rhythm prior.
            morphology_alternatives = [
                float(
                    morphology_scores[
                        rhythm_index,
                        j,
                    ]
                )
                for j in range(num_leads)
                if (
                    j != selected_index
                    and valid_matrix[
                        rhythm_index,
                        j,
                    ]
                )
            ]

            second_morphology = max(morphology_alternatives) if morphology_alternatives else -1.0

            morphology_margin = selected_morphology_score - second_morphology

            confident = (
                selected_valid
                and selected_morphology_score >= self.min_correlation
                and morphology_margin >= self.min_margin
            )

            candidates = tuple(
                sorted(
                    (
                        RhythmCandidate(
                            lead=lead,
                            correlation=float(
                                raw_correlations[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                            assignment_score=float(
                                assignment_scores[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                            overlap_samples=int(
                                overlaps[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                            overlap_fraction=float(
                                overlap_fractions[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                            valid=bool(
                                valid_matrix[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                        )
                        for j, lead in enumerate(LEAD_CHANNEL_ORDER)
                    ),
                    key=lambda candidate: (
                        candidate.valid,
                        candidate.assignment_score,
                    ),
                    reverse=True,
                )
            )

            matches.append(
                RhythmMatch(
                    rhythm_index=rhythm_index,
                    lead=LEAD_CHANNEL_ORDER[selected_index],
                    correlation=selected_raw_corr,
                    second_best_correlation=float(second_raw),
                    margin=float(raw_margin),
                    assignment_score=selected_assignment_score,
                    second_best_assignment_score=float(second_assignment),
                    assignment_margin=float(assignment_margin),
                    overlap_samples=int(
                        overlaps[
                            rhythm_index,
                            selected_index,
                        ]
                    ),
                    overlap_fraction=float(
                        overlap_fractions[
                            rhythm_index,
                            selected_index,
                        ]
                    ),
                    confident=bool(confident),
                    assigned=bool(selected_valid),
                    source="waveform",
                    raw_best_lead=LEAD_CHANNEL_ORDER[raw_best_index],
                    raw_best_correlation=float(
                        raw_correlations[
                            rhythm_index,
                            raw_best_index,
                        ]
                    ),
                    candidates=candidates,
                    reason=(
                        "ROBUST_LEGACY_V3_OVERLAP_SAFE: old OpenECG waveform "
                        "references + overlap-constrained small-lag waveform/"
                        "derivative morphology score + exact "
                        "legacy II/V1/V5 prior + Hungarian assignment. "
                        f"Selected pre-prior morphology score="
                        f"{selected_morphology_score:.4f}."
                    ),
                )
            )

        matches.sort(key=lambda match: match.rhythm_index)

        result = RhythmIdentificationResult(
            matches=tuple(matches),
            resolved_leads=tuple(match.lead for match in matches if (match.assigned and match.lead is not None)),
            correlation_matrix=raw_correlations,
            overlap_matrix=overlaps,
        )

        if self.debug:
            print(
                "[RhythmIdentifier] MODE=ROBUST_LEGACY_V4_EXISTENCE_AWARE "
                f"max_lag_samples={self.max_lag_samples} "
                f"derivative_weight={self.derivative_weight:.2f} "
                f"lag_overlap_retention={self.lag_overlap_retention:.2f}"
            )
            self._print_report(result)

        return result

    def identify_legacy_from_raw_lines(
        self,
        *,
        raw_lines: torch.Tensor,
        layout_def: Mapping[str, Any],
        avg_pixel_per_mm: float,
        flip: bool = False,
        mv_per_mm: float = 0.1,
        target_num_samples: int = 5000,
        required_valid_samples: int = 3,
        rhythm_row_indices: Sequence[int] | None = None,
    ) -> RhythmIdentificationResult:
        """Match rhythm leads using the upstream normalization of raw waveform rows."""
        processed = self._legacy_preprocess_raw_lines(
            raw_lines,
            avg_pixel_per_mm=avg_pixel_per_mm,
            mv_per_mm=mv_per_mm,
            target_num_samples=target_num_samples,
            required_valid_samples=required_valid_samples,
        )

        if rhythm_row_indices is None:
            # For legacy direct calls, select rhythm rows from layout metadata.
            (
                canonical,
                rhythm_lines,
            ) = self._legacy_build_references(
                processed,
                layout_def=layout_def,
                flip=flip,
            )
        else:
            # Use the rows selected by the rhythm detector and build the main canonical references.
            layout_without_rhythm = dict(layout_def)
            layout_without_rhythm["rhythm_leads"] = []

            (
                canonical,
                _,
            ) = self._legacy_build_references(
                processed,
                layout_def=layout_without_rhythm,
                flip=flip,
            )

            oriented_processed = self._legacy_orient_processed_lines(
                processed,
                flip=flip,
            )

            indices = [int(index) for index in rhythm_row_indices]

            for index in indices:
                if index < 0 or index >= oriented_processed.shape[0]:
                    raise IndexError(
                        f"Rhythm row index {index} is outside processed rows "
                        f"with size {oriented_processed.shape[0]}"
                    )

            if indices:
                rhythm_lines = oriented_processed[
                    indices,
                    :,
                ]
            else:
                rhythm_lines = torch.empty(
                    (
                        0,
                        oriented_processed.shape[1],
                    ),
                    dtype=oriented_processed.dtype,
                    device=oriented_processed.device,
                )

        num_rhythm = int(rhythm_lines.shape[0])

        if num_rhythm == 0:
            return self._empty_result()

        num_leads = len(LEAD_CHANNEL_ORDER)

        correlations = np.full(
            (
                num_rhythm,
                num_leads,
            ),
            -1.0,
            dtype=np.float32,
        )
        overlaps = np.zeros(
            (
                num_rhythm,
                num_leads,
            ),
            dtype=np.int32,
        )
        overlap_fractions = np.zeros(
            (
                num_rhythm,
                num_leads,
            ),
            dtype=np.float32,
        )
        valid_matrix = np.zeros(
            (
                num_rhythm,
                num_leads,
            ),
            dtype=np.bool_,
        )

        for rhythm_index in range(num_rhythm):
            rhythm = rhythm_lines[rhythm_index]

            for lead_index in range(num_leads):
                (
                    corr,
                    overlap,
                    overlap_fraction,
                    is_valid,
                ) = self._legacy_nan_cossim(
                    rhythm,
                    canonical[lead_index],
                )

                correlations[
                    rhythm_index,
                    lead_index,
                ] = corr
                overlaps[
                    rhythm_index,
                    lead_index,
                ] = overlap
                overlap_fractions[
                    rhythm_index,
                    lead_index,
                ] = overlap_fraction
                valid_matrix[
                    rhythm_index,
                    lead_index,
                ] = is_valid

        scores = correlations.astype(
            np.float64,
            copy=True,
        )

        preferred = self._legacy_preferred_lead_indices(num_rhythm)

        for lead_index in preferred:
            scores[
                :,
                lead_index,
            ] = self._inflate_correlation(
                scores[
                    :,
                    lead_index,
                ]
            )

        try:
            row_indices, col_indices = linear_sum_assignment(-scores)
        except ValueError:
            return self._empty_result()

        selected_by_row = {
            int(row): int(col)
            for row, col in zip(
                row_indices,
                col_indices,
            )
        }

        matches: list[RhythmMatch] = []

        for rhythm_index in range(num_rhythm):
            lead_index = selected_by_row.get(rhythm_index)

            if lead_index is None:
                matches.append(
                    self._unresolved_match(
                        rhythm_index,
                        correlations,
                        overlaps,
                        overlap_fractions,
                        valid_matrix,
                        reason=("Legacy Hungarian assignment returned no lead."),
                    )
                )
                continue

            selected_corr = float(
                correlations[
                    rhythm_index,
                    lead_index,
                ]
            )
            selected_score = float(
                scores[
                    rhythm_index,
                    lead_index,
                ]
            )

            raw_alternatives = [
                float(
                    correlations[
                        rhythm_index,
                        j,
                    ]
                )
                for j in range(num_leads)
                if j != lead_index
            ]
            second_raw = max(raw_alternatives) if raw_alternatives else -1.0
            raw_margin = selected_corr - second_raw

            score_alternatives = [
                float(
                    scores[
                        rhythm_index,
                        j,
                    ]
                )
                for j in range(num_leads)
                if j != lead_index
            ]
            second_score = max(score_alternatives) if score_alternatives else -1.0
            score_margin = selected_score - second_score

            raw_best_index = int(np.argmax(correlations[rhythm_index]))

            selected_valid = bool(
                valid_matrix[
                    rhythm_index,
                    lead_index,
                ]
            )

            confident = selected_valid and selected_corr >= self.min_correlation and raw_margin >= self.min_margin

            candidates = tuple(
                sorted(
                    (
                        RhythmCandidate(
                            lead=lead,
                            correlation=float(
                                correlations[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                            assignment_score=float(
                                scores[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                            overlap_samples=int(
                                overlaps[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                            overlap_fraction=float(
                                overlap_fractions[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                            valid=bool(
                                valid_matrix[
                                    rhythm_index,
                                    j,
                                ]
                            ),
                        )
                        for j, lead in enumerate(LEAD_CHANNEL_ORDER)
                    ),
                    key=lambda candidate: (
                        candidate.valid,
                        candidate.assignment_score,
                    ),
                    reverse=True,
                )
            )

            matches.append(
                RhythmMatch(
                    rhythm_index=rhythm_index,
                    lead=LEAD_CHANNEL_ORDER[lead_index],
                    correlation=selected_corr,
                    second_best_correlation=float(second_raw),
                    margin=float(raw_margin),
                    assignment_score=selected_score,
                    second_best_assignment_score=float(second_score),
                    assignment_margin=float(score_margin),
                    overlap_samples=int(
                        overlaps[
                            rhythm_index,
                            lead_index,
                        ]
                    ),
                    overlap_fraction=float(
                        overlap_fractions[
                            rhythm_index,
                            lead_index,
                        ]
                    ),
                    confident=bool(confident),
                    assigned=bool(selected_valid),
                    source="waveform",
                    raw_best_lead=LEAD_CHANNEL_ORDER[raw_best_index],
                    raw_best_correlation=float(
                        correlations[
                            rhythm_index,
                            raw_best_index,
                        ]
                    ),
                    candidates=candidates,
                    reason=(
                        "Exact legacy waveform path: raw SignalExtractor rows "
                        "-> old merge/normalize/interpolate -> old canonical "
                        "chunks -> corrected overlap-local cosine -> old "
                        "II/V1/V5 prior -> Hungarian assignment."
                    ),
                )
            )

        matches.sort(key=lambda match: match.rhythm_index)

        result = RhythmIdentificationResult(
            matches=tuple(matches),
            resolved_leads=tuple(match.lead for match in matches if (match.assigned and match.lead is not None)),
            correlation_matrix=correlations,
            overlap_matrix=overlaps,
        )

        if self.debug:
            print(
                "[RhythmIdentifier] "
                "MODE=BALANCED_EXISTENCE_EXACT_LEGACY_IDENTITY "
                "(existence=full-width span+spacing+activity+weak legacy sanity, "
                "robust morphology=diagnostic-only, identity=zero-lag legacy cosine "
                "+ exact II/V1/V5 prior + Hungarian)"
            )
            self._print_report(result)

        return result

    # Similarity

    def _build_similarity_matrices(
        self,
        rhythm_lines: torch.Tensor,
        canonical_lines: torch.Tensor,
    ) -> tuple[
        npt.NDArray[np.float32],
        npt.NDArray[np.int32],
        npt.NDArray[np.float32],
        npt.NDArray[np.bool_],
    ]:
        num_rhythm = int(rhythm_lines.shape[0])

        num_leads = len(LEAD_CHANNEL_ORDER)

        correlations = np.full(
            (
                num_rhythm,
                num_leads,
            ),
            -1.0,
            dtype=np.float32,
        )

        overlap_samples = np.zeros(
            (
                num_rhythm,
                num_leads,
            ),
            dtype=np.int32,
        )

        overlap_fractions = np.zeros(
            (
                num_rhythm,
                num_leads,
            ),
            dtype=np.float32,
        )

        valid = np.zeros(
            (
                num_rhythm,
                num_leads,
            ),
            dtype=np.bool_,
        )

        for rhythm_index in range(num_rhythm):
            rhythm = rhythm_lines[
                rhythm_index,
                :,
            ]

            for lead_index in range(num_leads):
                reference = canonical_lines[
                    lead_index,
                    :,
                ]

                (
                    correlation,
                    sample_count,
                    overlap_fraction,
                    is_valid,
                ) = self._similarity(
                    rhythm,
                    reference,
                )

                correlations[
                    rhythm_index,
                    lead_index,
                ] = correlation

                overlap_samples[
                    rhythm_index,
                    lead_index,
                ] = sample_count

                overlap_fractions[
                    rhythm_index,
                    lead_index,
                ] = overlap_fraction

                valid[
                    rhythm_index,
                    lead_index,
                ] = is_valid

        return (
            correlations,
            overlap_samples,
            overlap_fractions,
            valid,
        )

    def _similarity(
        self,
        rhythm: torch.Tensor,
        reference: torch.Tensor,
    ) -> tuple[
        float,
        int,
        float,
        bool,
    ]:
        """
        NaN-aware centered cosine similarity.

        This is mathematically equivalent to Pearson correlation when both
        vectors are centered over the same valid samples.
        """

        rhythm_finite = torch.isfinite(rhythm)

        reference_finite = torch.isfinite(reference)

        paired_mask = rhythm_finite & reference_finite

        overlap_samples = int(paired_mask.sum().item())

        reference_support = int(reference_finite.sum().item())

        if reference_support <= 0:
            return (
                -1.0,
                overlap_samples,
                0.0,
                False,
            )

        overlap_fraction = overlap_samples / reference_support

        if overlap_samples < self.min_overlap_samples or overlap_fraction < self.min_overlap_fraction:
            return (
                -1.0,
                overlap_samples,
                float(overlap_fraction),
                False,
            )

        x = rhythm[paired_mask].float()

        y = reference[paired_mask].float()

        # Center each waveform before comparing its shape.
        x = x - x.mean()

        y = y - y.mean()

        x_norm = torch.linalg.vector_norm(x)

        y_norm = torch.linalg.vector_norm(y)

        if (
            not torch.isfinite(x_norm)
            or not torch.isfinite(y_norm)
            or float(x_norm.item()) <= 1e-8
            or float(y_norm.item()) <= 1e-8
        ):
            return (
                -1.0,
                overlap_samples,
                float(overlap_fraction),
                False,
            )

        correlation = float(
            torch.dot(
                x / x_norm,
                y / y_norm,
            ).item()
        )

        correlation = float(
            np.clip(
                correlation,
                -1.0,
                1.0,
            )
        )

        if self.absolute_correlation:
            correlation = abs(correlation)

        return (
            correlation,
            overlap_samples,
            float(overlap_fraction),
            True,
        )

    # Legacy OpenECG rhythm prior

    def _inflate_correlation(
        self,
        value: float | npt.NDArray[np.floating],
    ) -> float | npt.NDArray[np.floating]:
        """
        Exact transform used by the old LeadIdentifier:

            1 - factor + factor * correlation

        with factor=0.75 by default.
        """
        return 1.0 - self.legacy_prior_factor + self.legacy_prior_factor * value

    def _legacy_preferred_lead_indices(
        self,
        num_rhythm_rows: int,
    ) -> tuple[int, ...]:
        """Return the upstream preference for II, V1, and V5 as rhythm row count increases."""
        if num_rhythm_rows == 1:
            return (LEAD_TO_INDEX["II"],)

        if num_rhythm_rows == 2:
            return (
                LEAD_TO_INDEX["II"],
                LEAD_TO_INDEX["V1"],
            )

        if num_rhythm_rows == 3:
            return (
                LEAD_TO_INDEX["II"],
                LEAD_TO_INDEX["V1"],
                LEAD_TO_INDEX["V5"],
            )

        return ()

    def _build_assignment_score_matrix(
        self,
        correlation_matrix: npt.NDArray[np.float32],
        valid_matrix: npt.NDArray[np.bool_],
        *,
        num_rhythm_rows: int,
    ) -> npt.NDArray[np.float64]:
        """
        Build the score matrix used for wildcard assignment.

        Raw correlations remain untouched.  Only valid preferred leads receive
        the legacy prior so an unavailable/NaN canonical lead cannot win merely
        because of the prior.
        """
        scores = correlation_matrix.astype(
            np.float64,
            copy=True,
        )

        preferred = self._legacy_preferred_lead_indices(num_rhythm_rows)

        for lead_index in preferred:
            valid_rows = valid_matrix[
                :,
                lead_index,
            ]

            scores[
                valid_rows,
                lead_index,
            ] = self._inflate_correlation(
                scores[
                    valid_rows,
                    lead_index,
                ]
            )

        # Keep invalid entries clearly below every valid correlation.
        scores[~valid_matrix] = -2.0

        return scores

    # Assignment

    def _assign(
        self,
        *,
        expected: Sequence[str],
        correlation_matrix: npt.NDArray[np.float32],
        overlap_matrix: npt.NDArray[np.int32],
        overlap_fraction_matrix: npt.NDArray[np.float32],
        valid_matrix: npt.NDArray[np.bool_],
    ) -> list[RhythmMatch]:
        num_rhythm = len(expected)

        if num_rhythm == 0:
            return []

        matches: list[RhythmMatch | None] = [None for _ in range(num_rhythm)]

        wildcard_indices: list[int] = []

        explicitly_reserved_leads: set[str] = set()

        # Use explicit layout rhythm labels and report waveform agreement separately.
        for rhythm_index, expected_lead in enumerate(expected):
            if expected_lead == "Any":
                wildcard_indices.append(rhythm_index)
                continue

            explicitly_reserved_leads.add(expected_lead)

            lead_index = LEAD_TO_INDEX[expected_lead]

            matches[rhythm_index] = self._build_explicit_match(
                rhythm_index=rhythm_index,
                lead=expected_lead,
                lead_index=lead_index,
                correlation_matrix=correlation_matrix,
                overlap_matrix=overlap_matrix,
                overlap_fraction_matrix=overlap_fraction_matrix,
                valid_matrix=valid_matrix,
            )

        if wildcard_indices:
            assignment_score_matrix = self._build_assignment_score_matrix(
                correlation_matrix,
                valid_matrix,
                num_rhythm_rows=num_rhythm,
            )

            wildcard_matches = self._assign_wildcards(
                wildcard_indices=wildcard_indices,
                reserved_leads=explicitly_reserved_leads,
                correlation_matrix=correlation_matrix,
                assignment_score_matrix=assignment_score_matrix,
                overlap_matrix=overlap_matrix,
                overlap_fraction_matrix=overlap_fraction_matrix,
                valid_matrix=valid_matrix,
            )

            for match in wildcard_matches:
                matches[match.rhythm_index] = match

        final: list[RhythmMatch] = []

        for rhythm_index, match in enumerate(matches):
            if match is None:
                match = self._unresolved_match(
                    rhythm_index,
                    correlation_matrix,
                    overlap_matrix,
                    overlap_fraction_matrix,
                    valid_matrix,
                    reason="No assignment was produced.",
                )

            final.append(match)

        return final

    def _assign_wildcards(
        self,
        *,
        wildcard_indices: Sequence[int],
        reserved_leads: set[str],
        correlation_matrix: npt.NDArray[np.float32],
        assignment_score_matrix: npt.NDArray[np.float64],
        overlap_matrix: npt.NDArray[np.int32],
        overlap_fraction_matrix: npt.NDArray[np.float32],
        valid_matrix: npt.NDArray[np.bool_],
    ) -> list[RhythmMatch]:
        available_lead_indices = [
            index
            for index, lead in enumerate(LEAD_CHANNEL_ORDER)
            if (not self.enforce_unique or lead not in reserved_leads)
        ]

        if not available_lead_indices:
            return [
                self._unresolved_match(
                    rhythm_index,
                    correlation_matrix,
                    overlap_matrix,
                    overlap_fraction_matrix,
                    valid_matrix,
                    reason="No canonical leads were available for wildcard assignment.",
                )
                for rhythm_index in wildcard_indices
            ]

        if not self.enforce_unique:
            return [
                self._best_independent_match(
                    rhythm_index=rhythm_index,
                    allowed_lead_indices=available_lead_indices,
                    correlation_matrix=correlation_matrix,
                    assignment_score_matrix=assignment_score_matrix,
                    overlap_matrix=overlap_matrix,
                    overlap_fraction_matrix=overlap_fraction_matrix,
                    valid_matrix=valid_matrix,
                )
                for rhythm_index in wildcard_indices
            ]

        # Maximize total correlation while assigning each lead to at most one rhythm row.
        scores = np.full(
            (
                len(wildcard_indices),
                len(available_lead_indices),
            ),
            -2.0,
            dtype=np.float64,
        )

        for local_row, rhythm_index in enumerate(wildcard_indices):
            for local_col, lead_index in enumerate(available_lead_indices):
                if valid_matrix[
                    rhythm_index,
                    lead_index,
                ]:
                    scores[
                        local_row,
                        local_col,
                    ] = float(
                        assignment_score_matrix[
                            rhythm_index,
                            lead_index,
                        ]
                    )

        # Convert scores to costs. A later check rejects any assigned pair with invalid data.
        row_indices, col_indices = linear_sum_assignment(-scores)

        chosen_by_rhythm: dict[
            int,
            int,
        ] = {}

        for local_row, local_col in zip(
            row_indices,
            col_indices,
        ):
            chosen_by_rhythm[int(wildcard_indices[int(local_row)])] = int(available_lead_indices[int(local_col)])

        output: list[RhythmMatch] = []

        for rhythm_index in wildcard_indices:
            lead_index = chosen_by_rhythm.get(rhythm_index)

            if lead_index is None:
                output.append(
                    self._unresolved_match(
                        rhythm_index,
                        correlation_matrix,
                        overlap_matrix,
                        overlap_fraction_matrix,
                        valid_matrix,
                        reason=("No unique lead remained for this rhythm row."),
                    )
                )
                continue

            output.append(
                self._build_waveform_match(
                    rhythm_index=rhythm_index,
                    selected_lead_index=lead_index,
                    correlation_matrix=correlation_matrix,
                    assignment_score_matrix=assignment_score_matrix,
                    overlap_matrix=overlap_matrix,
                    overlap_fraction_matrix=overlap_fraction_matrix,
                    valid_matrix=valid_matrix,
                )
            )

        return output

    def _best_independent_match(
        self,
        *,
        rhythm_index: int,
        allowed_lead_indices: Sequence[int],
        correlation_matrix: npt.NDArray[np.float32],
        assignment_score_matrix: npt.NDArray[np.float64],
        overlap_matrix: npt.NDArray[np.int32],
        overlap_fraction_matrix: npt.NDArray[np.float32],
        valid_matrix: npt.NDArray[np.bool_],
    ) -> RhythmMatch:
        valid_indices = [
            lead_index
            for lead_index in allowed_lead_indices
            if valid_matrix[
                rhythm_index,
                lead_index,
            ]
        ]

        if not valid_indices:
            return self._unresolved_match(
                rhythm_index,
                correlation_matrix,
                overlap_matrix,
                overlap_fraction_matrix,
                valid_matrix,
                reason="No canonical lead had sufficient valid waveform overlap.",
            )

        selected_lead_index = max(
            valid_indices,
            key=lambda lead_index: float(
                assignment_score_matrix[
                    rhythm_index,
                    lead_index,
                ]
            ),
        )

        return self._build_waveform_match(
            rhythm_index=rhythm_index,
            selected_lead_index=selected_lead_index,
            correlation_matrix=correlation_matrix,
            assignment_score_matrix=assignment_score_matrix,
            overlap_matrix=overlap_matrix,
            overlap_fraction_matrix=overlap_fraction_matrix,
            valid_matrix=valid_matrix,
        )

    def _build_waveform_match(
        self,
        *,
        rhythm_index: int,
        selected_lead_index: int,
        correlation_matrix: npt.NDArray[np.float32],
        assignment_score_matrix: npt.NDArray[np.float64],
        overlap_matrix: npt.NDArray[np.int32],
        overlap_fraction_matrix: npt.NDArray[np.float32],
        valid_matrix: npt.NDArray[np.bool_],
    ) -> RhythmMatch:
        candidates = self._candidate_table(
            rhythm_index,
            correlation_matrix,
            overlap_matrix,
            overlap_fraction_matrix,
            valid_matrix,
            assignment_score_matrix=assignment_score_matrix,
        )

        selected_lead = LEAD_CHANNEL_ORDER[selected_lead_index]

        selected_valid = bool(
            valid_matrix[
                rhythm_index,
                selected_lead_index,
            ]
        )

        selected_correlation = (
            float(
                correlation_matrix[
                    rhythm_index,
                    selected_lead_index,
                ]
            )
            if selected_valid
            else -1.0
        )

        selected_assignment_score = (
            float(
                assignment_score_matrix[
                    rhythm_index,
                    selected_lead_index,
                ]
            )
            if selected_valid
            else -2.0
        )

        valid_alternative_assignment_scores = [
            float(
                assignment_score_matrix[
                    rhythm_index,
                    lead_index,
                ]
            )
            for lead_index in range(len(LEAD_CHANNEL_ORDER))
            if (
                lead_index != selected_lead_index
                and valid_matrix[
                    rhythm_index,
                    lead_index,
                ]
            )
        ]

        second_best_assignment_score = (
            max(valid_alternative_assignment_scores) if valid_alternative_assignment_scores else -2.0
        )

        assignment_margin = selected_assignment_score - second_best_assignment_score

        (
            raw_best_lead,
            raw_best_correlation,
        ) = self._raw_best(
            rhythm_index,
            correlation_matrix,
            valid_matrix,
        )

        alternative_correlations = [
            float(
                correlation_matrix[
                    rhythm_index,
                    lead_index,
                ]
            )
            for lead_index in range(len(LEAD_CHANNEL_ORDER))
            if (
                lead_index != selected_lead_index
                and valid_matrix[
                    rhythm_index,
                    lead_index,
                ]
            )
        ]

        second_best = max(alternative_correlations) if alternative_correlations else -1.0

        margin = selected_correlation - second_best

        overlap_samples = int(
            overlap_matrix[
                rhythm_index,
                selected_lead_index,
            ]
        )

        overlap_fraction = float(
            overlap_fraction_matrix[
                rhythm_index,
                selected_lead_index,
            ]
        )

        confident = selected_valid and selected_correlation >= self.min_correlation and margin >= self.min_margin

        # Apply the best valid wildcard assignment and report thresholds as diagnostics.
        assigned = selected_valid

        preferred_indices = self._legacy_preferred_lead_indices(int(assignment_score_matrix.shape[0]))

        used_legacy_prior = (
            selected_lead_index in preferred_indices and abs(selected_assignment_score - selected_correlation) > 1e-12
        )

        if not selected_valid:
            reason = "Selected lead had insufficient valid waveform overlap."
        else:
            prior_note = " Legacy OpenECG prior was applied to this lead." if used_legacy_prior else ""

            confidence_note = (
                " Raw waveform confidence thresholds passed."
                if confident
                else (
                    " Raw waveform confidence thresholds did not fully pass; "
                    "the legacy algorithm still applies the selected winner."
                )
            )

            reason = (
                "Assigned using the legacy OpenECG rhythm rule: maximize the "
                "prior-adjusted waveform score and apply the valid winner." + prior_note + confidence_note
            )

        return RhythmMatch(
            rhythm_index=rhythm_index,
            lead=(selected_lead if assigned or selected_valid else None),
            correlation=selected_correlation,
            second_best_correlation=second_best,
            margin=float(margin),
            assignment_score=float(selected_assignment_score),
            second_best_assignment_score=float(second_best_assignment_score),
            assignment_margin=float(assignment_margin),
            overlap_samples=overlap_samples,
            overlap_fraction=overlap_fraction,
            confident=bool(confident),
            assigned=bool(assigned),
            source="waveform",
            raw_best_lead=raw_best_lead,
            raw_best_correlation=raw_best_correlation,
            candidates=tuple(candidates),
            reason=reason,
        )

    def _build_explicit_match(
        self,
        *,
        rhythm_index: int,
        lead: str,
        lead_index: int,
        correlation_matrix: npt.NDArray[np.float32],
        overlap_matrix: npt.NDArray[np.int32],
        overlap_fraction_matrix: npt.NDArray[np.float32],
        valid_matrix: npt.NDArray[np.bool_],
    ) -> RhythmMatch:
        candidates = self._candidate_table(
            rhythm_index,
            correlation_matrix,
            overlap_matrix,
            overlap_fraction_matrix,
            valid_matrix,
        )

        valid = bool(
            valid_matrix[
                rhythm_index,
                lead_index,
            ]
        )

        correlation = (
            float(
                correlation_matrix[
                    rhythm_index,
                    lead_index,
                ]
            )
            if valid
            else -1.0
        )

        (
            raw_best_lead,
            raw_best_correlation,
        ) = self._raw_best(
            rhythm_index,
            correlation_matrix,
            valid_matrix,
        )

        alternatives = [
            float(
                correlation_matrix[
                    rhythm_index,
                    index,
                ]
            )
            for index in range(len(LEAD_CHANNEL_ORDER))
            if (
                index != lead_index
                and valid_matrix[
                    rhythm_index,
                    index,
                ]
            )
        ]

        second_best = max(alternatives) if alternatives else -1.0

        margin = correlation - second_best

        # Report whether waveform evidence supports the layout-declared rhythm identity.
        waveform_supports = valid and correlation >= self.min_correlation and margin >= self.min_margin

        if not valid:
            reason = f"Layout explicitly declares rhythm lead {lead}; waveform " "validation had insufficient overlap."
        elif waveform_supports:
            reason = f"Layout explicitly declares rhythm lead {lead}, and waveform " "similarity supports it."
        else:
            reason = (
                f"Layout explicitly declares rhythm lead {lead}; waveform "
                "similarity does not independently pass confidence thresholds."
            )

        return RhythmMatch(
            rhythm_index=rhythm_index,
            lead=lead,
            correlation=correlation,
            second_best_correlation=second_best,
            margin=float(margin),
            assignment_score=float(correlation),
            second_best_assignment_score=float(second_best),
            assignment_margin=float(margin),
            overlap_samples=int(
                overlap_matrix[
                    rhythm_index,
                    lead_index,
                ]
            ),
            overlap_fraction=float(
                overlap_fraction_matrix[
                    rhythm_index,
                    lead_index,
                ]
            ),
            confident=bool(waveform_supports),
            assigned=True,
            source="layout_declared",
            raw_best_lead=raw_best_lead,
            raw_best_correlation=raw_best_correlation,
            candidates=tuple(candidates),
            reason=reason,
        )

    def _unresolved_match(
        self,
        rhythm_index: int,
        correlation_matrix: npt.NDArray[np.float32],
        overlap_matrix: npt.NDArray[np.int32],
        overlap_fraction_matrix: npt.NDArray[np.float32],
        valid_matrix: npt.NDArray[np.bool_],
        *,
        reason: str,
    ) -> RhythmMatch:
        candidates = self._candidate_table(
            rhythm_index,
            correlation_matrix,
            overlap_matrix,
            overlap_fraction_matrix,
            valid_matrix,
        )

        (
            raw_best_lead,
            raw_best_correlation,
        ) = self._raw_best(
            rhythm_index,
            correlation_matrix,
            valid_matrix,
        )

        return RhythmMatch(
            rhythm_index=rhythm_index,
            lead=None,
            correlation=-1.0,
            second_best_correlation=-1.0,
            margin=0.0,
            assignment_score=-2.0,
            second_best_assignment_score=-2.0,
            assignment_margin=0.0,
            overlap_samples=0,
            overlap_fraction=0.0,
            confident=False,
            assigned=False,
            source="unresolved",
            raw_best_lead=raw_best_lead,
            raw_best_correlation=raw_best_correlation,
            candidates=tuple(candidates),
            reason=reason,
        )

    # Candidate / diagnostics helpers

    def _candidate_table(
        self,
        rhythm_index: int,
        correlation_matrix: npt.NDArray[np.float32],
        overlap_matrix: npt.NDArray[np.int32],
        overlap_fraction_matrix: npt.NDArray[np.float32],
        valid_matrix: npt.NDArray[np.bool_],
        *,
        assignment_score_matrix: npt.NDArray[np.float64] | None = None,
    ) -> list[RhythmCandidate]:
        candidates = [
            RhythmCandidate(
                lead=lead,
                correlation=float(
                    correlation_matrix[
                        rhythm_index,
                        lead_index,
                    ]
                ),
                assignment_score=float(
                    (
                        assignment_score_matrix[
                            rhythm_index,
                            lead_index,
                        ]
                        if assignment_score_matrix is not None
                        else correlation_matrix[
                            rhythm_index,
                            lead_index,
                        ]
                    )
                ),
                overlap_samples=int(
                    overlap_matrix[
                        rhythm_index,
                        lead_index,
                    ]
                ),
                overlap_fraction=float(
                    overlap_fraction_matrix[
                        rhythm_index,
                        lead_index,
                    ]
                ),
                valid=bool(
                    valid_matrix[
                        rhythm_index,
                        lead_index,
                    ]
                ),
            )
            for lead_index, lead in enumerate(LEAD_CHANNEL_ORDER)
        ]

        candidates.sort(
            key=lambda candidate: (
                candidate.valid,
                candidate.assignment_score,
            ),
            reverse=True,
        )

        return candidates

    @staticmethod
    def _raw_best(
        rhythm_index: int,
        correlation_matrix: npt.NDArray[np.float32],
        valid_matrix: npt.NDArray[np.bool_],
    ) -> tuple[
        str | None,
        float,
    ]:
        valid_indices = np.flatnonzero(valid_matrix[rhythm_index])

        if valid_indices.size == 0:
            return None, -1.0

        best_index = int(
            valid_indices[
                np.argmax(
                    correlation_matrix[
                        rhythm_index,
                        valid_indices,
                    ]
                )
            ]
        )

        return (
            LEAD_CHANNEL_ORDER[best_index],
            float(
                correlation_matrix[
                    rhythm_index,
                    best_index,
                ]
            ),
        )

    @staticmethod
    def _normalize_expected_lead(
        lead: Any,
    ) -> str:
        value = str(lead).strip()

        if not value:
            return "Any"

        if value.casefold() in {
            "any",
            "*",
            "unknown",
            "wildcard",
        }:
            return "Any"

        if value.startswith("-"):
            value = value[1:]

        case_map = {
            "i": "I",
            "ii": "II",
            "iii": "III",
            "avr": "aVR",
            "avl": "aVL",
            "avf": "aVF",
            "v1": "V1",
            "v2": "V2",
            "v3": "V3",
            "v4": "V4",
            "v5": "V5",
            "v6": "V6",
        }

        normalized = case_map.get(value.casefold())

        if normalized is None:
            raise ValueError(f"Unsupported rhythm lead declaration: {lead!r}")

        return normalized

    @staticmethod
    def _normalize_rhythm_shape(
        rhythm_lines: torch.Tensor,
    ) -> torch.Tensor:
        if rhythm_lines.ndim == 1:
            return rhythm_lines.unsqueeze(0)

        if rhythm_lines.ndim != 2:
            raise ValueError(
                "rhythm_lines must have shape [width] or " f"[num_rhythm_rows, width], got {tuple(rhythm_lines.shape)}"
            )

        return rhythm_lines

    @staticmethod
    def _validate_inputs(
        rhythm_lines: torch.Tensor,
        canonical_lines: torch.Tensor,
    ) -> None:
        if canonical_lines.ndim != 2:
            raise ValueError("canonical_lines must have shape [12, width], " f"got {tuple(canonical_lines.shape)}")

        if canonical_lines.shape[0] != len(LEAD_CHANNEL_ORDER):
            raise ValueError(
                "canonical_lines must contain exactly 12 rows in canonical "
                f"lead order; got {canonical_lines.shape[0]}"
            )

        if rhythm_lines.shape[1] != canonical_lines.shape[1]:
            raise ValueError(
                "rhythm_lines and canonical_lines must have the same width: "
                f"{rhythm_lines.shape[1]} != {canonical_lines.shape[1]}"
            )

        if rhythm_lines.device != canonical_lines.device:
            raise ValueError(
                "rhythm_lines and canonical_lines must be on the same torch "
                f"device: {rhythm_lines.device} != {canonical_lines.device}"
            )

    @staticmethod
    def _empty_result() -> RhythmIdentificationResult:
        return RhythmIdentificationResult(
            matches=tuple(),
            resolved_leads=tuple(),
            correlation_matrix=np.empty(
                (
                    0,
                    len(LEAD_CHANNEL_ORDER),
                ),
                dtype=np.float32,
            ),
            overlap_matrix=np.empty(
                (
                    0,
                    len(LEAD_CHANNEL_ORDER),
                ),
                dtype=np.int32,
            ),
        )

    def _print_report(
        self,
        result: RhythmIdentificationResult,
    ) -> None:
        print()
        print("=" * 96)
        print("RHYTHM IDENTIFICATION")
        print("=" * 96)

        if not result.matches:
            print("No rhythm rows.")
            return

        for match in result.matches:
            print()
            print(
                f"Rhythm row {match.rhythm_index}: "
                f"lead={match.lead} "
                f"corr={match.correlation:.4f} "
                f"score={match.assignment_score:.4f} "
                f"raw_margin={match.margin:.4f} "
                f"score_margin={match.assignment_margin:.4f} "
                f"overlap={match.overlap_samples} "
                f"({match.overlap_fraction:.1%}) "
                f"confident={match.confident} "
                f"assigned={match.assigned} "
                f"source={match.source}"
            )

            print(
                "  ",
                match.reason,
            )

            top = [candidate for candidate in match.candidates if candidate.valid][:5]

            if top:
                print("  Top waveform candidates:")

                for candidate in top:
                    print(
                        f"    {candidate.lead:4} "
                        f"corr={candidate.correlation:.4f} "
                        f"score={candidate.assignment_score:.4f} "
                        f"overlap={candidate.overlap_samples} "
                        f"({candidate.overlap_fraction:.1%})"
                    )

        print()
        print(
            "Resolved rhythm leads:",
            list(result.resolved_leads),
        )
