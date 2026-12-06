"""Match OCR lead positions to ECG layouts and assemble canonical waveforms."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

# Internal representations


@dataclass(frozen=True)
class _Observation:
    index: int
    lead: str
    x: float
    y: float
    confidence: float
    mapping_type: str
    raw_text: str


@dataclass(frozen=True)
class _ExpectedLead:
    lead: str
    row: int
    col: int
    x: float
    y: float
    sign: int


@dataclass(frozen=True)
class _AxisModel:
    slope: float
    intercept: float
    informative: bool


@dataclass(frozen=True)
class _Transform:
    x: _AxisModel
    y: _AxisModel
    flip: bool


@dataclass(frozen=True)
class _MatchedPair:
    observation: _Observation
    expected: _ExpectedLead
    residual: float
    effective_confidence: float


# Lead identifier


class LeadIdentifier:
    """
    OCR-driven ECG layout matcher and signal canonicalizer.

    Parameters
    ----------
    layouts:
        Layout dictionary loaded from OpenECG's lead layout YAML.

    device:
        Retained for project/config compatibility.  Matching itself is mostly
        numpy/CPU; waveform tensors stay on their existing torch device.

    unet:
        Accepted only for backwards-compatible construction while the project
        is being migrated.  It is intentionally ignored.

    possibly_flipped:
        Evaluate a 180-degree flipped version of every layout.

    target_num_samples:
        Width to which extracted waveform rows are resampled before
        canonicalization, matching the legacy LeadIdentifier behavior.

    required_valid_samples:
        Minimum number of non-NaN rows needed for a waveform column to be kept
        during normalization/cropping.

    min_layout_matches:
        Minimum number of OCR/layout correspondences required before a layout
        is considered valid.

    max_match_residual:
        Maximum normalized geometric residual for an observation to count as a
        matched expected lead.

    missing_lead_penalty:
        Cost applied for expected lead labels not supported by OCR.

    unexpected_lead_penalty:
        Cost applied when strong OCR lead identities cannot be explained by a
        candidate layout.  Evidence is computed once per unique lead identity,
        so duplicate copies of an expected lead (for example a rhythm-strip II)
        do not hurt the candidate.

    unexpected_lead_min_confidence:
        Minimum effective OCR confidence required before an observed lead
        identity contributes to the unexpected-lead penalty.

    row_mismatch_penalty:
        Cost per difference between extracted signal-row count and the layout's
        ``total_rows``.

    rhythm_min_correlation / rhythm_min_margin:
        Confidence requirements for replacing a canonical lead with an
        identified full-width rhythm waveform.

    assign_ambiguous_rhythm:
        If True, use the best cosine match even when it does not satisfy the
        confidence thresholds.  False is safer and is the default.

    fallback_to_first_layout:
        Legacy-style behavior.  If False (recommended), an unresolved layout
        remains unresolved instead of silently selecting the first YAML entry.
    """

    LEAD_CHANNEL_ORDER: list[str] = [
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
    ]

    DEFAULT_LEAD_RELIABILITY: dict[str, float] = {
        # These printed labels are intrinsically harder OCR targets.
        "I": 0.35,
        "II": 0.80,
        "III": 0.90,
        # The remaining labels are much more distinctive.
        "aVR": 1.00,
        "aVL": 1.00,
        "aVF": 1.00,
        "V1": 1.00,
        "V2": 1.00,
        "V3": 1.00,
        "V4": 1.00,
        "V5": 1.00,
        "V6": 1.00,
    }

    def __init__(
        self,
        *,
        layouts: dict[str, Any],
        device: str | torch.device | None = None,
        unet: torch.nn.Module | None = None,
        possibly_flipped: bool = True,
        target_num_samples: int = 5000,
        required_valid_samples: int = 3,
        min_layout_matches: int = 3,
        max_match_residual: float = 0.35,
        missing_lead_penalty: float = 0.50,
        unexpected_lead_penalty: float = 0.75,
        unexpected_lead_min_confidence: float = 0.50,
        row_mismatch_penalty: float = 0.30,
        alias_confidence_factor: float = 0.80,
        lead_reliability: Mapping[str, float] | None = None,
        rhythm_min_correlation: float = 0.60,
        rhythm_min_margin: float = 0.03,
        assign_ambiguous_rhythm: bool = False,
        fallback_to_first_layout: bool = False,
        enable_cabrera_filter: bool = False,
        debug: bool = False,
        output_dir: str | Path = "sandbox",
    ) -> None:
        if not layouts:
            raise ValueError("LeadIdentifier requires at least one layout definition.")

        self.layouts = layouts
        if device is None:
            self.device = torch.device("cpu")
        else:
            device_string = str(device)
            if device_string.startswith("gpu:"):
                device_string = "cuda:" + device_string.split(":", 1)[1]
            self.device = torch.device(device_string)

        # Accept the former lead-name model argument for configuration compatibility.
        self.unet = unet

        self.possibly_flipped = bool(possibly_flipped)
        self.target_num_samples = int(target_num_samples)
        self.required_valid_samples = int(required_valid_samples)

        self.min_layout_matches = max(2, int(min_layout_matches))
        self.max_match_residual = float(max_match_residual)
        self.missing_lead_penalty = float(missing_lead_penalty)
        self.unexpected_lead_penalty = float(unexpected_lead_penalty)
        self.unexpected_lead_min_confidence = float(unexpected_lead_min_confidence)
        self.row_mismatch_penalty = float(row_mismatch_penalty)
        self.alias_confidence_factor = float(alias_confidence_factor)

        self.lead_reliability = dict(self.DEFAULT_LEAD_RELIABILITY)
        if lead_reliability is not None:
            self.lead_reliability.update({str(key): float(value) for key, value in lead_reliability.items()})

        self.rhythm_min_correlation = float(rhythm_min_correlation)
        self.rhythm_min_margin = float(rhythm_min_margin)
        self.assign_ambiguous_rhythm = bool(assign_ambiguous_rhythm)

        self.fallback_to_first_layout = bool(fallback_to_first_layout)
        self.enable_cabrera_filter = bool(enable_cabrera_filter)

        self.debug = bool(debug)
        self.output_dir = Path(output_dir)

        if self.debug:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    # Public API

    def identify_layout(
        self,
        observations: Sequence[Any],
        rows_in_layout: int,
        *,
        layouts: dict[str, Any] | None = None,
        check_flipped: bool | None = None,
    ) -> dict[str, Any]:
        """
        Match OCR lead observations to configured layouts.

        This method does not require waveform values and is useful for unit
        testing the OCR -> layout stage independently.
        """

        candidate_layouts = layouts if layouts is not None else self.layouts

        if isinstance(observations, torch.Tensor):
            raise TypeError(
                "LeadIdentifier now expects a sequence of LeadObservation "
                "objects from LeadOCR, not the old UNet/text feature-map tensor."
            )

        obs = self._coerce_observations(observations)

        if check_flipped is None:
            check_flipped = self.possibly_flipped

        best: dict[str, Any] = {
            "layout": None,
            "flip": False,
            "cost": float("inf"),
            "matched_observations": [],
        }
        candidates: list[dict[str, Any]] = []

        if len(obs) < 2:
            best["layout_candidates"] = candidates
            return best

        for layout_name, layout_def in candidate_layouts.items():
            expected = self._expected_leads(layout_def)

            if not expected:
                continue

            flip_options = (False, True) if check_flipped else (False,)

            for flip in flip_options:
                fit = self._fit_layout(
                    layout_name=layout_name,
                    layout_def=layout_def,
                    expected=expected,
                    observations=obs,
                    rows_in_layout=rows_in_layout,
                    flip=flip,
                )

                if fit is None:
                    continue

                candidates.append(fit)

                if fit["cost"] < best["cost"]:
                    best = fit

        candidates.sort(key=lambda item: item["cost"])
        best["layout_candidates"] = [
            {key: value for key, value in candidate.items() if key not in {"transform"}} for candidate in candidates
        ]

        if best.get("layout") is None and self.fallback_to_first_layout:
            first_name = next(iter(candidate_layouts))
            best = {
                "layout": first_name,
                "flip": False,
                "cost": float("inf"),
                "matched_observations": [],
                "layout_candidates": best["layout_candidates"],
                "fallback": True,
            }

        if self.debug and best.get("layout") is not None:
            self._save_match_debug(best, obs)

        # Keep the fitting object out of the serializable layout result.
        best.pop("transform", None)

        return best

    def __call__(
        self,
        lines: torch.Tensor,
        observations: Sequence[Any],
        avg_pixel_per_mm: float,
        mv_per_mm: float = 0.1,
        layout_should_include_substring: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Identify layout and canonicalize extracted ECG waveform rows.

        Args
        ----
        lines:
            Extracted waveform rows from SignalExtractor, shape [rows, width].

        observations:
            LeadObservation objects returned by LeadOCR.  Dict-like objects with
            ``lead``, ``x``, ``y`` and ``confidence`` are also accepted.

        avg_pixel_per_mm:
            Pixel calibration used by the existing OpenECG normalization.

        mv_per_mm:
            ECG amplitude scale; legacy default is 0.1 mV/mm.

        layout_should_include_substring:
            Optional existing OpenECG filter (e.g. "limb" or "precordial").
        """

        merged_lines = self._merge_nonoverlapping_lines(lines)

        # Convert downward image coordinates to upward voltage deflections.
        processed_lines = -self.normalize(
            merged_lines,
            avg_pixel_per_mm,
            mv_per_mm,
        )

        candidate_layouts = self.layouts.copy()

        if layout_should_include_substring is not None:
            needle = layout_should_include_substring.casefold()
            candidate_layouts = {name: desc for name, desc in candidate_layouts.items() if needle in name.casefold()}

        if not candidate_layouts:
            return {
                "rows_in_layout": int(processed_lines.shape[0]),
                "n_detected": len(observations),
                "layout": None,
                "flip": False,
                "cost": float("inf"),
                "canonical_lines": None,
                "lines": processed_lines,
                "resolved_rhythm_leads": [],
                "rhythm_matches": [],
                "matched_observations": [],
                "layout_candidates": [],
            }

        check_flipped = self.possibly_flipped

        # Enable the Cabrera waveform check only when six rows correspond to six limb leads.
        if self.enable_cabrera_filter:
            candidate_layouts, check_flipped = self._restrict_cabrera_layouts_if_needed(
                processed_lines,
                candidate_layouts,
                check_flipped,
            )

        rows_in_layout = int(processed_lines.shape[0])

        match = self.identify_layout(
            observations,
            rows_in_layout,
            layouts=candidate_layouts,
            check_flipped=check_flipped,
        )

        layout_name = match.get("layout")

        if layout_name is None or layout_name not in candidate_layouts:
            return {
                "rows_in_layout": rows_in_layout,
                "n_detected": len(observations),
                **match,
                "canonical_lines": None,
                "lines": processed_lines,
                "resolved_rhythm_leads": [],
                "rhythm_matches": [],
            }

        canonical, rhythm_matches, resolved_rhythm_leads = self._canonicalize_lines(
            processed_lines.clone(),
            match,
            candidate_layouts,
        )

        return {
            "rows_in_layout": rows_in_layout,
            "n_detected": len(observations),
            **match,
            "canonical_lines": canonical,
            "lines": processed_lines,
            "resolved_rhythm_leads": resolved_rhythm_leads,
            "rhythm_matches": rhythm_matches,
        }

    def recanonicalize(
        self,
        lines: torch.Tensor,
        layout_name: str,
        flip: bool,
    ) -> torch.Tensor:
        """
        Recanonicalize already-normalized rows with a known layout.

        Kept for compatibility with the previous LeadIdentifier.
        """

        if layout_name not in self.layouts:
            raise KeyError(f"Unknown layout: {layout_name}")

        match = {
            "layout": layout_name,
            "flip": bool(flip),
        }

        canonical, _, _ = self._canonicalize_lines(
            lines,
            match,
            self.layouts,
        )
        return canonical

    # Observation handling

    @staticmethod
    def _value(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    def _coerce_observations(
        self,
        observations: Sequence[Any],
    ) -> list[_Observation]:
        output: list[_Observation] = []

        for index, observation in enumerate(observations):
            lead = self._value(observation, "lead")
            x = self._value(observation, "x")
            y = self._value(observation, "y")

            # Compatibility with older OCR dictionaries containing center={x,y}.
            if (x is None or y is None) and isinstance(observation, Mapping):
                center = observation.get("center")
                if isinstance(center, Mapping):
                    x = center.get("x")
                    y = center.get("y")

            if lead is None or x is None or y is None:
                continue

            lead = str(lead).lstrip("-")
            if lead not in self.LEAD_CHANNEL_ORDER:
                continue

            confidence = float(
                self._value(
                    observation,
                    "confidence",
                    1.0,
                )
            )
            confidence = float(np.clip(confidence, 0.0, 1.0))

            mapping_type = str(
                self._value(
                    observation,
                    "mapping_type",
                    "exact",
                )
            )

            raw_text = str(
                self._value(
                    observation,
                    "raw_text",
                    lead,
                )
            )

            output.append(
                _Observation(
                    index=index,
                    lead=lead,
                    x=float(x),
                    y=float(y),
                    confidence=confidence,
                    mapping_type=mapping_type,
                    raw_text=raw_text,
                )
            )

        return output

    def _effective_confidence(
        self,
        observation: _Observation,
    ) -> float:
        confidence = observation.confidence

        if observation.mapping_type != "exact":
            confidence *= self.alias_confidence_factor

        confidence *= self.lead_reliability.get(
            observation.lead,
            1.0,
        )

        return max(confidence, 1e-4)

    # Layout definitions

    @staticmethod
    def _strip_sign(lead: str) -> tuple[str, int]:
        lead = str(lead)

        if lead.startswith("-"):
            return lead[1:], -1

        return lead, 1

    def _layout_grid(
        self,
        layout_def: dict[str, Any],
    ) -> list[list[str]]:
        """
        Normalize OpenECG layout definitions to a row-major grid.
        """

        layout_meta = layout_def.get("layout", {})
        rows = int(layout_meta.get("rows", 0))
        cols = int(layout_meta.get("cols", 0))
        leads = layout_def.get("leads", [])

        if rows <= 0 or cols <= 0:
            raise ValueError(f"Invalid layout metadata: rows={rows}, cols={cols}")

        if not isinstance(leads, list) or not leads:
            return []

        if isinstance(leads[0], list):
            grid = [[str(lead) for lead in row] for row in leads]
            return grid

        flat = [str(lead) for lead in leads]

        if cols == 1:
            return [[lead] for lead in flat]

        if len(flat) == rows * cols:
            return [flat[row * cols : (row + 1) * cols] for row in range(rows)]

        # Retain compatibility with unusual historical one-lead-per-row files.
        if len(flat) == rows:
            return [[lead] for lead in flat]

        raise ValueError(
            "Could not interpret layout lead grid: " f"rows={rows}, cols={cols}, number_of_leads={len(flat)}"
        )

    def _expected_leads(
        self,
        layout_def: dict[str, Any],
    ) -> list[_ExpectedLead]:
        grid = self._layout_grid(layout_def)
        if not grid:
            return []

        layout_meta = layout_def["layout"]
        rows = int(layout_meta["rows"])
        cols = int(layout_meta["cols"])

        expected: list[_ExpectedLead] = []

        for row_index, row in enumerate(grid):
            for col_index, raw_lead in enumerate(row):
                lead, sign = self._strip_sign(raw_lead)

                if lead in {"X", "Any"}:
                    continue

                if lead not in self.LEAD_CHANNEL_ORDER:
                    continue

                x = col_index / (cols - 1) if cols > 1 else 0.5

                y = row_index / (rows - 1) if rows > 1 else 0.5

                expected.append(
                    _ExpectedLead(
                        lead=lead,
                        row=row_index,
                        col=col_index,
                        x=float(x),
                        y=float(y),
                        sign=sign,
                    )
                )

        return expected

    # Robust geometric fitting

    @staticmethod
    def _weighted_linear_fit(
        observed: NDArray[np.float64],
        expected: NDArray[np.float64],
        weights: NDArray[np.float64],
    ) -> tuple[float, float] | None:
        if observed.size < 2:
            return None

        design = np.column_stack(
            [
                observed,
                np.ones_like(observed),
            ]
        )

        sqrt_weights = np.sqrt(np.clip(weights, 1e-8, None))

        weighted_design = design * sqrt_weights[:, None]

        weighted_expected = expected * sqrt_weights

        try:
            beta, *_ = np.linalg.lstsq(
                weighted_design,
                weighted_expected,
                rcond=None,
            )
        except np.linalg.LinAlgError:
            return None

        return float(beta[0]), float(beta[1])

    def _fit_axis(
        self,
        observed: NDArray[np.float64],
        expected: NDArray[np.float64],
        weights: NDArray[np.float64],
    ) -> _AxisModel | None:
        """
        Robustly fit expected = slope * observed + intercept.

        If all matched expected coordinates are identical, the axis is marked
        non-informative instead of forcing an arbitrary scale.
        """

        if expected.size == 0:
            return None

        if float(np.ptp(expected)) < 1e-8:
            return _AxisModel(
                slope=0.0,
                intercept=float(
                    np.average(
                        expected,
                        weights=weights,
                    )
                ),
                informative=False,
            )

        if observed.size < 2 or float(np.ptp(observed)) < 1e-8:
            return None

        current_weights = np.clip(
            weights.astype(np.float64),
            1e-6,
            None,
        )

        fit = self._weighted_linear_fit(
            observed,
            expected,
            current_weights,
        )

        if fit is None:
            return None

        slope, intercept = fit

        # Iteratively-reweighted Huber-style robust regression.
        for _ in range(6):
            predicted = slope * observed + intercept

            residual = expected - predicted

            median_residual = float(np.median(residual))

            mad = float(np.median(np.abs(residual - median_residual)))

            scale = max(
                1.4826 * mad,
                1e-4,
            )

            normalized = np.abs(residual) / scale

            robust = np.ones_like(normalized)

            mask = normalized > 1.5
            robust[mask] = 1.5 / normalized[mask]

            updated_weights = weights * robust

            fit = self._weighted_linear_fit(
                observed,
                expected,
                updated_weights,
            )

            if fit is None:
                break

            new_slope, new_intercept = fit

            if abs(new_slope - slope) < 1e-8 and abs(new_intercept - intercept) < 1e-8:
                slope = new_slope
                intercept = new_intercept
                break

            slope = new_slope
            intercept = new_intercept

        # Require a positive slope after applying any 180-degree correction.
        if slope <= 0:
            return None

        return _AxisModel(
            slope=float(slope),
            intercept=float(intercept),
            informative=True,
        )

    def _fit_transform_from_pairs(
        self,
        pairs: Sequence[
            tuple[
                _Observation,
                _ExpectedLead,
            ]
        ],
        *,
        flip: bool,
    ) -> _Transform | None:
        if len(pairs) < 2:
            return None

        observed_x = np.array(
            [-obs.x if flip else obs.x for obs, _ in pairs],
            dtype=np.float64,
        )

        observed_y = np.array(
            [-obs.y if flip else obs.y for obs, _ in pairs],
            dtype=np.float64,
        )

        expected_x = np.array(
            [expected.x for _, expected in pairs],
            dtype=np.float64,
        )

        expected_y = np.array(
            [expected.y for _, expected in pairs],
            dtype=np.float64,
        )

        weights = np.array(
            [self._effective_confidence(obs) for obs, _ in pairs],
            dtype=np.float64,
        )

        x_model = self._fit_axis(
            observed_x,
            expected_x,
            weights,
        )

        y_model = self._fit_axis(
            observed_y,
            expected_y,
            weights,
        )

        if x_model is None and y_model is None:
            return None

        # A constant fit lets the other axis resolve single-row or single-column layouts.
        if x_model is None:
            x_model = _AxisModel(
                slope=0.0,
                intercept=0.5,
                informative=False,
            )

        if y_model is None:
            y_model = _AxisModel(
                slope=0.0,
                intercept=0.5,
                informative=False,
            )

        if not x_model.informative and not y_model.informative:
            return None

        return _Transform(
            x=x_model,
            y=y_model,
            flip=flip,
        )

    @staticmethod
    def _apply_axis(
        value: float,
        model: _AxisModel,
        *,
        flip: bool,
    ) -> float:
        transformed_value = -value if flip else value

        if not model.informative:
            return model.intercept

        return model.slope * transformed_value + model.intercept

    def _transformed_point(
        self,
        observation: _Observation,
        transform: _Transform,
    ) -> tuple[float, float]:
        return (
            self._apply_axis(
                observation.x,
                transform.x,
                flip=transform.flip,
            ),
            self._apply_axis(
                observation.y,
                transform.y,
                flip=transform.flip,
            ),
        )

    @staticmethod
    def _residual(
        point_x: float,
        point_y: float,
        expected: _ExpectedLead,
        transform: _Transform,
    ) -> float:
        components: list[float] = []

        if transform.x.informative:
            components.append(point_x - expected.x)

        if transform.y.informative:
            components.append(point_y - expected.y)

        if not components:
            return float("inf")

        if len(components) == 1:
            return abs(components[0])

        return float(math.sqrt(sum(component * component for component in components) / len(components)))

    def _initial_pairs(
        self,
        observations: list[_Observation],
        expected: list[_ExpectedLead],
    ) -> list[
        tuple[
            _Observation,
            _ExpectedLead,
        ]
    ]:
        """
        Build initial correspondences using leads that occur once in the main
        layout.  All OCR copies are included so robust fitting can reject a
        repeated rhythm label as an outlier.
        """

        expected_by_lead: dict[
            str,
            list[_ExpectedLead],
        ] = {}

        for item in expected:
            expected_by_lead.setdefault(
                item.lead,
                [],
            ).append(item)

        pairs: list[
            tuple[
                _Observation,
                _ExpectedLead,
            ]
        ] = []

        for observation in observations:
            expected_items = expected_by_lead.get(
                observation.lead,
                [],
            )

            if len(expected_items) != 1:
                continue

            pairs.append(
                (
                    observation,
                    expected_items[0],
                )
            )

        return pairs

    def _assign_pairs(
        self,
        observations: list[_Observation],
        expected: list[_ExpectedLead],
        transform: _Transform,
    ) -> list[_MatchedPair]:
        """
        For each lead name, assign physical OCR occurrences to expected cells
        using Hungarian matching.  Distant extra copies remain unassigned.
        """

        observations_by_lead: dict[
            str,
            list[_Observation],
        ] = {}

        expected_by_lead: dict[
            str,
            list[_ExpectedLead],
        ] = {}

        for observation in observations:
            observations_by_lead.setdefault(
                observation.lead,
                [],
            ).append(observation)

        for item in expected:
            expected_by_lead.setdefault(
                item.lead,
                [],
            ).append(item)

        matched: list[_MatchedPair] = []

        for lead, expected_items in expected_by_lead.items():
            observed_items = observations_by_lead.get(
                lead,
                [],
            )

            if not observed_items:
                continue

            matrix = np.full(
                (
                    len(observed_items),
                    len(expected_items),
                ),
                fill_value=1e6,
                dtype=np.float64,
            )

            residual_matrix = np.full_like(
                matrix,
                fill_value=np.inf,
            )

            for obs_index, observation in enumerate(observed_items):
                point_x, point_y = self._transformed_point(
                    observation,
                    transform,
                )

                confidence = self._effective_confidence(observation)

                for exp_index, expected_item in enumerate(expected_items):
                    residual = self._residual(
                        point_x,
                        point_y,
                        expected_item,
                        transform,
                    )

                    # Confidence only gently breaks geometric ties.
                    confidence_penalty = (1.0 - min(confidence, 1.0)) * 0.05

                    matrix[
                        obs_index,
                        exp_index,
                    ] = (
                        residual + confidence_penalty
                    )

                    residual_matrix[
                        obs_index,
                        exp_index,
                    ] = residual

            row_indices, col_indices = linear_sum_assignment(matrix)

            for obs_index, exp_index in zip(
                row_indices,
                col_indices,
            ):
                residual = float(
                    residual_matrix[
                        obs_index,
                        exp_index,
                    ]
                )

                if not np.isfinite(residual) or residual > self.max_match_residual:
                    continue

                observation = observed_items[int(obs_index)]

                matched.append(
                    _MatchedPair(
                        observation=observation,
                        expected=expected_items[int(exp_index)],
                        residual=residual,
                        effective_confidence=self._effective_confidence(observation),
                    )
                )

        return matched

    def _fit_layout(
        self,
        *,
        layout_name: str,
        layout_def: dict[str, Any],
        expected: list[_ExpectedLead],
        observations: list[_Observation],
        rows_in_layout: int,
        flip: bool,
    ) -> dict[str, Any] | None:
        initial_pairs = self._initial_pairs(
            observations,
            expected,
        )

        if len(initial_pairs) < 2:
            return None

        transform = self._fit_transform_from_pairs(
            initial_pairs,
            flip=flip,
        )

        if transform is None:
            return None

        matched: list[_MatchedPair] = []

        # Refit after assignment to disambiguate repeated labels on the main grid and rhythm strips.
        for _ in range(3):
            matched = self._assign_pairs(
                observations,
                expected,
                transform,
            )

            if len(matched) < 2:
                break

            refit_pairs = [
                (
                    item.observation,
                    item.expected,
                )
                for item in matched
            ]

            new_transform = self._fit_transform_from_pairs(
                refit_pairs,
                flip=flip,
            )

            if new_transform is None:
                break

            transform = new_transform

        matched = self._assign_pairs(
            observations,
            expected,
            transform,
        )

        if len(matched) < self.min_layout_matches:
            return None

        total_expected_weight = sum(
            self.lead_reliability.get(
                item.lead,
                1.0,
            )
            for item in expected
        )

        matched_expected_ids = {
            (
                item.expected.lead,
                item.expected.row,
                item.expected.col,
            )
            for item in matched
        }

        missing_weight = sum(
            self.lead_reliability.get(
                item.lead,
                1.0,
            )
            for item in expected
            if (
                item.lead,
                item.row,
                item.col,
            )
            not in matched_expected_ids
        )

        residual_weight_sum = sum(item.effective_confidence for item in matched)

        if residual_weight_sum <= 0:
            return None

        weighted_residual = sum(item.residual * item.effective_confidence for item in matched) / residual_weight_sum

        missing_fraction = missing_weight / max(
            total_expected_weight,
            1e-8,
        )

        total_rows = int(
            layout_def.get(
                "total_rows",
                int(
                    layout_def.get(
                        "layout",
                        {},
                    ).get(
                        "rows",
                        len(self._layout_grid(layout_def)),
                    )
                )
                + len(
                    layout_def.get(
                        "rhythm_leads",
                        [],
                    )
                ),
            )
        )

        # Penalize missing main rows here. The rhythm detector classifies any extra rows.
        missing_main_rows = max(
            0,
            total_rows - rows_in_layout,
        )

        extra_rows = max(
            0,
            rows_in_layout - total_rows,
        )

        rows_difference = missing_main_rows

        row_penalty = missing_main_rows * self.row_mismatch_penalty

        missing_penalty = missing_fraction * self.missing_lead_penalty

        # Penalize each unexplained high-confidence lead once, even when a label repeats on a rhythm strip.
        expected_lead_names = {item.lead for item in expected}

        best_observed_confidence_by_lead: dict[str, float] = {}

        for observation in observations:
            effective_confidence = self._effective_confidence(observation)

            if effective_confidence < self.unexpected_lead_min_confidence:
                continue

            previous = best_observed_confidence_by_lead.get(
                observation.lead,
                0.0,
            )

            if effective_confidence > previous:
                best_observed_confidence_by_lead[observation.lead] = effective_confidence

        total_observed_evidence = sum(best_observed_confidence_by_lead.values())

        unexpected_leads = sorted(lead for lead in best_observed_confidence_by_lead if lead not in expected_lead_names)

        unexpected_observed_evidence = sum(best_observed_confidence_by_lead[lead] for lead in unexpected_leads)

        unexpected_fraction = (
            unexpected_observed_evidence
            / max(
                total_observed_evidence,
                1e-8,
            )
            if total_observed_evidence > 0
            else 0.0
        )

        unexpected_penalty = unexpected_fraction * self.unexpected_lead_penalty

        mean_confidence = float(
            np.mean(
                [
                    min(
                        item.effective_confidence,
                        1.0,
                    )
                    for item in matched
                ]
            )
        )

        confidence_penalty = (1.0 - mean_confidence) * 0.03

        cost = weighted_residual + missing_penalty + unexpected_penalty + row_penalty + confidence_penalty

        matched_output = [
            {
                "lead": item.observation.lead,
                "observation_index": item.observation.index,
                "raw_text": item.observation.raw_text,
                "confidence": item.observation.confidence,
                "effective_confidence": item.effective_confidence,
                "observed_x": item.observation.x,
                "observed_y": item.observation.y,
                "expected_x": item.expected.x,
                "expected_y": item.expected.y,
                "expected_row": item.expected.row,
                "expected_col": item.expected.col,
                "residual": item.residual,
            }
            for item in matched
        ]

        return {
            "layout": layout_name,
            "flip": flip,
            "cost": float(cost),
            "matched_count": len(matched),
            "expected_count": len(expected),
            "missing_fraction": float(missing_fraction),
            "unexpected_fraction": float(unexpected_fraction),
            "unexpected_penalty": float(unexpected_penalty),
            "unexpected_leads": unexpected_leads,
            "geometric_residual": float(weighted_residual),
            "rows_difference": int(rows_difference),
            "missing_main_rows": int(missing_main_rows),
            "extra_rows": int(extra_rows),
            "matched_observations": matched_output,
            "leads": [item.lead for item in expected],
            "transform": transform,
        }

    # Signal preprocessing

    def _merge_nonoverlapping_lines(
        self,
        lines: torch.Tensor,
    ) -> torch.Tensor:
        """
        Preserve the legacy OpenECG line-merging behavior.
        """

        if lines.ndim != 2:
            raise ValueError(f"Expected lines with shape [rows, width], got {tuple(lines.shape)}")

        if lines.shape[0] == 0:
            return lines

        if lines.shape[0] > 1:
            means = torch.nanmean(
                lines,
                dim=1,
            )

            sorted_indices = torch.argsort(means)

            lines = lines[sorted_indices]

        changed = True

        while changed and lines.shape[0] > 1:
            changed = False
            new_lines: list[torch.Tensor] = []

            index = 0

            while index < lines.shape[0]:
                if index < lines.shape[0] - 1:
                    row1 = lines[index]
                    row2 = lines[index + 1]

                    overlap = ~(torch.isnan(row1) | torch.isnan(row2))

                    if not torch.any(overlap):
                        merged = torch.where(
                            torch.isnan(row1),
                            row2,
                            row1,
                        )

                        new_lines.append(merged)

                        index += 2
                        changed = True
                        continue

                new_lines.append(lines[index])

                index += 1

            if new_lines:
                lines = torch.stack(new_lines)

        return lines

    def _interpolate_lines(
        self,
        lines: torch.Tensor,
        target_num_samples: int,
    ) -> torch.Tensor:
        if lines.shape[1] == target_num_samples:
            return lines

        if lines.shape[0] == 0:
            return torch.empty(
                (
                    0,
                    target_num_samples,
                ),
                dtype=lines.dtype,
                device=lines.device,
            )

        source_x = np.linspace(
            0.0,
            1.0,
            num=lines.shape[1],
        )

        target_x = np.linspace(
            0.0,
            1.0,
            num=target_num_samples,
        )

        interpolated: list[torch.Tensor] = []

        for row in lines:
            row_np = (
                row.detach()
                .cpu()
                .numpy()
                .astype(
                    np.float64,
                    copy=False,
                )
            )

            valid = np.isfinite(row_np)

            if valid.sum() == 0:
                target = np.full(
                    target_num_samples,
                    np.nan,
                    dtype=np.float64,
                )

            elif valid.sum() == 1:
                target = np.full(
                    target_num_samples,
                    row_np[valid][0],
                    dtype=np.float64,
                )

            else:
                # Interpolation bridges internal NaN gaps.
                target = np.interp(
                    target_x,
                    source_x[valid],
                    row_np[valid],
                )

                # Preserve NaN outside the original valid support.
                first_valid_x = source_x[np.flatnonzero(valid)[0]]

                last_valid_x = source_x[np.flatnonzero(valid)[-1]]

                target[target_x < first_valid_x] = np.nan

                target[target_x > last_valid_x] = np.nan

            interpolated.append(
                torch.tensor(
                    target,
                    dtype=lines.dtype,
                    device=lines.device,
                )
            )

        return torch.stack(interpolated)

    def normalize(
        self,
        lines: torch.Tensor,
        avg_pixel_per_mm: float,
        mv_per_mm: float,
    ) -> torch.Tensor:
        """
        Convert extracted y-coordinate traces into the legacy scaled signal
        representation and crop invalid horizontal margins.
        """

        if lines.shape[0] == 0:
            return torch.empty(
                (
                    0,
                    self.target_num_samples,
                ),
                dtype=lines.dtype,
                device=lines.device,
            )

        if avg_pixel_per_mm <= 0:
            raise ValueError(f"avg_pixel_per_mm must be positive, got {avg_pixel_per_mm}")

        lines = lines.clone()

        row_means = torch.nanmean(
            lines,
            dim=1,
            keepdim=True,
        )

        lines = lines - row_means

        lines = lines * (mv_per_mm / avg_pixel_per_mm) * 1000

        non_nan_per_column = torch.sum(
            ~torch.isnan(lines),
            dim=0,
        )

        valid_columns = non_nan_per_column >= self.required_valid_samples

        if torch.any(valid_columns):
            valid_indices = torch.nonzero(
                valid_columns,
                as_tuple=True,
            )[0]

            first_valid = int(valid_indices[0].item())

            last_valid = int(valid_indices[-1].item())

            lines = lines[
                :,
                first_valid : last_valid + 1,
            ]

        return self._interpolate_lines(
            lines,
            self.target_num_samples,
        )

    # Canonicalization

    def _canonicalize_lines(
        self,
        lines: torch.Tensor,
        match: dict[str, Any],
        layouts: dict[str, Any],
    ) -> tuple[
        torch.Tensor,
        list[dict[str, Any]],
        list[str],
    ]:
        canonical_order = self.LEAD_CHANNEL_ORDER
        num_leads = len(canonical_order)

        width = int(lines.shape[1])

        canonical = torch.full(
            (
                num_leads,
                width,
            ),
            float("nan"),
            dtype=lines.dtype,
            device=lines.device,
        )

        layout_name = match.get("layout")

        if layout_name is None or layout_name not in layouts:
            return canonical, [], []

        layout_def = layouts[layout_name]

        grid = self._layout_grid(layout_def)

        cols = int(layout_def["layout"]["cols"])

        flip = bool(
            match.get(
                "flip",
                False,
            )
        )

        working = lines

        if flip:
            # A 180-degree correction reverses row order, time, and polarity.
            working = -torch.flip(
                working,
                dims=[
                    0,
                    1,
                ],
            )

        chunk_width = width // cols

        for row_index, layout_row in enumerate(grid):
            if row_index >= working.shape[0]:
                continue

            for col_index, raw_lead in enumerate(layout_row):
                lead, sign = self._strip_sign(raw_lead)

                if lead not in canonical_order:
                    continue

                start = col_index * chunk_width

                end = (col_index + 1) * chunk_width if col_index < cols - 1 else width

                chunk = working[
                    row_index,
                    start:end,
                ]

                canonical_index = canonical_order.index(lead)

                canonical[
                    canonical_index,
                    start:end,
                ] = (
                    sign * chunk
                )

        rhythm_count = len(
            layout_def.get(
                "rhythm_leads",
                [],
            )
        )

        rhythm_matches: list[dict[str, Any]] = []

        resolved_rhythm_leads: list[str] = []

        if rhythm_count > 0 and working.shape[0] >= len(grid) + rhythm_count:
            rhythm_lines = working[-rhythm_count:, :]

            (
                rhythm_matches,
                resolved_rhythm_leads,
            ) = self._resolve_rhythm_lines(
                rhythm_lines,
                canonical,
            )

            for rhythm_match in rhythm_matches:
                if not rhythm_match["assigned"]:
                    continue

                lead = rhythm_match["lead"]

                rhythm_index = int(rhythm_match["rhythm_index"])

                canonical_index = canonical_order.index(lead)

                canonical[
                    canonical_index,
                    :,
                ] = rhythm_lines[
                    rhythm_index,
                    :,
                ]

        return (
            canonical,
            rhythm_matches,
            resolved_rhythm_leads,
        )

    # Rhythm identification by waveform cosine similarity

    @staticmethod
    def _nan_cossim(
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> float:
        both_exist = ~(torch.isnan(x) | torch.isnan(y))

        if not torch.any(both_exist):
            return -1.0

        x_overlap = x[both_exist]

        y_overlap = y[both_exist]

        if x_overlap.numel() <= 1 or y_overlap.numel() <= 1:
            return -1.0

        x_centered = x_overlap - x_overlap.mean()

        y_centered = y_overlap - y_overlap.mean()

        x_norm = torch.linalg.norm(x_centered)

        y_norm = torch.linalg.norm(y_centered)

        if not torch.isfinite(x_norm) or not torch.isfinite(y_norm) or x_norm <= 1e-8 or y_norm <= 1e-8:
            return -1.0

        similarity = torch.dot(
            x_centered / x_norm,
            y_centered / y_norm,
        )

        return float(similarity.item())

    def _resolve_rhythm_lines(
        self,
        rhythm_lines: torch.Tensor,
        canonical: torch.Tensor,
    ) -> tuple[
        list[dict[str, Any]],
        list[str],
    ]:
        """
        Match wildcard rhythm rows to canonical main leads.

        Unlike the legacy implementation, no II/V1/V5 prior is injected into
        the cosine scores.  The raw waveform evidence is preserved and the
        confidence/margin are reported explicitly.
        """

        num_rhythm = int(rhythm_lines.shape[0])

        num_leads = len(self.LEAD_CHANNEL_ORDER)

        correlations = np.full(
            (
                num_rhythm,
                num_leads,
            ),
            -1.0,
            dtype=np.float32,
        )

        for rhythm_index in range(num_rhythm):
            rhythm = rhythm_lines[rhythm_index, :]

            for lead_index in range(num_leads):
                correlations[
                    rhythm_index,
                    lead_index,
                ] = self._nan_cossim(
                    rhythm,
                    canonical[
                        lead_index,
                        :,
                    ],
                )

        safe_correlations = np.nan_to_num(
            correlations,
            nan=-1.0,
            posinf=-1.0,
            neginf=-1.0,
        )

        try:
            row_indices, col_indices = linear_sum_assignment(-safe_correlations)
        except ValueError:
            return [], []

        matches: list[dict[str, Any]] = []

        resolved: list[str] = []

        for rhythm_index, lead_index in zip(
            row_indices,
            col_indices,
        ):
            rhythm_index = int(rhythm_index)

            lead_index = int(lead_index)

            selected_correlation = float(
                safe_correlations[
                    rhythm_index,
                    lead_index,
                ]
            )

            row_scores = safe_correlations[rhythm_index]

            order = np.argsort(row_scores)[::-1]

            best_index = int(order[0])

            second_best = float(row_scores[order[1]]) if len(order) > 1 else -1.0

            # Compare the assigned lead with the best alternative; unique assignment can change the winner.
            alternatives = [float(row_scores[index]) for index in range(num_leads) if index != lead_index]

            best_alternative = max(alternatives) if alternatives else -1.0

            margin = selected_correlation - best_alternative

            confident = selected_correlation >= self.rhythm_min_correlation and margin >= self.rhythm_min_margin

            assigned = confident or self.assign_ambiguous_rhythm

            lead = self.LEAD_CHANNEL_ORDER[lead_index]

            matches.append(
                {
                    "rhythm_index": rhythm_index,
                    "lead": lead,
                    "correlation": selected_correlation,
                    "margin": float(margin),
                    "confident": bool(confident),
                    "assigned": bool(assigned),
                    "raw_best_lead": self.LEAD_CHANNEL_ORDER[best_index],
                    "raw_best_correlation": float(row_scores[best_index]),
                    "second_best_correlation": second_best,
                    "all_correlations": {
                        self.LEAD_CHANNEL_ORDER[index]: float(row_scores[index]) for index in range(num_leads)
                    },
                }
            )

            if assigned:
                resolved.append(lead)

            if self.debug:
                print(
                    "[LeadIdentifier] "
                    f"rhythm {rhythm_index} -> {lead} "
                    f"corr={selected_correlation:.3f} "
                    f"margin={margin:.3f} "
                    f"confident={confident} "
                    f"assigned={assigned}"
                )

        matches.sort(key=lambda item: item["rhythm_index"])

        return matches, resolved

    # Cabrera waveform check

    def _check_cabrera_limb(
        self,
        ts: NDArray[np.float64],
    ) -> tuple[float, float]:
        B = np.array(
            [
                [1.0, -0.5],  # aVL = I - 0.5 II
                [1.0, 0.0],  # I
                [0.5, 0.5],  # -aVR
                [0.0, 1.0],  # II
                [-0.5, 1.0],  # aVF
                [-1.0, 1.0],  # III
            ],
            dtype=np.float64,
        )

        A = np.linalg.pinv(B)

        compressed = ts.T @ B

        reconstructed = (compressed @ A).T

        cossim = self._nan_cossim(
            torch.from_numpy(reconstructed.flatten()).float(),
            torch.from_numpy(ts.flatten()).float(),
        )

        flipped_ts = np.flip(
            np.flip(
                ts,
                axis=0,
            ),
            axis=1,
        ).copy()

        flipped_compressed = flipped_ts.T @ B

        flipped_reconstructed = (flipped_compressed @ A).T

        flipped_cossim = self._nan_cossim(
            torch.from_numpy(flipped_reconstructed.flatten()).float(),
            torch.from_numpy(flipped_ts.flatten()).float(),
        )

        return (
            cossim,
            flipped_cossim,
        )

    def _restrict_cabrera_layouts_if_needed(
        self,
        lines: torch.Tensor,
        layouts: dict[str, Any],
        possibly_flipped: bool,
    ) -> tuple[
        dict[str, Any],
        bool,
    ]:
        should_check_flipped = possibly_flipped

        if lines.shape[0] != 6:
            return layouts, should_check_flipped

        cossim, flipped_cossim = self._check_cabrera_limb(lines.detach().cpu().numpy())

        max_cossim = max(
            cossim,
            flipped_cossim,
        )

        if max_cossim > 0.992:
            filtered = {
                name: desc
                for name, desc in layouts.items()
                if ("cabrera" in name.casefold() and "limb" in name.casefold())
            }

            if filtered:
                layouts = filtered

        elif max_cossim < 0.95:
            filtered = {
                name: desc
                for name, desc in layouts.items()
                if not ("cabrera" in name.casefold() and "limb" in name.casefold())
            }

            if filtered:
                layouts = filtered

        if flipped_cossim == max_cossim:
            should_check_flipped = True

        return (
            layouts,
            should_check_flipped,
        )

    # Debug layout visualization

    def _save_match_debug(
        self,
        match: dict[str, Any],
        observations: list[_Observation],
    ) -> None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return

        transform = match.get("transform")

        layout_name = match.get("layout")

        if transform is None or layout_name is None or layout_name not in self.layouts:
            return

        expected = self._expected_leads(self.layouts[layout_name])

        fig, ax = plt.subplots(
            1,
            1,
            figsize=(
                10,
                7,
            ),
        )

        for item in expected:
            ax.scatter(
                item.x,
                item.y,
                s=150,
                c="tab:blue",
            )

            ax.text(
                item.x,
                item.y,
                item.lead,
                ha="center",
                va="center",
                color="white",
                fontsize=8,
            )

        transformed_by_index: dict[
            int,
            tuple[
                float,
                float,
            ],
        ] = {}

        for observation in observations:
            point = self._transformed_point(
                observation,
                transform,
            )

            transformed_by_index[observation.index] = point

            ax.scatter(
                point[0],
                point[1],
                s=70,
                c="tab:red",
                alpha=0.65,
            )

            ax.text(
                point[0],
                point[1],
                observation.lead,
                fontsize=7,
                ha="left",
                va="bottom",
            )

        for item in match.get(
            "matched_observations",
            [],
        ):
            observed_point = transformed_by_index.get(int(item["observation_index"]))

            if observed_point is None:
                continue

            ax.plot(
                [
                    observed_point[0],
                    item["expected_x"],
                ],
                [
                    observed_point[1],
                    item["expected_y"],
                ],
                c="0.6",
                linewidth=1,
                alpha=0.7,
            )

        ax.invert_yaxis()
        ax.set_aspect(
            "equal",
            adjustable="box",
        )

        ax.set_title(
            f"{layout_name} " f"flip={match.get('flip', False)} " f"cost={match.get('cost', float('inf')):.4f}"
        )

        ax.set_xlabel("normalized layout x")

        ax.set_ylabel("normalized layout y")

        fig.tight_layout()

        output_path = self.output_dir / "ocr_layout_match.png"

        fig.savefig(
            output_path,
            dpi=200,
        )

        plt.close(fig)
