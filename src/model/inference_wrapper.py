"""Run ECG image alignment, waveform extraction, and OCR-based layout matching."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any, Generator, Mapping

import cv2
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor
from torch.nn import Module
from yacs.config import CfgNode as CN

from src.utils import import_class_from_path


@contextmanager
def timed_section(
    name: str,
    times_dict: dict[str, float],
) -> Generator[None, None, None]:
    """Context manager for timing code blocks."""

    start = time.time()
    yield
    times_dict[name] = time.time() - start


class InferenceWrapper(Module):
    def __init__(
        self,
        config: CN,
        device: str,
        resample_size: None | int | tuple[int, ...] = None,
        grid_class: int = 0,
        text_background_class: int = 1,
        signal_class: int = 2,
        background_class: int = 3,
        rotate_on_resample: bool = False,
        enable_timing: bool = False,
        minimum_image_size: int = 512,
        apply_dewarping: bool = True,
        include_raw_ocr_output: bool = False,
        lead_pipeline_debug: bool = False,
        lead_pipeline_debug_dir: str | Path = "sandbox/lead_pipeline_debug",
    ) -> None:
        """
        Args:
            config:
                OpenECG configuration node.

            device:
                Torch device used by the existing OpenECG neural-network
                pipeline, usually ``"cuda:0"`` or ``"cpu"``.

            resample_size:
                Optional initial image-resampling target.

            grid_class:
                Segmentation-model grid class index.

            text_background_class:
                Segmentation-model text/background class index.  This feature
                map is still returned for compatibility/debugging, but it is no
                longer fed into the lead identifier.

            signal_class:
                Segmentation-model ECG signal class index.

            background_class:
                Retained for existing config compatibility.

            rotate_on_resample:
                Rotate aligned tensors when portrait-oriented.

            enable_timing:
                Print stage timings.

            minimum_image_size:
                Minimum image side used by the existing resampling stage.

            apply_dewarping:
                Apply the existing grid-based signal dewarping stage.

            include_raw_ocr_output:
                If True, include all raw PaddleOCR detections in the returned
                dictionary.  False is preferable for normal inference because
                raw OCR output can be large.
        """

        super().__init__()

        self.config = config
        self.device = device
        self.resample_size = resample_size

        self.grid_class = grid_class
        self.text_background_class = text_background_class
        self.signal_class = signal_class
        self.background_class = background_class

        self.rotate_on_resample = rotate_on_resample
        self._timing_enabled = enable_timing
        self.minimum_image_size = minimum_image_size
        self.apply_dewarping = apply_dewarping
        self.include_raw_ocr_output = include_raw_ocr_output

        self.lead_pipeline_debug = bool(lead_pipeline_debug)
        self.lead_pipeline_debug_dir = Path(lead_pipeline_debug_dir)
        self._lead_pipeline_debug_counter = 0

        if self.lead_pipeline_debug:
            self.lead_pipeline_debug_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

        self.signal_extractor = self._load_signal_extractor()
        self.perspective_detector: Any = self._load_perspective_detector()
        self.segmentation_model: Any = self._load_segmentation_model().to(self.device)
        self.cropper: Any = self._load_cropper()
        self.pixel_size_finder: Any = self._load_pixel_size_finder()
        self.dewarper: Any = self._load_dewarper()

        self.lead_layouts = self._load_lead_layouts()

        self.lead_ocr: Any = self._load_lead_ocr()

        # Collapse layouts with identical main grids before using waveform evidence to choose a rhythm variant.
        identifier_layouts = self._build_main_layouts(self.lead_layouts)

        self.rhythm_variants_by_main_layout = self._build_rhythm_variant_index(
            self.lead_layouts,
            identifier_layouts,
        )

        self.identifier: Any = self._load_lead_identifier(identifier_layouts)

        self.rhythm_identifier: Any = self._load_rhythm_identifier()

        self.times: dict[str, float] = {}

    # Forward

    @torch.no_grad()
    def forward(
        self,
        image: Tensor,
        layout_should_include_substring: None | str = None,
    ) -> dict[str, Any]:
        """
        Perform the full ECG inference pipeline.

        New lead flow:
            aligned_image -> OCR observations
            extracted signals + observations -> MAIN layout
            extra waveform rows -> independent rhythm-existence validation
            validated rhythm rows -> waveform rhythm identification
        """

        self._check_image_dimensions(image)

        image = self.min_max_normalize(image)

        image = image.to(self.device)

        self.times = {}

        image = self._resample_image(image)

        (
            signal_prob,
            grid_prob,
            text_prob,
        ) = self._get_feature_maps(image)

        with timed_section(
            "Perspective detection",
            self.times,
        ):
            alignment_params = self.perspective_detector(grid_prob)

        with timed_section(
            "Cropping",
            self.times,
        ):
            source_points = self.cropper(
                signal_prob,
                alignment_params,
            )

        (
            aligned_image,
            aligned_signal_prob,
            aligned_grid_prob,
            aligned_text_prob,
        ) = self._align_feature_maps(
            image,
            signal_prob,
            grid_prob,
            text_prob,
            source_points,
        )

        with timed_section(
            "Pixel size search",
            self.times,
        ):
            (
                mm_per_pixel_x,
                mm_per_pixel_y,
            ) = self.pixel_size_finder(aligned_grid_prob)

            avg_pixel_per_mm = (1 / mm_per_pixel_x + 1 / mm_per_pixel_y) / 2

        with timed_section(
            "Dewarping",
            self.times,
        ):
            if self.apply_dewarping:
                self.dewarper.fit(
                    aligned_grid_prob.squeeze(),
                    avg_pixel_per_mm,
                )

                aligned_signal_prob = self.dewarper.transform(aligned_signal_prob.squeeze())

        with timed_section(
            "Signal extraction",
            self.times,
        ):
            signals = self.signal_extractor(aligned_signal_prob.squeeze())

        # Read lead labels directly from the perspective-aligned RGB image.

        with timed_section(
            "Lead OCR",
            self.times,
        ):
            ocr_result = self.lead_ocr.detect_result(aligned_image)

            lead_observations = ocr_result.observations

        debug_run_dir: Path | None = None

        if self.lead_pipeline_debug:
            self._lead_pipeline_debug_counter += 1

            debug_run_dir = self.lead_pipeline_debug_dir / f"run_{self._lead_pipeline_debug_counter:04d}"

            debug_run_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            self._print_lead_ocr_debug(
                aligned_image=aligned_image,
                signals=signals,
                ocr_result=ocr_result,
                output_dir=debug_run_dir,
            )

        with timed_section(
            "Lead layout identification",
            self.times,
        ):
            layout = self.identifier(
                signals,
                lead_observations,
                avg_pixel_per_mm,
                layout_should_include_substring=(layout_should_include_substring),
            )

        layout_name = layout.get("layout")

        layout_is_flipped = bool(
            layout.get(
                "flip",
                False,
            )
        )

        layout_cost = float(
            layout.get(
                "cost",
                float("inf"),
            )
        )

        canonical_main = layout.get("canonical_lines")

        processed_lines = layout.get("lines")

        if self.lead_pipeline_debug:
            self._print_layout_debug(
                layout=layout,
                output_dir=debug_run_dir,
            )

        final_canonical = canonical_main
        rhythm_matches: list[dict[str, Any]] = []
        resolved_rhythm_leads: list[str] = []

        rhythm_status: dict[str, Any] = {
            "attempted": False,
            "detected_count": 0,
            "detected_row_indices": [],
            "existence_candidates": [],
            "reason": ("No rhythm-capable variant exists for the selected MAIN layout."),
        }

        base_layout_name = layout_name

        if (
            base_layout_name is not None
            and base_layout_name in self.lead_layouts
            and canonical_main is not None
            and processed_lines is not None
        ):
            base_layout_def = self.lead_layouts[base_layout_name]

            max_rhythm_rows = self._max_supported_rhythm_rows(base_layout_name)

            if max_rhythm_rows > 0:
                rhythm_status["attempted"] = True

                if not hasattr(
                    self.rhythm_identifier,
                    "detect_and_identify_from_raw_lines",
                ):
                    raise RuntimeError(
                        "The configured rhythm identifier must implement detect_and_identify_from_raw_lines()."
                    )

                with timed_section(
                    "Rhythm existence + identification",
                    self.times,
                ):
                    rhythm_detection = self.rhythm_identifier.detect_and_identify_from_raw_lines(
                        raw_lines=signals,
                        main_layout_def=base_layout_def,
                        avg_pixel_per_mm=avg_pixel_per_mm,
                        max_rhythm_rows=max_rhythm_rows,
                        flip=layout_is_flipped,
                        mv_per_mm=0.1,
                        target_num_samples=int(processed_lines.shape[1]),
                        required_valid_samples=int(
                            getattr(
                                self.identifier,
                                "required_valid_samples",
                                3,
                            )
                        ),
                    )

                detected_row_indices = list(rhythm_detection.row_indices)

                rhythm_status["detected_count"] = len(detected_row_indices)

                rhythm_status["detected_row_indices"] = detected_row_indices

                rhythm_status["existence_candidates"] = [
                    candidate.to_dict() for candidate in rhythm_detection.candidates
                ]

                rhythm_result = rhythm_detection.identification

                if detected_row_indices:
                    oriented_lines = self._orient_processed_lines(
                        processed_lines,
                        flip=layout_is_flipped,
                    )

                    for row_index in detected_row_indices:
                        if row_index < 0 or row_index >= oriented_lines.shape[0]:
                            raise RuntimeError(
                                "Rhythm existence detector returned invalid "
                                f"row index {row_index} for "
                                f"{oriented_lines.shape[0]} processed rows."
                            )

                    rhythm_lines = oriented_lines[
                        detected_row_indices,
                        :,
                    ]

                    final_canonical = self.rhythm_identifier.apply_matches(
                        canonical_main,
                        rhythm_lines,
                        rhythm_result.matches,
                        clone=True,
                    )

                    rhythm_matches = [match.to_dict() for match in rhythm_result.matches]

                    resolved_rhythm_leads = list(rhythm_result.resolved_leads)

                    # Choose the rhythm-bearing variant after validating the extra waveform rows.
                    layout_name = self._layout_name_for_rhythm_count(
                        base_layout_name,
                        len(detected_row_indices),
                    )

                    layout["layout"] = layout_name

                    rhythm_status["reason"] = (
                        f"Detected {len(detected_row_indices)} genuine rhythm "
                        "row(s) independently from the MAIN layout, then "
                        "identified their lead identity by waveform similarity."
                    )

                    rhythm_status["correlation_matrix"] = rhythm_result.correlation_matrix.tolist()

                    rhythm_status["overlap_matrix"] = rhythm_result.overlap_matrix.tolist()

                else:
                    rhythm_status["reason"] = (
                        "Extra extracted rows were checked, but none passed "
                        "rhythm-existence validation. The ECG remains the "
                        f"MAIN layout {base_layout_name} with no rhythm strip."
                    )

                    layout_name = base_layout_name

            else:
                layout_name = base_layout_name

        # Use the dedicated rhythm detector as the source of public rhythm metadata.
        layout["canonical_lines"] = final_canonical
        layout["resolved_rhythm_leads"] = resolved_rhythm_leads
        layout["rhythm_matches"] = rhythm_matches

        self._print_profiling_results()

        lead_observation_dicts = [
            (
                observation.to_dict()
                if hasattr(
                    observation,
                    "to_dict",
                )
                else self._object_to_dict(observation)
            )
            for observation in lead_observations
        ]

        output: dict[str, Any] = {
            "layout_name": (layout_name if layout_name is not None else "Unknown layout"),
            "is_flipped": layout_is_flipped,
            "resolved_rhythm_leads": resolved_rhythm_leads,
            "input_image": image.cpu(),
            "aligned": {
                "image": aligned_image.cpu(),
                "signal_prob": aligned_signal_prob.cpu(),
                "grid_prob": aligned_grid_prob.cpu(),
                "text_prob": aligned_text_prob.cpu(),
            },
            "lead_ocr": {
                "observations": lead_observation_dicts,
                "n_observations": len(lead_observation_dicts),
                "image_width": int(ocr_result.image_width),
                "image_height": int(ocr_result.image_height),
            },
            "layout": {
                "name": layout_name,
                "is_flipped": layout_is_flipped,
                "cost": layout_cost,
                "matched_count": layout.get(
                    "matched_count",
                    0,
                ),
                "expected_count": layout.get(
                    "expected_count",
                    0,
                ),
                "missing_fraction": layout.get(
                    "missing_fraction",
                    None,
                ),
                "geometric_residual": layout.get(
                    "geometric_residual",
                    None,
                ),
                "matched_observations": layout.get(
                    "matched_observations",
                    [],
                ),
                "layout_candidates": layout.get(
                    "layout_candidates",
                    [],
                ),
            },
            "rhythm": {
                "resolved_leads": resolved_rhythm_leads,
                "matches": rhythm_matches,
                **rhythm_status,
            },
            "signal": {
                "raw_lines": signals.cpu(),
                "canonical_lines": (
                    final_canonical.cpu()
                    if isinstance(
                        final_canonical,
                        torch.Tensor,
                    )
                    else None
                ),
                "lines": (
                    processed_lines.cpu()
                    if isinstance(
                        processed_lines,
                        torch.Tensor,
                    )
                    else None
                ),
                "layout_matching_cost": layout_cost,
                "layout_is_flipped": str(layout_is_flipped),
                # Retain the nested field for older output consumers.
                "resolved_rhythm_leads": resolved_rhythm_leads,
                "rhythm_matches": rhythm_matches,
            },
            "pixel_spacing_mm": {
                "x": mm_per_pixel_x,
                "y": mm_per_pixel_y,
                "average_pixel_per_mm": avg_pixel_per_mm,
            },
            "source_points": source_points.cpu(),
        }

        if self.include_raw_ocr_output:
            output["lead_ocr"]["raw_detections"] = [
                (
                    detection.to_dict()
                    if hasattr(
                        detection,
                        "to_dict",
                    )
                    else self._object_to_dict(detection)
                )
                for detection in ocr_result.raw_detections
            ]

        return output

    # Lead and rhythm components

    def _load_lead_layouts(
        self,
    ) -> dict[str, Any]:
        section = self._get_config_section(
            "LEAD_IDENTIFIER",
            "LAYOUT_IDENTIFIER",
        )

        config_path = self._section_value(
            section,
            "config_path",
            None,
        )

        if config_path is None:
            raise ValueError("Lead identifier config must define config_path pointing " "to the lead-layout YAML.")

        with open(
            config_path,
            "r",
            encoding="utf-8",
        ) as file:
            layouts = yaml.safe_load(file)

        if (
            not isinstance(
                layouts,
                dict,
            )
            or not layouts
        ):
            raise ValueError(f"No lead layouts were loaded from {config_path}")

        return layouts

    def _load_lead_ocr(
        self,
    ) -> Any:
        section = self._get_config_section(
            "LEAD_OCR",
            required=False,
        )

        class_path = (
            self._section_value(
                section,
                "class_path",
                "src.model.lead_ocr.LeadOCR",
            )
            if section is not None
            else "src.model.lead_ocr.LeadOCR"
        )

        kwargs = self._section_kwargs(section)

        # A persistent OCR worker avoids conflicts between Paddle and Torch CUDA libraries on Windows.
        kwargs.setdefault(
            "device",
            self.device,
        )
        kwargs.setdefault(
            "execution_mode",
            "subprocess",
        )
        kwargs.setdefault(
            "conda_env",
            "ecg_ocr",
        )
        kwargs.setdefault(
            "subprocess_timeout_seconds",
            120.0,
        )

        lead_ocr_class = import_class_from_path(class_path)

        return lead_ocr_class(**kwargs)

    def _load_lead_identifier(
        self,
        layouts: dict[str, Any],
    ) -> Any:
        section = self._get_config_section(
            "LEAD_IDENTIFIER",
            "LAYOUT_IDENTIFIER",
        )

        class_path = self._section_value(
            section,
            "class_path",
            "src.model.lead_identifier.LeadIdentifier",
        )

        kwargs = self._section_kwargs(section)

        kwargs.pop(
            "unet",
            None,
        )

        kwargs.setdefault(
            "device",
            self.device,
        )

        identifier_class = import_class_from_path(class_path)

        return identifier_class(
            layouts=layouts,
            **kwargs,
        )

    def _load_rhythm_identifier(
        self,
    ) -> Any:
        section = self._get_config_section(
            "RHYTHM_IDENTIFIER",
            required=False,
        )

        class_path = (
            self._section_value(
                section,
                "class_path",
                "src.model.rhythm_identifier.RhythmIdentifier",
            )
            if section is not None
            else "src.model.rhythm_identifier.RhythmIdentifier"
        )

        kwargs = self._section_kwargs(section)

        rhythm_identifier_class = import_class_from_path(class_path)

        return rhythm_identifier_class(**kwargs)

    @staticmethod
    def _main_layout_signature(
        layout_def: Mapping[str, Any],
    ) -> tuple[Any, ...]:
        """
        Signature of the printed MAIN ECG grid only.

        Rhythm metadata and total_rows are intentionally excluded.
        """
        layout_meta = layout_def.get(
            "layout",
            {},
        )

        rows = int(
            layout_meta.get(
                "rows",
                0,
            )
        )

        cols = int(
            layout_meta.get(
                "cols",
                0,
            )
        )

        leads = layout_def.get(
            "leads",
            [],
        )

        normalized_leads: list[Any] = []

        if isinstance(
            leads,
            list,
        ):
            for row in leads:
                if isinstance(
                    row,
                    list,
                ):
                    normalized_leads.append(tuple(str(lead) for lead in row))
                else:
                    normalized_leads.append(str(row))

        return (
            rows,
            cols,
            tuple(normalized_leads),
        )

    @classmethod
    def _build_main_layouts(
        cls,
        layouts: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Collapse rhythm variants that share identical MAIN lead geometry.

        Example:
            standard_6x2
            standard_6x2_with_r1

        become ONE layout candidate:
            standard_6x2

        The representative with the fewest declared rhythm rows is preferred,
        normally the explicit no-rhythm variant.
        """
        grouped: dict[
            tuple[Any, ...],
            list[
                tuple[
                    str,
                    dict[str, Any],
                ]
            ],
        ] = {}

        for name, layout_def in layouts.items():
            signature = cls._main_layout_signature(layout_def)

            grouped.setdefault(
                signature,
                [],
            ).append(
                (
                    name,
                    layout_def,
                )
            )

        output: dict[str, Any] = {}

        for variants in grouped.values():
            representative_name, representative_def = min(
                variants,
                key=lambda item: (
                    len(
                        item[1].get(
                            "rhythm_leads",
                            [],
                        )
                    ),
                    len(item[0]),
                    item[0],
                ),
            )

            main_def = deepcopy(representative_def)

            main_rows = int(
                main_def.get(
                    "layout",
                    {},
                ).get(
                    "rows",
                    0,
                )
            )

            main_def["rhythm_leads"] = []

            main_def["total_rows"] = main_rows

            output[representative_name] = main_def

        return output

    @classmethod
    def _build_rhythm_variant_index(
        cls,
        all_layouts: dict[str, Any],
        main_layouts: dict[str, Any],
    ) -> dict[
        str,
        dict[
            int,
            str,
        ],
    ]:
        """
        Map each MAIN layout name to its configured rhythm-bearing variants.

        The mapping is metadata only.  These variants never participate in
        LeadIdentifier layout competition.
        """
        output: dict[
            str,
            dict[
                int,
                str,
            ],
        ] = {}

        for main_name, main_def in main_layouts.items():
            signature = cls._main_layout_signature(main_def)

            count_to_name: dict[
                int,
                str,
            ] = {}

            for candidate_name, candidate_def in all_layouts.items():
                if cls._main_layout_signature(candidate_def) != signature:
                    continue

                rhythm_count = len(
                    candidate_def.get(
                        "rhythm_leads",
                        [],
                    )
                )

                existing = count_to_name.get(rhythm_count)

                if existing is None or len(candidate_name) < len(existing):
                    count_to_name[rhythm_count] = candidate_name

            output[main_name] = count_to_name

        return output

    def _max_supported_rhythm_rows(
        self,
        main_layout_name: str,
    ) -> int:
        variants = self.rhythm_variants_by_main_layout.get(
            main_layout_name,
            {},
        )

        if not variants:
            return 0

        return max(variants.keys())

    def _layout_name_for_rhythm_count(
        self,
        main_layout_name: str,
        rhythm_count: int,
    ) -> str:
        variants = self.rhythm_variants_by_main_layout.get(
            main_layout_name,
            {},
        )

        return variants.get(
            int(rhythm_count),
            main_layout_name,
        )

    # OCR and layout diagnostics

    @staticmethod
    def _shape_string(
        value: Any,
    ) -> str:
        shape = getattr(
            value,
            "shape",
            None,
        )

        if shape is None:
            return "n/a"

        try:
            return "x".join(str(int(dimension)) for dimension in shape)
        except Exception:
            return str(shape)

    @staticmethod
    def _debug_value(
        obj: Any,
        key: str,
        default: Any = None,
    ) -> Any:
        if isinstance(
            obj,
            Mapping,
        ):
            return obj.get(
                key,
                default,
            )

        return getattr(
            obj,
            key,
            default,
        )

    def _print_lead_ocr_debug(
        self,
        *,
        aligned_image: Tensor,
        signals: Tensor,
        ocr_result: Any,
        output_dir: Path,
    ) -> None:
        """
        Show exactly what production LeadOCR returned to LeadIdentifier.

        The pass-name distribution is especially important: if every accepted
        observation/raw detection comes from ``degrid_*``, the production OCR
        never ran its normal-image fallback.
        """
        observations = list(
            getattr(
                ocr_result,
                "observations",
                [],
            )
        )

        raw_detections = list(
            getattr(
                ocr_result,
                "raw_detections",
                [],
            )
        )

        strong_names = {
            "aVR",
            "aVL",
            "aVF",
            "V1",
            "V2",
            "V3",
            "V4",
            "V5",
            "V6",
        }

        observation_pass_counts: dict[str, int] = {}

        raw_pass_counts: dict[str, int] = {}

        for observation in observations:
            pass_name = str(
                self._debug_value(
                    observation,
                    "pass_name",
                    "unknown",
                )
            )

            observation_pass_counts[pass_name] = (
                observation_pass_counts.get(
                    pass_name,
                    0,
                )
                + 1
            )

        for detection in raw_detections:
            pass_name = str(
                self._debug_value(
                    detection,
                    "pass_name",
                    "unknown",
                )
            )

            raw_pass_counts[pass_name] = (
                raw_pass_counts.get(
                    pass_name,
                    0,
                )
                + 1
            )

        unique_leads = sorted(
            {
                str(
                    self._debug_value(
                        observation,
                        "lead",
                        "",
                    )
                )
                for observation in observations
                if self._debug_value(
                    observation,
                    "lead",
                    None,
                )
            }
        )

        strong_leads = sorted(set(unique_leads) & strong_names)

        normal_raw_count = sum(
            count for pass_name, count in raw_pass_counts.items() if not pass_name.startswith("degrid_")
        )

        degrid_raw_count = sum(count for pass_name, count in raw_pass_counts.items() if pass_name.startswith("degrid_"))

        print()
        print("=" * 100)
        print("PIPELINE LEAD OCR DEBUG")
        print("=" * 100)

        print(
            "Debug directory:",
            output_dir,
        )

        print(
            "Aligned OCR input shape:",
            self._shape_string(aligned_image),
        )

        print(
            "Raw SignalExtractor shape:",
            self._shape_string(signals),
        )

        print(
            "OCR result image size:",
            f"{getattr(ocr_result, 'image_width', '?')}x" f"{getattr(ocr_result, 'image_height', '?')}",
        )

        print(
            "LeadOCR routing:",
            "grid_suppression_first=" f"{getattr(self.lead_ocr, 'grid_suppression_first', '?')},",
            "enable_grid_suppression=" f"{getattr(self.lead_ocr, 'enable_grid_suppression', '?')},",
            "fallback_min_strong=" f"{getattr(self.lead_ocr, 'grid_recovery_min_strong_leads', '?')}",
        )

        print(
            "Raw OCR detections:",
            len(raw_detections),
        )

        print(
            "Raw pass counts:",
            raw_pass_counts,
        )

        print(
            "Raw source totals:",
            f"degrid={degrid_raw_count}, normal={normal_raw_count}",
        )

        if (
            getattr(
                self.lead_ocr,
                "grid_suppression_first",
                False,
            )
            and normal_raw_count == 0
        ):
            print(
                "*** IMPORTANT: normal-image OCR was NOT merged for this ECG. "
                "Layout matching is using de-grid OCR only. ***"
            )

        print(
            "Accepted LeadObservation count:",
            len(observations),
        )

        print(
            "Accepted observation pass counts:",
            observation_pass_counts,
        )

        print(
            "Unique accepted leads:",
            unique_leads,
        )

        print(
            "Unique strong anchors:",
            strong_leads,
            f"(count={len(strong_leads)})",
        )

        print()
        print("OBSERVATIONS SENT TO LeadIdentifier:")

        if not observations:
            print("  <none>")
        else:
            for index, observation in enumerate(
                observations,
                start=1,
            ):
                lead = str(
                    self._debug_value(
                        observation,
                        "lead",
                        "?",
                    )
                )

                raw_text = str(
                    self._debug_value(
                        observation,
                        "raw_text",
                        "",
                    )
                )

                confidence = float(
                    self._debug_value(
                        observation,
                        "confidence",
                        0.0,
                    )
                )

                x = float(
                    self._debug_value(
                        observation,
                        "x",
                        float("nan"),
                    )
                )

                y = float(
                    self._debug_value(
                        observation,
                        "y",
                        float("nan"),
                    )
                )

                mapping_type = str(
                    self._debug_value(
                        observation,
                        "mapping_type",
                        "?",
                    )
                )

                pass_name = str(
                    self._debug_value(
                        observation,
                        "pass_name",
                        "?",
                    )
                )

                bbox = self._debug_value(
                    observation,
                    "bbox",
                    None,
                )

                print(
                    f"  {index:02d}. "
                    f"{lead:4} "
                    f"raw={raw_text!r:10} "
                    f"conf={confidence:.4f} "
                    f"mapping={mapping_type:5} "
                    f"xy=({x:8.1f}, {y:8.1f}) "
                    f"pass={pass_name:14} "
                    f"bbox={bbox}"
                )

        # Save diagnostics against the aligned image received by OCR.
        try:
            aligned_bgr = self.lead_ocr._to_bgr_uint8(aligned_image)

            cv2.imwrite(
                str(output_dir / "ocr_aligned_input.jpg"),
                aligned_bgr,
            )

            self.lead_ocr.save_debug(
                aligned_image,
                output_dir,
                result=ocr_result,
            )

            print(
                "Saved production OCR artifacts:",
                output_dir,
            )

            print(
                "Exact image sent to production OCR:",
                output_dir / "ocr_aligned_input.jpg",
            )

        except Exception as exc:
            print(
                "[PIPELINE LEAD OCR DEBUG] " "Could not save LeadOCR visualizations:",
                repr(exc),
            )

    def _print_layout_debug(
        self,
        *,
        layout: Mapping[str, Any],
        output_dir: Path | None,
    ) -> None:
        """
        Print the complete evidence used to choose the MAIN layout.
        """
        candidates = list(
            layout.get(
                "layout_candidates",
                [],
            )
            or []
        )

        print()
        print("=" * 100)
        print("PIPELINE MAIN LAYOUT DEBUG")
        print("=" * 100)

        print(
            "SELECTED:",
            layout.get("layout"),
            "cost=",
            layout.get("cost"),
            "flip=",
            layout.get("flip"),
            "rows_in_layout=",
            layout.get("rows_in_layout"),
            "n_detected=",
            layout.get("n_detected"),
        )

        print()
        print("LAYOUT CANDIDATES:")

        if not candidates:
            print("  <none>")

        for rank, candidate in enumerate(
            candidates,
            start=1,
        ):
            unexpected = candidate.get(
                "unexpected_leads",
                [],
            )

            print(
                f"  #{rank:02d} "
                f"{str(candidate.get('layout')):28} "
                f"cost={float(candidate.get('cost', float('inf'))):.6f} "
                f"matched={candidate.get('matched_count', '?')}/"
                f"{candidate.get('expected_count', '?')} "
                f"geom={float(candidate.get('geometric_residual', float('nan'))):.5f} "
                f"missing={float(candidate.get('missing_fraction', float('nan'))):.3f} "
                f"unexpected={unexpected} "
                f"unexpected_penalty="
                f"{float(candidate.get('unexpected_penalty', 0.0)):.4f} "
                f"missing_main_rows="
                f"{candidate.get('missing_main_rows', candidate.get('rows_difference', '?'))} "
                f"extra_rows={candidate.get('extra_rows', '?')}"
            )

            matched = candidate.get(
                "matched_observations",
                [],
            )

            if matched:
                matched_summary = ", ".join(
                    (
                        f"{item.get('lead')}"
                        f"({float(item.get('confidence', 0.0)):.2f},"
                        f"r={float(item.get('residual', 0.0)):.3f})"
                    )
                    for item in matched
                )

                print(
                    "       matched:",
                    matched_summary,
                )

        if output_dir is not None:
            try:
                output_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                payload = {
                    "selected_layout": layout.get("layout"),
                    "cost": layout.get("cost"),
                    "flip": layout.get("flip"),
                    "rows_in_layout": layout.get("rows_in_layout"),
                    "n_detected": layout.get("n_detected"),
                    "layout_candidates": candidates,
                }

                with (output_dir / "layout_debug.json").open(
                    "w",
                    encoding="utf-8",
                ) as file:
                    json.dump(
                        payload,
                        file,
                        indent=2,
                        ensure_ascii=False,
                        default=str,
                    )

                print(
                    "Saved layout debug JSON:",
                    output_dir / "layout_debug.json",
                )

            except Exception as exc:
                print(
                    "[PIPELINE MAIN LAYOUT DEBUG] " "Could not save layout JSON:",
                    repr(exc),
                )

    # Config helpers

    def _get_config_section(
        self,
        *names: str,
        required: bool = True,
    ) -> Any:
        for name in names:
            if hasattr(
                self.config,
                name,
            ):
                return getattr(
                    self.config,
                    name,
                )

            try:
                if name in self.config:
                    return self.config[name]
            except TypeError:
                pass

        if required:
            raise KeyError("None of the required config sections were found: " + ", ".join(names))

        return None

    @staticmethod
    def _section_value(
        section: Any,
        key: str,
        default: Any = None,
    ) -> Any:
        if section is None:
            return default

        if isinstance(
            section,
            Mapping,
        ):
            return section.get(
                key,
                default,
            )

        if hasattr(
            section,
            key,
        ):
            return getattr(
                section,
                key,
            )

        try:
            return section.get(
                key,
                default,
            )
        except AttributeError:
            return default

    def _section_kwargs(
        self,
        section: Any,
    ) -> dict[str, Any]:
        if section is None:
            return {}

        kwargs = self._section_value(
            section,
            "KWARGS",
            {},
        )

        if kwargs is None:
            return {}

        if isinstance(
            kwargs,
            CN,
        ):
            return {key: self._cfg_value_to_python(value) for key, value in kwargs.items()}

        if isinstance(
            kwargs,
            Mapping,
        ):
            return dict(kwargs)

        return dict(kwargs)

    @classmethod
    def _cfg_value_to_python(
        cls,
        value: Any,
    ) -> Any:
        if isinstance(
            value,
            CN,
        ):
            return {key: cls._cfg_value_to_python(item) for key, item in value.items()}

        if isinstance(
            value,
            list,
        ):
            return [cls._cfg_value_to_python(item) for item in value]

        if isinstance(
            value,
            tuple,
        ):
            return tuple(cls._cfg_value_to_python(item) for item in value)

        return value

    @staticmethod
    def _object_to_dict(
        value: Any,
    ) -> dict[str, Any]:
        if isinstance(
            value,
            Mapping,
        ):
            return dict(value)

        output: dict[str, Any] = {}

        for key in (
            "lead",
            "x",
            "y",
            "bbox",
            "confidence",
            "raw_text",
            "mapping_type",
            "pass_name",
            "text",
            "tile_bbox",
        ):
            if hasattr(
                value,
                key,
            ):
                item = getattr(
                    value,
                    key,
                )

                if isinstance(
                    item,
                    tuple,
                ):
                    item = list(item)

                output[key] = item

        return output

    # Rhythm orientation helper

    @staticmethod
    def _orient_processed_lines(
        lines: torch.Tensor,
        *,
        flip: bool,
    ) -> torch.Tensor:
        """
        Put normalized extracted rows into the same orientation used by the
        LeadIdentifier canonicalization.

        For a 180-degree flipped image:
            - reverse row order,
            - reverse horizontal/time direction,
            - invert signal polarity.
        """

        if not flip:
            return lines

        return -torch.flip(
            lines,
            dims=[
                0,
                1,
            ],
        )

    # Image alignment

    def _align_feature_maps(
        self,
        image: Tensor,
        signal_prob: Tensor,
        grid_prob: Tensor,
        text_prob: Tensor,
        source_points: Tensor,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ]:
        """Align image and segmentation feature maps."""

        with timed_section(
            "Feature map resampling",
            self.times,
        ):
            aligned_signal_prob = self.cropper.apply_perspective(
                signal_prob,
                source_points,
                fill_value=0,
            )

            aligned_image = self.cropper.apply_perspective(
                image,
                source_points,
                fill_value=0,
            )

            aligned_grid_prob = self.cropper.apply_perspective(
                grid_prob,
                source_points,
                fill_value=0,
            )

            aligned_text_prob = self.cropper.apply_perspective(
                text_prob,
                source_points,
                fill_value=0,
            )

            if self.rotate_on_resample:
                (
                    aligned_image,
                    aligned_signal_prob,
                    aligned_grid_prob,
                    aligned_text_prob,
                ) = self._rotate_on_resample(
                    aligned_image,
                    aligned_signal_prob,
                    aligned_grid_prob,
                    aligned_text_prob,
                )

            (
                aligned_image,
                aligned_signal_prob,
                aligned_grid_prob,
                aligned_text_prob,
            ) = self._crop_y(
                aligned_image,
                aligned_signal_prob,
                aligned_grid_prob,
                aligned_text_prob,
            )

            return (
                aligned_image,
                aligned_signal_prob,
                aligned_grid_prob,
                aligned_text_prob,
            )

    def _crop_y(
        self,
        image: Tensor,
        signal_prob: Tensor,
        grid_prob: Tensor,
        text_prob: Tensor,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ]:
        """Crop tensors vertically using signal+grid support."""

        def get_bounds(
            tensor: Tensor,
        ) -> tuple[
            int,
            int,
        ]:
            squeezed = tensor.squeeze()

            prob = torch.clamp(
                squeezed.sum(dim=tensor.dim() - 3) - squeezed.sum(dim=tensor.dim() - 3).mean(),
                min=0,
            )

            non_zero = (prob > 0).nonzero(as_tuple=True)[0]

            if non_zero.numel() == 0:
                return (
                    0,
                    tensor.shape[2] - 1,
                )

            return (
                int(non_zero[0].item()),
                int(non_zero[-1].item()),
            )

        (
            y1,
            y2,
        ) = get_bounds(signal_prob + grid_prob)

        slices = (
            slice(None),
            slice(None),
            slice(
                y1,
                y2 + 1,
            ),
            slice(None),
        )

        return (
            image[slices],
            signal_prob[slices],
            grid_prob[slices],
            text_prob[slices],
        )

    def _rotate_on_resample(
        self,
        aligned_image: Tensor,
        aligned_signal_prob: Tensor,
        aligned_grid_prob: Tensor,
        aligned_text_prob: Tensor,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ]:
        """Rotate all aligned tensors if height > width."""

        if aligned_image.shape[2] > aligned_image.shape[3]:
            aligned_image = torch.rot90(
                aligned_image,
                k=3,
                dims=(
                    2,
                    3,
                ),
            )

            aligned_signal_prob = torch.rot90(
                aligned_signal_prob,
                k=3,
                dims=(
                    2,
                    3,
                ),
            )

            aligned_grid_prob = torch.rot90(
                aligned_grid_prob,
                k=3,
                dims=(
                    2,
                    3,
                ),
            )

            aligned_text_prob = torch.rot90(
                aligned_text_prob,
                k=3,
                dims=(
                    2,
                    3,
                ),
            )

        return (
            aligned_image,
            aligned_signal_prob,
            aligned_grid_prob,
            aligned_text_prob,
        )

    # Image segmentation

    def _resample_image(
        self,
        image: Tensor,
    ) -> Tensor:
        with timed_section(
            "Initial resampling",
            self.times,
        ):
            if self.resample_size is None:
                return image

            height = image.shape[2]
            width = image.shape[3]

            min_dim = min(
                height,
                width,
            )

            max_dim = max(
                height,
                width,
            )

            if min_dim < self.minimum_image_size:
                scale = self.minimum_image_size / min_dim

                new_size = (
                    int(height * scale),
                    int(width * scale),
                )

                return F.interpolate(
                    image,
                    size=new_size,
                    mode="bilinear",
                    align_corners=False,
                )

            if isinstance(
                self.resample_size,
                int,
            ):
                if max_dim > self.resample_size:
                    scale = self.resample_size / max_dim

                    new_size = (
                        int(height * scale),
                        int(width * scale),
                    )

                    return F.interpolate(
                        image,
                        size=new_size,
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )

                return image

            if isinstance(
                self.resample_size,
                tuple,
            ):
                return F.interpolate(
                    image,
                    size=self.resample_size,
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )

            raise ValueError(
                "Invalid resample_size: " f"{self.resample_size}. " "Expected int or tuple of (height, width)."
            )

    def _get_feature_maps(
        self,
        image: Tensor,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
    ]:
        with timed_section(
            "Segmentation",
            self.times,
        ):
            logits = self.segmentation_model(image)

            prob = torch.softmax(
                logits,
                dim=1,
            )

            signal_prob = prob[
                :,
                [self.signal_class],
                :,
                :,
            ]

            grid_prob = prob[
                :,
                [self.grid_class],
                :,
                :,
            ]

            text_prob = prob[
                :,
                [self.text_background_class],
                :,
                :,
            ]

            signal_prob = self.process_sparse_prob(signal_prob)

            grid_prob = self.process_sparse_prob(grid_prob)

            text_prob = self.process_sparse_prob(text_prob)

            return (
                signal_prob,
                grid_prob,
                text_prob,
            )

    def process_sparse_prob(
        self,
        signal_prob: Tensor,
    ) -> Tensor:
        signal_prob = signal_prob - signal_prob.mean()

        signal_prob = torch.clamp(
            signal_prob,
            min=0,
        )

        signal_prob = signal_prob / (signal_prob.max() + 1e-9)

        return signal_prob

    @staticmethod
    def min_max_normalize(
        image: Tensor,
    ) -> Tensor:
        minimum = image.min()
        maximum = image.max()

        denominator = maximum - minimum

        if float(denominator.item()) <= 1e-12:
            return torch.zeros_like(image)

        return (image - minimum) / denominator

    # Component loading

    def _load_signal_extractor(
        self,
    ) -> Any:
        signal_extractor_class = import_class_from_path(self.config.SIGNAL_EXTRACTOR.class_path)

        return signal_extractor_class(**self.config.SIGNAL_EXTRACTOR.KWARGS)

    def _load_perspective_detector(
        self,
    ) -> Any:
        perspective_detector_class = import_class_from_path(self.config.PERSPECTIVE_DETECTOR.class_path)

        return perspective_detector_class(**self.config.PERSPECTIVE_DETECTOR.KWARGS)

    def _load_segmentation_model(
        self,
    ) -> Any:
        segmentation_model_class = import_class_from_path(self.config.SEGMENTATION_MODEL.class_path)

        segmentation_model = segmentation_model_class(**self.config.SEGMENTATION_MODEL.KWARGS)

        self._load_segmentation_model_weights(segmentation_model)

        return segmentation_model.eval()

    def _load_cropper(
        self,
    ) -> Any:
        cropper_class = import_class_from_path(self.config.CROPPER.class_path)

        return cropper_class(**self.config.CROPPER.KWARGS)

    def _load_pixel_size_finder(
        self,
    ) -> Any:
        pixel_size_finder_class = import_class_from_path(self.config.PIXEL_SIZE_FINDER.class_path)

        return pixel_size_finder_class(**self.config.PIXEL_SIZE_FINDER.KWARGS)

    def _load_dewarper(
        self,
    ) -> Any:
        dewarper_class = import_class_from_path(self.config.DEWARPER.class_path)

        return dewarper_class(**self.config.DEWARPER.KWARGS)

    def _load_segmentation_model_weights(
        self,
        segmentation_model: torch.nn.Module,
    ) -> None:
        """Load the existing four-class segmentation model weights."""

        checkpoint = torch.load(
            self.config.SEGMENTATION_MODEL.weight_path,
            weights_only=True,
            map_location=self.device,
        )

        if isinstance(
            checkpoint,
            tuple,
        ):
            checkpoint = checkpoint[0]

        checkpoint = {
            key.replace(
                "_orig_mod.",
                "",
            ): value
            for key, value in checkpoint.items()
        }

        segmentation_model.load_state_dict(checkpoint)

    # Resource cleanup

    def close(self) -> None:
        """Release external resources such as the persistent OCR worker."""

        lead_ocr = getattr(
            self,
            "lead_ocr",
            None,
        )

        if lead_ocr is not None and hasattr(
            lead_ocr,
            "close",
        ):
            lead_ocr.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # Validation / timing

    def _check_image_dimensions(
        self,
        image: Tensor,
    ) -> None:
        if image.dim() != 4:
            raise NotImplementedError("Expected 4 dimensions, got tensor with " f"{image.dim()} dimensions")

        if image.shape[0] != 1:
            raise NotImplementedError("Batch processing is not supported, got " f"tensor with shape {image.shape}")

        if image.shape[1] != 3:
            raise NotImplementedError("Expected 3 RGB channels, got " f"tensor with shape {image.shape}")

    def _print_profiling_results(
        self,
    ) -> None:
        if not self._timing_enabled:
            return

        if not self.times:
            return

        print(" Timing results:")

        max_length = max(len(section) for section in self.times)

        for section, duration in self.times.items():
            print(f"    " f"{section:<{max_length + 2}}" f"{duration:.2f} s")

        total_time = sum(self.times.values())

        print(f"Total time: {total_time:.2f} s")
