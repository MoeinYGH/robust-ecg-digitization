"""Detect printed ECG lead labels and return their positions in input-image coordinates.

Repeated labels at distinct locations are preserved for layout and rhythm matching."""

from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import cv2
import numpy as np
import numpy.typing as npt

try:
    import torch
except ImportError:  # Worker environment does not need Torch.
    torch = None  # type: ignore[assignment]

# Disable Paddle PIR before PaddleOCR initializes to support the Windows worker.
os.environ.setdefault("FLAGS_enable_pir_api", "0")


LEAD_NAMES: tuple[str, ...] = (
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
VALID_LEADS = frozenset(LEAD_NAMES)

MappingType = Literal["exact", "alias"]

WORKER_PROTOCOL_PREFIX = "__OPENECG_OCR_PROTOCOL__"


@dataclass(frozen=True)
class OCRPassConfig:
    """Configuration for one tiled OCR pass."""

    name: str
    tile_width: int
    tile_height: int
    overlap: int


@dataclass(frozen=True)
class OCRDetection:
    """Raw PP-OCR text detection in input-image coordinates."""

    text: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    x: float
    y: float
    width: float
    height: float
    pass_name: str
    tile_bbox: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "OCRDetection":
        data = dict(value)
        data["bbox"] = tuple(float(x) for x in data["bbox"])
        data["tile_bbox"] = tuple(int(x) for x in data["tile_bbox"])
        return cls(**data)


@dataclass(frozen=True)
class LeadObservation:
    """One physical occurrence of a recognized ECG lead label."""

    lead: str
    x: float
    y: float
    bbox: tuple[float, float, float, float]
    confidence: float
    raw_text: str
    mapping_type: MappingType
    pass_name: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "LeadObservation":
        data = dict(value)
        data["bbox"] = tuple(float(x) for x in data["bbox"])
        return cls(**data)


@dataclass
class LeadOCRResult:
    """Accepted lead observations plus raw OCR detections."""

    observations: list[LeadObservation]
    raw_detections: list[OCRDetection]
    image_width: int
    image_height: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "observations": [x.to_dict() for x in self.observations],
            "raw_detections": [x.to_dict() for x in self.raw_detections],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "LeadOCRResult":
        return cls(
            observations=[LeadObservation.from_dict(x) for x in value.get("observations", [])],
            raw_detections=[OCRDetection.from_dict(x) for x in value.get("raw_detections", [])],
            image_width=int(value["image_width"]),
            image_height=int(value["image_height"]),
        )


@dataclass(frozen=True)
class _Tile:
    image: npt.NDArray[np.uint8]
    x_offset: int
    y_offset: int
    bbox: tuple[int, int, int, int]
    pass_name: str


ROMAN_UNICODE: dict[str, str] = {
    "Ⅰ": "I",
    "Ⅱ": "II",
    "Ⅲ": "III",
    "ⅰ": "I",
    "ⅱ": "II",
    "ⅲ": "III",
}


def normalize_unicode_roman(text: str) -> str:
    output = str(text)
    for source, target in ROMAN_UNICODE.items():
        output = output.replace(source, target)
    return output


def clean_ocr_text(text: str) -> str:
    """Normalize OCR text without using any layout information."""

    output = normalize_unicode_roman(str(text).strip())
    return re.sub(r"\s+", "", output)


def map_text_to_lead(text: str) -> tuple[str | None, MappingType | None]:
    """
    Conservatively convert OCR text into an ECG lead.

    Important: isolated "1", "l" and "|" are NOT mapped to lead I. On ECG
    paper those fragments are too ambiguous and can come from V1, grid lines
    or waveform strokes.
    """

    cleaned = clean_ocr_text(text)
    if not cleaned:
        return None, None

    if cleaned in {"I", "II", "III"}:
        return cleaned, "exact"

    lower = cleaned.casefold()

    exact = {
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
    if lower in exact:
        return exact[lower], "exact"

    # Small, deliberately conservative OCR-confusion set.
    aliases = {
        "ovr": "aVR",
        "evr": "aVR",
        "avi": "aVL",
        "ovl": "aVL",
        "ov/l": "aVL",
        "ovf": "aVF",
        "vi": "V1",
        "v|": "V1",
    }
    if lower in aliases:
        return aliases[lower], "alias"

    return None, None


class LeadOCR:
    """
    PP-OCRv6 ECG lead-label extractor.

    Two full-width OCR passes are used:
        1. main: larger tiles
        2. fine: smaller tiles for tiny labels

    Neither pass assumes a particular ECG row/column layout.

    Torch tensors are interpreted as RGB because that matches OpenECG.
    Numpy arrays default to OpenCV-style BGR.
    """

    DEFAULT_MAIN_PASS = OCRPassConfig(
        name="main",
        tile_width=400,
        tile_height=250,
        overlap=100,
    )
    DEFAULT_FINE_PASS = OCRPassConfig(
        name="fine",
        tile_width=250,
        tile_height=180,
        overlap=80,
    )

    def __init__(
        self,
        *,
        device: str | torch.device = "gpu:0",
        det_side_len: int = 640,
        min_lead_confidence: float = 0.20,
        enable_fine_pass: bool = True,
        main_pass: OCRPassConfig | None = None,
        fine_pass: OCRPassConfig | None = None,
        predict_batch_size: int = 16,
        raw_duplicate_distance: float = 30.0,
        lead_duplicate_distance: float = 55.0,
        search_top_fraction: float = 0.0,
        search_bottom_fraction: float = 1.0,
        numpy_color_order: Literal["bgr", "rgb"] = "bgr",
        text_det_thresh: float = 0.30,
        text_det_box_thresh: float = 0.60,
        text_det_unclip_ratio: float = 1.50,
        verbose: bool = False,
        enable_grid_suppression: bool = True,
        grid_suppression_first: bool = True,
        grid_recovery_min_strong_leads: int = 4,
        enable_local_av_rescue: bool = True,
        av_rescue_min_candidate_confidence: float = 0.75,
        av_rescue_min_recognition_confidence: float = 0.55,
        av_rescue_min_margin: float = 0.08,
        av_rescue_scale: float = 3.0,
        execution_mode: Literal["local", "subprocess"] = "local",
        python_executable: str | None = None,
        conda_env: str | None = None,
        conda_executable: str | None = None,
        subprocess_timeout_seconds: float = 120.0,
        subprocess_max_retries: int = 1,
        worker_script_path: str | Path | None = None,
    ) -> None:
        self.device = self._normalize_device(device)
        self.det_side_len = int(det_side_len)
        self.min_lead_confidence = float(min_lead_confidence)
        self.enable_fine_pass = bool(enable_fine_pass)
        self.main_pass = main_pass or self.DEFAULT_MAIN_PASS
        self.fine_pass = fine_pass or self.DEFAULT_FINE_PASS
        self.predict_batch_size = max(1, int(predict_batch_size))
        self.raw_duplicate_distance = float(raw_duplicate_distance)
        self.lead_duplicate_distance = float(lead_duplicate_distance)
        self.search_top_fraction = float(search_top_fraction)
        self.search_bottom_fraction = float(search_bottom_fraction)
        self.numpy_color_order = numpy_color_order
        self.text_det_thresh = float(text_det_thresh)
        self.text_det_box_thresh = float(text_det_box_thresh)
        self.text_det_unclip_ratio = float(text_det_unclip_ratio)
        self.verbose = bool(verbose)
        self.enable_grid_suppression = bool(enable_grid_suppression)
        self.grid_suppression_first = bool(grid_suppression_first)
        self.grid_recovery_min_strong_leads = max(1, int(grid_recovery_min_strong_leads))

        self.enable_local_av_rescue = bool(enable_local_av_rescue)
        self.av_rescue_min_candidate_confidence = float(av_rescue_min_candidate_confidence)
        self.av_rescue_min_recognition_confidence = float(av_rescue_min_recognition_confidence)
        self.av_rescue_min_margin = float(av_rescue_min_margin)
        self.av_rescue_scale = float(av_rescue_scale)

        if not 0.0 <= self.av_rescue_min_candidate_confidence <= 1.0:
            raise ValueError("av_rescue_min_candidate_confidence must be in [0, 1]")

        if not 0.0 <= self.av_rescue_min_recognition_confidence <= 1.0:
            raise ValueError("av_rescue_min_recognition_confidence must be in [0, 1]")

        if self.av_rescue_min_margin < 0.0:
            raise ValueError("av_rescue_min_margin must be non-negative")

        if self.av_rescue_scale < 1.0:
            raise ValueError("av_rescue_scale must be >= 1.0")

        self.execution_mode = str(execution_mode).strip().lower()
        self.python_executable = python_executable
        self.conda_env = conda_env
        self.conda_executable = conda_executable
        self.subprocess_timeout_seconds = float(subprocess_timeout_seconds)
        self.subprocess_max_retries = max(0, int(subprocess_max_retries))
        self.worker_script_path = (
            Path(worker_script_path).resolve() if worker_script_path is not None else Path(__file__).resolve()
        )

        self.last_result: LeadOCRResult | None = None
        self._ocr: Any | None = None
        self._worker_process: subprocess.Popen[str] | None = None
        self._worker_stdout_queue: queue.Queue[str] | None = None
        self._worker_reader_thread: threading.Thread | None = None
        self._worker_config_path: Path | None = None
        self._worker_recent_output: list[str] = []

        if self.execution_mode not in {"local", "subprocess"}:
            raise ValueError("execution_mode must be either 'local' or 'subprocess', " f"got {execution_mode!r}")

        if self.subprocess_timeout_seconds <= 0:
            raise ValueError("subprocess_timeout_seconds must be > 0")

        if not 0.0 <= self.search_top_fraction < 1.0:
            raise ValueError("search_top_fraction must satisfy 0 <= value < 1")
        if not 0.0 < self.search_bottom_fraction <= 1.0:
            raise ValueError("search_bottom_fraction must satisfy 0 < value <= 1")
        if self.search_bottom_fraction <= self.search_top_fraction:
            raise ValueError("search_bottom_fraction must be greater than search_top_fraction")
        if self.numpy_color_order not in {"bgr", "rgb"}:
            raise ValueError("numpy_color_order must be either 'bgr' or 'rgb'")

        self._validate_pass_config(self.main_pass)
        self._validate_pass_config(self.fine_pass)

        if self.execution_mode == "local":
            self._ocr = self._build_ocr()
        else:
            # Start the standalone OCR worker on the first call.
            atexit.register(self.close)

        self._text_recognizer: Any | None = None

    # Public API

    def __call__(
        self,
        image: torch.Tensor | npt.NDArray[Any],
    ) -> list[LeadObservation]:
        return self.detect(image)

    def detect(
        self,
        image: torch.Tensor | npt.NDArray[Any],
    ) -> list[LeadObservation]:
        """Return only accepted ECG lead-label observations."""

        return self.detect_result(image).observations

    def detect_result(
        self,
        image: Any,
    ) -> LeadOCRResult:
        """Return accepted lead observations and raw PP-OCR detections."""

        if self.execution_mode == "subprocess":
            result = self._detect_result_subprocess(image)
        else:
            result = self._detect_result_local(image)

        self.last_result = result
        return result

    def _detect_result_local(
        self,
        image: Any,
    ) -> LeadOCRResult:
        """Run PP-OCR in the current Python process.

        Grid suppression is deliberately layout-agnostic.  It removes long
        horizontal/vertical paper-grid structures before OCR and never infers
        rows, columns, missing labels, or rhythm identity.
        """

        image_bgr = self._to_bgr_uint8(image)
        image_height, image_width = image_bgr.shape[:2]

        search_top = int(round(image_height * self.search_top_fraction))
        search_bottom = int(round(image_height * self.search_bottom_fraction))
        search_top = max(0, min(image_height - 1, search_top))
        search_bottom = max(search_top + 1, min(image_height, search_bottom))

        if self.verbose:
            print(
                f"[LeadOCR] image={image_width}x{image_height}, "
                f"search_y={search_top}:{search_bottom}, device={self.device}"
            )

        def run_source(source_bgr: npt.NDArray[np.uint8], *, prefix: str) -> list[OCRDetection]:
            region = source_bgr[search_top:search_bottom, :]
            output: list[OCRDetection] = []

            main_config = OCRPassConfig(
                name=f"{prefix}main",
                tile_width=self.main_pass.tile_width,
                tile_height=self.main_pass.tile_height,
                overlap=self.main_pass.overlap,
            )
            output.extend(
                self._run_pass(
                    region=region,
                    config=main_config,
                    global_x_offset=0,
                    global_y_offset=search_top,
                )
            )

            if self.enable_fine_pass:
                fine_config = OCRPassConfig(
                    name=f"{prefix}fine",
                    tile_width=self.fine_pass.tile_width,
                    tile_height=self.fine_pass.tile_height,
                    overlap=self.fine_pass.overlap,
                )
                output.extend(
                    self._run_pass(
                        region=region,
                        config=fine_config,
                        global_x_offset=0,
                        global_y_offset=search_top,
                    )
                )

            return output

        def finalize(raw_detections: list[OCRDetection]) -> tuple[list[OCRDetection], list[LeadObservation]]:
            deduped = self._deduplicate_raw(
                raw_detections,
                distance_threshold=self.raw_duplicate_distance,
            )
            deduped.sort(key=lambda x: (x.y, x.x))

            accepted = self._extract_lead_observations(
                deduped,
                image_width=image_width,
                image_height=image_height,
            )
            accepted = self._deduplicate_lead_observations(
                accepted,
                distance_threshold=self.lead_duplicate_distance,
            )
            accepted.sort(key=lambda x: (x.y, x.x))
            return deduped, accepted

        all_raw: list[OCRDetection] = []

        # Suppress grid lines before OCR and require enough distinct, balanced lead labels before stopping.
        if self.enable_grid_suppression and self.grid_suppression_first:
            if self.verbose:
                print("[LeadOCR] running grid-suppressed OCR first")
            degrid = self._suppress_ecg_grid_for_ocr(image_bgr)
            all_raw.extend(run_source(degrid, prefix="degrid_"))
            raw, observations = finalize(all_raw)

            if self._needs_complementary_source_ocr(observations):
                if self.verbose:
                    summary = self._strong_lead_summary(observations)

                    print(
                        "[LeadOCR] de-grid OCR is incomplete/unbalanced: "
                        f"unique_strong={summary['strong_count']} "
                        f"V={summary['v_count']} "
                        f"aV={summary['av_count']} "
                        f"strong={summary['strong_leads']}; "
                        "running neutral-ink complementary OCR"
                    )

                # Neutral-ink filtering preserves dark text while suppressing colored grid lines.
                neutral = self._suppress_colored_grid_for_ocr(image_bgr)

                all_raw.extend(
                    run_source(
                        neutral,
                        prefix="neutral_",
                    )
                )

                raw, observations = finalize(all_raw)

                # Re-read ambiguous aV detections in small upscaled crops before considering full-image OCR.
                if self.enable_local_av_rescue and self._needs_complementary_source_ocr(observations):
                    rescue_raw = self._run_local_av_rescue(
                        image_bgr=image_bgr,
                        detections=raw,
                        image_width=image_width,
                        image_height=image_height,
                    )

                    if rescue_raw:
                        all_raw.extend(rescue_raw)
                        raw, observations = finalize(all_raw)

                # Skip raw-image OCR when dense grid lines are likely to overwhelm detection.
                if self._needs_complementary_source_ocr(observations):
                    raw_risky, risk_info = self._raw_image_ocr_is_risky(image_bgr)

                    if raw_risky:
                        if self.verbose:
                            print(
                                "[LeadOCR] raw-image OCR skipped because the "
                                "image is grid-dense/high-risk: "
                                f"colored_line_fraction="
                                f"{risk_info['colored_line_fraction']:.4f}, "
                                f"dark_line_fraction="
                                f"{risk_info['dark_line_fraction']:.4f}"
                            )
                    else:
                        if self.verbose:
                            print("[LeadOCR] neutral-ink OCR is still incomplete; " "merging raw normal-image OCR")

                        all_raw.extend(
                            run_source(
                                image_bgr,
                                prefix="",
                            )
                        )

                        raw, observations = finalize(all_raw)

        else:
            all_raw.extend(run_source(image_bgr, prefix=""))
            raw, observations = finalize(all_raw)

            if self.enable_grid_suppression and self._needs_complementary_source_ocr(observations):
                if self.verbose:
                    summary = self._strong_lead_summary(observations)

                    print(
                        "[LeadOCR] normal-image OCR is incomplete/unbalanced: "
                        f"unique_strong={summary['strong_count']} "
                        f"V={summary['v_count']} "
                        f"aV={summary['av_count']} "
                        f"strong={summary['strong_leads']}; "
                        "running grid-suppressed recovery"
                    )

                degrid = self._suppress_ecg_grid_for_ocr(image_bgr)

                all_raw.extend(
                    run_source(
                        degrid,
                        prefix="degrid_",
                    )
                )

                raw, observations = finalize(all_raw)

            if self.enable_local_av_rescue and self._needs_complementary_source_ocr(observations):
                rescue_raw = self._run_local_av_rescue(
                    image_bgr=image_bgr,
                    detections=raw,
                    image_width=image_width,
                    image_height=image_height,
                )

                if rescue_raw:
                    all_raw.extend(rescue_raw)
                    raw, observations = finalize(all_raw)

        result = LeadOCRResult(
            observations=observations,
            raw_detections=raw,
            image_width=image_width,
            image_height=image_height,
        )

        if self.verbose:
            print(f"[LeadOCR] accepted lead occurrences: {len(observations)}")
            for obs in observations:
                print(
                    f"  {obs.lead:4} raw={obs.raw_text!r:8} "
                    f"conf={obs.confidence:.4f} "
                    f"xy=({obs.x:.1f}, {obs.y:.1f}) "
                    f"pass={obs.pass_name}"
                )

        return result

    def save_debug(
        self,
        image: torch.Tensor | npt.NDArray[Any],
        output_dir: str | Path,
        *,
        result: LeadOCRResult | None = None,
        raw_visualization_min_confidence: float = 0.20,
    ) -> None:
        """Save JSON and visualizations without performing layout inference."""

        result = result or self.last_result
        if result is None:
            raise ValueError(
                "No OCR result is available. Call detect()/detect_result() first " "or pass result= explicitly."
            )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        image_bgr = self._to_bgr_uint8(image)

        if self.enable_grid_suppression:
            cv2.imwrite(
                str(output_dir / "ocr_degridded_input.jpg"),
                self._suppress_ecg_grid_for_ocr(image_bgr),
            )

            cv2.imwrite(
                str(output_dir / "ocr_neutral_input.jpg"),
                self._suppress_colored_grid_for_ocr(image_bgr),
            )

        with (output_dir / "lead_observations.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "image_width": result.image_width,
                    "image_height": result.image_height,
                    "observations": [x.to_dict() for x in result.observations],
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        with (output_dir / "ocr_raw.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "image_width": result.image_width,
                    "image_height": result.image_height,
                    "detections": [x.to_dict() for x in result.raw_detections],
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        self._draw_lead_observations(
            image_bgr,
            result.observations,
            output_dir / "lead_observations.jpg",
        )
        self._draw_raw_detections(
            image_bgr,
            result.raw_detections,
            output_dir / "ocr_raw.jpg",
            min_confidence=raw_visualization_min_confidence,
        )

    # Persistent subprocess worker

    def _worker_config_payload(self) -> dict[str, Any]:
        """
        Configuration sent to the isolated PaddleOCR worker.

        The parent always writes a BGR PNG, so numpy_color_order is forced to
        "bgr" inside the worker regardless of how direct numpy input is treated
        by this object.
        """

        return {
            "device": self.device,
            "det_side_len": self.det_side_len,
            "min_lead_confidence": self.min_lead_confidence,
            "enable_fine_pass": self.enable_fine_pass,
            "main_pass": asdict(self.main_pass),
            "fine_pass": asdict(self.fine_pass),
            "predict_batch_size": self.predict_batch_size,
            "raw_duplicate_distance": self.raw_duplicate_distance,
            "lead_duplicate_distance": self.lead_duplicate_distance,
            "search_top_fraction": self.search_top_fraction,
            "search_bottom_fraction": self.search_bottom_fraction,
            "numpy_color_order": "bgr",
            "text_det_thresh": self.text_det_thresh,
            "text_det_box_thresh": self.text_det_box_thresh,
            "text_det_unclip_ratio": self.text_det_unclip_ratio,
            "verbose": self.verbose,
            "enable_grid_suppression": self.enable_grid_suppression,
            "grid_suppression_first": self.grid_suppression_first,
            "grid_recovery_min_strong_leads": self.grid_recovery_min_strong_leads,
            "enable_local_av_rescue": self.enable_local_av_rescue,
            "av_rescue_min_candidate_confidence": (self.av_rescue_min_candidate_confidence),
            "av_rescue_min_recognition_confidence": (self.av_rescue_min_recognition_confidence),
            "av_rescue_min_margin": self.av_rescue_min_margin,
            "av_rescue_scale": self.av_rescue_scale,
        }

    def _clean_parent_python_environment(self) -> dict[str, str]:
        """
        Build an environment that does not leak the active OpenECG venv into
        the OCR worker.

        This matters on Windows because an activated venv can remain ahead of
        the requested Conda environment on PATH, causing ``conda run ... python``
        to execute the project's Python instead of the OCR environment.
        """
        env = os.environ.copy()

        for key in (
            "VIRTUAL_ENV",
            "PYTHONHOME",
            "PYTHONPATH",
            "__PYVENV_LAUNCHER__",
        ):
            env.pop(key, None)

        current_prefix = Path(sys.prefix).resolve()

        cleaned_path: list[str] = []
        for raw_part in env.get("PATH", "").split(os.pathsep):
            if not raw_part:
                continue

            try:
                part = Path(raw_part).resolve()
                if part == current_prefix or current_prefix in part.parents:
                    continue
            except Exception:
                pass

            cleaned_path.append(raw_part)

        env["PATH"] = os.pathsep.join(cleaned_path)
        return env

    def _resolve_conda_env_python(self, conda: str) -> Path:
        """
        Resolve the actual Python executable belonging to ``self.conda_env``.

        Do not keep ``conda run ... python`` as the persistent worker command:
        with an already-active project venv on Windows, ``python`` can resolve
        back to the project venv. Resolve once, then execute the OCR env's
        python.exe directly.
        """
        assert self.conda_env is not None

        configured = Path(self.conda_env).expanduser()
        if configured.exists():
            prefix = configured.resolve()
            executable = prefix / "python.exe" if os.name == "nt" else prefix / "bin" / "python"
            if executable.exists():
                return executable

        clean_env = self._clean_parent_python_environment()
        conda_env_list_error: Exception | None = None

        try:
            completed = subprocess.run(
                [str(conda), "env", "list", "--json"],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=clean_env,
                timeout=30,
            )

            stdout = completed.stdout.strip()
            # Some Conda wrappers can emit informational text before JSON.
            json_start = stdout.find("{")
            if json_start >= 0:
                stdout = stdout[json_start:]

            payload = json.loads(stdout)
            env_paths = payload.get("envs", [])
            target = self.conda_env.casefold()

            for raw_prefix in env_paths:
                prefix = Path(raw_prefix)
                if prefix.name.casefold() == target or str(prefix).casefold() == target:
                    executable = prefix / "python.exe" if os.name == "nt" else prefix / "bin" / "python"
                    if executable.exists():
                        return executable.resolve()

        except Exception as exc:
            conda_env_list_error = exc

        try:
            completed = subprocess.run(
                [
                    str(conda),
                    "run",
                    "-n",
                    self.conda_env,
                    "python",
                    "-c",
                    "import sys; print(sys.executable)",
                ],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=clean_env,
                timeout=60,
            )

            candidates = [line.strip() for line in completed.stdout.splitlines() if line.strip()]

            for candidate in reversed(candidates):
                executable = Path(candidate.strip('"'))
                if executable.exists():
                    return executable.resolve()

        except Exception as fallback_exc:
            raise RuntimeError(
                "Could not resolve the Python executable for Conda environment "
                f"{self.conda_env!r}. "
                f"`conda env list --json` error: {conda_env_list_error!r}; "
                f"fallback `conda run` error: {fallback_exc!r}. "
                "You can bypass Conda discovery by setting "
                "LEAD_OCR.KWARGS.python_executable to the full path of "
                "ecg_ocr\\python.exe."
            ) from fallback_exc

        raise RuntimeError(
            "Conda environment "
            f"{self.conda_env!r} was not resolved to a Python executable. "
            "Set LEAD_OCR.KWARGS.python_executable explicitly if necessary."
        )

    def _resolve_worker_python_command(self) -> list[str]:
        """
        Return the exact Python executable used to launch the OCR worker.

        Priority:
            1. explicit python_executable
            2. resolved Python executable inside conda_env
            3. current interpreter
        """
        if self.python_executable:
            executable = Path(self.python_executable).expanduser().resolve()
            if not executable.exists():
                raise FileNotFoundError(f"LeadOCR python_executable does not exist: {executable}")
            return [str(executable)]

        if self.conda_env:
            conda = (
                self.conda_executable
                or os.environ.get("CONDA_EXE")
                or shutil.which("conda.exe")
                or shutil.which("conda")
            )
            if not conda:
                raise RuntimeError(
                    "LeadOCR subprocess mode was configured with "
                    f"conda_env={self.conda_env!r}, but Conda could not be found. "
                    "Set LEAD_OCR.KWARGS.conda_executable or "
                    "LEAD_OCR.KWARGS.python_executable explicitly."
                )

            executable = self._resolve_conda_env_python(str(conda))
            return [str(executable)]

        return [sys.executable]

    def _worker_environment(
        self,
        python_executable: str,
    ) -> dict[str, str]:
        """
        Build an isolated environment for the worker process.

        The selected OCR environment is placed first on PATH so its Windows
        DLLs are found before DLLs from the OpenECG/Torch environment.
        """
        env = self._clean_parent_python_environment()
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("FLAGS_enable_pir_api", "0")

        executable = Path(python_executable).resolve()

        if executable.parent.name.casefold() in {"bin", "scripts"}:
            worker_prefix = executable.parent.parent
        else:
            worker_prefix = executable.parent

        prepend = [
            worker_prefix,
            worker_prefix / "Library" / "bin",
            worker_prefix / "DLLs",
            worker_prefix / "Scripts",
            worker_prefix / "bin",
        ]

        existing_parts = [part for part in env.get("PATH", "").split(os.pathsep) if part]

        new_parts: list[str] = []
        seen: set[str] = set()

        for part in prepend:
            if part.exists():
                value = str(part)
                key = value.casefold()
                if key not in seen:
                    new_parts.append(value)
                    seen.add(key)

        for part in existing_parts:
            key = part.casefold()
            if key not in seen:
                new_parts.append(part)
                seen.add(key)

        env["PATH"] = os.pathsep.join(new_parts)

        if self.conda_env:
            env["CONDA_PREFIX"] = str(worker_prefix)
            env["CONDA_DEFAULT_ENV"] = self.conda_env

        return env

    def _worker_command(self) -> list[str]:
        if self._worker_config_path is None:
            raise RuntimeError("OCR worker config has not been created.")

        return [
            *self._resolve_worker_python_command(),
            str(self.worker_script_path),
            "--worker-loop",
            "--worker-config",
            str(self._worker_config_path),
        ]

    def _start_worker_reader(self) -> None:
        if self._worker_process is None or self._worker_process.stdout is None:
            raise RuntimeError("OCR worker stdout is not available.")

        output_queue: queue.Queue[str] = queue.Queue()
        self._worker_stdout_queue = output_queue

        def _reader() -> None:
            # Keep references alive while the worker thread drains stdout during close().
            process = self._worker_process
            if process is None or process.stdout is None:
                return

            for line in process.stdout:
                output_queue.put(line.rstrip("\r\n"))

        self._worker_reader_thread = threading.Thread(
            target=_reader,
            name="OpenECG-LeadOCR-worker-reader",
            daemon=True,
        )
        self._worker_reader_thread.start()

    def _remember_worker_output(self, line: str) -> None:
        if not line:
            return

        self._worker_recent_output.append(line)
        if len(self._worker_recent_output) > 80:
            self._worker_recent_output = self._worker_recent_output[-80:]

        if self.verbose and not line.startswith(WORKER_PROTOCOL_PREFIX):
            print(f"[LeadOCR worker] {line}")

    def _worker_diagnostics(self) -> str:
        if not self._worker_recent_output:
            return "(no worker output captured)"
        return "\n".join(self._worker_recent_output[-30:])

    def _wait_for_worker_message(
        self,
        *,
        request_id: str | None,
        accepted_types: set[str],
    ) -> dict[str, Any]:
        if self._worker_process is None or self._worker_stdout_queue is None:
            raise RuntimeError("OCR worker is not running.")

        deadline = __import__("time").monotonic() + self.subprocess_timeout_seconds

        while True:
            if self._worker_process.poll() is not None:
                raise RuntimeError(
                    "LeadOCR worker exited unexpectedly with code "
                    f"{self._worker_process.returncode}.\n"
                    f"Recent worker output:\n{self._worker_diagnostics()}"
                )

            remaining = deadline - __import__("time").monotonic()
            if remaining <= 0:
                self.close(force=True)
                raise TimeoutError(
                    "Timed out waiting for the LeadOCR worker after "
                    f"{self.subprocess_timeout_seconds:.1f} seconds.\n"
                    f"Recent worker output:\n{self._worker_diagnostics()}"
                )

            try:
                line = self._worker_stdout_queue.get(timeout=min(0.25, remaining))
            except queue.Empty:
                continue

            self._remember_worker_output(line)

            if not line.startswith(WORKER_PROTOCOL_PREFIX):
                continue

            payload_text = line[len(WORKER_PROTOCOL_PREFIX) :]
            try:
                payload = json.loads(payload_text)
            except json.JSONDecodeError:
                continue

            if payload.get("type") not in accepted_types:
                continue

            if request_id is not None and payload.get("id") != request_id:
                continue

            return payload

    def _ensure_worker(self) -> None:
        if self._worker_process is not None and self._worker_process.poll() is None:
            return

        if not self.worker_script_path.exists():
            raise FileNotFoundError(f"LeadOCR worker script not found: {self.worker_script_path}")

        config_file = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            prefix="openecg_lead_ocr_worker_",
            delete=False,
            encoding="utf-8",
        )
        try:
            json.dump(
                self._worker_config_payload(),
                config_file,
                ensure_ascii=False,
            )
            config_file.flush()
        finally:
            config_file.close()

        self._worker_config_path = Path(config_file.name)

        command = self._worker_command()
        env = self._worker_environment(command[0])

        if self.verbose:
            print(
                "[LeadOCR] Starting isolated OCR worker:",
                " ".join(command),
            )

        self._worker_recent_output = []

        self._worker_process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            cwd=str(self.worker_script_path.parent),
        )

        self._start_worker_reader()

        message = self._wait_for_worker_message(
            request_id=None,
            accepted_types={"ready", "startup_error"},
        )

        if message["type"] == "startup_error":
            self.close(force=True)
            raise RuntimeError(
                "LeadOCR worker failed during startup.\n"
                f"Worker Python: {message.get('python_executable', 'unknown')}\n"
                f"Worker prefix: {message.get('python_prefix', 'unknown')}\n"
                f"{message.get('error', 'unknown error')}\n"
                f"Recent worker output:\n{self._worker_diagnostics()}"
            )

    def _send_worker_request(self, payload: dict[str, Any]) -> None:
        if (
            self._worker_process is None
            or self._worker_process.stdin is None
            or self._worker_process.poll() is not None
        ):
            raise RuntimeError("LeadOCR worker is not available.")

        self._worker_process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._worker_process.stdin.flush()

    def _detect_result_subprocess(
        self,
        image: Any,
    ) -> LeadOCRResult:
        """Run OCR in the isolated persistent Paddle environment.

        A timed-out worker is killed by _wait_for_worker_message().  We then
        restart it and retry the same ECG up to subprocess_max_retries times.
        """

        image_bgr = self._to_bgr_uint8(image)
        last_error: Exception | None = None

        for attempt in range(self.subprocess_max_retries + 1):
            try:
                self._ensure_worker()
                request_id = uuid.uuid4().hex

                with tempfile.TemporaryDirectory(prefix="openecg_lead_ocr_request_") as temp_dir:
                    temp_dir_path = Path(temp_dir)
                    image_path = temp_dir_path / "aligned_ecg.png"
                    result_path = temp_dir_path / "ocr_result.json"

                    if not cv2.imwrite(str(image_path), image_bgr):
                        raise RuntimeError(f"Failed to write temporary OCR image: {image_path}")

                    self._send_worker_request(
                        {
                            "type": "detect",
                            "id": request_id,
                            "image_path": str(image_path),
                            "result_path": str(result_path),
                        }
                    )

                    message = self._wait_for_worker_message(
                        request_id=request_id,
                        accepted_types={"done", "error"},
                    )

                    if message["type"] == "error":
                        raise RuntimeError(
                            "LeadOCR worker failed while processing an ECG:\n"
                            f"{message.get('error', 'unknown error')}\n"
                            f"Recent worker output:\n{self._worker_diagnostics()}"
                        )

                    if not result_path.exists():
                        raise RuntimeError(
                            "LeadOCR worker reported success but did not create " f"the result file: {result_path}"
                        )

                    with result_path.open(
                        "r",
                        encoding="utf-8",
                    ) as file:
                        payload = json.load(file)

                return LeadOCRResult.from_dict(payload)

            except TimeoutError as exc:
                last_error = exc
                self.close(force=True)
                if attempt >= self.subprocess_max_retries:
                    raise
                if self.verbose:
                    print(
                        "[LeadOCR] OCR worker timed out; restarting and retrying "
                        f"({attempt + 1}/{self.subprocess_max_retries})"
                    )

        assert last_error is not None
        raise last_error

    def close(self, *, force: bool = False) -> None:
        """Shut down the persistent OCR worker, if one is running."""

        process = self._worker_process

        if process is not None and process.poll() is None:
            if not force and process.stdin is not None:
                try:
                    process.stdin.write(json.dumps({"type": "shutdown"}) + "\n")
                    process.stdin.flush()
                    process.wait(timeout=5.0)
                except Exception:
                    force = True

            if force and process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=3.0)
                except Exception:
                    try:
                        process.kill()
                    except Exception:
                        pass

        self._worker_process = None
        self._worker_stdout_queue = None
        self._worker_reader_thread = None

        if self._worker_config_path is not None:
            try:
                self._worker_config_path.unlink(missing_ok=True)
            except Exception:
                pass
            self._worker_config_path = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # PaddleOCR setup

    def _build_ocr(self) -> Any:
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise ImportError(
                "LeadOCR requires PaddleOCR. Install paddleocr plus a compatible "
                "paddlepaddle or paddlepaddle-gpu package."
            ) from exc

        if self.verbose:
            print(f"[LeadOCR] Loading PP-OCRv6 on {self.device}...")

        return PaddleOCR(
            text_detection_model_name="PP-OCRv6_medium_det",
            text_recognition_model_name="PP-OCRv6_medium_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_det_limit_type="min",
            text_det_limit_side_len=self.det_side_len,
            text_det_thresh=self.text_det_thresh,
            text_det_box_thresh=self.text_det_box_thresh,
            text_det_unclip_ratio=self.text_det_unclip_ratio,
            text_rec_score_thresh=0.0,
            enable_mkldnn=False,
            device=self.device,
        )

    @staticmethod
    def _normalize_device(device: str | torch.device) -> str:
        """Convert torch CUDA device strings to Paddle GPU strings."""

        value = str(device).strip().lower()
        if value == "cpu":
            return "cpu"
        if value in {"cuda", "gpu"}:
            return "gpu:0"
        if value.startswith("cuda:"):
            return "gpu:" + value.split(":", 1)[1]
        return value

    # Input conversion

    def _to_bgr_uint8(
        self,
        image: torch.Tensor | npt.NDArray[Any],
    ) -> npt.NDArray[np.uint8]:
        """
        Convert OpenECG tensors or numpy images to OpenCV BGR uint8.

        Torch:
            [1,3,H,W], [3,H,W], [1,H,W], [H,W]
            Three-channel tensors are interpreted as RGB.

        Numpy:
            HxW / HxWx1 / HxWx3 / HxWx4
            Color order is controlled by numpy_color_order.
        """

        if torch is not None and isinstance(image, torch.Tensor):
            arr = image.detach().cpu().float().numpy()

            if arr.ndim == 4:
                if arr.shape[0] != 1:
                    raise ValueError(f"LeadOCR supports one image at a time, got {arr.shape}")
                arr = arr[0]

            if arr.ndim == 3 and arr.shape[0] in {1, 3, 4}:
                arr = np.moveaxis(arr, 0, -1)

            arr = self._numeric_array_to_uint8(arr)

            if arr.ndim == 2:
                return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            if arr.ndim != 3:
                raise ValueError(f"Unsupported torch image shape: {arr.shape}")

            channels = arr.shape[2]
            if channels == 1:
                return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
            if channels == 3:
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            if channels == 4:
                return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            raise ValueError(f"Unsupported torch channel count: {channels}")

        arr = self._numeric_array_to_uint8(np.asarray(image))

        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.ndim != 3:
            raise ValueError(f"Unsupported numpy image shape: {arr.shape}")

        channels = arr.shape[2]
        if channels == 1:
            return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
        if channels == 3:
            if self.numpy_color_order == "rgb":
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            return np.ascontiguousarray(arr)
        if channels == 4:
            code = cv2.COLOR_RGBA2BGR if self.numpy_color_order == "rgb" else cv2.COLOR_BGRA2BGR
            return cv2.cvtColor(arr, code)

        raise ValueError(f"Unsupported numpy channel count: {channels}")

    @staticmethod
    def _numeric_array_to_uint8(
        array: npt.NDArray[Any],
    ) -> npt.NDArray[np.uint8]:
        if array.dtype == np.uint8:
            return np.ascontiguousarray(array)

        out = np.asarray(array).astype(np.float32, copy=False)
        finite = np.isfinite(out)

        if not np.any(finite):
            return np.zeros(out.shape, dtype=np.uint8)

        finite_values = out[finite]
        minimum = float(finite_values.min())
        maximum = float(finite_values.max())

        out = np.nan_to_num(
            out,
            nan=0.0,
            posinf=maximum,
            neginf=minimum,
        )

        # OpenECG tensors are normalized to approximately 0..1.
        if minimum >= -1e-6 and maximum <= 1.5:
            out *= 255.0

        return np.ascontiguousarray(np.clip(out, 0.0, 255.0).astype(np.uint8))

    # Tiling

    @staticmethod
    def _validate_pass_config(config: OCRPassConfig) -> None:
        if config.tile_width <= 0 or config.tile_height <= 0:
            raise ValueError(f"Invalid tile size for OCR pass '{config.name}'")
        if config.overlap < 0:
            raise ValueError(f"Negative overlap for OCR pass '{config.name}'")
        if config.overlap >= min(config.tile_width, config.tile_height):
            raise ValueError(f"Overlap must be smaller than both tile dimensions for " f"OCR pass '{config.name}'")

    def _generate_tiles(
        self,
        image: npt.NDArray[np.uint8],
        config: OCRPassConfig,
        *,
        global_x_offset: int,
        global_y_offset: int,
    ) -> list[_Tile]:
        height, width = image.shape[:2]
        step_x = config.tile_width - config.overlap
        step_y = config.tile_height - config.overlap
        tiles: list[_Tile] = []

        y = 0
        while True:
            y2 = min(y + config.tile_height, height)
            y1 = max(0, y2 - config.tile_height)

            x = 0
            while True:
                x2 = min(x + config.tile_width, width)
                x1 = max(0, x2 - config.tile_width)

                gx1 = global_x_offset + x1
                gy1 = global_y_offset + y1
                gx2 = global_x_offset + x2
                gy2 = global_y_offset + y2

                tiles.append(
                    _Tile(
                        image=np.ascontiguousarray(image[y1:y2, x1:x2]),
                        x_offset=gx1,
                        y_offset=gy1,
                        bbox=(gx1, gy1, gx2, gy2),
                        pass_name=config.name,
                    )
                )

                if x2 >= width:
                    break
                x += step_x

            if y2 >= height:
                break
            y += step_y

        return tiles

    # PaddleOCR inference

    def _run_pass(
        self,
        *,
        region: npt.NDArray[np.uint8],
        config: OCRPassConfig,
        global_x_offset: int,
        global_y_offset: int,
    ) -> list[OCRDetection]:
        tiles = self._generate_tiles(
            region,
            config,
            global_x_offset=global_x_offset,
            global_y_offset=global_y_offset,
        )

        if self.verbose:
            print(
                f"[LeadOCR:{config.name}] tiles={len(tiles)}, "
                f"tile={config.tile_width}x{config.tile_height}, "
                f"overlap={config.overlap}"
            )

        detections: list[OCRDetection] = []

        for start in range(0, len(tiles), self.predict_batch_size):
            batch = tiles[start : start + self.predict_batch_size]
            results = list(self._ocr.predict([tile.image for tile in batch]))

            if len(results) != len(batch):
                raise RuntimeError(f"PaddleOCR returned {len(results)} results for " f"{len(batch)} input tiles.")

            for result, tile in zip(results, batch):
                detections.extend(self._parse_result(result, tile))

            if self.verbose:
                done = min(start + len(batch), len(tiles))
                print(f"[LeadOCR:{config.name}] {done:03d}/{len(tiles):03d}")

        return detections

    @staticmethod
    def _result_payload(result: Any) -> dict[str, Any]:
        if isinstance(result, dict):
            payload: Any = result
        else:
            payload = getattr(result, "json", None)
            if callable(payload):
                payload = payload()

        if payload is None or not isinstance(payload, dict):
            raise RuntimeError(f"Unexpected PaddleOCR result object: {type(result).__name__}")

        if "res" in payload and isinstance(payload["res"], dict):
            payload = payload["res"]

        return payload

    @staticmethod
    def _to_python(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, dict):
            return {k: LeadOCR._to_python(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [LeadOCR._to_python(v) for v in value]
        return value

    def _parse_result(
        self,
        result: Any,
        tile: _Tile,
    ) -> list[OCRDetection]:
        payload = self._result_payload(result)

        texts = self._to_python(payload.get("rec_texts", []))
        scores = self._to_python(payload.get("rec_scores", []))
        boxes = self._to_python(payload.get("rec_boxes", []))
        polys = self._to_python(payload.get("rec_polys", []))

        detections: list[OCRDetection] = []

        for i, text in enumerate(texts):
            confidence = float(scores[i]) if i < len(scores) else 0.0
            bbox: Sequence[float] | None = boxes[i] if i < len(boxes) else None
            poly = polys[i] if i < len(polys) else None

            if bbox is None and poly is not None:
                p = np.asarray(poly, dtype=np.float32)
                if p.ndim == 2 and p.shape[1] >= 2:
                    bbox = (
                        float(p[:, 0].min()),
                        float(p[:, 1].min()),
                        float(p[:, 0].max()),
                        float(p[:, 1].max()),
                    )

            if bbox is None or len(bbox) < 4:
                continue

            x1, y1, x2, y2 = map(float, bbox[:4])

            gx1 = x1 + tile.x_offset
            gy1 = y1 + tile.y_offset
            gx2 = x2 + tile.x_offset
            gy2 = y2 + tile.y_offset

            width = gx2 - gx1
            height = gy2 - gy1

            if width <= 0 or height <= 0:
                continue

            detections.append(
                OCRDetection(
                    text=str(text),
                    confidence=confidence,
                    bbox=(gx1, gy1, gx2, gy2),
                    x=(gx1 + gx2) / 2.0,
                    y=(gy1 + gy2) / 2.0,
                    width=width,
                    height=height,
                    pass_name=tile.pass_name,
                    tile_bbox=tile.bbox,
                )
            )

        return detections

    # Filtering / deduplication

    @staticmethod
    def _distance(
        ax: float,
        ay: float,
        bx: float,
        by: float,
    ) -> float:
        return math.hypot(ax - bx, ay - by)

    @staticmethod
    def _raw_text_key(text: str) -> str:
        return clean_ocr_text(text).casefold()

    def _deduplicate_raw(
        self,
        detections: list[OCRDetection],
        *,
        distance_threshold: float,
    ) -> list[OCRDetection]:
        """
        Remove overlapping-tile copies of the same raw text.

        Distant copies are intentionally retained.
        """

        kept: list[OCRDetection] = []

        for candidate in sorted(
            detections,
            key=lambda x: x.confidence,
            reverse=True,
        ):
            candidate_key = self._raw_text_key(candidate.text)
            duplicate = False

            for existing in kept:
                if candidate_key != self._raw_text_key(existing.text):
                    continue

                if (
                    self._distance(
                        candidate.x,
                        candidate.y,
                        existing.x,
                        existing.y,
                    )
                    <= distance_threshold
                ):
                    duplicate = True
                    break

            if not duplicate:
                kept.append(candidate)

        return kept

    @staticmethod
    def _reasonable_lead_box(
        detection: OCRDetection,
        *,
        lead: str,
        image_width: int,
        image_height: int,
    ) -> bool:
        """Reject physically implausible OCR boxes for printed lead labels.

        Dense ECG grids can produce high-confidence strings such as ``v2`` in
        6x7-pixel boxes.  Confidence alone is therefore not sufficient.
        """

        width = float(detection.width)
        height = float(detection.height)

        if width <= 0 or height <= 0:
            return False

        max_width = max(220.0, image_width * 0.15)
        max_height = max(120.0, image_height * 0.10)
        if width > max_width or height > max_height:
            return False

        min_height = max(8.0, image_height * 0.007)
        if height < min_height:
            return False

        if width / height > 7.0:
            return False

        if lead.startswith("V"):
            min_width = max(6.0, image_width * 0.004)
        elif lead.startswith("aV"):
            min_width = max(8.0, image_width * 0.005)
        else:
            # I/II/III can legitimately be narrow.
            min_width = max(2.0, image_width * 0.001)

        if width < min_width:
            return False

        min_area = max(45.0, image_width * image_height * 1.5e-5)
        if width * height < min_area:
            return False

        return True

    @staticmethod
    def _strong_lead_summary(
        observations: Sequence[LeadObservation],
    ) -> dict[str, Any]:
        """
        Summarize UNIQUE reliable non-Roman OCR lead identities.

        This is deliberately an OCR-quality diagnostic, not a layout decision.

        Why unique identities matter
        ----------------------------
        Tiled OCR can return multiple physical observations of the same lead
        identity (for example duplicate V5 detections from overlapping tiles).
        Counting occurrences would incorrectly make an incomplete OCR result
        look more complete.
        """

        unique = {
            str(observation.lead)
            for observation in observations
            if observation.lead
            not in {
                "I",
                "II",
                "III",
            }
        }

        v_leads = {lead for lead in unique if lead.startswith("V")}

        av_leads = {
            lead
            for lead in unique
            if lead
            in {
                "aVR",
                "aVL",
                "aVF",
            }
        }

        return {
            "strong_count": len(unique),
            "v_count": len(v_leads),
            "av_count": len(av_leads),
            "strong_leads": tuple(sorted(unique)),
            "v_leads": tuple(sorted(v_leads)),
            "av_leads": tuple(sorted(av_leads)),
        }

    @classmethod
    def _count_strong_leads(
        cls,
        observations: Sequence[LeadObservation],
    ) -> int:
        """
        Count UNIQUE reliable non-Roman lead identities.

        Kept as a compatibility helper for diagnostics/tests.
        """

        return int(cls._strong_lead_summary(observations)["strong_count"])

    def _needs_complementary_source_ocr(
        self,
        observations: Sequence[LeadObservation],
    ) -> bool:
        """
        Decide whether OCR should run the complementary image source.

        Production normally runs the grid-suppressed image first because dense
        ECG paper can make normal-image PP-OCR extremely expensive.  Previously
        the pipeline stopped as soon as it had ``N`` strong observations.

        That stopping rule was flawed in two ways:

        1. duplicate observations of the same lead could inflate the count;
        2. de-grid preprocessing can preserve V1..V6 extremely well while
           weakening small aVR/aVL/aVF labels.

        The second case was reproduced on IMG_2613 and IMG_2605: de-grid OCR
        found V1..V6 plus only aVR, reached the old threshold, skipped the normal
        image entirely, and consequently starved LeadIdentifier of the limb-label
        evidence that standalone OCR could recover.

        This method remains layout-agnostic.  It does NOT infer a 6x2/3x4/etc.
        layout.  It only asks whether the OCR vocabulary returned by one image
        preprocessing source is incomplete or strongly one-sided enough to
        justify the complementary source.
        """

        summary = self._strong_lead_summary(observations)

        strong_count = int(summary["strong_count"])

        v_count = int(summary["v_count"])

        av_count = int(summary["av_count"])

        if strong_count < self.grid_recovery_min_strong_leads:
            return True

        # A V-lead-heavy result can hide aVR, aVL, or aVF after grid suppression.
        if v_count >= 4 and av_count < 2:
            return True

        return False

    @staticmethod
    def _suppress_colored_grid_for_ocr(
        image_bgr: npt.NDArray[np.uint8],
    ) -> npt.NDArray[np.uint8]:
        """
        Preserve dark/neutral printed text while suppressing coloured ECG grid.

        This is intentionally different from the morphological de-grid pass.
        The morphological pass is very effective on dense paper but can weaken
        short/vertical characters.  This complementary pass instead exploits
        colour: red/blue grid pixels usually have at least one bright channel,
        whereas black/gray printed lead labels stay dark in every channel.

        Taking the per-pixel maximum channel therefore makes coloured grid lines
        much lighter without erasing neutral text strokes.
        """
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Colored-grid suppression received an empty image")

        neutral = np.max(
            image_bgr,
            axis=2,
        ).astype(np.uint8)

        min_dim = min(neutral.shape[:2])

        sigma = max(
            5.0,
            min_dim * 0.008,
        )

        background = cv2.GaussianBlur(
            neutral,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
        )

        normalized = cv2.divide(
            neutral,
            np.maximum(
                background,
                1,
            ),
            scale=255,
        )

        clahe = cv2.createCLAHE(
            clipLimit=1.8,
            tileGridSize=(
                8,
                8,
            ),
        )

        enhanced = clahe.apply(normalized)

        enhanced = cv2.medianBlur(
            enhanced,
            3,
        )

        return cv2.cvtColor(
            enhanced,
            cv2.COLOR_GRAY2BGR,
        )

    @staticmethod
    def _raw_image_ocr_is_risky(
        image_bgr: npt.NDArray[np.uint8],
    ) -> tuple[
        bool,
        dict[str, float],
    ]:
        """
        Cheap image-level guard against raw OCR on dense ECG paper.

        Raw PP-OCR on dense grid scans can generate thousands of detections and
        stall for minutes.  The decision here is layout-agnostic: it only
        measures the fraction of long coloured/dark line structures.

        Returns
        -------
        risky:
            True when untouched-image OCR should be avoided.

        diagnostics:
            Fractions used by debug output.
        """
        if image_bgr is None or image_bgr.size == 0:
            return (
                True,
                {
                    "colored_line_fraction": 1.0,
                    "dark_line_fraction": 1.0,
                },
            )

        height, width = image_bgr.shape[:2]
        min_dim = min(
            height,
            width,
        )

        line_len = max(
            15,
            int(round(min_dim * 0.015)),
        )

        bgr16 = image_bgr.astype(np.int16)

        chroma = (bgr16.max(axis=2) - bgr16.min(axis=2)).astype(np.uint8)

        colored_mask = (chroma > 18).astype(np.uint8) * 255

        horizontal_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                line_len,
                1,
            ),
        )

        vertical_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                1,
                line_len,
            ),
        )

        colored_horizontal = cv2.morphologyEx(
            colored_mask,
            cv2.MORPH_OPEN,
            horizontal_kernel,
        )

        colored_vertical = cv2.morphologyEx(
            colored_mask,
            cv2.MORPH_OPEN,
            vertical_kernel,
        )

        colored_lines = np.maximum(
            colored_horizontal,
            colored_vertical,
        )

        colored_line_fraction = float(np.mean(colored_lines > 0))

        gray = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2GRAY,
        )

        dark_ink = 255 - gray

        dark_mask = (dark_ink > 25).astype(np.uint8) * 255

        dark_horizontal = cv2.morphologyEx(
            dark_mask,
            cv2.MORPH_OPEN,
            horizontal_kernel,
        )

        dark_vertical = cv2.morphologyEx(
            dark_mask,
            cv2.MORPH_OPEN,
            vertical_kernel,
        )

        dark_lines = np.maximum(
            dark_horizontal,
            dark_vertical,
        )

        dark_line_fraction = float(np.mean(dark_lines > 0))

        # Thresholds are deliberately conservative.  Even a few tenths of a
        # percent of long coloured lines across a full ECG page can produce a
        # very large PP-OCR candidate set.  Dense black/gray grids are covered
        # by the dark-line term.
        risky = colored_line_fraction >= 0.0025 or dark_line_fraction >= 0.020

        return (
            bool(risky),
            {
                "colored_line_fraction": colored_line_fraction,
                "dark_line_fraction": dark_line_fraction,
            },
        )

    @staticmethod
    def _suppress_ecg_grid_for_ocr(
        image_bgr: npt.NDArray[np.uint8],
    ) -> npt.NDArray[np.uint8]:
        """Remove long ECG-paper grid structures while preserving short text strokes."""

        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Grid suppression received an empty image")

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        min_dim = min(gray.shape[:2])

        sigma = max(7.0, min_dim * 0.009)
        background = cv2.GaussianBlur(
            gray,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
        )
        normalized = cv2.divide(
            gray,
            np.maximum(background, 1),
            scale=255,
        )

        ink = 255 - normalized
        line_len = max(11, int(round(min_dim * 0.010)))
        if line_len % 2 == 0:
            line_len += 1

        horizontal = cv2.morphologyEx(
            ink,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, 1)),
        )
        vertical = cv2.morphologyEx(
            ink,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_len)),
        )

        residual = cv2.subtract(ink, np.maximum(horizontal, vertical))
        nonzero = residual[residual > 0]
        high = float(np.percentile(nonzero, 99.5)) if nonzero.size else 1.0
        high = max(high, 1.0)

        boosted = np.clip(
            residual.astype(np.float32) * (255.0 / high),
            0,
            255,
        ).astype(np.uint8)

        cleaned = cv2.medianBlur(255 - boosted, 3)
        return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)

    def _is_ambiguous_av_detection(
        self,
        detection: OCRDetection,
    ) -> bool:
        """
        Return True for high-confidence *incomplete* aV-family OCR.

        Examples seen in production:
            "aV"
            "aV="
            "VR"

        These strings are intentionally NOT mapped directly to aVR/aVL/aVF,
        because doing so globally would be unsafe.  They are only used as
        triggers for a local enlarged re-read of the same text region.
        """
        if detection.confidence < self.av_rescue_min_candidate_confidence:
            return False

        mapped, _ = map_text_to_lead(detection.text)

        if mapped is not None:
            return False

        cleaned = clean_ocr_text(detection.text)

        lower = cleaned.casefold()

        if not cleaned:
            return False

        # Clear incomplete aV-family prefixes.
        if lower.startswith("av") and len(cleaned) <= 5:
            return True

        # Missing leading 'a' can also happen after de-grid preprocessing.
        if lower in {
            "vr",
            "vl",
            "vf",
        }:
            return True

        return False

    def _deduplicate_av_rescue_candidates(
        self,
        detections: Sequence[OCRDetection],
    ) -> list[OCRDetection]:
        """
        Keep one ambiguous aV-family detection per physical text location.
        """
        candidates = [detection for detection in detections if self._is_ambiguous_av_detection(detection)]

        candidates.sort(
            key=lambda detection: detection.confidence,
            reverse=True,
        )

        kept: list[OCRDetection] = []

        distance_threshold = max(
            35.0,
            self.lead_duplicate_distance,
        )

        for candidate in candidates:
            if any(
                self._distance(
                    candidate.x,
                    candidate.y,
                    existing.x,
                    existing.y,
                )
                <= distance_threshold
                for existing in kept
            ):
                continue

            kept.append(candidate)

        return kept

    def _av_rescue_crop(
        self,
        image_bgr: npt.NDArray[np.uint8],
        detection: OCRDetection,
    ) -> tuple[
        npt.NDArray[np.uint8],
        tuple[int, int, int, int],
    ]:
        """
        Crop around an ambiguous aV label with extra room on the right.

        Paddle often detected only the "aV" part of aVL/aVF in the full tiled
        pass.  The extra right padding deliberately includes the missing final
        character without using any row/layout assumptions.
        """
        image_height, image_width = image_bgr.shape[:2]

        width = max(
            1.0,
            float(detection.width),
        )

        height = max(
            1.0,
            float(detection.height),
        )

        left_pad = max(
            14.0,
            width * 0.35,
        )

        right_pad = max(
            36.0,
            width * 1.00,
        )

        y_pad = max(
            14.0,
            height * 0.45,
        )

        x1 = max(
            0,
            int(np.floor(detection.bbox[0] - left_pad)),
        )

        y1 = max(
            0,
            int(np.floor(detection.bbox[1] - y_pad)),
        )

        x2 = min(
            image_width,
            int(np.ceil(detection.bbox[2] + right_pad)),
        )

        y2 = min(
            image_height,
            int(np.ceil(detection.bbox[3] + y_pad)),
        )

        crop = np.ascontiguousarray(
            image_bgr[
                y1:y2,
                x1:x2,
            ]
        )

        return (
            crop,
            (
                x1,
                y1,
                x2,
                y2,
            ),
        )

    def _prepare_av_rescue_variants(
        self,
        crop_bgr: npt.NDArray[np.uint8],
    ) -> list[
        tuple[
            str,
            npt.NDArray[np.uint8],
        ]
    ]:
        """
        Build several OCR-friendly views of the same tiny ambiguous text crop.

        No layout information is used.
        """
        if crop_bgr.size == 0:
            return []

        scale = float(self.av_rescue_scale)

        width = max(
            1,
            int(round(crop_bgr.shape[1] * scale)),
        )

        height = max(
            1,
            int(round(crop_bgr.shape[0] * scale)),
        )

        original = cv2.resize(
            crop_bgr,
            (
                width,
                height,
            ),
            interpolation=cv2.INTER_CUBIC,
        )

        neutral = self._suppress_colored_grid_for_ocr(crop_bgr)

        neutral = cv2.resize(
            neutral,
            (
                width,
                height,
            ),
            interpolation=cv2.INTER_CUBIC,
        )

        gray = cv2.cvtColor(
            crop_bgr,
            cv2.COLOR_BGR2GRAY,
        )

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(
                4,
                4,
            ),
        )

        gray = clahe.apply(gray)

        gray = cv2.resize(
            gray,
            (
                width,
                height,
            ),
            interpolation=cv2.INTER_CUBIC,
        )

        gray_bgr = cv2.cvtColor(
            gray,
            cv2.COLOR_GRAY2BGR,
        )

        border = max(
            8,
            int(round(8 * scale)),
        )

        def add_border(
            image: npt.NDArray[np.uint8],
        ) -> npt.NDArray[np.uint8]:
            return cv2.copyMakeBorder(
                image,
                border,
                border,
                border,
                border,
                cv2.BORDER_CONSTANT,
                value=(
                    255,
                    255,
                    255,
                ),
            )

        return [
            (
                "original",
                add_border(original),
            ),
            (
                "neutral",
                add_border(neutral),
            ),
            (
                "gray",
                add_border(gray_bgr),
            ),
        ]

    def _get_text_recognizer(
        self,
    ) -> Any:
        """
        Lazily build PaddleOCR's recognition-only PP-OCRv6 model.

        The previous local rescue still ran the full OCR pipeline, so text
        detection could simply rediscover the same truncated "aV" box.  This
        model receives a crop that is already known to be a text line and
        therefore bypasses that second detection step entirely.
        """
        if self._text_recognizer is not None:
            return self._text_recognizer

        try:
            from paddleocr import TextRecognition
        except ImportError as exc:
            raise ImportError("Local aV rescue requires paddleocr.TextRecognition.") from exc

        if self.verbose:
            print("[LeadOCR:aV-rescue] loading recognition-only " "PP-OCRv6_medium_rec")

        self._text_recognizer = TextRecognition(
            model_name="PP-OCRv6_medium_rec",
            device=self.device,
            enable_mkldnn=False,
        )

        return self._text_recognizer

    def _av_rescue_textline_variants(
        self,
        image_bgr: npt.NDArray[np.uint8],
        detection: OCRDetection,
    ) -> list[
        tuple[
            str,
            npt.NDArray[np.uint8],
        ]
    ]:
        """
        Produce tight right-extended text-line crops.

        We trust the already-detected ambiguous "aV" location.  The only
        geometric operation is to include a little more image to the right,
        where the missing R/L/F character should physically continue.
        No ECG row/layout information is used.
        """
        image_height, image_width = image_bgr.shape[:2]

        x1, y1, x2, y2 = map(
            float,
            detection.bbox,
        )

        box_w = max(
            1.0,
            x2 - x1,
        )

        box_h = max(
            1.0,
            y2 - y1,
        )

        left_pad = max(
            3.0,
            0.08 * box_w,
        )

        vertical_pad = max(
            2.0,
            0.10 * box_h,
        )

        # Several conservative right extensions.  Recognition-only OCR will
        # vote across these instead of relying on one arbitrary crop width.
        right_extensions = (
            max(
                12.0,
                0.40 * box_h,
            ),
            max(
                22.0,
                0.70 * box_h,
            ),
            max(
                32.0,
                1.00 * box_h,
            ),
        )

        variants: list[
            tuple[
                str,
                npt.NDArray[np.uint8],
            ]
        ] = []

        for extension_index, right_pad in enumerate(
            right_extensions,
            start=1,
        ):
            cx1 = max(
                0,
                int(np.floor(x1 - left_pad)),
            )

            cy1 = max(
                0,
                int(np.floor(y1 - vertical_pad)),
            )

            cx2 = min(
                image_width,
                int(np.ceil(x2 + right_pad)),
            )

            cy2 = min(
                image_height,
                int(np.ceil(y2 + vertical_pad)),
            )

            crop = np.ascontiguousarray(
                image_bgr[
                    cy1:cy2,
                    cx1:cx2,
                ]
            )

            if crop.size == 0:
                continue

            # Recognition-only models expect a text-line-like crop.  Normalize
            # to a moderate height while preserving aspect ratio.
            target_height = 64

            scale = target_height / max(
                1,
                int(crop.shape[0]),
            )

            target_width = max(
                32,
                int(round(crop.shape[1] * scale)),
            )

            original = cv2.resize(
                crop,
                (
                    target_width,
                    target_height,
                ),
                interpolation=cv2.INTER_CUBIC,
            )

            neutral = self._suppress_colored_grid_for_ocr(crop)

            neutral = cv2.resize(
                neutral,
                (
                    target_width,
                    target_height,
                ),
                interpolation=cv2.INTER_CUBIC,
            )

            gray = cv2.cvtColor(
                crop,
                cv2.COLOR_BGR2GRAY,
            )

            gray = cv2.GaussianBlur(
                gray,
                (
                    3,
                    3,
                ),
                0,
            )

            gray = cv2.normalize(
                gray,
                None,
                0,
                255,
                cv2.NORM_MINMAX,
            )

            gray = cv2.resize(
                gray,
                (
                    target_width,
                    target_height,
                ),
                interpolation=cv2.INTER_CUBIC,
            )

            gray_bgr = cv2.cvtColor(
                gray,
                cv2.COLOR_GRAY2BGR,
            )

            variants.extend(
                [
                    (
                        f"right{extension_index}_original",
                        original,
                    ),
                    (
                        f"right{extension_index}_neutral",
                        neutral,
                    ),
                    (
                        f"right{extension_index}_gray",
                        gray_bgr,
                    ),
                ]
            )

        return variants

    @staticmethod
    def _recognition_only_payload(
        result: Any,
    ) -> tuple[
        str,
        float,
    ]:
        """Parse a PaddleOCR TextRecognition result defensively."""
        payload = getattr(
            result,
            "json",
            None,
        )

        if callable(payload):
            payload = payload()

        if not isinstance(
            payload,
            Mapping,
        ):
            return (
                "",
                0.0,
            )

        payload = payload.get(
            "res",
            payload,
        )

        if not isinstance(
            payload,
            Mapping,
        ):
            return (
                "",
                0.0,
            )

        raw_text = str(
            payload.get(
                "rec_text",
                "",
            )
        )

        try:
            confidence = float(
                payload.get(
                    "rec_score",
                    0.0,
                )
            )
        except (
            TypeError,
            ValueError,
        ):
            confidence = 0.0

        return (
            raw_text,
            confidence,
        )

    def _run_local_av_rescue(
        self,
        *,
        image_bgr: npt.NDArray[np.uint8],
        detections: Sequence[OCRDetection],
        image_width: int,
        image_height: int,
    ) -> list[OCRDetection]:
        """Re-read incomplete aV labels directly from expanded text crops.

        Accept aVR, aVL, and aVF based on recognition alone. Running the text
        detector again could truncate the expanded label to "aV".
        """
        candidates = self._deduplicate_av_rescue_candidates(detections)

        if not candidates:
            return []

        recognizer = self._get_text_recognizer()

        rescued: list[OCRDetection] = []

        for candidate in candidates:
            variants = self._av_rescue_textline_variants(
                image_bgr,
                candidate,
            )

            if not variants:
                continue

            images = [image for _name, image in variants]

            batch_size = min(
                len(images),
                max(
                    1,
                    self.predict_batch_size,
                ),
            )

            try:
                results = list(
                    recognizer.predict(
                        input=images,
                        batch_size=batch_size,
                    )
                )
            except TypeError:
                # Compatibility with versions exposing positional input.
                results = list(
                    recognizer.predict(
                        images,
                        batch_size=batch_size,
                    )
                )

            if len(results) != len(variants):
                if self.verbose:
                    print(
                        "[LeadOCR:aV-rescue] recognition-only result count "
                        f"{len(results)} != variant count {len(variants)}"
                    )
                continue

            scores_by_lead: dict[
                str,
                list[float],
            ] = {
                "aVR": [],
                "aVL": [],
                "aVF": [],
            }

            debug_reads: list[
                tuple[
                    str,
                    str,
                    float,
                    str | None,
                ]
            ] = []

            for (
                variant_name,
                _image,
            ), result in zip(
                variants,
                results,
            ):
                raw_text, confidence = self._recognition_only_payload(result)

                lead, mapping_type = map_text_to_lead(raw_text)

                debug_reads.append(
                    (
                        variant_name,
                        raw_text,
                        confidence,
                        lead,
                    )
                )

                if lead not in {
                    "aVR",
                    "aVL",
                    "aVF",
                }:
                    continue

                if confidence < self.av_rescue_min_recognition_confidence:
                    continue

                score = float(confidence)

                if mapping_type != "exact":
                    score *= 0.85

                scores_by_lead[lead].append(score)

            if self.verbose:
                print(
                    "[LeadOCR:aV-rescue] recognition-only reads for "
                    f"{candidate.text!r} at "
                    f"({candidate.x:.1f}, {candidate.y:.1f})"
                )

                for (
                    variant_name,
                    raw_text,
                    confidence,
                    lead,
                ) in debug_reads:
                    print(
                        "    "
                        f"{variant_name:24} "
                        f"read={raw_text!r:12} "
                        f"score={confidence:.3f} "
                        f"mapped={lead}"
                    )

            aggregate: dict[str, float] = {}

            votes: dict[str, int] = {}

            for lead, scores in scores_by_lead.items():
                if not scores:
                    continue

                ordered = sorted(
                    scores,
                    reverse=True,
                )

                votes[lead] = len(ordered)

                # Best confidence plus a small independent-agreement bonus.
                aggregate[lead] = float(
                    min(
                        1.0,
                        ordered[0]
                        + 0.02
                        * max(
                            0,
                            len(ordered) - 1,
                        ),
                    )
                )

            if not aggregate:
                if self.verbose:
                    print("[LeadOCR:aV-rescue] no aVR/aVL/aVF recovered for " f"{candidate.text!r}")
                continue

            ranking = sorted(
                aggregate.items(),
                key=lambda item: (
                    votes.get(
                        item[0],
                        0,
                    ),
                    item[1],
                ),
                reverse=True,
            )

            best_lead, best_score = ranking[0]

            best_votes = votes.get(
                best_lead,
                0,
            )

            if len(ranking) > 1:
                second_lead, second_score = ranking[1]

                second_votes = votes.get(
                    second_lead,
                    0,
                )
            else:
                second_score = -1.0
                second_votes = 0

            repeated_agreement = best_votes >= 2 and best_votes > second_votes

            decisive_single = (
                best_votes >= 1
                and best_score
                >= max(
                    0.90,
                    self.av_rescue_min_recognition_confidence,
                )
                and (second_score < 0.0 or (best_score - second_score) >= self.av_rescue_min_margin)
            )

            if not (repeated_agreement or decisive_single):
                if self.verbose:
                    print(
                        "[LeadOCR:aV-rescue] ambiguous recognition-only "
                        f"decision: aggregate={aggregate}, votes={votes}"
                    )
                continue

            if not self._reasonable_lead_box(
                candidate,
                lead=best_lead,
                image_width=image_width,
                image_height=image_height,
            ):
                continue

            rescued_detection = OCRDetection(
                text=best_lead,
                confidence=float(
                    np.clip(
                        best_score,
                        0.0,
                        1.0,
                    )
                ),
                bbox=candidate.bbox,
                x=candidate.x,
                y=candidate.y,
                width=candidate.width,
                height=candidate.height,
                pass_name="av_rescue_rec",
                tile_bbox=candidate.tile_bbox,
            )

            rescued.append(rescued_detection)

            if self.verbose:
                print(
                    "[LeadOCR:aV-rescue] RECOVERED "
                    f"{candidate.text!r} -> {best_lead} "
                    f"score={best_score:.3f}, votes={best_votes}"
                )

        return rescued

    def _extract_lead_observations(
        self,
        detections: list[OCRDetection],
        *,
        image_width: int,
        image_height: int,
    ) -> list[LeadObservation]:
        observations: list[LeadObservation] = []

        for detection in detections:
            if detection.confidence < self.min_lead_confidence:
                continue

            lead, mapping_type = map_text_to_lead(detection.text)
            if lead is None or mapping_type is None:
                continue

            if not self._reasonable_lead_box(
                detection,
                lead=lead,
                image_width=image_width,
                image_height=image_height,
            ):
                if self.verbose:
                    print(
                        f"[LeadOCR] reject tiny/implausible {lead} "
                        f"raw={detection.text!r} conf={detection.confidence:.3f} "
                        f"size={detection.width:.1f}x{detection.height:.1f}"
                    )
                continue

            observations.append(
                LeadObservation(
                    lead=lead,
                    x=detection.x,
                    y=detection.y,
                    bbox=detection.bbox,
                    confidence=detection.confidence,
                    raw_text=detection.text,
                    mapping_type=mapping_type,
                    pass_name=detection.pass_name,
                )
            )

        return observations

    def _deduplicate_lead_observations(
        self,
        observations: list[LeadObservation],
        *,
        distance_threshold: float,
    ) -> list[LeadObservation]:
        """
        Merge only nearby copies of the same canonical lead.

        Exact mappings beat aliases, then confidence breaks ties. Distant
        occurrences of the same lead are preserved.
        """

        def quality(obs: LeadObservation) -> tuple[int, float]:
            degrid_bonus = 0.08 if obs.pass_name.startswith("degrid_") else 0.0
            return (
                1 if obs.mapping_type == "exact" else 0,
                obs.confidence + degrid_bonus,
            )

        kept: list[LeadObservation] = []

        for candidate in sorted(observations, key=quality, reverse=True):
            duplicate = False

            for existing in kept:
                if candidate.lead != existing.lead:
                    continue

                if (
                    self._distance(
                        candidate.x,
                        candidate.y,
                        existing.x,
                        existing.y,
                    )
                    <= distance_threshold
                ):
                    duplicate = True
                    break

            if not duplicate:
                kept.append(candidate)

        return kept

    # Debug visualization

    @staticmethod
    def _draw_lead_observations(
        image_bgr: npt.NDArray[np.uint8],
        observations: list[LeadObservation],
        output_path: Path,
    ) -> None:
        canvas = image_bgr.copy()

        for obs in observations:
            x1, y1, x2, y2 = [int(round(v)) for v in obs.bbox]

            cv2.rectangle(
                canvas,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2,
            )

            label = f"{obs.lead} {obs.confidence:.2f}"
            if obs.mapping_type != "exact":
                label += " [alias]"

            cv2.putText(
                canvas,
                label,
                (x1, max(18, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

        cv2.imwrite(str(output_path), canvas)

    @staticmethod
    def _draw_raw_detections(
        image_bgr: npt.NDArray[np.uint8],
        detections: list[OCRDetection],
        output_path: Path,
        *,
        min_confidence: float,
    ) -> None:
        canvas = image_bgr.copy()

        for det in detections:
            if det.confidence < min_confidence:
                continue

            x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]

            cv2.rectangle(
                canvas,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                1,
            )

            cv2.putText(
                canvas,
                f"{det.text} {det.confidence:.2f}",
                (x1, max(15, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

        cv2.imwrite(str(output_path), canvas)


# Worker + standalone testing CLI


def _print_observations(observations: list[LeadObservation]) -> None:
    print()
    print("=" * 100)
    print("ECG LEAD LABEL OCCURRENCES")
    print("=" * 100)

    if not observations:
        print("No accepted ECG lead labels were detected.")
        return

    for i, obs in enumerate(observations, start=1):
        print(
            f"{i:02d}. lead={obs.lead:4} raw={obs.raw_text!r:8} "
            f"conf={obs.confidence:.4f} mapping={obs.mapping_type:5} "
            f"center=({obs.x:.1f}, {obs.y:.1f}) "
            f"bbox={obs.bbox} pass={obs.pass_name}"
        )


def _emit_worker_message(payload: dict[str, Any]) -> None:
    print(
        WORKER_PROTOCOL_PREFIX + json.dumps(payload, ensure_ascii=False),
        flush=True,
    )


def _pass_config_from_dict(value: dict[str, Any]) -> OCRPassConfig:
    return OCRPassConfig(
        name=str(value["name"]),
        tile_width=int(value["tile_width"]),
        tile_height=int(value["tile_height"]),
        overlap=int(value["overlap"]),
    )


def _run_worker_loop(config_path: str | Path) -> None:
    """
    Persistent OCR worker entry point.

    It initializes PaddleOCR exactly once, then accepts JSON-line requests on
    stdin. The parent OpenECG process communicates through temporary PNG/JSON
    files so Paddle and Torch never share one process.
    """

    try:
        with Path(config_path).open(
            "r",
            encoding="utf-8",
        ) as file:
            config = json.load(file)

        config["main_pass"] = _pass_config_from_dict(config["main_pass"])
        config["fine_pass"] = _pass_config_from_dict(config["fine_pass"])
        config["execution_mode"] = "local"

        detector = LeadOCR(**config)

        _emit_worker_message(
            {
                "type": "ready",
                "pid": os.getpid(),
            }
        )

    except Exception:
        _emit_worker_message(
            {
                "type": "startup_error",
                "error": traceback.format_exc(),
                "python_executable": sys.executable,
                "python_prefix": sys.prefix,
            }
        )
        return

    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue

        try:
            request = json.loads(raw_line)
        except json.JSONDecodeError:
            continue

        request_type = request.get("type")

        if request_type == "shutdown":
            break

        if request_type != "detect":
            continue

        request_id = str(request.get("id", ""))

        try:
            image_path = Path(request["image_path"])
            result_path = Path(request["result_path"])

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_COLOR,
            )
            if image is None:
                raise RuntimeError(f"Could not read worker image: {image_path}")

            result = detector.detect_result(image)

            result_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            with result_path.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    result.to_dict(),
                    file,
                    ensure_ascii=False,
                )

            _emit_worker_message(
                {
                    "type": "done",
                    "id": request_id,
                }
            )

        except Exception:
            _emit_worker_message(
                {
                    "type": "error",
                    "id": request_id,
                    "error": traceback.format_exc(),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Extract ECG lead labels and their positions using PP-OCRv6. "
            "No layout or rhythm identification is performed."
        )
    )

    parser.add_argument(
        "image",
        nargs="?",
        help="Input ECG image",
    )
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--output", default="results/lead_ocr")
    parser.add_argument("--det-side-len", type=int, default=640)
    parser.add_argument("--min-confidence", type=float, default=0.20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--top", type=float, default=0.0)
    parser.add_argument("--bottom", type=float, default=1.0)
    parser.add_argument("--no-fine-pass", action="store_true")
    parser.add_argument("--quiet", action="store_true")

    # Internal persistent-worker interface used by InferenceWrapper.
    parser.add_argument(
        "--worker-loop",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--worker-config",
        help=argparse.SUPPRESS,
    )

    args = parser.parse_args()

    if args.worker_loop:
        if not args.worker_config:
            raise ValueError("--worker-loop requires --worker-config")
        _run_worker_loop(args.worker_config)
        return

    if not args.image:
        parser.error("image is required unless --worker-loop is used")

    image = cv2.imread(
        args.image,
        cv2.IMREAD_COLOR,
    )
    if image is None:
        raise RuntimeError(f"Could not read image: {args.image}")

    detector = LeadOCR(
        execution_mode="local",
        device=args.device,
        det_side_len=args.det_side_len,
        min_lead_confidence=args.min_confidence,
        enable_fine_pass=not args.no_fine_pass,
        predict_batch_size=args.batch_size,
        search_top_fraction=args.top,
        search_bottom_fraction=args.bottom,
        numpy_color_order="bgr",
        verbose=not args.quiet,
    )

    result = detector.detect_result(image)
    _print_observations(result.observations)
    detector.save_debug(
        image,
        args.output,
        result=result,
    )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)
    print(
        "Observations:",
        Path(args.output) / "lead_observations.json",
    )
    print(
        "Visualization:",
        Path(args.output) / "lead_observations.jpg",
    )
    print(
        "Raw OCR:",
        Path(args.output) / "ocr_raw.json",
    )


if __name__ == "__main__":
    main()
