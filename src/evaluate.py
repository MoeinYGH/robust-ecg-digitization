import argparse
import csv
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from scipy.stats import pearsonr
from tqdm import tqdm
from yacs.config import CfgNode as CN

from src.config.default import get_cfg
from src.utils import find_config_path

logger = logging.getLogger(__name__)

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def crop_ahus_raw_timeseries(gt: npt.NDArray[Any]) -> npt.NDArray[Any]:
    if gt.shape[0] > 5000:
        return gt[:5000]
    return gt


def find_ground_truth_csvs(gt_dir: str) -> list[tuple[str, str]]:
    results: list[tuple[str, str]] = []

    if not os.path.isdir(gt_dir):
        return results

    for fname in os.listdir(gt_dir):
        if fname.startswith("digital_signal_") and fname.endswith(".csv"):
            base_name = fname[len("digital_signal_") : -len(".csv")]
            folder_name_to_match = f"{base_name}-0"
            full_path = os.path.join(gt_dir, fname)
            results.append((folder_name_to_match, full_path))

    return results


def find_digitized_csv(gt_folder: str) -> dict[str, str]:
    results: dict[str, str] = {}
    if not os.path.isdir(gt_folder):
        return results
    for fname in os.listdir(gt_folder):
        if fname.endswith("_timeseries_canonical.csv"):
            stem = fname[: -len("_timeseries_canonical.csv")]
            results[stem] = os.path.join(gt_folder, fname)
    return results


def load_signal_csv(path: str) -> npt.NDArray[Any]:
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    if data.ndim == 1:
        data = data[None, :]
    return data.T if data.shape[0] < data.shape[1] else data  # (samples, leads)


def load_lead_layouts(config_path: str) -> dict[str, Any]:
    """Load the digitizer's layout definitions for active-window masking."""
    with open(config_path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_digitization_metadata(metadata_path: Path) -> dict[str, tuple[str, list[str]]]:
    """Read detected layouts and resolved rhythm leads by output file stem."""
    if not metadata_path.is_file():
        return {}

    metadata = {}
    with metadata_path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            file_stem = row.get("file_path")
            layout = row.get("lead_layout")
            if not file_stem or not layout:
                continue
            rhythm_names = row.get("resolved_rhythm_leads") or ""
            rhythms = [name.strip() for name in rhythm_names.replace(",", ";").split(";")]
            metadata[file_stem] = (layout, rhythms if rhythm_names else [])
    return metadata


def build_active_window_mask(
    layout_name: str,
    layouts: dict[str, Any],
    n_leads: int,
    n_samples: int,
    resolved_rhythm_leads: list[str] | None = None,
) -> npt.NDArray[np.bool_] | None:
    """Mark printed samples in canonical lead order.

    Main-grid columns occupy equal time intervals. A named or resolved rhythm
    strip activates the whole lead. An unknown layout returns None.
    """
    if layout_name not in layouts:
        return None

    layout_def = layouts[layout_name]
    cols = layout_def["layout"]["cols"]
    leads_grid = layout_def["leads"]
    rhythm_leads = layout_def.get("rhythm_leads", [])

    if isinstance(leads_grid[0], list):
        position_entries = []
        for row in leads_grid:
            for col_idx, lead_name in enumerate(row):
                position_entries.append((lead_name, col_idx))
    else:
        position_entries = [(lead_name, 0) for lead_name in leads_grid]

    mask = np.zeros((n_leads, n_samples), dtype=bool)
    col_width = n_samples / cols if cols > 0 else n_samples
    lead_indices = {name: index for index, name in enumerate(LEAD_NAMES[:n_leads])}

    for lead_name, col_idx in position_entries:
        # Cabrera layouts may mark the polarity of a canonical lead.
        clean_name = lead_name.lstrip("-")
        if clean_name not in lead_indices:
            continue
        canon_idx = lead_indices[clean_name]
        start = int(round(col_idx * col_width))
        end = int(round((col_idx + 1) * col_width))
        mask[canon_idx, start:end] = True

    wildcard_position = 0
    for rhythm_entry in rhythm_leads:
        if rhythm_entry == "Any":
            if resolved_rhythm_leads is not None and wildcard_position < len(resolved_rhythm_leads):
                resolved_name = resolved_rhythm_leads[wildcard_position]
                clean_name = str(resolved_name).lstrip("-")
                if clean_name in lead_indices:
                    canon_idx = lead_indices[clean_name]
                    mask[canon_idx, :] = True
            wildcard_position += 1
            continue
        clean_name = str(rhythm_entry).lstrip("-")
        if clean_name not in lead_indices:
            continue
        mask[lead_indices[clean_name], :] = True

    return mask


def compute_dtw_metric(gt_valid: npt.NDArray[Any], pred_valid: npt.NDArray[Any]) -> float:
    gt_2d = gt_valid.reshape(-1, 1)
    pred_2d = pred_valid.reshape(-1, 1)
    distance, path = fastdtw(gt_2d, pred_2d, dist=euclidean)
    return float(distance / len(path))


def compute_metrics(
    gt: npt.NDArray[Any],
    pred: npt.NDArray[Any],
    n_translations: int = 0,
    active_window_mask: npt.NDArray[np.bool_] | None = None,
    min_valid_samples: int = 100,
) -> dict[str, list[float]]:
    """Score each lead over its printed window or the full trace.

    Quality metrics require at least `min_valid_samples` non-NaN pairs.
    """
    gt = crop_ahus_raw_timeseries(gt)
    gt, pred = gt.T, pred.T  # (leads, samples)

    n_leads, n_samples = gt.shape

    if active_window_mask is not None:
        gt_masked = np.where(active_window_mask[:n_leads, :n_samples], gt, np.nan)
    else:
        gt_masked = gt

    metrics: dict[str, list[float]] = {
        "pearson": [],
        "rms": [],
        "snr_db": [],
        "snr_c_db": [],
        "shift": [],
        "nans_fraction": [],
        "dtw": [],
    }

    max_shift = n_translations // 2
    min_shift = -n_translations // 2
    shifts = [0] if n_translations <= 1 else np.arange(min_shift, max_shift + 1).tolist()

    for lead in range(n_leads):
        best_snr = -np.inf
        best_metrics = {
            "pearson": np.nan,
            "rms": np.nan,
            "snr_db": np.nan,
            "snr_c_db": np.nan,
            "shift": 0,
            "nans_fraction": np.nan,
        }

        for shift in shifts:
            if shift == 0:
                gt_aligned = gt_masked[lead]
                pred_shifted = pred[lead]
            elif shift > 0:
                gt_aligned = gt_masked[lead][shift:]
                pred_shifted = pred[lead][:-shift]
            else:
                gt_aligned = gt_masked[lead][:shift]
                pred_shifted = pred[lead][-shift:]

            valid_gt_mask = ~np.isnan(gt_aligned)
            if not np.any(valid_gt_mask):
                continue

            valid_mask = valid_gt_mask & ~np.isnan(pred_shifted)
            missing_mask = valid_gt_mask & np.isnan(pred_shifted)
            n_valid = int(np.sum(valid_mask))

            nans_fraction_this_shift = float(np.mean(np.isnan(pred_shifted[valid_gt_mask])))

            if n_valid < min_valid_samples:
                pearson = np.nan
                rms = np.nan
                snr_db = np.nan
                snr_c_db = np.nan
            else:
                gt_valid = gt_aligned[valid_mask]
                pred_valid = pred_shifted[valid_mask]

                gt_valid_centered = gt_valid - np.mean(gt_valid)
                pred_valid_centered = pred_valid - np.mean(pred_valid)

                try:
                    pearson = pearsonr(gt_valid_centered, pred_valid_centered)[0]
                except Exception:
                    pearson = np.nan

                rms = float(np.sqrt(np.mean((gt_valid_centered - pred_valid_centered) ** 2)))
                power_signal_valid = float(np.mean(gt_valid_centered**2))
                power_noise_valid = float(np.mean((gt_valid_centered - pred_valid_centered) ** 2))
                snr_db = 10 * np.log10(power_signal_valid / power_noise_valid) if power_noise_valid > 0 else np.nan

                # SNR_c treats missing predictions as a flat baseline, so their reference energy counts as error.
                gt_mean_active = np.mean(gt_aligned[valid_gt_mask])
                gt_centered_full = gt_aligned - gt_mean_active

                p_signal = float(np.mean(gt_centered_full[valid_gt_mask] ** 2))
                err_valid = float(np.sum((gt_centered_full[valid_mask] - pred_valid_centered) ** 2))
                err_missing = float(np.sum(gt_centered_full[missing_mask] ** 2))

                total_gt_samples = int(np.sum(valid_gt_mask))
                p_noise = float((err_valid + err_missing) / total_gt_samples)

                snr_c_db = 10 * np.log10(p_signal / p_noise) if p_noise > 0 else np.nan

            current_snr_for_selection = snr_db if not np.isnan(snr_db) else -np.inf
            if best_snr < current_snr_for_selection:
                best_snr = current_snr_for_selection
                best_metrics = {
                    "pearson": pearson,
                    "rms": rms,
                    "snr_db": snr_db,
                    "snr_c_db": snr_c_db,
                    "shift": shift,
                    "nans_fraction": nans_fraction_this_shift,
                }

        mask_zero = ~np.isnan(gt_masked[lead]) & ~np.isnan(pred[lead])
        n_valid_zero = int(np.sum(mask_zero))
        if n_valid_zero >= min_valid_samples:
            gt_valid_zero = gt_masked[lead][mask_zero] - np.mean(gt_masked[lead][mask_zero])
            pred_valid_zero = pred[lead][mask_zero] - np.mean(pred[lead][mask_zero])
            try:
                dtw_dist = compute_dtw_metric(gt_valid_zero, pred_valid_zero)
            except Exception:
                dtw_dist = np.nan
        else:
            dtw_dist = np.nan

        metrics["pearson"].append(best_metrics["pearson"])
        metrics["rms"].append(best_metrics["rms"])
        metrics["snr_db"].append(best_metrics["snr_db"])
        metrics["snr_c_db"].append(best_metrics["snr_c_db"])
        metrics["shift"].append(best_metrics["shift"])
        metrics["nans_fraction"].append(best_metrics["nans_fraction"])
        metrics["dtw"].append(dtw_dist)

    return metrics


def main(cfg: CN) -> None:
    digitized_dir: str = cfg["digitized_dir"]
    ground_truth_dir: str = cfg["ground_truth_dir"]
    results_csv: str = cfg["results_csv"]
    n_translations: int = cfg.get("shift_steps", 0)
    lead_layouts_path: str | None = cfg.get("lead_layouts_path", None)
    metadata_csv_path: str | None = cfg.get("digitization_metadata_csv", None)

    layouts: dict[str, Any] = {}
    if lead_layouts_path is not None and os.path.isfile(lead_layouts_path):
        layouts = load_lead_layouts(lead_layouts_path)
    else:
        print(
            "WARNING: lead_layouts_path not set or not found -- active-window masking "
            "will be DISABLED (metrics computed over the full unmasked signal, legacy "
            "behavior). Set `lead_layouts_path` in the evaluate config to enable it."
        )

    root_metadata = load_digitization_metadata(Path(digitized_dir) / "digitization_metadata.csv")
    explicit_metadata = load_digitization_metadata(Path(metadata_csv_path)) if metadata_csv_path else {}

    gt_files = find_ground_truth_csvs(ground_truth_dir)
    if not gt_files:
        print("No ground truth files found.")
        return

    print(f"Found {len(gt_files)} ground truth records. Matching with digitized CSVs...")
    results: list[dict[str, Any]] = []
    n_unmasked_fallback = 0

    for folder, gt_csv in tqdm(gt_files):
        digitized_folder = os.path.join(digitized_dir, folder)
        digitized_csvs = find_digitized_csv(digitized_folder)

        if not digitized_csvs and os.path.isdir(digitized_dir):
            base_stem = folder
            for fname in os.listdir(digitized_dir):
                if base_stem in fname and fname.endswith("_timeseries_canonical.csv"):
                    stem = fname[: -len("_timeseries_canonical.csv")]
                    digitized_csvs[stem] = os.path.join(digitized_dir, fname)

        if not digitized_csvs:
            continue

        gt_signal = crop_ahus_raw_timeseries(load_signal_csv(gt_csv))
        folder_metadata = load_digitization_metadata(Path(digitized_folder) / "digitization_metadata.csv")
        for stem, digitized_csv in digitized_csvs.items():
            digitized_signal = load_signal_csv(digitized_csv)
            if gt_signal.shape[0] != digitized_signal.shape[0]:
                logger.warning(
                    "Skipping %s: expected %d samples to match %s, got %d.",
                    digitized_csv,
                    gt_signal.shape[0],
                    gt_csv,
                    digitized_signal.shape[0],
                )
                continue

            n_leads = min(gt_signal.shape[1], digitized_signal.shape[1])
            n_samples = gt_signal.shape[0]

            active_window_mask = None
            keys = (stem, stem.removesuffix("_background"), folder, f"{folder}_background")
            match = next(
                (
                    source[key]
                    for source in (explicit_metadata, folder_metadata, root_metadata)
                    for key in keys
                    if key in source
                ),
                None,
            )
            layout_name, resolved_rhythm_leads = match if match is not None else (None, [])
            if layout_name is not None and layouts:
                active_window_mask = build_active_window_mask(
                    layout_name,
                    layouts,
                    n_leads,
                    n_samples,
                    resolved_rhythm_leads=resolved_rhythm_leads,
                )
                if active_window_mask is None:
                    n_unmasked_fallback += 1
            else:
                n_unmasked_fallback += 1

            metrics = compute_metrics(
                gt_signal[:, :n_leads],
                digitized_signal[:, :n_leads],
                n_translations=n_translations,
                active_window_mask=active_window_mask,
            )

            row: dict[str, Any] = {
                "folder": folder,
                "gt_csv": os.path.basename(gt_csv),
                "digitized_csv": os.path.basename(digitized_csv),
                "detected_layout": layout_name if layout_name is not None else "unknown",
                **{f"pearson_{i+1}": v for i, v in enumerate(metrics["pearson"])},
                **{f"rms_{i+1}": v for i, v in enumerate(metrics["rms"])},
                **{f"snr_db_{i+1}": v for i, v in enumerate(metrics["snr_db"])},
                **{f"snr_c_db_{i+1}": v for i, v in enumerate(metrics["snr_c_db"])},
                **{f"shift_{i+1}": v for i, v in enumerate(metrics["shift"])},
                **{f"nans_fraction_{i+1}": v for i, v in enumerate(metrics["nans_fraction"])},
                **{f"dtw_{i+1}": v for i, v in enumerate(metrics["dtw"])},
            }
            results.append(row)

    if not results:
        print("Warning: No matching digitized CSV files were found!")
        return

    print(
        f"\nActive-window masking applied to {len(results) - n_unmasked_fallback}/{len(results)} files; "
        f"{n_unmasked_fallback} fell back to unmasked (unknown layout or missing metadata)."
    )

    df = pd.DataFrame(results)
    Path(results_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_csv, index=False)
    print(f"Successfully evaluated {len(results)} records! Metrics saved to {results_csv}")


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description="Evaluate digitized ECGs against ground truth.")
    argparser.add_argument(
        "--config",
        type=str,
        default="evaluate.yml",
        help="Config file name or path (searched in . and src/config/). Default: evaluate.yml",
    )

    args = argparser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    config_path = find_config_path(args.config)
    cfg = get_cfg(config_path)
    main(cfg)
