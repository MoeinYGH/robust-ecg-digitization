import argparse
import csv
import logging
import os
import random
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch
from torchvision.io import decode_image
from tqdm import tqdm
from yacs.config import CfgNode as CN

from src.config.default import get_cfg
from src.utils import find_config_path, import_class_from_path

if TYPE_CHECKING:
    from src.model.document_segmenter import DocumentSegmenter

logger = logging.getLogger(__name__)

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
METADATA_COLUMNS = ["file_path", "matching_cost", "is_flipped", "lead_layout", "resolved_rhythm_leads"]


def get_candidate_file_paths(config: CN) -> list[str]:
    candidate_filenames: list[str] = []
    for root, _, files in os.walk(config.DATA.images_path):
        for file in files:
            if file.endswith(tuple(config.DATA.image_extensions)):
                candidate_filenames.append(os.path.join(root, file))
    random.seed(42)
    random.shuffle(candidate_filenames)
    return candidate_filenames


def clear_and_prepare_output_dir(config: CN) -> None:
    output_path: str = config.DATA.output_path
    if os.path.exists(output_path):
        for root, dirs, files in os.walk(output_path, topdown=False):
            if config.DATA.get("clear_output_dir_if_exists", False):
                for name in files:
                    os.remove(os.path.join(root, name))
                for name in dirs:
                    os.rmdir(os.path.join(root, name))
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    copy_file_structure(config.DATA.images_path, output_path)


def copy_file_structure(src: str, dst: str) -> None:
    for root, _, _ in os.walk(src):
        rel_path: str = os.path.relpath(root, src)
        target_dir: str = os.path.join(dst, rel_path)
        os.makedirs(target_dir, exist_ok=True)


def decode_and_prepare_image(file_path: str, document_segmenter: "DocumentSegmenter | None" = None) -> torch.Tensor:
    image: torch.Tensor = decode_image(file_path, mode="RGB")
    C, H, W = image.shape
    if C == 1:
        image = image.expand(3, H, W)
    elif C == 4:
        image = image[:3]

    if document_segmenter is not None:
        img_np = image.permute(1, 2, 0).cpu().numpy()
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        segmented_bgr = document_segmenter(img_bgr)
        segmented_rgb = cv2.cvtColor(segmented_bgr, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(segmented_rgb).permute(2, 0, 1)

    return image.unsqueeze(0)


def canonical_from_got_values(got_values: dict[str, Any]) -> torch.Tensor | None:
    canonical: torch.Tensor | None = None
    if "signal" in got_values and isinstance(got_values["signal"], dict):
        canonical = got_values["signal"].get("canonical_lines")
    elif "canonical_lines" in got_values:
        canonical = got_values["canonical_lines"]
    return canonical


def save_timeseries_csv(canonical: torch.Tensor | None, output_basepath: str) -> None:
    if canonical is None:
        return
    data: npt.NDArray[Any] = canonical.squeeze().cpu().numpy()
    if data.ndim == 1:
        data = data[None, :]
    n_leads = data.shape[0]
    col_names = LEAD_NAMES[:n_leads]
    data = data.T
    header = ",".join(col_names)
    np.savetxt(output_basepath + "_timeseries_canonical.csv", data, delimiter=",", header=header, comments="")


def save_png_plot(got_values: dict[str, Any], canonical: torch.Tensor | None, output_basepath: str) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(20, 14))
    axs[0, 0].imshow(got_values["input_image"].squeeze().permute(1, 2, 0).cpu().numpy() * 0.999)
    source_points = got_values["source_points"]
    axs[0, 0].scatter(source_points[:, 0].cpu().numpy(), source_points[:, 1].cpu().numpy(), s=20, c="red")
    axs[0, 1].imshow(got_values["aligned"]["image"].squeeze().permute(1, 2, 0).cpu().numpy() * 0.999)
    axs[1, 0].imshow(got_values["aligned"]["signal_prob"].squeeze().cpu().numpy(), interpolation="none", vmin=0, vmax=1)
    for i in range(0, 15, 2):
        for j in range(0, 15, 2):
            xval = i * 5 / got_values["pixel_spacing_mm"]["x"]
            yval = j * 5 / got_values["pixel_spacing_mm"]["y"]
            axs[0, 1].add_patch(
                plt.Rectangle(  # type: ignore
                    (xval, yval),
                    width=5 / got_values["pixel_spacing_mm"]["x"],
                    height=5 / got_values["pixel_spacing_mm"]["y"],
                    edgecolor="red",
                    facecolor="none",
                )
            )
    if canonical is not None:
        lines: npt.NDArray[Any] = canonical.squeeze().cpu().numpy()
        lines = lines - np.linspace(0, 24_000, num=lines.shape[0])[:, None]
        axs[1, 1].plot(lines.T, linewidth=0.5)
    plt.tight_layout()
    plt.suptitle(
        got_values.get("layout_name", "") + " Layout cost: " + f'{got_values["signal"]["layout_matching_cost"]:.2f}',
        fontsize=16,
    )
    plt.savefig(output_basepath + ".png", dpi=200)
    plt.close()


def save_matching_cost(got_values: dict[str, Any], output_basepath: str) -> None:
    output_base = Path(output_basepath)
    metadata_file = output_base.with_name("digitization_metadata.csv")
    signal = got_values.get("signal", {})
    resolved_rhythms = got_values.get("resolved_rhythm_leads")
    if resolved_rhythms is None:
        resolved_rhythms = signal.get("resolved_rhythm_leads", "")
    if isinstance(resolved_rhythms, (list, tuple)):
        resolved_rhythms = ";".join(str(lead) for lead in resolved_rhythms)

    if metadata_file.is_file():
        with metadata_file.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)
            legacy_rows = list(reader) if next(reader, None) == METADATA_COLUMNS[:-1] else None
        if legacy_rows is not None:
            with TemporaryDirectory(dir=metadata_file.parent) as temp_dir:
                updated_file = Path(temp_dir) / metadata_file.name
                with updated_file.open("w", encoding="utf-8", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(METADATA_COLUMNS)
                    writer.writerows((row + [""])[: len(METADATA_COLUMNS)] for row in legacy_rows if row)
                updated_file.replace(metadata_file)

    with metadata_file.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(METADATA_COLUMNS)
        writer.writerow(
            [
                output_base.name,
                signal.get("layout_matching_cost", float("nan")),
                got_values.get("is_flipped", False),
                got_values.get("layout_name", ""),
                resolved_rhythms or "",
            ]
        )


def save_outputs(got_values: dict[str, Any], output_basepath: str, save_mode: str = "all") -> None:
    canonical = canonical_from_got_values(got_values)
    if save_mode in ["all", "timeseries_only"]:
        save_timeseries_csv(canonical, output_basepath)
    if save_mode in ["all", "png_only"]:
        save_png_plot(got_values, canonical, output_basepath)
    save_matching_cost(got_values, output_basepath)


def process_one_file(
    file_path: str,
    config: CN,
    inference_wrapper: Any,
    save_mode: str,
    document_segmenter: "DocumentSegmenter | None" = None,
) -> None:
    image = decode_and_prepare_image(file_path, document_segmenter)
    layout_should_include_substring: str | None = None
    if config.DATA.get("layout_should_include_substring") is not None:
        if "limb" in str(file_path):
            layout_should_include_substring = "limb"
        elif "precordial" in str(file_path):
            layout_should_include_substring = "precordial"

    got_values = inference_wrapper(image, layout_should_include_substring=layout_should_include_substring)

    if config.DATA.get("output_path") is not None:
        rel_path = os.path.relpath(file_path, config.DATA.images_path)
        output_file_path = os.path.join(config.DATA.output_path, rel_path)
        output_basepath = os.path.splitext(output_file_path)[0]
        os.makedirs(os.path.dirname(output_basepath), exist_ok=True)
        save_outputs(got_values, output_basepath, save_mode)


def main(config: CN) -> None:
    if not os.path.isdir(config.DATA.images_path):
        raise FileNotFoundError(f"ECG image directory does not exist: {config.DATA.images_path}")
    file_paths = get_candidate_file_paths(config)
    include_list = config.DATA.get("path_should_include", [])
    file_paths = [path for path in file_paths if not include_list or any(part in path for part in include_list)]
    if not file_paths:
        raise ValueError(f"No matching ECG images found in {config.DATA.images_path}")

    inference_wrapper_class = import_class_from_path(config.MODEL.class_path)
    inference_wrapper = inference_wrapper_class(**config.MODEL.KWARGS)
    save_mode: str = getattr(config.DATA, "save_mode", "all")

    document_segmenter = None
    if config.DATA.get("apply_document_segmentation", False):
        from src.model.document_segmenter import DocumentSegmenter

        document_segmenter = DocumentSegmenter(weight_path=config.DATA.get("sam2_weight_path", "sam2.1_b.pt"))
    if config.DATA.get("output_path") is not None:
        clear_and_prepare_output_dir(config)

    for file_path in tqdm(file_paths, desc="Digitizing ECGs", unit="image"):
        try:
            process_one_file(file_path, config, inference_wrapper, save_mode, document_segmenter)
        except Exception as error:
            logger.error("Could not digitize %s: %s", file_path, error)
            logger.debug("Digitization error", exc_info=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Digitize ECGs and save output.")
    parser.add_argument(
        "--config",
        type=str,
        default="inference_wrapper_ahus_testset.yml",
        help="Config file name or path (searched in . and src/config/)",
    )
    parser.add_argument("--verbose", action="store_true", help="Show diagnostic messages.")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Override config options like A.B.C=123 or DATA.save_mode='png_only' (spaces require quotes).",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s: %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    config_path = find_config_path(args.config)
    cfg = get_cfg(config_path)

    if args.overrides:
        kv_list: list[str] = []
        for ov in args.overrides:
            if "=" not in ov:
                raise ValueError(f"Malformed override '{ov}'. Use KEY=VALUE (e.g., MODEL.device='cuda:0').")
            k, v = ov.split("=", 1)

            node = cfg
            key_parts = k.split(".")
            exists = True
            for part in key_parts[:-1]:
                if isinstance(node, CN) and part in node:
                    node = node[part]
                else:
                    exists = False
                    break
            if not exists or not isinstance(node, CN) or key_parts[-1] not in node:
                warnings.warn(f"Config key '{k}' not found in loaded config. Override skipped.", stacklevel=1)
                continue

            kv_list.extend([k, v])

        if kv_list:
            cfg.merge_from_list(kv_list)

    main(cfg)
