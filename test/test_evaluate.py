from pathlib import Path

import numpy as np
import pandas as pd
from yacs.config import CfgNode

from src.digitize import LEAD_NAMES, save_matching_cost
from src.evaluate import load_digitization_metadata
from src.evaluate import main as evaluate


def test_evaluate_nested_output_with_resolved_rhythm_leads(tmp_path: Path) -> None:
    ground_truth_dir = tmp_path / "ground_truth"
    digitized_dir = tmp_path / "digitized"
    record_dir = digitized_dir / "00001_lr-0"
    ground_truth_dir.mkdir()
    record_dir.mkdir(parents=True)

    time = np.linspace(0, 4 * np.pi, 192)
    reference = np.tile(np.sin(time)[:, None], (1, len(LEAD_NAMES)))
    prediction = reference + 0.05 * np.cos(time)[:, None]
    prediction[-24:, 1] = np.nan
    header = ",".join(LEAD_NAMES)
    np.savetxt(ground_truth_dir / "digital_signal_00001_lr.csv", reference, delimiter=",", header=header, comments="")
    np.savetxt(
        record_dir / "00001_lr-0_background_timeseries_canonical.csv",
        prediction,
        delimiter=",",
        header=header,
        comments="",
    )

    metadata_file = record_dir / "digitization_metadata.csv"
    metadata_file.write_text(
        "file_path,matching_cost,is_flipped,lead_layout\nold_record,0.2,False,standard_3x4\n", encoding="utf-8"
    )
    save_matching_cost(
        {"layout_name": "standard_3x4_with_r2", "resolved_rhythm_leads": ["II", "III"]},
        str(record_dir / "00001_lr-0_background"),
    )
    assert load_digitization_metadata(metadata_file) == {
        "old_record": ("standard_3x4", []),
        "00001_lr-0_background": ("standard_3x4_with_r2", ["II", "III"]),
    }

    results_file = tmp_path / "metrics.csv"
    evaluate(
        CfgNode(
            {
                "ground_truth_dir": str(ground_truth_dir),
                "digitized_dir": str(digitized_dir),
                "results_csv": str(results_file),
                "lead_layouts_path": "src/config/lead_layouts_all.yml",
            }
        )
    )

    result = pd.read_csv(results_file).iloc[0]
    assert result["detected_layout"] == "standard_3x4_with_r2"
    assert np.isnan(result["pearson_1"])
    assert result["pearson_3"] > 0.99
    assert result["nans_fraction_2"] == 24 / 192
    assert result["snr_c_db_2"] < result["snr_db_2"]
