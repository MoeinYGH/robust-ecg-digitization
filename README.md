# Robust ECG Image Digitization

Research code for *Robust ECG Image Digitization Through Background Segmentation, Lead Layout Identification, and Missing-Sample-Aware Evaluation* (ICBME 2026). The pipeline converts scans and photographs of ECG printouts into digital waveforms.

The project extends [Open ECG Digitizer](https://github.com/Ahus-AIM/Open-ECG-Digitizer) with three methods described in the paper.

- SAM2 isolates the ECG sheet from the background before grid and waveform extraction. [Document segmentation](src/model/document_segmenter.py)
- PaddleOCR locates printed lead labels. The pipeline matches them to predefined layouts and uses waveform similarity to identify rhythm strips. [Lead OCR](src/model/lead_ocr.py) · [Layout matching](src/model/lead_identifier.py) · [Rhythm identification](src/model/rhythm_identifier.py)
- Missing-sample-aware evaluation counts gaps inside printed lead windows as reconstruction error in the complete SNR metric. [Evaluation](src/evaluate.py)

## Results reported in the paper

The comparison used 166 synthetic ECG images generated from [PTB-XL](https://physionet.org/content/ptb-xl/) with [ECG-Image-Kit](https://github.com/alphanumericslab/ecg-image-kit) and composited onto complex backgrounds.

| Metric | Open ECG Digitizer | Proposed pipeline |
| --- | ---: | ---: |
| Pearson correlation | 0.7974 | 0.9286 |
| RMS error (µV) | 92.27 | 48.58 |
| Complete SNR (dB) | 7.45 | 12.77 |
| Missing-sample fraction | 0.017 | 0.002 |

## Installation

Use Python 3.12 and Git LFS. Run the commands from the repository root in an activated virtual environment. The default configuration uses CUDA for PyTorch and PaddleOCR. Install a PyTorch build for your platform and CUDA version. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```sh
python -m pip install -r requirements.txt
git lfs pull
```

Set up the OCR worker in a separate Conda environment. Install the GPU build of PaddlePaddle in `ecg_ocr` using the wheel for your platform and CUDA version. The verified GPU setup used PyTorch 2.6.0 with CUDA 12.4, PaddlePaddle GPU 3.3.0, and PaddleOCR 3.7.0. [PaddleOCR installation guide](https://www.paddleocr.ai/main/en/version3.x/installation.html)

```sh
conda create -n ecg_ocr python=3.12
conda run -n ecg_ocr python -m pip install "paddleocr>=3.7,<4"
```

The worker uses the `ecg_ocr` environment by default. To use a separate Python environment without Conda, set `MODEL.KWARGS.config.LEAD_OCR.KWARGS.python_executable` to its Python executable in the [inference configuration](src/config/inference_wrapper_ahus_testset.yml). The first run may download the [SAM 2.1 base checkpoint](https://docs.ultralytics.com/reference/models/sam/build/) and the OCR models. You can also place the SAM checkpoint at `weights/sam2.1_b.pt` ahead of time.

## Digitize ECG images

Place PNG or JPEG files under `data/images/`, or pass a different input directory. The digitizer mirrors input subdirectories in the output.

```sh
python -m src.digitize --config src/config/inference_wrapper_ahus_testset.yml DATA.images_path=data/images DATA.output_path=output/digitized
```

Each image produces a waveform CSV and a diagnostic PNG by default. The waveform CSV contains the 12 canonical leads in microvolts (µV) with `NaN` for unavailable samples. Each output folder also contains a `digitization_metadata.csv` with layout and rhythm-strip assignments. Set `DATA.save_mode=timeseries_only` to skip plots. Use `--verbose` for segmentation and file-processing logs.

## Evaluate digitized waveforms

Place reference CSVs in `data/ground_truth/` with names such as `digital_signal_00001_lr.csv`. The evaluator looks for outputs in a matching subdirectory such as `00001_lr-0/` or for files with that record identifier in the output root. References need a header, canonical lead order, values in microvolts, and the same sampling grid as the digitized output. The default inference configuration produces 5,000 samples per lead.

```sh
python -m src.evaluate --config evaluate.yml
```

The [evaluation configuration](evaluate.yml) writes per-record metrics to `output/evaluation_results.csv`. It uses digitization metadata to determine which portions of each lead were printed. Set `digitization_metadata_csv` in the YAML when using a separate metadata file.

## Citation and attribution

> Moein Yeganeh, [Artin Zarei](https://github.com/artinZareie), Atefe Ebrahimi, and Somayeh Afrasiabi. “Robust ECG Image Digitization Through Background Segmentation, Lead Layout Identification, and Missing-Sample-Aware Evaluation.” ICBME, 2026.

Please also cite the upstream project for its segmentation, geometric correction, and waveform extraction components. [Stenhede, Bjørnstad, and Ranjbar, *Digitizing Paper ECGs at Scale*](https://doi.org/10.1038/s41746-025-02327-1)

The repository retains the upstream [CC BY-SA 4.0 license](LICENSE).
