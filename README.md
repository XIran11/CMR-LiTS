# CMR-LiTS

**A Causality-Inspired Framework for Multi-Scale Refined Liver Tumor Segmentation**

[中文说明](README_zh-CN.md)

CMR-LiTS combines a residual 3D U-Net with Text-guided Counterfactual Learning (TCL), Lorentz Hierarchical Semantic Learning (LHSL), lesion-aware patch bags, and Evidence-guided Candidate Decision (ECD). One implementation supports LiTS, WAW-TACE, CRLM and HCC-TACE-Seg. Train a separate model for each dataset using its own patient manifest.

The code is organized into three main parts: the model and candidate decision method, training objectives, and a shared data, training and inference entry point.

## Installation

Use Python 3.10 or later and a PyTorch build appropriate for your hardware. Install the package from the repository root:

```bash
python -m pip install -e .
python -m cmr_lits --help
```

Dependencies are PyTorch, NumPy, SciPy, nibabel and OpenCLIP.

## Data preparation

Each case contains a 3D NIfTI CT in Hounsfield units and a matching label volume: background `0`, liver `1`, tumor `2`. Images and masks must share physical coordinates and contrast phase. Assign the same `patient_id` to all scans from one patient.

Prepare a CSV manifest with these columns:

| Column | Description |
| --- | --- |
| `case_id` | Unique case or scan identifier |
| `patient_id` | Patient identifier used for split isolation |
| `image` | CT path, absolute or relative to the CSV |
| `label` | Combined segmentation label path |
| `split` | Patient-level assignment: `train`, `val`, or `test` |

Set the variables below to your input and output paths:

```bash
MANIFEST="<patient CSV manifest path>"
TEXT_CACHE="<output CLIP text cache path>"
RUN_DIR="<experiment output directory>"
```

Use a fixed patient-level 7:1:2 partition, rounded to whole patients, or preserve the cohort's predefined partition. Record the assignment in the `split` column and keep it fixed across compared methods. The code checks patient isolation when loading the CSV.

Convert separate liver and tumor annotations to the combined `0/1/2` format before training.

## Training

Encode the ten fixed prompts with frozen CLIP ViT-B/16, then train liver localization and tumor segmentation:

```bash
python -m cmr_lits text --output "$TEXT_CACHE"
python -m cmr_lits train --manifest "$MANIFEST" --run "$RUN_DIR" --stage liver --device cuda
python -m cmr_lits train --manifest "$MANIFEST" --run "$RUN_DIR" --stage tumor \
  --text "$TEXT_CACHE" --device cuda
```

The text command downloads OpenAI CLIP weights when needed; `--pretrained` also accepts a local OpenCLIP-compatible ViT-B/16 weight path. The text encoder remains frozen, while the feature adapters and semantic heads are trained.

The default tumor model uses encoder widths `32/64/128/256` and a 128-dimensional auxiliary projection. Each bag contains four same-case `64 × 128 × 128` patches, with three bags per optimization batch. AdamW uses learning rate `2e-4`, weight decay `1e-4`, five warm-up epochs, and cosine decay to 1% of the base rate, for a maximum of 320 tumor-training epochs.

Default parameters are defined in the unified entry point, and the effective recipe is saved with each run. Use `--config` to supply a JSON file with parameter overrides. Target spacing and physical-size normalization are estimated from training patients only. Validation selects the saved model and segmentation threshold. Training starts from initialization; use a new run directory to train another model.

## Candidate calibration and prediction

With the networks fixed, fit ECD on validation candidates:

```bash
python -m cmr_lits calibrate --manifest "$MANIFEST" --run "$RUN_DIR" --device cuda
```

ECD combines exactly three evidence groups: segmentation confidence, hierarchical semantic consistency, and intervention responses. Standardization, weighted logistic regression, candidate thresholds and boundary settings are calibrated on validation data and fixed before testing.

```bash
TEST_OUTPUT="<test results directory>"
INPUT_CT="<new CT path>"
OUTPUT_MASK="<output prediction path>"

python -m cmr_lits evaluate --manifest "$MANIFEST" --run "$RUN_DIR" \
  --output "$TEST_OUTPUT" --device cuda
python -m cmr_lits predict --run "$RUN_DIR" --image "$INPUT_CT" \
  --output "$OUTPUT_MASK" --device cuda
```

Prediction uses the CT and saved model/calibration artifacts without reference annotations. Output labels retain the input grid and affine and use the same `0/1/2` encoding.

## Method and evaluation

TCL subtracts a spatially gated projection along a text-derived direction aligned with detached visual prototypes. Lorentz prototype contrast uses a fixed tangent radius. Scale alignment separately maps the **unnormalized** gated foreground vectors through a bounded radial map, retaining feature magnitude. Both objectives supervise the encoder; the decoder receives the original bottleneck features.

LHSL models tumor presence with parallel focality and size branches. Patch-level and case-level supervision support coexisting lesion sizes, while presence-weighted bag aggregation connects local patches to case composition. Lesion-centered, boundary/context, off-center and liver-background sampling retain both full-tumor and selected-focus targets.

Evaluation reports all-case mean Dice, size-stratified lesion Dice, pooled lesion recall/precision/F1, HD95 and ASSD. Lesions use 3D six-connectivity. Size is the maximum physical bounding-box side: small `<30 mm`, medium `30–50 mm`, and large `>50 mm`. Matching is one to one; missed reference lesions receive zero size Dice. Surface distances use physical boundary-to-boundary measurements. One-sided empty surface distances are undefined and reported with valid-case counts.

## Data and code availability

This repository provides data preparation, the complete primary method, training, calibration, inference and evaluation code. Obtain datasets from their original providers and follow their access and citation requirements:

- [LiTS](https://competitions.codalab.org/competitions/17094)
- [WAW-TACE](https://doi.org/10.5281/zenodo.12741586)
- [CRLM](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/)
- [HCC-TACE-Seg](https://www.cancerimagingarchive.net/collection/hcc-tace-seg/)

Dataset images and trained segmentation weights are not distributed here. Reproduction of cohort-level results requires full training and evaluation.

## Citation

Please cite the CMR-LiTS manuscript and original datasets when using this implementation. Citation metadata is included in the repository. Source-code licensing remains to be determined.
