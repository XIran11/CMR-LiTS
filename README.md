# CMR-LiTS

**A Causality-Inspired Framework for Multi-Scale Refined Liver Tumor Segmentation**

[中文说明](README_zh-CN.md)

CMR-LiTS combines a residual 3D U-Net with Text-guided Counterfactual Learning (TCL), Lorentz Hierarchical Semantic Learning (LHSL), lesion-aware patch bags, and Evidence-guided Candidate Decision (ECD). One implementation supports LiTS, WAW-TACE, CRLM and HCC-TACE-Seg. Train a separate model for each dataset using its own patient manifest.

The package contains the model, training objectives, and a shared entry point for data loading, training and CT inference.

## Installation

Use Python 3.10 or later and a PyTorch build appropriate for your hardware. Install the package from the repository root:

```bash
python -m pip install -e .
python -m cmr_lits --help
```

Dependencies are PyTorch, NumPy, SciPy, nibabel and OpenCLIP.

## Data preparation

Each training or calibration case contains a 3D NIfTI CT in Hounsfield units and a matching label volume with background `0`, liver `1` and tumor `2`. Images and masks must share physical coordinates and contrast phase. Assign the same `patient_id` to all scans from one patient.

Prepare a CSV manifest with these columns:

| Column | Description |
| --- | --- |
| `case_id` | Unique case or scan identifier |
| `patient_id` | Patient identifier used for split isolation |
| `image` | CT path, absolute or relative to the CSV |
| `label` | Combined segmentation label path |
| `split` | Patient-level assignment (`train`, `val`, or `test`) |

Set the variables below to your input and output paths:

```bash
MANIFEST="<patient CSV manifest path>"
TEXT_CACHE="<output CLIP text cache path>"
RUN_DIR="<experiment output directory>"
```

Use the cohort's predefined patient-level partition or a fixed 7:1:2 partition. The loader checks patient isolation. Network training uses `train` rows and ECD fitting uses `val` rows. Optional `test` rows can record held-out assignments with blank image and label paths.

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

The tumor objective follows manuscript Equations (6), (13) and (14). Voxel segmentation uses a weighted average of soft Dice losses at full, half and quarter resolution. TCL adds visual alignment, HSIC, Lorentz prototype contrast and scale alignment. LHSL uses weighted patch and case attribute supervision and the intervention loss, with a gradual contribution during early training.

The run saves its configuration and the final checkpoint for each network. Use `--config` on the first training command to override the defaults. The code estimates target spacing and the physical-size normalization range from training patients when those values are unspecified.

## Candidate calibration and prediction

With the networks fixed, fit the ECD fusion model on validation candidates:

```bash
python -m cmr_lits calibrate --manifest "$MANIFEST" --run "$RUN_DIR" --device cuda
```

One-to-one matching assigns the training labels for ECD. Fitting standardizes the segmentation, semantic and intervention scores and learns a weighted, L2-regularized logistic model. The command saves its coefficients and the configured decision thresholds in `decision.json`. Set the desired deployment thresholds in the run configuration. If validation candidates contain fewer than two label classes, prediction uses the configured tumor probability threshold.

```bash
INPUT_CT="<new CT path>"
OUTPUT_MASK="<output prediction path>"

python -m cmr_lits predict --run "$RUN_DIR" --image "$INPUT_CT" \
  --output "$OUTPUT_MASK" --device cuda
```

Prediction uses the CT and saved model/calibration artifacts without reference annotations. Output labels retain the input grid and affine and use the same `0/1/2` encoding.

## Model details

TCL subtracts a spatially gated projection along a text-derived direction aligned with detached visual prototypes. Lorentz prototype contrast uses a fixed tangent radius. Scale alignment separately maps the **unnormalized** gated foreground vectors through a bounded radial map, retaining feature magnitude. Both objectives supervise the encoder; the decoder receives the original bottleneck features.

LHSL models tumor presence with parallel focality and size branches. Patch-level and case-level supervision support coexisting lesion sizes, while presence-weighted bag aggregation connects local patches to case composition. Lesion-centered, boundary/context, off-center and liver-background sampling retain both full-tumor and selected-focus targets.

Lesion size groups use the longest side of the physical bounding box. The code uses `<30 mm` for small, `30–50 mm` for medium, and `>50 mm` for large.

## Data and code availability

Obtain datasets from their original providers and follow their access and citation requirements.

- [LiTS](https://competitions.codalab.org/competitions/17094)
- [WAW-TACE](https://doi.org/10.5281/zenodo.12741586)
- [CRLM](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/)
- [HCC-TACE-Seg](https://www.cancerimagingarchive.net/collection/hcc-tace-seg/)

## Citation

Please cite the CMR-LiTS manuscript and original datasets when using this implementation. Citation metadata is included in the repository. Source-code licensing remains to be determined.
