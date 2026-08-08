# Breast Ultrasound Segmentation and Classification

This repository presents a leakage-aware benchmark for breast ultrasound image analysis on the **Breast Ultrasound Images (BUSI)** dataset. The project studies two complementary tasks—lesion segmentation and image classification—and combines them in a dual-stage pipeline that first localizes the lesion and then predicts whether it is benign or malignant.

The main emphasis is not only model performance, but also trustworthy evaluation. Exact and near-duplicate images are grouped before splitting so that visually equivalent samples cannot appear across training, validation, and test sets.

## Highlights

- Audited the BUSI dataset with MD5 and perceptual hashing, identifying exact conflicts and extensive near-duplicate structure.
- Built cluster-grouped, class-stratified splits with zero duplicate-cluster overlap between train, validation, and test sets.
- Benchmarked 13 published or reproduced architectures across segmentation, classification, and joint learning.
- Developed an EfficientNet-B4-encoder U-Net that achieved **0.760 Dice** and **0.688 IoU** on the held-out segmentation test set.
- Developed an out-of-fold dual-stage ensemble that achieved **0.8753 macro-F1**, **0.8919 balanced accuracy**, and **0.9032 malignant recall**.
- Quantified uncertainty using five random seeds and 2,000 bootstrap resamples instead of relying on a single run.

## System Overview

![Dual-stage breast ultrasound analysis pipeline](figures/ImprovedDualStage_StrongCls_pipeline.png)

The final pipeline contains two stages:

1. **Lesion segmentation:** an ImageNet-pretrained EfficientNet-B4 encoder with a U-Net decoder predicts the lesion mask.
2. **ROI-based classification:** the predicted mask defines a lesion-centred crop, which is classified as benign or malignant by an EfficientNet-B0 ensemble.

To prevent the classifier from learning unrealistically clean segmentation outputs, training ROIs are generated from **out-of-fold (OOF) predicted masks** using five-fold cross-fitting. The final test predictions are aggregated across five random seeds.

## Dataset and Leakage-Aware Splitting

The [BUSI dataset](https://doi.org/10.1016/j.dib.2019.104863) contains 780 grayscale ultrasound images collected from 600 female patients aged 25–75:

| Class | Images | Proportion |
|---|---:|---:|
| Benign | 437 | 56% |
| Malignant | 210 | 27% |
| Normal | 133 | 17% |

### Duplicate audit

The audit revealed that conventional random image-level splitting would overestimate generalization:

- MD5 hashing identified an exact cross-class conflict: `benign (433).png` and `malignant (145).png` contain identical image data with different labels.
- Perceptual hashing with Hamming distance <= 5 identified 186 near-duplicate pairs, including 10 cross-class pairs.
- In total, 124 duplicate clusters covered 277 images—approximately **36% of BUSI**.

![Duplicate and near-duplicate examples](figures/fig09_duplicates.png)

After removing the conflicting duplicate and merging multiple masks belonging to the same lesion image, connected duplicate groups were assigned wholly to one split. Splits were class-stratified at the cluster level with seed 42.

| Task | Train | Validation | Test | Duplicate clusters crossing splits |
|---|---:|---:|---:|---:|
| Segmentation | 445 | 102 | 98 | 0 |
| Classification | 540 | 120 | 118 | 0 |

The segmentation split contains 645 lesion-bearing images over 532 clusters. The classification split contains 778 retained images over 626 clusters. Final dual-stage evaluation uses the 98-image benign/malignant test subset.

## Methods

### Segmentation benchmark

The project reproduces or evaluates the following segmentation approaches under a common split and evaluation protocol:

- U-Net
- Yap Patch-LeNet
- FCN-AlexNet
- Attention U-Net
- DeepLabV3+
- nnU-Net
- AAU-Net
- CResU-Net
- MTL-OCA segmentation branch
- Proposed EfficientNet-B4 U-Net

The proposed segmenter uses an ImageNet-pretrained EfficientNet-B4 encoder, U-Net skip connections and decoder, and 20.2 million parameters. Training experiments examine Focal-Tversky plus binary cross-entropy, test-time augmentation, and largest-connected-component post-processing.

![Segmentation predictions](figures/Improved_PretrainedUNet_EffB4_examples.png)

### Classification benchmark

Three image classifiers are trained and compared using the same leakage-aware split:

- ResNet-18
- DenseNet-121
- EfficientNet-B0

The final dual-stage classifier uses EfficientNet-B0 on lesion-centred ROIs derived from predicted masks. Additional experiments concatenate either six shape descriptors or fourteen radiomic features with the learned visual representation.

### Evaluation protocol

- All image and mask preprocessing uses a consistent 256 x 256 canvas.
- Segmentation is evaluated with Dice, IoU, precision, recall, and detection F-score.
- Classification is evaluated with macro-F1, balanced accuracy, accuracy, macro-AUC, and malignant recall.
- Final dual-stage results use five-seed ensembling and 2,000 bootstrap resamples for 95% confidence intervals.
- Results were produced with PyTorch 2.10 and CUDA 12.8 on an NVIDIA RTX 5060 Laptop GPU; the complete experiment suite required approximately six GPU hours.

## Results

### Segmentation

| Model | Dice | IoU | Precision | Recall | Detection F-score |
|---|---:|---:|---:|---:|---:|
| **Improved U-Net (EfficientNet-B4)** | **0.760** | **0.688** | **0.765** | **0.790** | **0.854** |
| DeepLabV3+ | 0.739 | 0.652 | — | — | — |
| AAU-Net | 0.730 | — | — | — | — |
| nnU-Net | 0.717 | — | — | — | — |
| CResU-Net | 0.693 | — | — | — | — |
| U-Net | 0.648 | 0.570 | — | — | — |
| Attention U-Net | 0.629 | — | — | — | — |
| MTL-OCA | 0.612 | — | — | — | — |
| FCN-AlexNet | 0.582 | — | — | — | — |
| Yap Patch-LeNet | 0.285 | — | — | — | — |

![Segmentation Dice comparison](figures/fig_seg_dice_bar.png)

The controlled ablation shows that pretrained representation learning—not the added loss or inference heuristics—accounts for the improvement:

| Configuration | Dice | Change |
|---|---:|---:|
| U-Net trained from scratch | 0.648 | — |
| + pretrained EfficientNet-B4 encoder | **0.765** | **+0.117** |
| + Focal-Tversky objective | 0.760 | -0.005 |
| + TTA and post-processing | 0.760 | +0.000 |

Focal-Tversky loss and post-processing altered the precision-recall behaviour and mask cleanliness, but did not improve overlap beyond the pretrained-encoder model.

### Whole-image classification

| Model | Macro-F1 | Balanced accuracy | Accuracy | Macro-AUC |
|---|---:|---:|---:|---:|
| **EfficientNet-B0** | **0.8277** | **0.8524** | **0.8475** | **0.9688** |
| ResNet-18 | 0.8096 | — | — | — |
| DenseNet-121 | 0.7931 | — | — | — |
| MTL-OCA | 0.7197 | — | — | — |

EfficientNet-B0 also achieved a malignant recall of 0.8065 and was selected as the classifier for the dual-stage system.

### Final dual-stage system

| Configuration | Macro-F1 | Balanced accuracy | Accuracy | Macro-AUC | Malignant recall |
|---|---:|---:|---:|---:|---:|
| **OOF masks, five-seed ensemble** | **0.8753** | **0.8919** | **0.8878** | **0.9379** | **0.9032** |
| OOF masks + shape features | 0.8753 | — | — | — | — |
| OOF masks + radiomics | 0.8629 | — | — | — | 0.8710 |

The selected ensemble obtained a per-seed macro-F1 of 0.8466 +/- 0.0108 and a bootstrapped 95% confidence interval of **[0.8000, 0.9361]**. Shape and radiomic feature variants had overlapping confidence intervals and provided no reliable improvement; ensembling was the only tested addition that consistently survived the uncertainty analysis.

![Bootstrap confidence intervals for the dual-stage variants](figures/fig_dualstage_ci.png)

## Repository Structure

```text
.
├── COMP9444_Notebook.ipynb       # End-to-end project notebook
├── EDA/                          # Dataset audit, preprocessing, and EDA outputs
├── Models/
│   ├── common/                   # Shared data loading and leakage-aware splits
│   ├── Improvement/              # EfficientNet-B4 U-Net experiments
│   ├── ImprovedDualStage/        # OOF masks and final ROI classifier
│   ├── UNet_Ronneberger2015/
│   ├── Chen-2018-DeepLab V3/
│   ├── Tan and Le-2019-EffcientNet/
│   └── ...                       # Remaining reproduced baselines
├── datasets/                     # BUSI data tracked with Git LFS
├── figures/                      # Figures used in the report and this README
├── papers/                       # Reference material
└── utils/                        # Shared utilities
```

## Setup

The repository stores large data and model artefacts with Git LFS. Install and initialize Git LFS before cloning:

```bash
git lfs install
git clone https://github.com/16ounce/Breast-Ultrasound-Segmentation-Classification.git
cd Breast-Ultrasound-Segmentation-Classification
git lfs pull
```

Create an isolated Python environment and install the principal dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision segmentation-models-pytorch \
  albumentations opencv-python numpy pandas scikit-learn scikit-image \
  scipy matplotlib seaborn pillow imagehash tqdm jupyter
```

For GPU training, install the PyTorch build appropriate for your CUDA environment by following the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Reproducing the Main Experiments

Run commands from the repository root.

### Train the improved segmenter

```bash
python Models/Improvement/train.py
```

### Generate out-of-fold segmentation masks

```bash
python Models/ImprovedDualStage/make_oof_masks.py
```

### Train the final dual-stage classifier

```bash
python Models/ImprovedDualStage/train_from_cache.py --features none --seeds 5
```

Feature-ablation variants can be run with `--features shape` or `--features radiomics`. Individual baseline folders under `Models/` contain their corresponding `model.py` and `train.py` implementations.

## Limitations

- BUSI is a small, single-source dataset, so results do not establish clinical generalization.
- Duplicate-aware splitting reduces leakage but cannot replace external validation on independent institutions and devices.
- The dual-stage evaluation covers benign and malignant lesions; normal images are included in the whole-image classification benchmark but not in lesion-ROI evaluation.
- Predictions from this repository must be treated as experimental decision-support outputs, not autonomous diagnoses.

## Reference

If you use BUSI, please cite the original dataset publication:

```bibtex
@article{al_dhabyani2020dataset,
  title   = {Dataset of Breast Ultrasound Images},
  author  = {Al-Dhabyani, Walid and Gomaa, Mohammed and Khaled, Hussien and Fahmy, Aly},
  journal = {Data in Brief},
  volume  = {28},
  pages   = {104863},
  year    = {2020},
  doi     = {10.1016/j.dib.2019.104863}
}
```
