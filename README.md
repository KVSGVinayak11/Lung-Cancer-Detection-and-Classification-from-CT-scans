# 🫁 Lung Cancer Detection & Classification from CT Scans

A deep-learning pipeline that classifies chest CT scans into **six clinically
relevant categories** — Normal, Benign, and four malignant subtypes
(Adenocarcinoma, Large Cell Carcinoma, Squamous Cell Carcinoma, and a general
Malignant class) — using dual-output CNNs (**EfficientNet-B3** and
**ResNet50**) with a shared classification head that jointly predicts the
6-class subtype **and** a binary cancer/no-cancer flag.

The project is built around **leakage-aware, patient-grouped data splitting**
and a genuine **cross-dataset external evaluation** (train on two Kaggle
sources, test on a third from a different scanner), followed by
**EigenCAM explainability** and **TorchScript export** for deployment.

> ⚠️ **Research / educational use only.** This repository is **not** a
> medical device and must not be used for real clinical diagnosis or
> treatment decisions. See [Disclaimer](#-disclaimer).

---

## ✨ Key Features

- **Multi-source dataset merging** across 3 public CT datasets with a
  canonical 6-class label map that reconciles inconsistent folder/class
  naming conventions.
- **Leakage-aware, patient-grouped splitting** using `GroupShuffleSplit` on
  patient IDs extracted from filenames, plus an explicit **leakage audit**
  that verifies zero patient overlap between train/val/internal-test.
- **Deduplication** via MD5 content hashing (and perceptual hashing support
  via `imagehash`) to remove exact and near-duplicate images before
  splitting.
- **Genuine cross-dataset (external) evaluation**: one dataset (IQ-OTH/NCCD,
  different scanner/protocol) is held out entirely and never touched during
  training, giving an honest estimate of out-of-distribution generalization.
- **Dual-output architecture**: a shared backbone (EfficientNet-B3 or
  ResNet50) feeds a shared MLP head with two output branches — 6-class
  subtype logits and a binary malignancy logit — trained jointly.
- **Class-imbalance handling**: `WeightedRandomSampler` + inverse-frequency
  class-weighted loss with a targeted boost for the minority Benign class.
- **MixUp augmentation**, mixed-precision (AMP) training, and cosine/step LR
  scheduling.
- **Rich evaluation**: accuracy, F1 (per class), ROC-AUC for the binary
  cancer head, confusion matrices (counts + row-normalized), and a
  side-by-side model comparison (EfficientNet-B3 vs ResNet50).
- **Explainability** with **EigenCAM** (via `pytorch-grad-cam`) to visualize
  which regions of the CT scan drive each prediction.
- **Deployment-ready export**: full PyTorch checkpoints, a `TorchScript`
  trace, and a `model_config.json` manifest.

---

## 🗂️ Datasets

The notebook consumes three public Kaggle CT-scan classification datasets
(all paths are configured for a Kaggle `Input` mount and are **not**
included in this repository):

| Role | Dataset | Kaggle handle |
|---|---|---|
| Train/Val/Internal test | Chest CT-Scan (augmented) | `raidaalotaibi/cheast-ctscan-use-data-augmentation` |
| Train/Val/Internal test | CT Scan Images for Lung Cancer | `dishantrathi20/ct-scan-images-for-lung-cancer` |
| **External test** (held out, cross-dataset) | IQ-OTH/NCCD Lung Cancer Dataset | `adityamahimkar/iqothnccd-lung-cancer-dataset` |
| Reference (nodule annotations, prepared but not trained in this notebook) | Lung Nodules Detection Dataset | `younesselbrag/lung-nodules-detection-dataset-annotations` |
| Reference (external, independent) | LUNA16 | `baoluu22022004/luna16` |

**Why a held-out external dataset?** The two training datasets are
Kaggle-aggregated with heterogeneous acquisition protocols; the IQ-OTH/NCCD
set comes from a different scanner (Siemens SOMATOM) and only provides
3-class annotations (Normal / Benign / Malignant). The 6-class model
predictions are mapped down to this 3-class scheme purely for that
evaluation — see [Methodology](#-methodology) — which is the only
scientifically valid comparison given its annotation granularity, and it
directly answers "does the model generalize beyond its training
distribution?"

See [`docs/DATASET_SETUP.md`](docs/DATASET_SETUP.md) for how to download and
lay out the data locally or on Kaggle.

---

## 🧠 Methodology

1. **Config & imports** — reproducibility (fixed seed), device setup.
2. **Path & label mapping** — canonical 6-class label map covering all
   folder-naming variants across the three source datasets.
3. **Leakage-aware collection** — per-dataset collectors extract a
   patient/group ID from each filename (regex-based for augmented vs.
   original images, and for LIDC-style filenames), then deduplicate by MD5
   hash. The external dataset is deduplicated internally only, never
   cross-deduped against the training pool (to avoid biasing the external
   split).
4. **Group-based split + leakage audit** — `GroupShuffleSplit` on patient
   groups produces Train (60%) / Val (20%) / Internal Test (20%) from the
   two training datasets; a leakage audit programmatically confirms zero
   group overlap across all three splits. The third dataset is reserved
   entirely as the external test set.
5. **EDA** — class distribution plots and sample images per class.
6. **Transforms & DataLoaders** — resize to 300×300, flips, rotation, color
   jitter, affine translation, normalization (ImageNet stats), MixUp, and a
   `WeightedRandomSampler` with extra oversampling for the minority Benign
   class.
7. **Dual-output models** — `EfficientNetB3Classifier` and
   `ResNet50Classifier` share an identical head (fair comparison): a small
   MLP followed by two linear heads — 6-class subtype logits and a
   single-logit binary cancer flag.
8. **Loss, optimizer, scheduler** — weighted cross-entropy (with a Benign
   boost) for the subtype head, BCE-with-logits for the binary head, AMP
   mixed-precision training.
9. **Training loop** — joint loss (`loss_cls + loss_bin`), MixUp-aware,
   with per-epoch train/val loss & accuracy tracking and best-checkpoint
   saving.
10. **Training curves**, **internal test evaluation** (6-class, DS1+DS2
    held-out), and **external cross-dataset evaluation** (3-class,
    IQ-OTH/NCCD) — see mapping table below.
11. **Model comparison**, **confusion matrices**, and **per-class F1**
    analysis for EfficientNet-B3 vs ResNet50.
12. **EigenCAM explainability** on one representative sample per class.
13. **Export** — full checkpoints (`.pth`), TorchScript trace (`.pt`), and
    a `model_config.json` manifest.

**6-class → 3-class mapping used only for external evaluation:**

| 6-class prediction | External (3-class) label |
|---|---|
| Normal | Normal |
| Benign | Benign |
| Adenocarcinoma | Malignant |
| Large Cell Carcinoma | Malignant |
| Squamous Cell Carcinoma | Malignant |
| Malignant (general) | Malignant |

---

## 📁 Repository Structure

```
lung-cancer-ct-classification/
├── notebooks/
│   └── lung-cancer-detection-classification-from-ct.ipynb   # end-to-end pipeline
├── assets/                # generated figures land here when running locally
├── models/                # exported checkpoints / TorchScript (gitignored)
├── docs/
│   └── DATASET_SETUP.md   # how to obtain & lay out the datasets
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## ⚙️ Setup

```bash
git clone https://github.com/<your-username>/lung-cancer-ct-classification.git
cd lung-cancer-ct-classification

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended (the notebook uses AMP
mixed-precision training and two backbone comparisons). It runs fine on CPU
for small-scale experimentation, just much more slowly.

### Get the data

The datasets are **not** bundled in this repo (medical imaging data +
licensing). Download them from Kaggle and set the paths at the top of the
notebook (`BASE`, `DS1`, `DS2`, `DS3`, …) to point at your local copies.
Full instructions: [`docs/DATASET_SETUP.md`](docs/DATASET_SETUP.md).

### Run

```bash
jupyter notebook notebooks/lung-cancer-detection-classification-from-ct.ipynb
```

Run cells top-to-bottom. Section headers in the notebook mirror the
[Methodology](#-methodology) steps above, so you can jump to a specific
stage (e.g. re-run only evaluation/explainability once checkpoints exist).

---

## 📤 Outputs

Running the full notebook produces, under the working directory
(`WORKING`, default `./` or `/kaggle/working` on Kaggle):

- `class_distribution.png`, `sample_images.png` — EDA figures
- `training_curves.png` — loss/accuracy curves for both backbones
- `confusion_efficientnetb3.png`, `confusion_resnet50.png`
- `lung_cancer_efficientnetb3_final.pth`, `lung_cancer_resnet50_final.pth` —
  full checkpoints (weights + metadata: class names, image size, metrics,
  training history, split method)
- `lung_cancer_torchscript.pt` — TorchScript trace of the best model
- `model_config.json` — deployment manifest

Actual accuracy/F1/AUC numbers depend on your data split and hardware and
are therefore not hard-coded here — see the notebook's own comparison table
and confusion matrices after a run for your results.

---

## 🔍 Explainability

The notebook uses **EigenCAM** (`pytorch-grad-cam`) on the best-performing
model's final convolutional layer to generate class-activation overlays for
one sample per class, helping sanity-check that the model attends to
lesion/lung regions rather than scan borders, text, or artifacts.

---

## 🩺 Disclaimer

This project is intended for **research and educational purposes only**. It
is **not** a certified or validated diagnostic tool, has not undergone
clinical trials or regulatory review, and must not be used to make or
inform real medical decisions. Always consult a qualified healthcare
professional for diagnosis and treatment.

---

## 🙏 Acknowledgments

- IQ-OTH/NCCD Lung Cancer Dataset (Al-Yasriy et al.)
- LIDC-IDRI-derived Kaggle datasets used for training
- LUNA16 challenge dataset
- [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam) for
  EigenCAM
- PyTorch / torchvision for pretrained EfficientNet-B3 and ResNet50 weights

## 📄 License

Released under the [MIT License](LICENSE).
