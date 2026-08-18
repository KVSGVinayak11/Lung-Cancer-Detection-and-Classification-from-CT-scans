# Dataset Setup

This project uses public Kaggle CT-scan datasets. They are **not** included
in this repository — download them yourself and point the notebook's path
variables at your local copies.

## 1. Get a Kaggle API token

1. Create a Kaggle account if you don't have one.
2. Go to **Account → Settings → API → Create New Token**. This downloads
   `kaggle.json`.
3. Place it at `~/.kaggle/kaggle.json` and restrict permissions:
   ```bash
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   pip install kaggle
   ```

## 2. Download the datasets

```bash
mkdir -p data && cd data

kaggle datasets download -d raidaalotaibi/cheast-ctscan-use-data-augmentation -p ds1 --unzip
kaggle datasets download -d dishantrathi20/ct-scan-images-for-lung-cancer -p ds2 --unzip
kaggle datasets download -d adityamahimkar/iqothnccd-lung-cancer-dataset -p ds3 --unzip

# Optional (referenced but not trained in the current notebook version)
kaggle datasets download -d younesselbrag/lung-nodules-detection-dataset-annotations -p nodules --unzip
kaggle datasets download -d baoluu22022004/luna16 -p luna16 --unzip
```

## 3. Point the notebook at your data

In the notebook's **"Dataset Paths & Label Mapping"** section, update:

```python
BASE = Path('data')  # or wherever you downloaded to

DS1 = BASE / 'ds1'
DS2 = BASE / 'ds2' / 'LungcancerDataSet' / 'Data'
DS3 = BASE / 'ds3'

NODULE_DS = BASE / 'nodules' / 'ct_images'
LUNA16    = BASE / 'luna16'
```

Adjust subfolder names to match whatever the unzip produces — Kaggle
dataset internal structures occasionally change. The notebook prints a
verification block (✓ / ✗ NOT FOUND) right after these paths are defined,
so you'll immediately see if a path needs correcting.

## 4. (Optional) Pretrained EfficientNet-B3 weights

If you have a local `.pth` file for EfficientNet-B3 (e.g. downloaded
separately for an offline/Kaggle-no-internet environment), place it
anywhere under `data/` — the notebook auto-discovers any
`efficientnet_b3*.pth` file. Otherwise it falls back to
`torchvision`'s standard pretrained weights / random init as configured in
the model class.

## Running on Kaggle instead

If you'd rather run this on Kaggle directly (as it was originally
authored), create a new Kaggle Notebook, attach the three datasets above as
**Input** data sources, and upload
`notebooks/lung-cancer-detection-classification-from-ct.ipynb` — the
default paths (`/kaggle/input/datasets/...`) will work without
modification.
