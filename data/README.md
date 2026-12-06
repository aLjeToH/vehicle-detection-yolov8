# Dataset

Source: [Vehicle Detection Dataset](https://www.kaggle.com/datasets/daudshah/vehicle-detection-dataset) on Kaggle. It is a YOLO-format export of the Roboflow Universe project [ai-traffic-system](https://universe.roboflow.com/object-detection-sn8ac/ai-traffic-system/dataset/1) and is licensed under **CC BY 4.0**.

9,440 images in total: 7,556 train / 1,072 valid / 812 test. There are 7 classes: `bicycle`, `bus`, `car`, `motorbike`, `rickshaw`, `truck`, `van`.

## Download

Option A: Kaggle CLI. You need an API token from your Kaggle account settings, saved to `~/.kaggle/kaggle.json`.

```bash
kaggle datasets download -d daudshah/vehicle-detection-dataset -p data/ --unzip
```

Option B: download the archive manually from the Kaggle page and extract it into `data/`.

## Expected layout

Rename or move the extracted folder so that it matches the paths in [data.yaml](data.yaml):

```
data/
├── data.yaml
└── vehicles/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── valid/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
```

Each label file uses the YOLO format: one object per line, `class_id x_center y_center width height`, with coordinates normalized to [0, 1].

`data/vehicles/` is listed in `.gitignore`, so the dataset is never committed.
