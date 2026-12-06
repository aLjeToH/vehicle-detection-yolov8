# Vehicle Detection with YOLOv8

Real-time detection of 7 vehicle classes (bicycle, bus, car, motorbike, rickshaw, truck, van) in traffic-camera images. The model is YOLOv8n from Ultralytics, trained locally on an NVIDIA RTX 5070 in two stages: a base training run, then fine-tuning with a lower learning rate and a cosine schedule.

![Stage 1 vs Stage 2 on test images](assets/stage1_vs_stage2.jpg)
*Test images, conf = 0.4. Left: the model after stage 1. Right: after fine-tuning. The fine-tuned model finds the vans that the first model missed.*

| Metric (validation set) | Stage 1 | Stage 2 | Change |
|---|---|---|---|
| mAP50 | 0.607 | **0.660** | +0.053 |
| mAP50-95 | 0.399 | **0.438** | +0.039 |
| Precision | 0.667 | 0.649 | −0.018 |
| Recall | 0.583 | **0.665** | +0.082 |
| Train cls loss | 0.954 | **0.764** | −20% |
| Val cls loss | 1.045 | **0.931** | −11% |

## Dataset

[Vehicle Detection Dataset](https://www.kaggle.com/datasets/daudshah/vehicle-detection-dataset) on Kaggle. It is a YOLO-format export of the Roboflow project *ai-traffic-system* and is licensed under CC BY 4.0.

| Split | Images |
|---|---|
| train | 7,556 |
| valid | 1,072 |
| test | 812 |

Classes: `bicycle`, `bus`, `car`, `motorbike`, `rickshaw`, `truck`, `van`.

The dataset is not included in this repository. See [data/README.md](data/README.md) for how to download it and lay it out.

## Training process

| | Stage 1: base training | Stage 2: fine-tuning |
|---|---|---|
| Start weights | `yolov8n.pt` (COCO) | stage 1 `best.pt` |
| Epochs | 15 | 35 (50 in total) |
| Image size / batch | 640 / 32 | 640 / 32 |
| lr0 / lrf | 0.01 / 0.01 (default) | 0.001 / 0.01 |
| LR schedule | linear | cosine (`cos_lr=True`) |
| Warmup epochs | 3 | 1 |
| Wall time (RTX 5070) | ~9 min | ~20 min |

Stage 1 converges quickly but leaves room for improvement, especially in classification. Stage 2 restarts from the best checkpoint with a 10× lower learning rate and a short warmup, so the pretrained features are not disrupted. The cosine schedule anneals the LR smoothly toward the end of training. The largest gains are in recall and classification loss. Per class (normalized confusion matrix, diagonal), `van` improved from 0.32 to 0.41 and `bicycle` from 0.60 to 0.68. Vans mislabelled as `bus` dropped from 16% to 11%, and as `car` from 11% to 8%.

## Results

**Training curves**

| Stage 1 | Stage 2 |
|---|---|
| ![](assets/stage1_results.png) | ![](assets/stage2_results.png) |

**Normalized confusion matrix**

| Stage 1 | Stage 2 |
|---|---|
| ![](assets/stage1_confusion_matrix_normalized.png) | ![](assets/stage2_confusion_matrix_normalized.png) |

**Validation batch predictions**

| Stage 1 | Stage 2 |
|---|---|
| ![](assets/stage1_val_batch0_pred.jpg) | ![](assets/stage2_val_batch0_pred.jpg) |
| ![](assets/stage1_val_batch1_pred.jpg) | ![](assets/stage2_val_batch1_pred.jpg) |

On a set of 9 test images, the fine-tuned model detected 24 objects versus 20 for the stage 1 model, including 5 vans that the first model missed entirely.

## Quick start

### 1. Install

```bash
git clone https://github.com/aLjeToH/vehicle-detection-yolov8.git
cd vehicle-detection-yolov8
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
```

Install PyTorch for your GPU first ([pytorch.org/get-started](https://pytorch.org/get-started/locally/)), then install the rest:

```bash
pip install -r requirements.txt
```

> **RTX 50-series (Blackwell, sm_120):** stable PyTorch builds for older CUDA versions do not support these GPUs. Install a build for **CUDA 12.8 or newer**, for example:
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`

### 2. Download pretrained weights

Download `best.pt` (stage 2) from the [v1.0 release](https://github.com/aLjeToH/vehicle-detection-yolov8/releases/tag/v1.0):

```bash
curl -L -o best.pt https://github.com/aLjeToH/vehicle-detection-yolov8/releases/download/v1.0/best.pt
```

### 3. Predict

The source can be an image, a folder of images or a video. Annotated results are saved to `runs/predict/exp*`.

```bash
python src/predict.py --weights best.pt --source path/to/image.jpg
python src/predict.py --weights best.pt --source path/to/folder --conf 0.4
python src/predict.py --weights best.pt --source path/to/video.mp4
```

### 4. Train from scratch

```bash
# Stage 1: 15 epochs from COCO-pretrained yolov8n.pt
python src/train.py --data data/data.yaml --epochs 15 --batch 32 --device 0

# Stage 2: fine-tune the best stage-1 checkpoint for 35 more epochs
python src/finetune.py --weights runs/detect/stage1/weights/best.pt --epochs 35 --lr0 0.001
```

Run any script with `--help` to see all options. If your GPU has less memory, lower `--batch` to 16 or 8.

### 5. Export to ONNX

```bash
python src/export_onnx.py --weights best.pt --simplify
```

## Project structure

```
├── assets/            # plots and example detections used in this README
├── data/
│   ├── data.yaml      # class names and dataset paths
│   └── README.md      # dataset download instructions
├── src/
│   ├── train.py       # stage 1: base training
│   ├── finetune.py    # stage 2: fine-tuning with a cosine LR schedule
│   ├── predict.py     # inference on images, folders and videos
│   └── export_onnx.py # ONNX export
└── requirements.txt
```

## Limitations

- **Small and occluded objects.** YOLOv8n is the smallest model in the family, so distant vehicles in dense traffic and heavily occluded vehicles are often missed. Recall stays at about 0.66.
- **Van is the weakest class (0.41 on the confusion-matrix diagonal).** Vans are still confused with `car` and `bus`, which look alike from a typical traffic-camera angle, and 40% of them are missed. The dataset also labels many box trucks as `van`, which makes the class boundary blurry.
- **Dataset bias.** Many images are consecutive frames from a small number of roadside and highway cameras, with daytime light and similar viewpoints, so near-duplicate frames inflate the effective dataset size. Expect worse results on night scenes, dashcam footage or other regions. Classes such as `rickshaw` and `bicycle` have relatively few examples.
- **Short training budget.** The model was trained for 50 epochs only. Longer training, a larger model (`yolov8s/m`) or a higher input resolution would likely improve mAP.

## Future work

- C# inference with **ONNX Runtime** (`Microsoft.ML.OnnxRuntime`) for a desktop or service app, using the exported `.onnx` model.
- Try larger models and higher `imgsz` for small objects.
- Add tracking (ByteTrack / BoT-SORT) for vehicle counting on video.

## License

The code is released under the [MIT](LICENSE) license. The dataset is licensed under CC BY 4.0 by its authors.
