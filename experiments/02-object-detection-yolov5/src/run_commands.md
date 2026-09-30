# Run commands (tasks 7 and 8)

All commands are executed from the root of the course YOLOv5 repository, that
is the folder containing `train.py` and `detect.py`. Paths of the completed
files of this experiment use the layout of the original assignment:

* `data/voc2yolo.py`, `data/VOC.yaml`
* `models/yolov5s.yaml`, `models/common.py`
* `utils/metrics.py`
* `train.py`, `detect.py`

## 0. Prepare the data (tasks 1 and 2)

```bash
# Convert the VOC2007 annotations and write the train / val image-path txt files
python data/voc2yolo.py --voc-root . --sets train val
```

This writes `VOCdevkit/VOC2007/labels/<image_id>.txt` (one line per object:
`class_id x_center y_center width height`, all normalised) plus the image-path
lists `VOCdevkit/VOC2007/train.txt` and `VOCdevkit/VOC2007/val.txt` that
`data/VOC.yaml` points to.

## 1. Training (task 7)

```bash
python train.py --data data/VOC.yaml --cfg models/yolov5s.yaml --weights yolov5s.pt --img-size 640 --epochs 300 --device 0 --batch-size 16
```

| Flag | Value used here | Meaning |
| --- | --- | --- |
| `--data` | `data/VOC.yaml` | data set configuration written in task 2 |
| `--cfg` | `models/yolov5s.yaml` | backbone configuration completed in task 3 |
| `--weights` | `yolov5s.pt` | COCO pre-trained weights, transfer learning |
| `--img-size` | `640` | square input resolution of the network |
| `--epochs` | `300` | total number of training epochs |
| `--device` | `0` | first CUDA GPU, use `cpu` when no GPU is available |
| `--batch-size` | `16` | images per iteration, lower it if the GPU runs out of memory |

CPU-only or low-memory machines can use, for example:

```bash
python train.py --data data/VOC.yaml --cfg models/yolov5s.yaml --weights yolov5s.pt --img-size 416 --epochs 100 --device cpu --batch-size 8
```

The best checkpoint is written to `runs/train/exp/weights/best.pt`.

## 2. Inference (task 8)

```bash
python detect.py --weights runs/train/exp/weights/best.pt --imgsz 640 --source data/images --device 0 --conf-thres 0.25
```

| Flag | Value used here | Meaning |
| --- | --- | --- |
| `--weights` | `runs/train/exp/weights/best.pt` | checkpoint of the best training epoch |
| `--imgsz` | `640` | inference resolution, keep it equal to training |
| `--source` | `data/images` | test image file or folder |
| `--device` | `0` | first CUDA GPU, use `cpu` for CPU inference |
| `--conf-thres` | `0.25` | objectness/class confidence threshold |

Useful extra flags: `--iou-thres 0.45` (NMS IoU), `--classes 0 14` (keep only
selected classes), `--agnostic-nms` (class-agnostic NMS), `--max-det 1000`
(maximum boxes kept per image), `--project runs/detect --name exp`.

Visualised results are saved to `runs/detect/exp/`.

## 3. Validation only

```bash
python val.py --data data/VOC.yaml --weights runs/train/exp/weights/best.pt --img-size 640 --device 0 --batch-size 16
```

This prints the per-class precision, recall, AP@0.5 and mAP@0.5:0.95 computed
by `utils/metrics.py` (task 6).
