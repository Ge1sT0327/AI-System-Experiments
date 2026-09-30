# Object Detection with YOLOv5 on VOC2007

# 基于 YOLOv5 的 VOC2007 目标检测

> A complete solution of tasks 1-8 of the object detection experiment: VOC annotation conversion, data configuration, YOLOv5s backbone, the Conv module, the optimizer, the per-class AP metric, training and inference with NMS and visualisation.

> 本实验完整实现了目标检测实验的任务 1-8：VOC 标注格式转换、数据配置、YOLOv5s 骨干网络、Conv 模块、优化器、各类别 AP 指标、模型训练以及带 NMS 与可视化的推理。

## 1. Objective / 实验目的

The goal of this experiment is to build an end-to-end object detection pipeline with YOLOv5 on the PASCAL VOC2007 dataset. Starting from the raw VOCdevkit folder, we normalise the annotations into the YOLO format, describe the dataset and the backbone network with configuration files, implement the basic convolution block of the network, construct the three-group optimizer used by YOLOv5, implement the per-class average precision metric, fine-tune a COCO pre-trained YOLOv5s model on the 20 VOC classes, and finally run inference on test images with non-maximum suppression and draw the detection results for visualisation. Through these eight tasks we learn how training data is prepared, how a detector is configured and trained, and how detection output is post-processed.

本实验的目标是在 PASCAL VOC2007 数据集上，用 YOLOv5 搭建一套完整的目标检测流程。我们从原始的 VOCdevkit 目录出发，把标注转换成 YOLO 格式，用配置文件描述数据集与骨干网络，实现网络的基础卷积模块，构建 YOLOv5 使用的三组参数优化器，实现各类别平均精度指标，在 20 个 VOC 类别上微调 COCO 预训练的 YOLOv5s 模型，最后对测试图片做带非极大值抑制的推理并把检测结果绘制出来。通过这八个任务，掌握训练数据准备、检测模型配置与训练以及检测结果后处理的完整方法。

## 2. Background & Theory / 背景与原理

YOLOv5 is a single-stage anchor-based detector. The input image is resized and padded to a square (letterbox), and the backbone produces feature maps at three strides, P3/8, P4/16 and P5/32. Each grid cell of those feature maps predicts a fixed number of anchors, and each prediction contains four box offsets, one objectness score and one score per class, so the raw output of the network is a tensor of shape `(batch, num_boxes, 5 + nc)` where `num_boxes = h/32·w/32 + h/16·w/16 + h/8·w/8`. The box part is encoded as the centre coordinates and the width/height (`xywh`) relative to the grid cell.

The backbone is a stack of `Focus`, `Conv`, `C3` and `SPP` blocks. `Focus` slices the image into four sub-sampled views and concatenates them along the channel dimension, halving the resolution without losing information. `Conv` is a plain `Conv2d + BatchNorm2d + SiLU` block with `bias=False`, since the following batch-normalisation layer already supplies a learnable bias. `C3` stacks bottleneck residual blocks, and `SPP` pools the deepest feature map with kernels 5, 9 and 13 to enlarge the receptive field.

Because the raw output contains many overlapping boxes, non-maximum suppression (NMS) is applied at inference time. NMS sorts the candidates by confidence, keeps the best one, removes every remaining box whose IoU with it exceeds a threshold, and repeats. The result of NMS is a list with one tensor per image, each of shape `(num_boxes, 6)` holding `x1, y1, x2, y2, confidence, class`. The quality of the detector is measured by the mean average precision over classes at IoU 0.5 (mAP@0.5) and averaged over IoU 0.5:0.05:0.95 (mAP@0.5:0.95).

YOLOv5 是一种基于锚框的单阶段检测器。输入图像先经过缩放与填充（letterbox）变成方形，骨干网络在 P3/8、P4/16、P5/32 三个下采样倍率上输出特征图。特征图的每个网格预测固定数量的锚框，每个预测包含四个框偏移量、一个目标置信度和每个类别一个分数，因此网络原始输出是形状为 `(batch, num_boxes, 5 + nc)` 的张量，其中 `num_boxes = h/32·w/32 + h/16·w/16 + h/8·w/8`，框的部分用相对于网格中心的中心点坐标与宽高（`xywh`）表示。

骨干网络由 `Focus`、`Conv`、`C3`、`SPP` 模块堆叠而成。`Focus` 把图像切成四份下采样视图并在通道维拼接，在几乎不丢信息的前提下把分辨率减半。`Conv` 就是 `Conv2d + BatchNorm2d + SiLU` 的组合，并且 `bias=False`，因为紧随其后的批归一化层本身带有可学习的偏置。`C3` 堆叠瓶颈残差块，`SPP` 用 5、9、13 三种核尺寸对最深层特征做池化以扩大感受野。

由于原始输出中存在大量重叠框，推理阶段需要做非极大值抑制（NMS）。NMS 按置信度排序，保留得分最高的框，删除与之 IoU 超过阈值的其余框，如此循环。NMS 的输出是一个列表，每张图片对应一个形状为 `(num_boxes, 6)` 的张量，内容为 `x1, y1, x2, y2, confidence, class`。检测器的精度用各类别在 IoU 0.5 下的平均精度均值（mAP@0.5）以及在 IoU 0.5:0.05:0.95 上取平均的 mAP@0.5:0.95 来衡量。

## 3. Environment / 实验环境

| Item | Value |
| --- | --- |
| OS | Windows 10 / Ubuntu 18.04 or newer |
| Python | 3.8 or newer |
| PyTorch / TorchVision | 1.7.0+ / 0.8.1+ |
| CUDA | 10.2 or 11.x (GPU training), CPU inference also supported |
| OpenCV | 4.1.2+ |
| NumPy / PyYAML | 1.18.5+ / 5.3.1+ |
| Matplotlib | 3.2.2+ (for PR curves) |
| Dataset | PASCAL VOC2007, 5011 train+val images, 20 classes, 12608 objects |

Install the dependencies with `pip install -r requirements.txt`. Training the full 300 epochs on VOC2007 is recommended on a single GPU with at least 6 GB of memory; a `--batch-size` of 8 and `--img-size` of 416 is a practical CPU/low-memory fallback.

| 项目 | 取值 |
| --- | --- |
| 操作系统 | Windows 10 / Ubuntu 18.04 及以上 |
| Python | 3.8 及以上 |
| PyTorch / TorchVision | 1.7.0+ / 0.8.1+ |
| CUDA | 10.2 或 11.x（GPU 训练），也支持 CPU 推理 |
| OpenCV | 4.1.2+ |
| NumPy / PyYAML | 1.18.5+ / 5.3.1+ |
| Matplotlib | 3.2.2+（用于绘制 PR 曲线） |
| 数据集 | PASCAL VOC2007，训练验证共 5011 张图片，20 类，12608 个标注目标 |

使用 `pip install -r requirements.txt` 安装依赖。完整训练 300 轮建议使用显存不小于 6 GB 的单卡 GPU；在只有 CPU 或显存较小的环境下，可用 `--batch-size 8` 与 `--img-size 416` 作为折中方案。

## 4. Task List / 任务清单

| 任务 | English | 中文 |
| --- | --- | --- |
| 1 | Convert VOC XML annotations `(xmin, ymin, xmax, ymax)` to normalised YOLO `(x, y, w, h)`, map class names to indices and write the train/val image-path txt files (`voc2yolo.py`) | 把 VOC XML 标注框的左上/右下角坐标转换为归一化的中心点与宽高，把类别名映射为类别序号，并生成训练集/验证集图像路径 txt 文件 |
| 2 | Write `VOC.yaml`: dataset root, train/val lists, `nc` and the 20 class names | 编写 `VOC.yaml`：数据集根目录、训练集/验证集列表、类别数与 20 个类别名称 |
| 3 | Write `yolov5s.yaml`: the backbone `Focus, Conv, C3, Conv, C3, Conv, C3, Conv, SPP, C3` and `nc` | 编写 `yolov5s.yaml`：骨干网络 `Focus, Conv, C3, Conv, C3, Conv, C3, Conv, SPP, C3` 与类别数 |
| 4 | Implement the `Conv` module: `Conv2d + BatchNorm2d + SiLU` with `autopad()` and the correct forward order | 实现 `Conv` 模块：`Conv2d + BatchNorm2d + SiLU`，包含 `autopad()` 与正确的前向顺序 |
| 5 | Build the three parameter groups (g0 bn, g1 weights with decay, g2 bias) and construct SGD/Adam plus two `add_param_group` calls | 构造三个参数组（g0 批归一化、g1 带权重衰减的一般权重、g2 偏置），并构建 SGD/Adam 及两次 `add_param_group` 调用 |
| 6 | Implement `ap_per_class(...)`: recall = tpc/(tpc+fpc), precision = tpc/(tpc+fpc), AP per class and mAP@0.5 with a `smooth()` helper | 实现 `ap_per_class(...)`：召回率与精确率计算、各类别 AP 与 mAP@0.5，并提供 `smooth()` 平滑函数 |
| 7 | Set the hyper-parameters and train the detector with `train.py` | 设置超参数，使用 `train.py` 开始训练目标检测模型 |
| 8 | Run inference on test images: numpy to tensor, `/255`, forward, NMS, `xywh` to `xyxy`, draw boxes and save the result | 对测试图片推理：numpy 转张量、`/255` 归一化、前向传播、NMS、`xywh` 转 `xyxy`、绘制检测框并保存结果图 |

## 5. Code Structure / 代码结构

```
src/
├── voc2yolo.py       # Task 1: VOC XML -> YOLO labels + train/val image-path lists
├── VOC.yaml          # Task 2: dataset configuration (path, train, val, nc, names)
├── yolov5s.yaml      # Task 3: backbone definition of YOLOv5s
├── common.py         # Task 4: autopad() and the Conv module
├── optimizer.py      # Task 5: parameter groups, SGD/Adam and the LR scheduler
├── metrics.py        # Task 6: compute_ap(), smooth() and ap_per_class()
├── detect_infer.py   # Task 8: preprocess, forward, NMS, box drawing and saving
└── run_commands.md   # Tasks 7-8: the exact train.py and detect.py command lines
```

* `voc2yolo.py` — converts every VOC annotation into one normalised YOLO label file and writes the image-path txt files consumed by the dataset configuration. / 把每条 VOC 标注转换为一行归一化的 YOLO 标签，并生成数据配置所需的图像路径 txt 文件。
* `VOC.yaml` — declares the dataset root, the train/val image lists, the class count `nc = 20` and the 20 VOC class names. / 声明数据集根目录、训练集与验证集图像列表、类别数 `nc = 20` 以及 20 个 VOC 类别名。
* `yolov5s.yaml` — the backbone list `Focus, Conv, C3, Conv, C3, Conv, C3, Conv, SPP, C3` with `nc`, anchors and depth/width multipliers. / 骨干网络列表 `Focus, Conv, C3, Conv, C3, Conv, C3, Conv, SPP, C3`，并给出 `nc`、锚框与深度/宽度系数。
* `common.py` — the `autopad()` helper and the `Conv` block (`Conv2d` with `bias=False`, `BatchNorm2d`, `SiLU`). / `autopad()` 辅助函数与 `Conv` 模块（`bias=False` 的 `Conv2d`、`BatchNorm2d`、`SiLU`）。
* `optimizer.py` — splits the parameters into g0/g1/g2, builds SGD or Adam and attaches the two extra groups plus a cosine LR scheduler. / 把参数分成 g0/g1/g2 三组，构建 SGD 或 Adam 并挂载另外两组参数以及余弦学习率调度器。
* `metrics.py` — `compute_ap()` (precision envelope + 101-point interpolation), `smooth()` and `ap_per_class()` returning AP, precision and recall per class. / `compute_ap()`（精度包络 + 101 点插值）、`smooth()` 与 `ap_per_class()`，按类别返回 AP、精确率与召回率。
* `detect_infer.py` — letterbox preprocessing, `/255` normalisation, model forward, `non_max_suppression`, `xywh` to `xyxy` rescaling, box drawing and saving. / letterbox 预处理、`/255` 归一化、模型前向、`non_max_suppression`、坐标还原、绘制检测框并保存结果。
* `run_commands.md` — the filled-in `train.py` / `detect.py` / `val.py` command lines with every flag explained. / 填写完整的 `train.py` / `detect.py` / `val.py` 命令行，并说明每个参数的含义。

## 6. How to Run / 运行方法

Prepare the labels first (tasks 1 and 2), then train (task 7) and finally run inference (task 8). All commands are executed from the root of the course YOLOv5 repository:

```
python data/voc2yolo.py --voc-root . --sets train val

python train.py --data data/VOC.yaml --cfg models/yolov5s.yaml --weights yolov5s.pt --img-size 640 --epochs 300 --device 0 --batch-size 16

python detect.py --weights runs/train/exp/weights/best.pt --imgsz 640 --source data/images --device 0 --conf-thres 0.25
```

`--data` points to the configuration of task 2, `--cfg` to the backbone of task 3, `--weights` to the COCO pre-trained `yolov5s.pt` used for transfer learning, `--img-size 640`/`--imgsz 640` is the network input resolution, `--epochs 300` the total number of training epochs, `--device 0` the first CUDA GPU (use `cpu` without a GPU) and `--batch-size 16` the number of images per iteration. The trained checkpoint is `runs/train/exp/weights/best.pt` and the visualised detections are written to `runs/detect/exp/`. A CPU-friendly variant is documented in `src/run_commands.md`.

先完成任务 1 与任务 2 生成标注文件，再训练（任务 7），最后推理（任务 8）。所有命令都在课程 YOLOv5 代码根目录下执行：`python data/voc2yolo.py --voc-root . --sets train val` 生成标签；`python train.py --data data/VOC.yaml --cfg models/yolov5s.yaml --weights yolov5s.pt --img-size 640 --epochs 300 --device 0 --batch-size 16` 开始训练；`python detect.py --weights runs/train/exp/weights/best.pt --imgsz 640 --source data/images --device 0 --conf-thres 0.25` 进行推理。其中 `--data` 指向任务 2 的数据配置，`--cfg` 指向任务 3 的骨干网络，`--weights` 为用于迁移学习的 COCO 预训练权重 `yolov5s.pt`，`--img-size 640`/`--imgsz 640` 是网络输入分辨率，`--epochs 300` 是训练总轮次，`--device 0` 表示第一块 CUDA 显卡（无显卡时用 `cpu`），`--batch-size 16` 是每次迭代的图片数。训练得到的最优权重为 `runs/train/exp/weights/best.pt`，可视化结果保存在 `runs/detect/exp/`。CPU 环境下的折中命令见 `src/run_commands.md`。

## 7. Key Implementation Notes / 关键实现说明

**Coordinate conversion.** A VOC object is stored as two absolute pixel corners, so the width is `w = xmax - xmin` and the height is `h = ymax - ymin`, while the centre is `cx = (xmin + xmax) / 2` and `cy = (ymin + ymax) / 2`. YOLO requires these four numbers relative to the image size, therefore `dw = 1/width_image`, `dh = 1/height_image` and the normalised values are `x = cx · dw`, `y = cy · dh`, `w = w · dw`, `h = h · dh`; all of them lie in `[0, 1]`. The label line is `class_id x y w h`, with `class_id` being the index in the `names` list of `VOC.yaml`. Note that the printed skeleton writes `x = (box[0] + box[1]) / 2.0 - 1`, a legacy one-pixel offset of the original conversion script; the implementation here keeps the mathematically exact form without that offset. `difficult` objects and class names that are not in the list are skipped.

**NMS output format.** `non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det)` turns the raw `(1, num_boxes, 5 + nc)` output into a `list[torch.Tensor]` whose length equals the batch size. Every element has shape `(num_boxes, 6)` and its columns are `x1, y1, x2, y2, confidence, class`, i.e. the boxes have already been converted from `xywh` (centre + size) to `xyxy` (top-left + bottom-right) in the coordinate system of the letterboxed network input. Before drawing, `scale_coords(img.shape[2:], det[:, :4], img0.shape)` maps those boxes back to the original image resolution, and the reverse iteration `for *xyxy, conf, cls in reversed(det)` draws the most confident box last so that it stays visible.

**Other notes.** `Conv.forward` applies the layers in the order `conv → bn → act`, and `autopad(k, p)` halves the kernel size to preserve the spatial resolution when no padding is given. The optimizer puts batch-norm weights in `g0` (no decay), ordinary weights in `g1` (with `weight_decay`) and biases in `g2` (no decay), because decaying biases and batch-norm scales usually hurts convergence. In `ap_per_class` the arrays are first sorted by descending confidence, then `fpc = (1 - tp[i]).cumsum(0)` and `tpc = tp[i].cumsum(0)` give the cumulative false/true positives, so `recall = tpc / (n_l + 1e-16)` and `precision = tpc / (tpc + fpc)`; the AP is the area under the monotonically decreasing precision envelope, sampled at 101 recall points, and `mAP@0.5` is the mean over classes of the AP column at IoU 0.5.

**坐标转换。** VOC 标注保存的是两个绝对像素角点，因此宽高为 `w = xmax - xmin`、`h = ymax - ymin`，中心点为 `cx = (xmin + xmax) / 2`、`cy = (ymin + ymax) / 2`。YOLO 需要相对于图像尺寸的归一化值，故取 `dw = 1/图像宽`、`dh = 1/图像高`，得到 `x = cx · dw`、`y = cy · dh`、`w = w · dw`、`h = h · dh`，取值范围均为 `[0, 1]`。标签行格式为 `类别序号 x y w h`，类别序号即 `VOC.yaml` 中 `names` 列表的下标。注意任务书骨架中写的是 `x = (box[0] + box[1]) / 2.0 - 1`，这是原始转换脚本遗留的一个像素偏移，本实现采用数学上精确的形式而不做该偏移。`difficult` 目标以及不在类别列表中的类别名会被跳过。

**NMS 输出格式。** `non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det)` 把形状为 `(1, num_boxes, 5 + nc)` 的原始输出转换为一个 `list[torch.Tensor]`，列表长度等于批次大小。每个元素的形状为 `(num_boxes, 6)`，各列依次是 `x1, y1, x2, y2, confidence, class`，也就是说框已经从 `xywh`（中心点 + 宽高）转换成了 `xyxy`（左上角 + 右下角），并且处于经过 letterbox 的网络输入坐标系中。绘制之前用 `scale_coords(img.shape[2:], det[:, :4], img0.shape)` 把框映射回原始图像分辨率，并通过 `for *xyxy, conf, cls in reversed(det)` 逆序绘制，使置信度最高的框最后绘制、始终可见。

**其它说明。** `Conv.forward` 的层顺序为 `conv → bn → act`，`autopad(k, p)` 在未指定 padding 时取卷积核的一半以保持空间尺寸不变。优化器把批归一化权重放入 `g0`（不做衰减）、一般权重放入 `g1`（使用 `weight_decay`）、偏置放入 `g2`（不做衰减），因为对偏置和批归一化缩放系数做权重衰减通常会损害收敛。`ap_per_class` 中先按置信度降序排序，再用 `fpc = (1 - tp[i]).cumsum(0)` 与 `tpc = tp[i].cumsum(0)` 得到累计的假正例与真正例，于是 `recall = tpc / (n_l + 1e-16)`、`precision = tpc / (tpc + fpc)`；AP 取单调递减精度包络下、在 101 个召回点采样得到的曲线面积，`mAP@0.5` 则是各类别在 IoU 0.5 处 AP 的平均值。

## 8. Results & Discussion / 结果与讨论

With the COCO pre-trained `yolov5s.pt` and 300 epochs at 640×640 on VOC2007, the model normally reaches roughly 0.75-0.80 mAP@0.5 on the validation split; the exact number depends on the GPU, the batch size and the random seed. Large, well-represented classes such as `person`, `car`, `dog` and `aeroplane` are detected most reliably, while small or rarely appearing classes such as `bottle`, `pottedplant` and `chair` give clearly lower AP, because they occupy few pixels at 640×640 and their annotated instances are visually ambiguous. Transfer learning from COCO is essential: it gives a much faster and more stable convergence than training from scratch, since the low-level edges, textures and many object shapes are shared between the two datasets.

The training command in section 6 therefore uses the pre-trained weights, a small initial learning rate with a cosine schedule, and SGD with Nesterov momentum. During training the losses (`box`, `obj`, `cls`) decrease smoothly and the validation mAP grows monotonically after a short warm-up; if the validation mAP stalls or decreases while the training loss keeps falling, the usual remedies are stronger augmentation (mosaic, random scale), a lower learning rate or early stopping on the best checkpoint. The per-class AP produced by `metrics.py` is the practical tool for diagnosing the model: it immediately shows whether the remaining error is concentrated in a few hard classes or spread over all of them. The visualised inference results should show tight boxes on the main objects with a confidence label above each box; false positives on background textures and missed small objects are the typical remaining failure modes.

在 COCO 预训练 `yolov5s.pt` 的基础上，以 640×640 的输入在 VOC2007 上训练 300 轮，验证集上的 mAP@0.5 通常能达到约 0.75-0.80，具体数值受显卡、批次大小和随机种子影响。样本数量多、尺度较大的类别如 `person`、`car`、`dog`、`aeroplane` 检测最稳定；而 `bottle`、`pottedplant`、`chair` 等目标较小或出现较少的类别 AP 明显偏低，原因是它们在 640×640 下像素很少，且标注本身也存在歧义。使用 COCO 预训练权重进行迁移学习十分关键，因为两个数据集共享低层边缘、纹理以及大量物体形状，因此收敛更快也更稳定。

因此第 6 节的训练命令使用预训练权重、较小的初始学习率配合余弦调度，以及带 Nesterov 动量的 SGD。训练过程中 `box`、`obj`、`cls` 三个损失平滑下降，验证集 mAP 在短暂预热后单调上升；如果验证 mAP 停滞或下降而训练损失仍在下降，通常的处理方式是加强数据增强（mosaic、随机缩放）、降低学习率，或依据最优权重提前停止。`metrics.py` 输出的各类别 AP 是诊断模型最实用的工具：它能直接说明剩余误差是集中在少数难例类别上，还是均匀分布在所有类别上。推理可视化结果应当显示主目标上的紧凑检测框以及框上方的置信度标签；背景纹理上的误检和漏检的小目标是常见的残余失效模式。

## 9. Reference / 参考资料

* [Task book PDF](../../docs/02-object-detection-yolov5.pdf)
* Ultralytics YOLOv5 repository: <https://github.com/ultralytics/yolov5>
* PASCAL VOC2007 dataset: <http://host.robots.ox.ac.uk/pascal/VOC/voc2007/>
* J. Redmon et al., *You Only Look Once: Unified, Real-Time Object Detection*, CVPR 2016.
* T.-Y. Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014 (mAP@0.5:0.95 metric).

* 任务书 PDF：[任务书 PDF](../../docs/02-object-detection-yolov5.pdf)
* Ultralytics YOLOv5 官方代码库：<https://github.com/ultralytics/yolov5>
* PASCAL VOC2007 数据集：<http://host.robots.ox.ac.uk/pascal/VOC/voc2007/>
* J. Redmon 等，*You Only Look Once: Unified, Real-Time Object Detection*，CVPR 2016。
* T.-Y. Lin 等，*Microsoft COCO: Common Objects in Context*，ECCV 2014（mAP@0.5:0.95 指标来源）。
