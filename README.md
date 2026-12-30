# AI System Experiments — Course Repository
# 人工智能系统实验 —— 课程实验仓库

![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch&logoColor=white)
![YOLOv5](https://img.shields.io/badge/Detection-YOLOv5-00b894)
![Edge AI](https://img.shields.io/badge/Edge%20AI-Jetson%20Nano%20%2F%20JetBot-76b900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> Six hands-on experiments covering deep-learning training, object detection, model
> compression, embedded deployment and autonomous driving on a JetBot.
>
> 六个动手实验，覆盖深度学习训练、目标检测、模型压缩、嵌入式部署与 JetBot 智能小车自动驾驶。

The repository collects the complete set of laboratory assignments of the
**AI System Experiments (人工智能系统实验)** course at the School of Artificial
Intelligence, Xidian University. Every experiment directory contains the
**completed, runnable code**, the **original task book**, and a **detailed
bilingual README**.

本仓库整理了西安电子科技大学人工智能学院《人工智能系统实验》课程的全部实验任务。
每个实验目录都包含**补全后可运行的代码**、**原始任务书**以及**详细的中英双语自述文件**。

---

## 1. Overview / 概述

The six experiments form a continuous pipeline that starts from a plain
convolutional classifier and ends with an autonomous driving car:

| Stage | What you learn |
| --- | --- |
| 01 | Train a CNN from scratch on a GPU cluster — the full training loop |
| 02 | Prepare a detection dataset and train YOLOv5 on VOC2007 |
| 03 | Compress a VGG11 with structured channel pruning |
| 04 | Deploy the detector to an embedded device (Jetson Nano + TensorRT) |
| 05 | Build a keypoint dataset and deploy a gesture classifier on the JetBot |
| 06 | Regress a target point and let the car follow a lane autonomously |

六个实验构成一条完整的进阶链路：从最基础的卷积分类器出发，最终完成一辆可自动驾驶的智能小车。

| 阶段 | 学习内容 |
| --- | --- |
| 01 | 在 GPU 集群上从零训练卷积神经网络，掌握完整训练流程 |
| 02 | 准备检测数据集并在 VOC2007 上训练 YOLOv5 |
| 03 | 用结构化通道剪枝压缩 VGG11 |
| 04 | 将检测模型部署到嵌入式设备（Jetson Nano + TensorRT） |
| 05 | 制作关键点数据集并在 JetBot 上部署手势分类器 |
| 06 | 回归目标点，让小车沿车道线自主行驶 |

---

## 2. Repository Structure / 仓库结构

```
AI-System-Experiments/
├── README.md                     # this file / 本文件
├── LICENSE                       # MIT License
├── .gitignore
├── docs/                         # original task books (PDF) / 原始任务书
│   ├── 01-image-classifier-cifar10.pdf
│   ├── 02-object-detection-yolov5.pdf
│   ├── 03-model-pruning-vgg11.pdf
│   ├── 04-embedded-object-detection-jetson.pdf
│   ├── 05-gesture-recognition-jetbot.pdf
│   └── 06-lane-line-detection-jetbot.pdf
└── experiments/
    ├── 01-image-classifier-cifar10/          # README.md + src/
    ├── 02-object-detection-yolov5/           # README.md + src/
    ├── 03-model-pruning-vgg11/               # README.md + src/
    ├── 04-embedded-object-detection-jetson/  # README.md + src/ + images/
    ├── 05-gesture-recognition-jetbot/        # README.md + src/ + images/
    └── 06-lane-line-detection-jetbot/        # README.md + src/ + images/
```

---

## 3. Experiments at a Glance / 实验总览

| # | Experiment | 实验 | Platform | Guide | Task book | Code |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | Image classifier on CIFAR-10 (MyNet CNN) | CIFAR-10 图像分类器 | GPU cluster | [README](experiments/01-image-classifier-cifar10/README.md) | [PDF](docs/01-image-classifier-cifar10.pdf) | [src](experiments/01-image-classifier-cifar10/src) |
| 02 | Object detection with YOLOv5 on VOC2007 | YOLOv5 目标检测 | GPU / cluster | [README](experiments/02-object-detection-yolov5/README.md) | [PDF](docs/02-object-detection-yolov5.pdf) | [src](experiments/02-object-detection-yolov5/src) |
| 03 | Structured pruning of VGG11 | VGG11 模型剪枝 | GPU | [README](experiments/03-model-pruning-vgg11/README.md) | [PDF](docs/03-model-pruning-vgg11.pdf) | [src](experiments/03-model-pruning-vgg11/src) |
| 04 | Embedded detection on Jetson Nano | 嵌入式目标检测 | Jetson Nano | [README](experiments/04-embedded-object-detection-jetson/README.md) | [PDF](docs/04-embedded-object-detection-jetson.pdf) | [src](experiments/04-embedded-object-detection-jetson/src) |
| 05 | Gesture recognition on JetBot | 手势识别 | JetBot (Jetson Nano) | [README](experiments/05-gesture-recognition-jetbot/README.md) | [PDF](docs/05-gesture-recognition-jetbot.pdf) | [src](experiments/05-gesture-recognition-jetbot/src) |
| 06 | Lane-line following on JetBot | 车道线检测自动驾驶 | JetBot (Jetson Nano) | [README](experiments/06-lane-line-detection-jetbot/README.md) | [PDF](docs/06-lane-line-detection-jetbot.pdf) | [src](experiments/06-lane-line-detection-jetbot/src) |

Every experiment README follows the same bilingual outline: objective,
background & theory, environment, task list, code structure, how to run, key
implementation notes, results & discussion, and references.

每个实验的自述文件都采用统一的中英双语结构：实验目的、背景与原理、实验环境、任务清单、
代码结构、运行方法、关键实现说明、结果与讨论、参考资料。

---

## 4. Gallery / 实验图片

Figures extracted from the original task books / 从原始任务书中提取的实验图片：

**Gesture recognition on the JetBot / JetBot 手势识别**

![Gesture samples for the five classes](experiments/05-gesture-recognition-jetbot/images/fig07-gesture-samples.png)

*图 五种手势的数据样例 / Figure — samples of the five gesture classes*

**Lane-line ground-truth annotation / 车道线标注**

![Track frame with the green ground-truth point](experiments/06-lane-line-detection-jetbot/images/annotation-sample-1.png)

*图 绿色点为标注的目标点 / Figure — the green dot is the annotated ground-truth target point*

**Detection result on the embedded device / 嵌入式端检测结果**

![Object detection result drawn on the image](experiments/04-embedded-object-detection-jetson/images/fig07-image-detection-result.png)

*图 YOLOv5 图片检测结果 / Figure — YOLOv5 image-detection result*

---

## 5. Common Environment / 通用环境

| Experiment | Python | Frameworks | Hardware |
| --- | --- | --- | --- |
| 01 | 3.8+ | PyTorch, torchvision | CUDA GPU (or CPU) |
| 02 | 3.8+ | PyTorch, torchvision, OpenCV | CUDA GPU |
| 03 | 3.8+ | PyTorch, torchvision, thop | CUDA GPU |
| 04 | 3.6 | PyTorch 1.7, torchvision 0.8.1, TensorRT 7 | Jetson Nano, JetPack 4.5 |
| 05 | 3.6 (car) / 3.8+ (PC) | MediaPipe, OpenCV, PyTorch | JetBot (Jetson Nano) |
| 06 | 3.6 (car) / 3.8+ (PC) | PyTorch, torchvision, OpenCV | JetBot (Jetson Nano) |

Each experiment folder has its own `requirements.txt`. Install with:

```bash
cd experiments/<experiment-name>
pip install -r requirements.txt
```

每个实验目录下都有自己的 `requirements.txt`，按上面的方式安装即可。

---

## 6. How to Use / 使用方法

1. Pick an experiment and read its README — the task list tells you what the
   assignment asked for, and the code structure explains how it was solved.
2. Open the matching PDF in [`docs/`](docs) for the original wording.
3. Run the entry scripts from the experiment folder, e.g.

```bash
# 01 — train the CIFAR-10 classifier
cd experiments/01-image-classifier-cifar10/src
python train.py --epochs 2 --device cuda

# 03 — prune VGG11 (after pre-training)
python vggprune.py --dir_data ./data --model ./checkpoints/vgg11.pth --save ./checkpoints/pruned.pth

# 06 — train the lane-following network
cd experiments/06-lane-line-detection-jetbot/src
python train.py --data ./dataset
```

1. 选一个实验，先读它的 README：任务清单说明作业要求，代码结构说明实现方式。
2. 需要原始表述时，打开 [`docs/`](docs) 中对应的任务书 PDF。
3. 在实验目录中运行入口脚本（见上面的示例）。

---

## 7. Notes / 说明

- The code was written to **complete the skeletons given in the task books**
  (every `???` blank is filled in). It is intended as a reference solution and
  study material — it is not a copy of any official solution.
- The hardware experiments (04, 05, 06) target the **Jetson Nano / JetBot**
  platform. Their code is complete but must be run on the car; the PC-side
  scripts (keypoint extraction, model training) run on a normal machine.
- Figures under each `images/` folder were extracted from the original task
  books so that the READMEs are self-contained.

- 代码是在任务书给定骨架的基础上**补全**的（所有 `???` 空白均已填写），作为参考实现与
  学习资料，并非任何官方答案的复制。
- 硬件类实验（04、05、06）面向 **Jetson Nano / JetBot** 平台，代码完整但需在小车上运行；
  PC 端脚本（关键点提取、模型训练）在普通电脑上即可执行。
- 各 `images/` 目录下的图片均提取自原始任务书，以便自述文件自成一体。

---

## 8. References / 参考资料

1. Krizhevsky, A. *Learning Multiple Layers of Features from Tiny Images.* Technical Report, University of Toronto, 2009. (CIFAR-10)
2. Everingham, M., et al. *The Pascal Visual Object Classes (VOC) Challenge.* IJCV, 2010.
3. Redmon, J., et al. *You Only Look Once: Unified, Real-Time Object Detection.* CVPR 2016.
4. Jocher, G., et al. [YOLOv5](https://github.com/ultralytics/yolov5).
5. Simonyan, K., & Zisserman, A. *Very Deep Convolutional Networks for Large-Scale Image Recognition.* ICLR 2015.
6. He, K., et al. *Deep Residual Learning for Image Recognition.* CVPR 2016.
7. Li, H., et al. *Pruning Filters for Efficient ConvNets.* ICLR 2017.
8. Zhang, F., et al. *MediaPipe Hands: On-device Real-time Hand Tracking.* 2020.
9. NVIDIA. [JetPack SDK](https://developer.nvidia.com/embedded/jetpack) · [TensorRT](https://developer.nvidia.com/tensorrt).
10. NVIDIA. [JetBot](https://github.com/NVIDIA-AI-IOT/jetbot).

---

## 9. License / 开源协议

This repository is released under the [MIT License](LICENSE).
