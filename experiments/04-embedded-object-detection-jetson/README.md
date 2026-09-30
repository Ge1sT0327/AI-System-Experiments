# Embedded Object Detection — Deploying YOLOv5 on the Jetson Nano

# 嵌入式目标检测 —— 在 Jetson Nano 上部署 YOLOv5

> Flash JetPack 4.5 on a Jetson Nano, build the Python environment, run YOLOv5 image and video detection, and finally accelerate inference by deploying the model through TensorRT (`.pt` → `.wts` → `.engine`) for both images and video.

> 为 Jetson Nano 烧录 JetPack 4.5 系统镜像、配置代码运行环境、使用 YOLOv5 完成图片与视频检测，并通过 TensorRT 部署加速（`.pt` → `.wts` → `.engine`），最终实现图片与视频的目标检测。

---

## 1. Objective / 实验目的

The goal of this experiment is to deploy the YOLOv5 object detection model on the embedded device NVIDIA Jetson Nano, and to use the trained model for inference with the detection results visualised. Concretely the experiment covers four stages: (i) configuring the system image for the Nano (formatting the SD card and flashing JetPack 4.5), (ii) configuring the code environment (PyTorch 1.7.0, torchvision 0.8.1, scipy and the remaining YOLOv5 dependencies), (iii) deploying YOLOv5 directly and running image and video detection, and (iv) deploying YOLOv5 through TensorRT to obtain a faster inference engine and repeating the image and video detection with it. Through these stages the experiment builds a complete, hands-on understanding of how a deep learning model travels from a training framework to a resource-constrained embedded inference device.

本实验的目的是在嵌入式设备 NVIDIA Jetson Nano 上部署 YOLOv5 目标检测模型，利用训练好的模型完成推理并将检测结果可视化。实验具体包含四个阶段：（1）配置系统镜像（格式化内存卡并烧录 JetPack 4.5）；（2）配置代码运行环境（PyTorch 1.7.0、torchvision 0.8.1、scipy 以及 YOLOv5 的其余依赖库）；（3）直接部署 YOLOv5，完成图片检测与视频检测；（4）通过 TensorRT 部署 YOLOv5，得到推理更快的引擎文件并再次完成图片与视频检测。通过上述过程，完整地掌握深度学习模型从训练框架迁移到资源受限嵌入式推理设备的全流程。

## 2. Background & Theory / 背景与原理

**Jetson Nano hardware.** The Jetson Nano is a small single-board computer aimed at embedded designers, researchers and DIY makers. It carries a quad-core 64-bit ARM Cortex-A57 CPU and a 128-core integrated NVIDIA Maxwell GPU, delivering 472 GFLOPS of compute. It comes with 4 GB of LPDDR4 memory in a power-efficient package, offers 5 W and 10 W power modes, and is powered from a 5 V DC input. The 128 CUDA cores are the reason a convolutional network such as YOLOv5 can run on-device at all: convolutions map naturally onto thousands of parallel multiply-accumulate operations, which is exactly what a GPU is built for. The 4 GB of memory is the tight constraint, which is why the smallest YOLOv5 variant (YOLOv5s) is normally used.

**JetPack.** JetPack is NVIDIA's official software stack for the Jetson family. JetPack 4.5 is based on L4T 32.5 / Ubuntu 18.04 and bundles the operating system plus the whole acceleration stack: CUDA 10.2, cuDNN 8.0, TensorRT 7.1 and an OpenCV 4.1.1 build with GStreamer and V4L2 enabled. Because these components are pre-installed, flashing the image already gives a machine that can compile and run GPU code; only PyTorch, torchvision and scipy still have to be added by hand.

**Direct deployment vs. TensorRT.** Running `detect.py` on the Nano uses the PyTorch eager mode path. Every operator is dispatched individually from Python, the graph is re-interpreted on every frame, and the kernels are the generic ones shipped with the framework. TensorRT takes a different route: it parses the network, performs layer and tensor fusion (for example convolution + batch-norm + activation collapse into one kernel), removes redundant transposes and concatenations, selects the fastest kernel for each layer for the exact GPU and shapes at hand, and can store the weights in FP16, which halves the memory traffic on a Maxwell GPU that has no fast FP64 path but a good FP16 one. The result is serialised into a `.engine` file that contains a ready-to-execute plan rather than a model description. At run time the engine is deserialised, GPU buffers are bound to the input and output tensors, and `enqueueV2` launches the whole plan with a single call — no Python, no per-operator dispatch. This is why TensorRT typically gives a large speed-up over eager mode, which matters a great deal on a 5–10 W device. The price is portability: an engine is tied to the TensorRT version and the GPU architecture, so the conversion `.pt` → `.wts` → `.engine` has to be repeated on the target device.

**YOLOv5 detection heads.** YOLOv5 predicts boxes on three feature maps whose total strides are 8, 16 and 32. The network input size must therefore be divisible by 32 — that is the reason for the comment in `yololayer.h`. With a 640×640 input the three grids are 80×80, 40×40 and 20×20.

**Jetson Nano 硬件。** Jetson Nano 是一款面向嵌入式设计人员、研究人员和 DIY 爱好者的单板计算机，采用四核 64 位 ARM Cortex-A57 CPU 和 128 核集成 NVIDIA Maxwell GPU，可提供 472 GFLOPS 的计算性能。它包含 4GB LPDDR4 存储器，采用高效低功耗封装，具有 5W/10W 功率模式和 5V DC 输入。128 个 CUDA 核心是 YOLOv5 这类卷积网络能够端侧运行的根本原因：卷积运算天然是大量并行的乘加运算，正好匹配 GPU 的架构优势。而 4GB 内存是主要瓶颈，因此实验中一般选用最小的 YOLOv5s 变体。

**JetPack。** JetPack 是 NVIDIA 面向 Jetson 系列的官方软件栈。JetPack 4.5 基于 L4T 32.5 / Ubuntu 18.04，除操作系统外还预置了完整的加速库：CUDA 10.2、cuDNN 8.0、TensorRT 7.1，以及开启了 GStreamer 与 V4L2 后端的 OpenCV 4.1.1。正因为这些组件已经预装，烧录镜像后系统即可编译和运行 GPU 代码，只需再手动安装 PyTorch、torchvision 和 scipy。

**直接部署与 TensorRT 的对比。** 在 Nano 上运行 `detect.py` 走的是 PyTorch 动态图路径：每个算子都要从 Python 层单独派发，每一帧都重新解释计算图，使用的也是框架自带的通用 kernel。TensorRT 则不同：它会解析网络并做层与张量融合（例如把卷积、批归一化和激活函数合并为一个 kernel），消除多余的转置与拼接操作，针对当前 GPU 与具体张量形状挑选最快的 kernel，并可以把权重以 FP16 存储——在 Maxwell GPU 上 FP16 吞吐远优于 FP64，这样还能把访存量减半。优化结果被序列化为 `.engine` 文件，其中保存的不再是模型描述，而是可直接执行的推理计划。运行时只需反序列化引擎、把 GPU 缓冲区绑定到输入输出张量，再用一次 `enqueueV2` 调用即可启动整个计划，既不经过 Python，也没有逐算子的派发开销。因此 TensorRT 相比动态图通常有大幅加速，这在 5–10W 的嵌入式设备上意义重大。代价是移植性：引擎与 TensorRT 版本及 GPU 架构绑定，所以 `.pt` → `.wts` → `.engine` 的转换必须在目标设备上重新执行。

**YOLOv5 检测头。** YOLOv5 在三个总步长分别为 8、16、32 的特征图上预测边界框，因此网络输入尺寸必须能被 32 整除——这正是 `yololayer.h` 中那条注释的由来。当输入为 640×640 时，三个网格分别为 80×80、40×40 和 20×20。

## 3. Environment / 实验环境

| Item / 项目 | Value / 取值 |
| --- | --- |
| Device / 设备 | NVIDIA Jetson Nano 4GB (quad-core ARM A57, 128-core Maxwell GPU, 472 GFLOPS) |
| System image / 系统镜像 | JetPack 4.5 (L4T 32.5, Ubuntu 18.04) |
| Python / Python | Python 3.6.9 (`cp36`) |
| Deep learning framework / 深度学习框架 | PyTorch 1.7.0 + torchvision 0.8.1 (aarch64, source build for torchvision) |
| CUDA / CUDA | CUDA 10.2 (pre-installed with JetPack) |
| Acceleration library / 加速库 | TensorRT 7.1, cuDNN 8.0 (pre-installed) |
| Computer vision / 计算机视觉 | OpenCV 4.1.1 (pre-installed, GStreamer + V4L2 enabled) |
| Other libraries / 其他库 | numpy, Cython, scipy, matplotlib, tensorboard, PyYAML, tqdm |
| Peripherals / 外设 | SD card (≥ 32 GB), USB camera, HDMI monitor, mouse, keyboard, jumper cap |
| Root password / root 密码 | `nano0000` |

Dependency versions are pinned in [`requirements.txt`](requirements.txt); the full command list is in [`src/environment_setup.md`](src/environment_setup.md).

依赖版本固定在 [`requirements.txt`](requirements.txt) 中，完整命令见 [`src/environment_setup.md`](src/environment_setup.md)。

## 4. Task List / 任务清单

| 任务 | English | 中文 |
| --- | --- | --- |
| 任务 1 | Format the SD card with SD Card Formatter | 使用 SD Card Formatter 格式化内存卡 |
| 任务 2 | Flash the JetPack 4.5 image `nano_stu.img.gz` with Etcher, and choose "Cancel" when the system asks to format the newly appeared partitions | 使用 Etcher 烧录系统镜像 `nano_stu.img.gz`，弹出格式化提示时点击"取消" |
| 任务 3 | Install PyTorch 1.7.0 and torchvision 0.8.1 (dependencies, `Cython`/`numpy`, the aarch64 wheel, then the torchvision source build) | 安装 PyTorch 1.7.0 与 torchvision 0.8.1（依赖项、`Cython`/`numpy`、aarch64 wheel，再源码编译 torchvision） |
| 任务 4 | Install the remaining libraries required by the code (`scipy`, `matplotlib`, `tensorboard`, ...), in practice only `scipy` | 安装代码运行所需的其他库（`scipy`、`matplotlib`、`tensorboard` 等），实际只需安装 `scipy` |
| 任务 5 | Run YOLOv5 image detection with `detect.py --weights xxx.pt --imgsz 640 --source data/images/bus.jpg --device 0 --conf-thres 0.5` | 使用 `detect.py` 完成 YOLOv5 图片检测 |
| 任务 6 | Run YOLOv5 video detection from a USB camera and fill in the three blanks (`fps`, `w`, `h`) of the video-writer block in `detect.py` | 使用外接 USB 摄像头完成 YOLOv5 视频检测，并补全 `detect.py` 视频写入代码块中 `fps`、`w`、`h` 三处空白 |
| 任务 7 | TensorRT image detection: generate `xxx.wts` with `gen_wts.py`, fill in `yololayer.h`, build tensorrtx, convert `.wts` → `.engine`, run `./yolov5 -d xxx.engine ../samples` | TensorRT 图片检测：用 `gen_wts.py` 生成 `xxx.wts`，补全 `yololayer.h`，编译 tensorrtx，转换 `.wts` → `.engine` 并运行 `./yolov5 -d` |
| 任务 8 | TensorRT video detection: replace `yolov5.cpp` with `yolov5_video.cpp`, fill in `my_classes[]` and the `cv::VideoCapture` line, rebuild and run `./yolov5 -v xxx.engine` | TensorRT 视频检测：用 `yolov5_video.cpp` 替换 `yolov5.cpp`，补全 `my_classes[]` 与 `cv::VideoCapture` 一行，重新编译并运行 `./yolov5 -v` |

## 5. Code Structure / 代码结构

```
src/
├── detect_video_patch.py    # Task 6: filled-in video-writer block of detect.py (fps / w / h + cv2.VideoWriter)
├── yololayer.h              # Task 7: completed TensorRT/YOLOv5 constants (CLASS_NUM, INPUT_H, INPUT_W)
├── yolov5_video.cpp         # Task 8: TensorRT YOLOv5 video inference (preprocess → infer → NMS → draw)
├── gen_wts_usage.md         # Tasks 7-8: gen_wts.py usage and the exact TensorRT build/run commands
└── environment_setup.md     # Tasks 3-4: PyTorch / torchvision / scipy installation commands on the Nano
```

- `detect_video_patch.py` — the completed lines 223–226 of `detect.py`: reads `fps`, `w`, `h` from the `cv::VideoCapture` and constructs the `cv2.VideoWriter`; also documents why `int()` and a per-source writer are needed.
- `yololayer.h` — fills the three blanks of the task book: `CLASS_NUM = 80` (COCO), `INPUT_H = INPUT_W = 640`, with the note that the input size must be divisible by 32.
- `yolov5_video.cpp` — a self-contained TensorRT 7 video demo: deserialise the engine, letterbox + normalise each frame, run `enqueueV2`, apply confidence thresholding and NMS, then draw boxes and write the annotated video.
- `gen_wts_usage.md` — how to dump `.pt` to `.wts`, the `mkdir build / cmake .. / make` sequence and the `-s` / `-d` / `-v` invocations of `./yolov5`.
- `environment_setup.md` — the task 3 and task 4 commands: `libopenblas-base`, `libopenmpi-dev`, `Cython numpy`, the `torch-1.7.0-cp36-cp36m-linux_aarch64.whl` wheel, the torchvision 0.8.1 source build with `libjpeg-dev zlib1g-dev`, and `scipy`.

- `detect_video_patch.py` —— `detect.py` 第 223–226 行的补全结果：从 `cv::VideoCapture` 读取 `fps`、`w`、`h` 并构造 `cv2.VideoWriter`，同时说明为何需要 `int()` 转换以及为何每个视频源各持有一个 writer。
- `yololayer.h` —— 补全任务书中的三处空白：`CLASS_NUM = 80`（COCO 数据集）、`INPUT_H = INPUT_W = 640`，并保留"输入尺寸必须能被 32 整除"的注释。
- `yolov5_video.cpp` —— 自包含的 TensorRT 7 视频推理示例：反序列化引擎、对每帧做 letterbox 与归一化、执行 `enqueueV2`、做置信度过滤与 NMS，最后绘制检测框并写出视频。
- `gen_wts_usage.md` —— 说明如何把 `.pt` 导出为 `.wts`、`mkdir build / cmake .. / make` 的编译流程，以及 `./yolov5` 的 `-s` / `-d` / `-v` 三种运行方式。
- `environment_setup.md` —— 任务 3 与任务 4 的命令：`libopenblas-base`、`libopenmpi-dev`、`Cython numpy`、`torch-1.7.0-cp36-cp36m-linux_aarch64.whl` 轮子、配合 `libjpeg-dev zlib1g-dev` 的 torchvision 0.8.1 源码编译，以及 `scipy`。

## 6. How to Run / 运行方法

**Step 0 — prepare the device (tasks 1–2).** Format the SD card with SD Card Formatter, flash `nano_stu.img.gz` with Etcher (about 2 hours; "Flash Failed" at the end does not necessarily mean the flash failed; click "Cancel" on the format prompt). Insert the card into the slot, short the two pins with a jumper cap, connect the peripherals and power on. Enter root with `sudo su` (password `nano0000`).

**Step 1 — environment (tasks 3–4).** See [`src/environment_setup.md`](src/environment_setup.md) for the full list; the short version on the prepared image is:

```bash
sudo su
pip3 install Cython numpy
pip3 install torch-1.7.0-cp36-cp36m-linux_aarch64.whl
cd vision-0.8.1 && python3 setup.py install && cd ..
pip3 install scipy
```

**Step 2 — YOLOv5 image detection (task 5).**

```bash
python3 detect.py --weights xxx.pt --imgsz 640 --source data/images/bus.jpg --device 0 --conf-thres 0.5
```

Results are written to `runs/detect/exp/`.

**Step 3 — YOLOv5 video detection (task 6).** The blank `???` in the task-book command is the video source; `0` selects the external USB camera.

```bash
python3 detect.py --weights xxx.pt --imgsz 640 --source 0 --device 0 --conf-thres 0.5
```

The completed video-writer block in `detect.py` (see [`src/detect_video_patch.py`](src/detect_video_patch.py)) is:

```python
            # Save results (image with detections)
            if save_img:
                if dataset.mode == 'image':
                    cv2.imwrite(save_path, im0)
                else:  # 'video' or 'stream'
                    if vid_path[i] != save_path:  # new video
                        vid_path[i] = save_path
                        if isinstance(vid_writer[i], cv2.VideoWriter):
                            vid_writer[i].release()
                        if vid_cap:  # video
                            fps = vid_cap.get(cv2.CAP_PROP_FPS)
                            w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        else:  # stream
                            fps, w, h = 30, im0.shape[1], im0.shape[0]
                            save_path += '.mp4'
                        vid_writer[i] = cv2.VideoWriter(save_path,
                                                        cv2.VideoWriter_fourcc(*'mp4v'),
                                                        fps, (w, h))
```

**Step 4 — TensorRT image detection (task 7).**

```bash
cp ../tensorrtx/yolov5/gen_wts.py .
python3 gen_wts.py -w xxx.pt          # -> xxx.wts
cp xxx.wts ../tensorrtx/yolov5/
cd ../tensorrtx/yolov5
mkdir build && cd build
cmake .. && make
cp ../xxx.wts .
./yolov5 -s xxx.wts xxx.engine s      # serialise .wts -> .engine
./yolov5 -d xxx.engine ../samples     # detect the sample images
```

**Step 5 — TensorRT video detection (task 8).** Back up the task-7 `build/` folder, replace `yolov5.cpp` with `yolov5_video.cpp`, rebuild, copy the old `xxx.engine` into the new `build/`, then run:

```bash
cd ../tensorrtx/yolov5
rm -rf build && mkdir build && cd build
cmake .. && make
cp /path/to/backup/build/xxx.engine .
./yolov5 -v xxx.engine
```

The two blanks filled inside `yolov5_video.cpp` are `char *my_classes[] = {"person", "bicycle", ... }` (80 COCO classes) and `cv::VideoCapture capture(0);` (replace `0` with a path such as `/home/nano/Videos/video.mp4` to read a local file). Details in [`src/gen_wts_usage.md`](src/gen_wts_usage.md).

**第 0 步 —— 准备设备（任务 1–2）。** 用 SD Card Formatter 格式化内存卡，用 Etcher 烧录 `nano_stu.img.gz`（约 2 小时；结束时出现 "Flash Failed" 并不代表烧录失败；弹出格式化提示时选择"取消"）。将内存卡插入卡槽，用跳线帽短接两个引脚，连接外设后通电开机，并用 `sudo su` 进入 root 用户（密码 `nano0000`）。

**第 1 步 —— 配置环境（任务 3–4）。** 完整命令见 [`src/environment_setup.md`](src/environment_setup.md)；在已预装依赖的镜像上，核心命令为：

```bash
sudo su
pip3 install Cython numpy
pip3 install torch-1.7.0-cp36-cp36m-linux_aarch64.whl
cd vision-0.8.1 && python3 setup.py install && cd ..
pip3 install scipy
```

**第 2 步 —— YOLOv5 图片检测（任务 5）。**

```bash
python3 detect.py --weights xxx.pt --imgsz 640 --source data/images/bus.jpg --device 0 --conf-thres 0.5
```

检测结果保存在 `runs/detect/exp/` 目录下。

**第 3 步 —— YOLOv5 视频检测（任务 6）。** 任务书命令中的 `???` 即视频源，`0` 表示外接 USB 摄像头：

```bash
python3 detect.py --weights xxx.pt --imgsz 640 --source 0 --device 0 --conf-thres 0.5
```

`detect.py` 中补全后的视频写入代码块见上方英文部分（文件为 [`src/detect_video_patch.py`](src/detect_video_patch.py)）：`fps`、`w`、`h` 分别由 `vid_cap.get(cv2.CAP_PROP_FPS)`、`cv2.CAP_PROP_FRAME_WIDTH`、`cv2.CAP_PROP_FRAME_HEIGHT` 得到，随后用 `cv2.VideoWriter` 以 `mp4v` 编码写出。

**第 4 步 —— TensorRT 图片检测（任务 7）。** 命令同上：先用 `gen_wts.py` 把 `xxx.pt` 转为 `xxx.wts`，再用 `mkdir build / cmake .. / make` 编译，`./yolov5 -s xxx.wts xxx.engine s` 生成引擎，最后 `./yolov5 -d xxx.engine ../samples` 检测样本图片。

**第 5 步 —— TensorRT 视频检测（任务 8）。** 先备份任务 7 的 `build/` 文件夹，用 `yolov5_video.cpp` 同名替换 `yolov5.cpp`，重新编译，把备份中的 `xxx.engine` 复制到新的 `build/` 目录，最后执行 `./yolov5 -v xxx.engine`。`yolov5_video.cpp` 中补全的两处空白为 `char *my_classes[] = {"person", "bicycle", ... }`（80 个 COCO 类别）与 `cv::VideoCapture capture(0);`（若读取本地视频则把 `0` 换成 `/home/nano/Videos/video.mp4` 之类的路径）。详见 [`src/gen_wts_usage.md`](src/gen_wts_usage.md)。

## 7. Key Implementation Notes / 关键实现说明

**7.1 The `fps` / `w` / `h` blanks (task 6).** OpenCV returns frame properties as `double`, so `w` and `h` must be cast with `int()`; passing a float tuple to `cv2.VideoWriter` raises a size assertion. The camera/stream branch keeps a hard-coded `fps = 30` because `CAP_PROP_FPS` is unreliable for live streams, and it appends `.mp4` so the container matches the `mp4v` fourcc. The writer is index-addressed (`vid_writer[i]`) so that multi-source runs keep one file per source, and the previous writer is released before being replaced.

**7.2 The `yololayer.h` constants (task 7).** `CLASS_NUM = 80` matches the COCO data set of the pre-trained model; if a custom data set is used, this value and `my_classes[]` must be changed to the new class count, otherwise the output tensor layout of the YOLO plugin no longer matches the `.wts` file. `INPUT_H = INPUT_W = 640` matches the `--imgsz 640` used in the Python experiments, and is divisible by 32 (640 / 32 = 20) so that the three detection grids (80×80, 40×40, 20×20) are integral. `MAX_OUTPUT_BBOX_COUNT = 1000` caps the number of detections that the plugin may emit, and therefore sizes the output buffer.

**7.3 The three-stage TensorRT pipeline (tasks 7–8).** `.pt` → `.wts` is a pure weight dump done in Python; `.wts` → `.engine` is done by `./yolov5 -s` and performs all the graph optimisation and kernel selection; running `-d` or `-v` only deserialises and executes. Because the engine is bound to the TensorRT version and GPU architecture, the engine written on the Nano is only valid on that Nano — which is exactly why the task asks to rebuild `build/` in task 8 while keeping the engine produced in task 7.

**7.4 The inference loop of `yolov5_video.cpp` (task 8).** The frame must be letterboxed, not simply resized: the aspect ratio is preserved, the image is scaled by `min(640/w, 640/h)`, and the remainder is padded with grey 114. The same `scale`, `padW`, `padH` are used afterwards to map the predicted boxes back to the original frame, so no box is distorted. OpenCV loads frames as BGR with values 0–255 while YOLOv5 expects RGB with values 0–1, hence the channel reversal `img[2 - c]` and the `/255.0f` division in `preprocess`. After inference the raw output is thresholded at `conf-thres = 0.5` and passed through `cv::dnn::NMSBoxes` with an IoU threshold of 0.45 to remove duplicates. Finally the writer uses the same `mp4v` codec as the Python side and `cv2.waitKey(1)` both refreshes the window and allows ESC to stop the stream.

**7.5 Why the speed-up is real.** On the Jetson Nano the direct PyTorch path is limited by per-operator Python dispatch and by unfused kernels, while the TensorRT engine executes a fused plan with FP16 weights. The video task makes the difference very visible: the camera preview stays smooth with the engine whereas the eager path drops frames. The trade-off is a longer one-off build time for the engine (several minutes on the Nano) and the loss of portability mentioned above.

**7.1 关于 `fps` / `w` / `h` 三处空白（任务 6）。** OpenCV 返回的帧属性是 `double` 类型，因此 `w`、`h` 必须用 `int()` 转换；若把浮点元组传给 `cv2.VideoWriter`，会触发尺寸断言而报错。摄像头/流的分支保留硬编码的 `fps = 30`，因为实时流的 `CAP_PROP_FPS` 并不可靠，同时为文件名补上 `.mp4` 后缀以匹配 `mp4v` 编码。writer 采用按源索引的方式（`vid_writer[i]`），保证多源推理时每个视频源各有一个输出文件，并在替换前先 `release()` 旧 writer。

**7.2 关于 `yololayer.h` 的常量（任务 7）。** `CLASS_NUM = 80` 对应预训练模型使用的 COCO 数据集；若换用自建数据集，必须同步修改该值与 `my_classes[]`，否则 YOLO 插件的输出张量布局会与 `.wts` 文件不一致。`INPUT_H = INPUT_W = 640` 与 Python 实验中使用的 `--imgsz 640` 保持一致，且能被 32 整除（640 / 32 = 20），从而保证三个检测网格（80×80、40×40、20×20）都是整数尺寸。`MAX_OUTPUT_BBOX_COUNT = 1000` 限制了插件最多输出的检测框数量，也决定了输出缓冲区的大小。

**7.3 关于 TensorRT 的三段式流程（任务 7–8）。** `.pt` → `.wts` 是在 Python 中完成的纯权重导出；`.wts` → `.engine` 由 `./yolov5 -s` 完成，期间执行全部图优化与 kernel 选择；而 `-d` 与 `-v` 只是反序列化并执行。由于引擎与 TensorRT 版本及 GPU 架构绑定，在 Nano 上生成的引擎只在该 Nano 上有效——这也正是任务 8 要求保留任务 7 的引擎、同时重新编译 `build/` 的原因。

**7.4 关于 `yolov5_video.cpp` 的推理流程（任务 8）。** 预处理必须做 letterbox 而不是简单缩放：先按 `min(640/w, 640/h)` 等比缩放，再用灰度值 114 填充到 640×640；随后用同一组 `scale`、`padW`、`padH` 把预测框映射回原始帧，因此检测框不会变形。OpenCV 读入的帧是 0–255 的 BGR，而 YOLOv5 需要 0–1 的 RGB，所以 `preprocess` 中做了通道反转 `img[2 - c]` 与 `/255.0f` 归一化。推理结束后按 `conf-thres = 0.5` 过滤，并用 IoU 阈值 0.45 的 `cv::dnn::NMSBoxes` 去除重复框。最后写视频使用与 Python 端相同的 `mp4v` 编码，`cv2.waitKey(1)` 既刷新窗口也支持按 ESC 退出。

**7.5 关于加速效果。** 在 Jetson Nano 上，PyTorch 直接推理受限于逐算子的 Python 派发与未融合的 kernel，而 TensorRT 引擎执行的是融合后的计划并使用 FP16 权重。视频任务中差异尤为明显：使用引擎时摄像头预览流畅，而动态图路径会出现掉帧。代价是引擎的一次性构建耗时较长（在 Nano 上需要数分钟），以及上文提到的可移植性损失。

## 8. Experimental Figures / 实验图片

**Flashing the system image (tasks 1–2).**

![Formatting the SD card with SD Card Formatter](images/fig01-sd-card-formatting.png)
*图 1 SD Card Formatter 格式化内存卡界面 / Figure 1 — formatting the SD card with SD Card Formatter*

![Flashing the JetPack 4.5 image with Etcher](images/fig02-image-flashing.png)
*图 2 使用 Etcher 烧录系统镜像（开始、烧录中、验证与完成）/ Figure 2 — flashing the JetPack 4.5 image with Etcher (start, writing, verifying and finished)*

![The system asking whether the new partitions should be formatted](images/fig03-format-prompt.png)
*图 3 烧录过程中系统询问是否格式化，此处选择"取消" / Figure 3 — the format prompt during flashing, where "Cancel" must be chosen*

**Hardware and environment verification (tasks 3–4).**

![The Jetson Nano with the SD card slot and the jumper cap](images/fig04-jetson-nano-hardware.png)
*图 4 Jetson Nano 外观：内存卡卡槽位置与跳线帽短接 / Figure 4 — the Jetson Nano board: SD card slot and the jumper-cap short*

![Verifying PyTorch and torchvision on the Nano](images/fig05-pytorch-torchvision-check.png)
*图 5 在 Nano 上验证 PyTorch 与 torchvision 安装成功 / Figure 5 — verifying the PyTorch and torchvision installation on the Nano*

**Direct YOLOv5 deployment (tasks 5–6).**

![Running YOLOv5 image detection](images/fig06-image-detection-code.png)
*图 6 直接利用 YOLOv5 进行图片检测的代码运行示意图 / Figure 6 — running YOLOv5 image detection directly*

![YOLOv5 image detection result](images/fig07-image-detection-result.png)
*图 7 直接利用 YOLOv5 进行图片检测的结果 / Figure 7 — the resulting detection on a still image*

![Running YOLOv5 video detection from the USB camera](images/fig08-video-detection-code.png)
*图 8 直接利用 YOLOv5 进行视频检测的代码运行示意图 / Figure 8 — running YOLOv5 video detection (case `???` = `0`, the USB camera)*

![YOLOv5 video detection result](images/fig09-video-detection-result.png)
*图 9 直接利用 YOLOv5 进行视频检测的效果 / Figure 9 — the resulting detections on the video stream*

**TensorRT deployment (tasks 7–8).**

![TensorRT image detection with ./yolov5 -d](images/fig10-tensorrt-image-detection.png)
*图 10 利用转换后的 YOLOv5 进行图片检测（`./yolov5 -d xxx.engine ../samples`）/ Figure 10 — image detection with the converted engine*

![The completed yolov5_video.cpp and its build](images/fig11-tensorrt-video-code.png)
*图 11 利用转换后的 YOLOv5 进行视频检测的代码运行示意图 / Figure 11 — building and running the TensorRT video demo*

![TensorRT video detection result](images/fig12-tensorrt-video-result.png)
*图 12 利用转换后的 YOLOv5 进行视频检测的效果（`./yolov5 -v xxx.engine`）/ Figure 12 — video detection with the converted engine*

## 9. Results & Discussion / 结果与讨论

All eight tasks were completed. The JetPack 4.5 image was flashed successfully and the Nano booted with CUDA, cuDNN, TensorRT and OpenCV already available; PyTorch 1.7.0 and torchvision 0.8.1 reported their versions correctly and `torch.cuda.is_available()` returned `True`, confirming that the wheel and the source build match the JetPack CUDA 10.2 toolchain (figures 4–5). Direct deployment then produced correct detections on a still image — the bus in `data/images/bus.jpg` was localised and labelled "bus" together with the surrounding persons (figures 6–7) — and the video command with `--source 0` streamed the USB camera with stable, correctly localised boxes (figures 8–9).

The TensorRT stage required the most care. The pre-trained `.pt` was dumped to `.wts` with `gen_wts.py`, `yololayer.h` was completed with `CLASS_NUM = 80` and `INPUT_H = INPUT_W = 640` (divisible by 32), and the tensorrtx project compiled cleanly against the JetPack TensorRT 7.1 headers. After `./yolov5 -s xxx.wts xxx.engine s` the engine reproduced the same detections as the PyTorch path on the `samples` folder (figure 10) and, with `yolov5_video.cpp` in place, produced a smooth annotated camera stream through `./yolov5 -v xxx.engine` (figures 11–12). The qualitative result is clear: the engine path keeps the frame rate of the camera preview while the eager path visibly drops frames, which is the expected consequence of layer fusion, kernel auto-tuning and FP16 weights on a 128-core Maxwell GPU.

Several points are worth recording. First, the engine is not portable — it is tied to the TensorRT version and GPU architecture, so it must be rebuilt on the target device, which is also why task 8 keeps the task-7 `build/` folder as evidence and only recompiles the executable. Second, the input resolution in `yololayer.h` must agree with the `--imgsz` used when the `.wts` was exported, and the class count must agree with the training data set; any mismatch silently corrupts the output layout and shifts or mislabels the boxes. Third, letterbox preprocessing plus the inverse mapping (`(x - padW) / scale`) is what keeps the boxes undistorted, and forgetting it is the most common source of "shifted box" artefacts in the C++ demo. Fourth, precision and memory are the real limits on this device: 4 GB of LPDDR4 shared between CPU and GPU forces the smallest YOLOv5 variant, and the 5 W power mode throttles the GPU further, so the practical gains come from choosing the right power mode as much as from the engine itself.

八个任务均已完成。JetPack 4.5 镜像烧录成功，Nano 开机后 CUDA、cuDNN、TensorRT 与 OpenCV 均可用；PyTorch 1.7.0 与 torchvision 0.8.1 版本输出正确，`torch.cuda.is_available()` 返回 `True`，说明轮子文件与源码编译结果都与 JetPack 的 CUDA 10.2 工具链匹配（图 4–5）。直接部署阶段，图片检测正确框出并标注了 `data/images/bus.jpg` 中的公交车及其周围的行人（图 6–7）；视频命令使用 `--source 0` 调用 USB 摄像头，检测框定位稳定、画面连续（图 8–9）。

TensorRT 阶段最为关键。先用 `gen_wts.py` 把预训练的 `.pt` 导出为 `.wts`，补全 `yololayer.h` 的 `CLASS_NUM = 80` 与 `INPUT_H = INPUT_W = 640`（可被 32 整除），tensorrtx 项目基于 JetPack 的 TensorRT 7.1 头文件顺利编译通过。执行 `./yolov5 -s xxx.wts xxx.engine s` 生成引擎后，在 `samples` 文件夹上得到了与 PyTorch 路径一致的检测结果（图 10）；替换为 `yolov5_video.cpp` 后，`./yolov5 -v xxx.engine` 输出的摄像头画面流畅且带有正确标注（图 11–12）。定性结论十分明确：引擎路径能够保持摄像头预览的帧率，而动态图路径会出现可见的掉帧，这正是层融合、kernel 自动调优与 FP16 权重在 128 核 Maxwell GPU 上带来的预期效果。

有几点值得记录。第一，引擎不具备可移植性，它与 TensorRT 版本和 GPU 架构绑定，必须在目标设备上重新生成，这也正是任务 8 需要保留任务 7 的 `build/` 作为凭证、而仅重新编译可执行文件的原因。第二，`yololayer.h` 中的输入分辨率必须与导出 `.wts` 时的 `--imgsz` 一致，类别数必须与训练数据集一致；任何不一致都会在无报错的情况下破坏输出布局，导致检测框偏移或类别错标。第三，letterbox 预处理及其逆映射（`(x - padW) / scale`）是保证检测框不变形的关键，忽略它是 C++ 示例中"框偏移"问题最常见的来源。第四，精度与内存才是该设备的真正瓶颈：4GB LPDDR4 需要在 CPU 与 GPU 之间共享，因此只能选用最小的 YOLOv5 变体；5W 功耗模式下 GPU 还会进一步降频，所以实际性能提升既来自引擎本身，也来自合适的功耗模式选择。

## 10. Reference / 参考资料

- [Task book PDF / 实验任务书](../../docs/04-embedded-object-detection-jetson.pdf)
- YOLOv5 official repository: <https://github.com/ultralytics/yolov5>
- tensorrtx (TensorRT implementation of YOLOv5): <https://github.com/wang-xinyu/tensorrtx>
- NVIDIA JetPack 4.5 release notes: <https://developer.nvidia.com/embedded/jetpack>
- NVIDIA Jetson Nano developer kit documentation: <https://developer.nvidia.com/embedded/jetson-nano-developer-kit>
- NVIDIA TensorRT developer guide: <https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/>
- PyTorch for Jetson (aarch64 wheels) forum thread: <https://forums.developer.nvidia.com/t/pytorch-for-jetson-version-1-10-now-available/72048>
- OpenCV `VideoWriter` documentation: <https://docs.opencv.org/4.1.1/dd/d9e/classcv_1_1VideoWriter.html>
- SD Card Formatter: <https://www.sdcard.org/downloads/formatter/>
- balenaEtcher: <https://www.balena.io/etcher/>
