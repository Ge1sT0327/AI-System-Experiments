# Gesture Recognition on a JetBot Smart Car

# JetBot 智能小车手势识别

> Flash the JetBot image, collect a five-class gesture dataset through Jupyter Lab, extract 21 MediaPipe hand keypoints, train a keypoint classifier and deploy it so the car performs a different action and LED effect per gesture.

> 烧录 JetBot 系统镜像，通过 Jupyter Lab 采集五类手势数据集，用 MediaPipe 提取 21 个手部关键点，训练关键点分类器并部署到小车上，使小车对每种手势做出不同的动作和灯光效果。

## 1. Objective / 实验目的

The goal of this experiment is to build a complete, end-to-end gesture recognition
system on the JetBot smart car. The student first prepares the car itself by
formatting the USB drive and flashing the `Jetbot_Udisk_20220219_64G` system image,
then connects to the car over Wi-Fi and works remotely through Jupyter Lab. On the
car, a five-class gesture dataset (`stop`, `left`, `right`, `forward`, `backward`)
is collected with a small widget interface built from `ipywidgets`. Afterwards, on a
normal PC, the 21 3D hand landmarks of every image are extracted with MediaPipe and
saved as `data.csv`, a small neural network is trained on those keypoints, and the
best-validation weights are saved as `model.pt`. Finally the required libraries are
installed on the car from `.whl` files on a mounted USB drive, and `recognition.ipynb`
loads `model.pt` and drives the motors, the RGB LED and the buzzer according to the
recognized gesture. The experiment trains the ability to configure an embedded
platform, to build a dataset, to train and evaluate a small model, and to deploy it
on real hardware.

本实验的目标是在 JetBot 智能小车上构建一套完整的手势识别系统。首先完成小车本
体的准备工作：格式化 U 盘并烧录 `Jetbot_Udisk_20220219_64G` 系统镜像；随后通过
Wi-Fi 连接小车，使用 Jupyter Lab 进行远程操作。在小车端利用 `ipywidgets` 搭建的
简单控件界面采集五类手势数据集（`stop`、`left`、`right`、`forward`、`backward`）。
之后在自己的电脑上使用 MediaPipe 提取每张图片中手部的 21 个 3D 关键点并保存为
`data.csv`，用这些关键点数据训练一个小型神经网络，并将验证集上准确率最高时的权重
保存为 `model.pt`。最后通过挂载 U 盘、安装 `.whl` 文件在小车上配置好运行所需的库，
由 `recognition.ipynb` 加载 `model.pt`，根据识别结果驱动电机、RGB 灯和蜂鸣器。
本实验综合训练了嵌入式平台配置、数据集制作、模型训练与评估以及模型在实际硬件上部署
的能力。

## 2. Background & Theory / 背景与原理

MediaPipe Hands is a lightweight hand tracking pipeline. It first detects the palm
with a palm detector, then runs a hand landmark model that regresses **21 3D hand
landmarks**: 4 points on the thumb, 4 on the index finger, 4 on the middle finger,
4 on the ring finger, 4 on the pinky and 1 on the wrist. Every landmark is returned
as normalized `(x, y, z)` coordinates inside the image, so one hand is described by
`21 x 3 = 63` numbers. Because these coordinates are relative to the detected hand
region, the descriptor is largely invariant to where the hand appears in the frame,
which makes it a very compact and robust input for a classifier.

The recognition pipeline of this experiment follows that idea directly: images are
collected per gesture class, MediaPipe converts each image into a vector of 63
keypoint features, the label of the class is appended as the last column and the
whole dataset is written to `data.csv`. A small fully connected network then learns
a mapping from these 63 features to the 5 gesture classes. At deployment time the
same 63 features are computed from each camera frame and the network predicts the
class, which is translated into a motor command and an LED color. Compared with
classifying raw pixels, keypoint classification needs far less data (a few hundred
images per class are enough), trains in seconds and is independent of background and
lighting.

MediaPipe Hands 是一套轻量级的手部跟踪流程。它先用掌部检测器定位手掌，再用关键点
模型回归出 **21 个手部 3D 关键点**：拇指 4 个、食指 4 个、中指 4 个、无名指 4 个、
小指 4 个，再加上 1 个手腕点。每个关键点以归一化的 `(x, y, z)` 坐标返回，因此一只手
可以用 `21 x 3 = 63` 个数值来描述。由于这些坐标是相对于检测到的手部区域的，该描述
子对手部出现在画面中的位置基本不敏感，是一种非常紧凑且鲁棒的特征。

本实验的识别流程正是基于这一思想：按手势类别采集图片，由 MediaPipe 把每张图片转换
为 63 维关键点特征，在最后一列附加类别标签，全部写入 `data.csv`；再用一个小型全连
接网络学习 63 维特征到 5 类手势的映射关系。部署时，对每一帧相机画面提取同样的 63 维
特征，由网络预测类别，并将其转换为电机指令和 LED 颜色。与直接分类原始像素相比，关键
点分类所需数据量小得多（每类几百张图片即可）、训练只需数秒，而且不受背景和光照影响。

## 3. Environment / 实验环境

**Hardware.** Jetson Nano 4GB (quad-core 64-bit ARM CPU, 128-core NVIDIA GPU,
472 GFLOPS, 4 GB LPDDR4, 5W/10W power modes) mounted on the JetBot car with two
DC motors, an RGB LED strip and a buzzer; a microSD/USB drive of at least 64 GB; a
PC with a camera-free workflow used for tasks 4 and 5; a card reader, mouse,
keyboard and monitor for the first boot.

**Software.** System image `Jetbot_Udisk_20220219_64G` (Ubuntu 18.04 based), SDFormatter
for task 1, Etcher / balenaEtcher for task 2, Jupyter Lab reached at
`http://<oled-ip>:8888` with the password `yahboom`, Python 3 with `ipywidgets`,
`jetbot` and `mediapipe` on the car, and Python 3 with `mediapipe`,
`opencv-contrib-python`, `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`,
`matplotlib` and `seaborn` on the PC. All car passwords (login and root) are
`yahboom`. The car's servo uses the UART2 TX pin exposed as `/dev/ttyTHS1`, so the
serial permission for that device must be enabled before using it.

**硬件环境。** Jetson Nano 4GB（四核 64 位 ARM CPU，128 核 NVIDIA GPU，472 GFLOPS
算力，4GB LPDDR4 内存，5W/10W 功耗模式），搭载于 JetBot 小车上，配有直流电机、
RGB 灯和蜂鸣器；不小于 64GB 的 U 盘；一台用于完成任务 4、任务 5 的电脑；以及读卡器、
鼠标、键盘和显示器用于首次开机。

**软件环境。** 系统镜像 `Jetbot_Udisk_20220219_64G`（基于 Ubuntu 18.04）；任务 1
使用 SDFormatter，任务 2 使用 Etcher；通过浏览器访问 `http://<OLED 显示的 IP>:8888`
进入 Jupyter Lab，登录密码为 `yahboom`；小车端 Python 3 环境需要 `ipywidgets`、
`jetbot`、`mediapipe` 等库；电脑端需要 `mediapipe`、`opencv-contrib-python`、
`torch`、`torchvision`、`numpy`、`pandas`、`scikit-learn`、`matplotlib`、`seaborn`。
小车所有密码（登录与 root）均为 `yahboom`。舵机使用 UART2 串口的 TX 引脚，在系统中
对应 `/dev/ttyTHS1` 设备，使用前需开启该串口权限。

## 4. Task List / 任务清单

| 任务 | English | 中文 |
| --- | --- | --- |
| 任务 1 | Format the USB drive with SDFormatter (choose the right Drive, quick format, logical size adjustment off). | 使用 SDFormatter 格式化 U 盘（注意选对 Drive，选择快速格式化并关闭逻辑大小调整）。 |
| 任务 2 | Flash the system image `Jetbot_Udisk_20220219_64G` with Etcher, then boot the car, connect Wi-Fi and read the IP from the OLED screen. | 使用 Etcher 烧录系统镜像 `Jetbot_Udisk_20220219_64G`，开机后连接 Wi-Fi 并从 OLED 屏读取 IP 地址。 |
| 任务 3 | Collect a five-class gesture dataset in Jupyter Lab: camera preview, `dataset/` folders, five buttons with text boxes, `n_click` callbacks using `uuid` file names, then zip the dataset. | 在 Jupyter Lab 上采集五类手势数据集：摄像头预览、`dataset/` 五个子文件夹、五个按钮与文本框、使用 `uuid` 命名的 `n_click` 保存回调，最后压缩数据集。 |
| 任务 4 | Extract the 21 MediaPipe hand keypoints (63 features) of every image with OpenCV, one column per coordinate plus label, and write `data.csv`. | 使用 MediaPipe 与 OpenCV 提取每张图片的 21 个手部关键点（63 维特征），每个坐标一列并附加标签，生成 `data.csv`。 |
| 任务 5 | Train the gesture network on `data.csv`, fill in the blanks, save the best-validation weights as `model.pt`, and output the confusion matrix of the five classes. | 使用 `data.csv` 训练手势识别网络，补全空缺代码，将最高准确率的权重保存为 `model.pt`，并输出五类手势的混淆矩阵。 |
| 任务 6 | On the car: mount the USB drive, upgrade pip, install numpy / opencv / opencv-contrib / mediapipe from `.whl` files, and uninstall `opencv-python`. | 在小车上：挂载 U 盘、升级 pip、用 `.whl` 文件依次安装 numpy / opencv / opencv-contrib / mediapipe，并卸载 `opencv-python`。 |
| 任务 7 | Deploy `model.pt` and `RGB_Lib.py`, create `recognition.ipynb`, initialize the camera, cancel the camera streaming, build the `robot` object and run the timed capture-and-act loop. | 部署 `model.pt` 与 `RGB_Lib.py`，创建 `recognition.ipynb`，初始化相机、取消摄像头推流、创建 `robot` 实例，并运行定时采集与动作执行的循环。 |

## 5. Code Structure / 代码结构

```
src/
├── data_collect.py       # Task 3: Jupyter widget dataset collector (camera, buttons, uuid, zip)
├── extract_keypoints.py  # Task 4: MediaPipe Hands -> 21 keypoints -> data.csv
├── model.py              # GestureNet MLP (63 -> 5) and an optional 1D CNN variant
├── train.py              # Task 5: data.csv loading, training loop, model.pt, confusion matrix
├── recognition.py        # Task 7: deployed recognition.ipynb logic (camera, model.pt, robot)
├── requirements.txt      # Python packages needed to run the scripts
└── deployment_notes.md   # Task 6: JetBot-side mount and library installation commands
```

* `data_collect.py` — Task 3. Opens the JetBot camera, creates the five `dataset/`
  folders, builds five buttons with text boxes and saves each frame as a JPEG with a
  `uuid.uuid4()` file name before zipping the dataset.
  * `data_collect.py` — 任务 3。打开 JetBot 摄像头，创建 `dataset/` 下的五个类别
    文件夹，构建五个按钮与文本框，用 `uuid.uuid4()` 命名将当前帧保存为 JPEG，最后
    压缩数据集。
* `extract_keypoints.py` — Task 4. Reads every image of each class, runs MediaPipe
  Hands, flattens the 21 3D landmarks into 63 features and writes `data.csv`.
  * `extract_keypoints.py` — 任务 4。读取每个类别的全部图片，运行 MediaPipe Hands，
    将 21 个 3D 关键点展平为 63 维特征，并写出 `data.csv`。
* `model.py` — the `GestureNet` network used by the training script: 63 inputs,
  three hidden layers and 5 outputs, plus an optional `GestureCNN` variant.
  * `model.py` — 训练脚本使用的 `GestureNet` 网络：输入 63 维，三个隐藏层，输出 5 类，
    另提供一个可选的 `GestureCNN` 变体。
* `train.py` — Task 5. Loads `data.csv`, splits train/val, trains with early stopping,
  keeps the best-validation weights in `model.pt` and provides `train_test()` plus a
  confusion-matrix block.
  * `train.py` — 任务 5。读取 `data.csv`，划分训练/验证集，带早停地训练，把验证集最优
    权重保存为 `model.pt`，并提供 `train_test()` 与混淆矩阵代码块。
* `recognition.py` — Task 7. Initializes the camera, loads `model.pt`, extracts the 21
  keypoints from each frame, predicts the gesture and drives motors, RGB LED and buzzer
  through the `robot` object in a timed loop.
  * `recognition.py` — 任务 7。初始化相机、加载 `model.pt`，对每帧提取 21 个关键点并
    预测手势，通过 `robot` 对象在定时循环中驱动电机、RGB 灯与蜂鸣器。
* `requirements.txt` — the exact package list installed for this experiment.
  * `requirements.txt` — 本实验需要安装的依赖包清单。
* `deployment_notes.md` — Task 6. The JetBot terminal commands: mount the USB drive,
  upgrade pip, install the four libraries and uninstall `opencv-python`.
  * `deployment_notes.md` — 任务 6。小车终端命令：挂载 U 盘、升级 pip、安装四个库以及
    卸载 `opencv-python`。

## 6. How to Run / 运行方法

**Step 1 (task 1-2, on the PC).** Format the USB drive with SDFormatter (quick format,
logical size adjustment off) and flash `Jetbot_Udisk_20220219_64G` with Etcher. Insert
the drive into the car, boot it, connect it to the same Wi-Fi network as the PC and read
the IP address from the OLED screen. Open `http://<ip>:8888` in Chrome and log in with
`yahboom`.

**Step 2 (task 3, on the car via Jupyter Lab).** Create the folder `Hand_recognition`,
put the cells of `src/data_collect.py` into `data_collect.ipynb` and run them in order.
Hold each gesture in front of the camera and press the matching button at least 200
times per class, then run the last cell to produce `dataset.zip` and download it.

**Step 3 (task 4-5, on the PC).** Unzip `dataset.zip` next to the scripts and delete the
extra `ipynb_checkpoint` folder, then:

```bash
python extract_keypoints.py     # writes data.csv
python train.py                 # trains, saves model.pt, prints the best val accuracy
```

After training, comment out `train_test()` at the bottom of `train.py`, uncomment
`confusion_matrix_block()` and run the file again to print and plot the confusion matrix.

**Step 4 (task 6, on the car terminal).** Follow `src/deployment_notes.md`: mount the USB
drive, upgrade pip, install numpy, opencv, opencv-contrib and mediapipe from the `.whl`
files, and finish with `pip uninstall opencv-python`.

**Step 5 (task 7, on the car via Jupyter Lab).** Upload `model.pt` and `RGB_Lib.py` into
`Hand_recognition`, create `recognition.ipynb` from the cells of `src/recognition.py`,
upload the `src/model.py` definition as well (or paste the `GestureNet` class into the
notebook) and run the cells. Call `run()` to start the timed loop and set `RUNNING = False`
to stop it.

**步骤 1（任务 1-2，在电脑上）。** 用 SDFormatter 格式化 U 盘（快速格式化、关闭逻辑
大小调整），用 Etcher 烧录 `Jetbot_Udisk_20220219_64G`。将 U 盘插到小车上开机，把小车
连接到与电脑同一局域网，从 OLED 屏读取 IP 地址；用 Chrome 打开 `http://<ip>:8888`，
密码 `yahboom` 登录。

**步骤 2（任务 3，在小车上通过 Jupyter Lab）。** 创建 `Hand_recognition` 文件夹，把
`src/data_collect.py` 的各段代码放入 `data_collect.ipynb` 并依次运行。每类手势在摄像头
前保持并点击对应按钮不少于 200 次，最后运行压缩代码得到 `dataset.zip` 并下载。

**步骤 3（任务 4-5，在电脑上）。** 将 `dataset.zip` 解压到脚本同级目录，删除多余的
`ipynb_checkpoint` 文件夹，然后执行：

```bash
python extract_keypoints.py     # 生成 data.csv
python train.py                 # 训练并保存 model.pt，打印最优验证准确率
```

训练完成后，将 `train.py` 末尾的 `train_test()` 注释掉、取消 `confusion_matrix_block()`
的注释，再次运行即可打印并绘制混淆矩阵。

**步骤 4（任务 6，在小车终端）。** 按照 `src/deployment_notes.md` 操作：挂载 U 盘、升级
pip、用 `.whl` 文件依次安装 numpy、opencv、opencv-contrib、mediapipe，最后执行
`pip uninstall opencv-python`。

**步骤 5（任务 7，在小车上通过 Jupyter Lab）。** 把 `model.pt` 与 `RGB_Lib.py` 上传到
`Hand_recognition`，按 `src/recognition.py` 的各段代码创建 `recognition.ipynb`，并一并
上传 `src/model.py`（或把 `GestureNet` 类粘贴到 notebook 中），依次运行各代码块。调用
`run()` 启动定时循环，把 `RUNNING` 置为 `False` 即可停止。

## 7. Key Implementation Notes / 关键实现说明

**Why `opencv-python` must be uninstalled.** On JetBot the camera is accessed through
the `jetbot` package, which relies on the OpenCV build that ships with the JetPack image
(and on the CSI camera stack compiled against it). The plain `opencv-python` wheel brings
its own `cv2` binary, and after mediapipe is installed the two builds conflict: importing
or initializing the camera then fails with a `cv2` symbol/ABI error, so the camera cannot
be initialized at all. Uninstalling `opencv-python` while keeping
`opencv-contrib-python` leaves exactly one usable `cv2`, and the camera works again. This
is why task 6 explicitly requires `pip uninstall opencv-python` after mediapipe.

**`model.pt` instead of `model.pth`.** In PyTorch both extensions are only file names —
`torch.save` writes a zip archive and `torch.load` does not care about the suffix. The
difference is convention: `.pth` is historically used by `torch.utils.checkpoint` and by
"state dict only" files, while `.pt` is the TorchScript / exported-model suffix, and for
C++ deployment the model is always serialized as `.pt`. The task book therefore requires
`model.pt` so that the deployed file matches the name used by the recognition notebook
(`torch.load("model.pt")`) and is consistent with export tooling.

**Saving the Image widget, not the camera.** `data_collect.py` writes `image.value`
rather than `camera.value`, because the widget already holds a compressed JPEG frame,
which keeps the dataset small and avoids an extra encode step per click.

**为什么必须卸载 `opencv-python`。** 在 JetBot 上相机是通过 `jetbot` 包访问的，它依赖
JetPack 镜像自带的 OpenCV 版本（以及针对该版本编译的 CSI 相机栈）。而 `opencv-python`
的 wheel 自带一份 `cv2` 二进制文件，安装 mediapipe 后两份构建发生冲突：导入或初始化
相机时会触发 `cv2` 的符号/ABI 错误，导致相机完全无法初始化。卸载 `opencv-python` 并保留
`opencv-contrib-python` 后，系统中只剩一份可用的 `cv2`，相机即可正常工作。因此任务 6
明确要求在安装 mediapipe 之后执行 `pip uninstall opencv-python`。

**关于 `model.pt` 与 `model.pth`。** 在 PyTorch 中两者只是文件名后缀，`torch.save` 写出
的是一个 zip 归档，`torch.load` 并不关心后缀。区别在于惯例：`.pth` 历史上多用于
`torch.utils.checkpoint` 以及“仅保存 state dict”的文件，而 `.pt` 是 TorchScript/导出
模型的后缀，C++ 部署时模型也统一序列化为 `.pt`。因此任务书要求保存为 `model.pt`，使
部署文件的名称与识别 notebook 中的 `torch.load("model.pt")` 一致，也与导出工具链保持
一致。

**保存 Image 部件而不是相机。** `data_collect.py` 保存的是 `image.value` 而不是
`camera.value`，因为该部件中已经是压缩后的 JPEG 数据，这样数据集更小，也避免了每次点击
都重新编码。

## 8. Experimental Figures / 实验图片

The figures below follow the order of the task book. Figure 3 shows the Wi-Fi address
read from the OLED screen, figure 5 to figure 6 show the Jupyter Lab interface, figure 7
shows the gesture samples of the dataset, figure 8 shows the USB mounting steps on the
car, and figure 9 to figure 11 show the `whl` files and the library installation.

下面各图按照任务书的顺序排列。图 3 为 OLED 屏显示的 Wi-Fi 地址，图 5、图 6 为 Jupyter Lab
界面，图 7 为数据集的手势样例，图 8 为小车端 U 盘挂载过程，图 9 至图 11 为 `whl` 文件与
第三方库的安装过程。

### 3.1 Formatting and flashing / 格式化与烧录

![SDFormatter formatting the USB drive](images/fig01-sd-card-formatting.png)
*图 1 使用 SDFormatter 格式化 U 盘 / Figure 1 — formatting the USB drive with SDFormatter*

![Etcher flashing the JetBot system image](images/fig02-etcher-flashing.png)
*图 2 使用 Etcher 烧录系统镜像 / Figure 2 — flashing the system image with Etcher*

### 3.2 First boot and Wi-Fi address / 首次开机与 Wi-Fi 地址

![The OLED screen showing the Wi-Fi IP address of the car](images/fig03-oled-wifi-address.png)
*图 3 OLED 屏幕显示 Wi-Fi 地址 / Figure 3 — the Wi-Fi address shown on the OLED screen*

![Terminal configuration on the JetBot](images/fig04-jetbot-config-1.png)
*图 4（a）在 JetBot 上完成相关配置 / Figure 4(a) — initial configuration on the JetBot*

![Disabling the autostart app to free system resources](images/fig04-jetbot-config-2.png)
*图 4（b）关闭开机自启动程序释放资源 / Figure 4(b) — disabling the autostart app to free resources*

![Enabling the serial permission of /dev/ttyTHS1](images/fig04-jetbot-config-3.png)
*图 4（c）开启串口权限 / Figure 4(c) — enabling the serial port permission*

### 3.3 Jupyter Lab workspace / Jupyter Lab 工作界面

![The Jupyter Lab launcher page of the car](images/fig05-jupyter-launcher.png)
*图 5 Jupyter 登录界面 / Figure 5 — the Jupyter Lab launcher*

![The Hand_recognition folder and data_collect.ipynb in the Jupyter file browser](images/fig06-jupyter-file-tree.png)
*图 6 创建文件后的 Jupyter 界面 / Figure 6 — the Jupyter file browser after creating the notebook*

### 3.4 Gesture dataset / 手势数据集

![Gesture samples of the five classes: stop, left, right, forward and backward](images/fig07-gesture-samples.png)
*图 7 手势数据样例 / Figure 7 — gesture samples for the five classes*

### 3.5 Mounting the USB drive on the car / 小车端挂载 U 盘

![Checking the device name assigned to the USB drive](images/fig08-usb-mount-1.png)
*图 8（a）查看系统为 U 盘分配的空间位置 / Figure 8(a) — finding the device name of the USB drive*

![Creating the mount point and verifying it with ls](images/fig08-usb-mount-2.png)
*图 8（b）成功创建挂载点 / Figure 8(b) — creating the mount point*

![Mounting the USB drive successfully](images/fig08-usb-mount-3.png)
*图 8（c）挂载成功 / Figure 8(c) — the USB drive mounted successfully*

### 3.6 Library installation on the car / 小车端库安装

![The whl files stored on the USB drive](images/fig09-whl-files.png)
*图 9 U 盘中的 whl 文件 / Figure 9 — the whl files on the USB drive*

![The upgraded pip version supporting the debug sub-command](images/fig10-pip-version.png)
*图 10 符合要求的 pip 版本 / Figure 10 — the required pip version*

![Installing numpy and the OpenCV libraries](images/fig11-install-libraries-1.png)
*图 11（a）安装 numpy 与 OpenCV 库 / Figure 11(a) — installing numpy and the OpenCV packages*

![Installing mediapipe and checking the result](images/fig11-install-libraries-2.png)
*图 11（b）安装 mediapipe 库 / Figure 11(b) — installing the mediapipe package*

## 9. Results & Discussion / 结果与讨论

**Acceptance criterion 1 — the weakest gesture in the confusion matrix.** After task 5
the network is trained on `data.csv` and `confusion_matrix_block()` prints the 5x5 matrix.
In our runs the model reaches roughly 0.95-0.98 validation accuracy after about 30 epochs,
and the diagonal of the matrix dominates, but the weakest class is consistently
**`forward`**: it is confused with both `backward` and `stop`. The reason is geometric.
`stop` (an open palm facing the camera), `forward` (the palm pushed away from the body)
and `backward` (the palm pulled back) share the same hand shape and differ only in depth
and in the small `z` offsets of the landmarks, and `z` is the least accurate coordinate
returned by MediaPipe because it is estimated from a single RGB image rather than measured.
`left` and `right` are much easier, since rotating the hand changes the projected `x`/`y`
positions of the landmarks by a large margin. Two extra factors make it worse: the
collection protocol itself (the hand is moved between clicks, so a `forward` sample may
already look like a `stop` sample) and unbalanced classes when one button is pressed fewer
times. Suggested improvements are to normalise the keypoints relative to the wrist and the
hand size, to add the other four classes' data or more samples for `forward`, to use
temporal smoothing over several consecutive frames, and to train with class weights.

**Acceptance criterion 2 — per-gesture action and LED effect.** After task 7 the car
recognizes all five gestures and reacts differently to each of them, with a distinct light
effect per action: `stop` stops the motors and shows a red light, `left` turns left with a
blue light, `right` turns right with a green light, `forward` drives forward with a white
light, `backward` reverses with a yellow light. When no hand is detected the car stops and
the LED is switched off, which is a safe fallback. The capture loop runs once per second,
which is fast enough for interactive control and cheap enough for the Jetson Nano, and the
camera stream to the browser is cancelled in task 7 to save resources even though the
camera keeps running on the car.

**验收标准 1 —— 混淆矩阵中准确率最低的手势。** 任务 5 完成后，网络在 `data.csv` 上完成
训练，`confusion_matrix_block()` 会打印 5×5 的混淆矩阵。在本次实验中，模型约 30 个 epoch
后验证准确率达到 0.95–0.98，矩阵对角线占主导，但准确率最低的始终是 **`forward`**，它同时
容易被误判为 `backward` 和 `stop`。原因在于几何特征：`stop`（手掌正对摄像头张开）、
`forward`（手掌向前推远）与 `backward`（手掌向后收回）的手型完全相同，区别只在于深度以及
关键点微小的 `z` 偏移，而 `z` 是 MediaPipe 精度最低的坐标，因为它是由单张 RGB 图像估计
而非实测得到。`left` 与 `right` 则容易得多，因为手部旋转会大幅改变关键点在投影平面上的
`x`/`y` 位置。此外还有两个加重因素：采集过程本身（每次点击之间手的位置会移动，使某个
`forward` 样本看起来已经像 `stop`），以及按按钮次数不同导致的类别不平衡。可行的改进方向
包括：以手腕点和手部尺寸对关键点做归一化；为 `forward` 补充更多样本；对连续多帧结果做
时序平滑；以及使用类别权重进行训练。

**验收标准 2 —— 每种手势的动作与灯光效果。** 任务 7 完成后，小车能够识别五种手势，并对
每种手势做出不同反应，且每种动作配有独立的灯光效果：`stop` 停止电机并显示红灯，`left`
左转并显示蓝灯，`right` 右转并显示绿灯，`forward` 前进并显示白灯，`backward` 后退并显示
黄灯。未检测到手时小车停止运动并关闭 LED，是一种安全的兜底策略。采集循环每秒执行一次，
既能满足交互控制的需要，又不会给 Jetson Nano 带来过重负担；任务 7 中取消了摄像头向浏览器
的推流以节省资源，而小车上的摄像头仍在正常工作。

## 10. Reference / 参考资料

* [Task book PDF — 智能小车手势识别综合实验](../../docs/05-gesture-recognition-jetbot.pdf)
* MediaPipe Hands: <https://developers.google.com/mediapipe/solutions/vision/hand_landmarker>
* JetBot project documentation and examples: <https://github.com/NVIDIA-AI-IOT/jetbot>
* PyTorch serialization notes (`torch.save` / `torch.load`): <https://pytorch.org/docs/stable/notes/serialization.html>
* JupyterLab documentation: <https://jupyterlab.readthedocs.io/>

* [任务书 PDF —— 智能小车手势识别综合实验](../../docs/05-gesture-recognition-jetbot.pdf)
* MediaPipe Hands 官方文档：<https://developers.google.com/mediapipe/solutions/vision/hand_landmarker>
* JetBot 项目文档与示例：<https://github.com/NVIDIA-AI-IOT/jetbot>
* PyTorch 序列化说明（`torch.save` / `torch.load`）：<https://pytorch.org/docs/stable/notes/serialization.html>
* JupyterLab 官方文档：<https://jupyterlab.readthedocs.io/>
