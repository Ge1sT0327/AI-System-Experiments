# Training an Image Classifier on CIFAR-10 with PyTorch

# 使用 PyTorch 在 CIFAR-10 上训练图像分类器

> Complete solution for the open-source deep-learning platform assignment: build a small CNN (MyNet), train it on CIFAR-10 with cross-entropy loss and SGD, and evaluate overall and per-class accuracy on the test set (tasks 0-8).

> 开源深度学习平台作业的完整实现：构建小型卷积网络 MyNet，用交叉熵损失与 SGD 在 CIFAR-10 上训练，并在测试集上评估总体准确率与各类别准确率（任务 0-8）。

## 1. Objective / 实验目的

The goal of this experiment is to become familiar with an open-source deep-learning platform (PyTorch) by building a complete image-classification pipeline from scratch. We load and normalise CIFAR-10 with `torchvision`, define a convolutional network (`MyNet`) composed of two convolution layers and three fully connected layers, define the loss function and the optimiser, train the network on the training split, and then measure its performance on the test split both globally and per class. Additional goals are to learn how to submit a job to the university high-performance computing cluster with JSUB, to move training onto a GPU and compare it with CPU training, and finally to improve the model by widening its convolution layers.

本实验的目的是通过从零搭建一条完整的图像分类流水线来熟悉开源深度学习平台 PyTorch。我们使用 `torchvision` 加载并规范化 CIFAR-10 数据集，定义一个由两个卷积层和三个全连接层组成的卷积神经网络 `MyNet`，定义损失函数与优化器，在训练集上训练网络，然后在测试集上分别统计总体准确率与各类别准确率。此外还要学习使用 JSUB 向学校高性能计算集群提交任务，将训练迁移到 GPU 上并与 CPU 训练进行效率对比，最后通过增加卷积层特征通道数来改进模型。

## 2. Background & Theory / 背景与原理

CIFAR-10 contains 60 000 colour images of size 3x32x32 belonging to ten classes (`plane, car, bird, cat, deer, dog, frog, horse, ship, truck`): 50 000 for training and 10 000 for testing. Raw pixel values lie in [0, 1] after `ToTensor`, so a per-channel normalisation with mean 0.5 and standard deviation 0.5 maps them to [-1, 1], which centres the inputs and makes optimisation more stable.

The classifier is a convolutional neural network. A convolution layer slides learnable 5x5 kernels over the input and produces feature maps, so local spatial patterns such as edges and colour blobs are detected with very few parameters. A 2x2 max-pooling layer halves the spatial resolution and gives the representation a small amount of translation invariance. Fully connected layers at the end combine the extracted features into ten class scores (logits).

Training minimises the classification cross-entropy between the predicted logits and the one-hot labels. The gradient of this loss with respect to every weight is computed by back propagation, and stochastic gradient descent with momentum 0.9 updates the parameters: the momentum term accumulates a running average of past gradients and damps the oscillation of plain SGD.

CIFAR-10 包含 6 万张 3x32x32 的彩色图像，分为十个类别（`plane, car, bird, cat, deer, dog, frog, horse, ship, truck`），其中 5 万张用于训练、1 万张用于测试。经过 `ToTensor` 后像素值位于 [0, 1]，再用均值 0.5、标准差 0.5 做逐通道规范化即可映射到 [-1, 1]，使输入以零为中心，训练更稳定。

分类器是一个卷积神经网络。卷积层用可学习的 5x5 卷积核在输入上滑动生成特征图，因此只需很少的参数就能检测边缘、色块等局部空间模式；2x2 最大池化层把空间分辨率减半，并带来一定的平移不变性；最后用全连接层把提取到的特征组合成十个类别的得分（logits）。

训练的目标是最小化预测 logits 与真实标签之间的分类交叉熵。该损失对每个权重的梯度通过反向传播计算，再由动量 0.9 的随机梯度下降更新参数：动量项累积历史梯度的滑动平均，从而抑制普通 SGD 的震荡。

## 3. Environment / 实验环境

The code targets the university high-performance computing cluster. Task 0 requires anaconda3 at `/apps/software/anaconda3`, a conda environment named `pytorch` that already contains PyTorch, and the JSUB scheduler; jobs go to the `aiai` queue and request one GPGPU on the `gpu14` node. The same code runs locally on a CPU-only machine, where the device simply falls back to `cpu`. The reported results in section 8 were obtained with Python 3.9, PyTorch 1.13 (CUDA 11.7) and torchvision 0.14.

本实验代码面向学校高性能计算集群。任务 0 需要位于 `/apps/software/anaconda3` 的 anaconda3、一个已安装 PyTorch 的名为 `pytorch` 的 conda 环境以及 JSUB 调度系统；任务提交到 `aiai` 队列，并在 `gpu14` 节点上申请 1 块 GPGPU。同一份代码也可以在没有 GPU 的本地机器上运行，此时设备自动回退为 `cpu`。第 8 节给出的结果基于 Python 3.9、PyTorch 1.13（CUDA 11.7）和 torchvision 0.14。

## 4. Task List / 任务清单

| 任务 | English | 中文 |
| --- | --- | --- |
| 0 | Learn the supercomputing platform: edit the JSUB script and submit it to the `aiai` queue; check the GPU environment with `check_pytorch.py` | 学习超算平台使用方法：修改 JSUB 脚本并提交到 `aiai` 队列，用 `check_pytorch.py` 检查 GPU 环境 |
| 1 | Load CIFAR-10 with `torchvision.datasets`, build the `ToTensor` + `Normalize` transform and the two `DataLoader` objects | 用 `torchvision.datasets` 加载 CIFAR-10，构建 `ToTensor` + `Normalize` 变换与两个 `DataLoader` |
| 2 | Define the convolutional network `MyNet` (conv1 3->6 k5, pool, conv2 6->16 k5, fc1, fc2, fc3) | 定义卷积神经网络 `MyNet`（conv1 3->6 k5、池化、conv2 6->16 k5、三个全连接层） |
| 3 | Define the loss function: `nn.CrossEntropyLoss` and `optim.SGD(lr=0.001, momentum=0.9)` | 定义损失函数：`nn.CrossEntropyLoss` 与 `optim.SGD(lr=0.001, momentum=0.9)` |
| 4 | Train the classifier for 2 epochs and save the parameters to `cifar_net.pth` | 训练分类器 2 轮，并把参数保存到 `cifar_net.pth` |
| 5 | Evaluate the trained model on the whole test set and report the overall accuracy | 在完整测试集上评估训练好的模型，报告总体准确率 |
| 6 | Report the prediction accuracy of every single class on the test set | 统计测试集上每个类别的预测准确率 |
| 7 | Train on the GPU (`mynet.to(device)`, `data[0].to(device)`) and compare the speed with CPU training | 在 GPU 上训练（`mynet.to(device)`、`data[0].to(device)`），并与 CPU 训练比较速度 |
| 8 | Improve the model by changing the number of feature channels of the two convolution layers and compare accuracies | 改进模型：修改两个卷积层的特征通道数并对比准确率 |

## 5. Code Structure / 代码结构

```
experiments/01-image-classifier-cifar10/
|-- README.md            # this bilingual report / 本双语实验报告
|-- requirements.txt     # Python dependencies / Python 依赖包
`-- src/
    |-- check_pytorch.py # task 0: print torch version and CUDA availability / 任务 0：打印 torch 版本与 CUDA 可用性
    |-- myjob.sh         # task 0: JSUB script submitted to the aiai queue / 任务 0：提交到 aiai 队列的 JSUB 脚本
    |-- data.py          # task 1: CIFAR-10 datasets, normalisation and DataLoaders / 任务 1：CIFAR-10 数据集、规范化与数据加载器
    |-- model.py         # task 2: the MyNet convolutional network / 任务 2：MyNet 卷积神经网络
    |-- train.py         # tasks 3/4/7/8: loss, SGD, training loop, model saving, device selection / 任务 3/4/7/8：损失、SGD、训练循环、模型保存、设备选择
    `-- evaluate.py      # tasks 5/6: overall accuracy and per-class accuracy / 任务 5/6：总体准确率与各类别准确率
```

Each file is short and single-purpose: `data.py` owns every dataset detail, `model.py` owns the architecture only, `train.py` and `evaluate.py` are entry scripts with `argparse`, so a channel width or a device can be changed from the command line without editing the source.

每个文件都很短且职责单一：`data.py` 只负责数据集的全部细节，`model.py` 只描述网络结构，`train.py` 与 `evaluate.py` 是带 `argparse` 的入口脚本，因此无需修改源码即可在命令行中改变通道数或设备。

## 6. How to Run / 运行方法

Install the dependencies and check the environment (task 0):

```bash
cd experiments/01-image-classifier-cifar10
pip install -r requirements.txt
cd src
python check_pytorch.py
```

Submit the environment check to the cluster queue (task 0); the output is written to `output.<jobid>` and errors to `error.<jobid>`:

```bash
cd src
jsub < myjob.sh
```

Inspect the data loaders and the network architecture (tasks 1 and 2):

```bash
python data.py --batch-size 4
python model.py
```

Train on the CPU and then evaluate (tasks 3, 4, 5 and 6):

```bash
python train.py --device cpu --epochs 2 --batch-size 4 --out cifar_net_cpu.pth
python evaluate.py --model cifar_net_cpu.pth --device cpu
```

Train on the GPU, evaluate and compare the wall-clock time with the CPU run (task 7):

```bash
python train.py --device cuda --epochs 2 --batch-size 4 --out cifar_net.pth
python evaluate.py --model cifar_net.pth --device cuda
```

Widen the convolution layers and compare the accuracies (task 8):

```bash
python train.py --device cuda --conv1-out 12 --conv2-out 32 --out cifar_net_wide.pth
python evaluate.py --model cifar_net_wide.pth --device cuda
```

## 7. Key Implementation Notes / 关键实现说明

**Data normalisation.** `transforms.Compose([ToTensor(), Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))])` converts the PIL images to tensors and rescales each channel from [0, 1] to [-1, 1]. Only the training loader uses `shuffle=True`; the test loader keeps the original order, and both use `num_workers=2` so that loading overlaps with the forward/backward computation.

**Architecture and the 800/400 typo.** The task book prints `Linear(in_features=800, out_features=120)`, but with 3x32x32 inputs the tensor entering the first fully connected layer is 16x5x5 = 400. Since 16·s² = 800 has no integer solution, no square feature map can ever yield 800 features: the 800 in the assignment is a typo. `model.py` therefore uses `nn.Linear(16*5*5, 120)` (the classic value of this network) and documents the discrepancy, which keeps the forward pass mathematically consistent and runnable.

**Training loop.** For every mini-batch the order is `optimizer.zero_grad()` -> forward -> `criterion(outputs, labels)` -> `loss.backward()` -> `optimizer.step()`. Forgetting `zero_grad()` would accumulate gradients across batches. The loss is logged as a running average over `--log-interval` batches. The task book uses `tqdm.notebook`, which only works inside Jupyter, so the plain-`print` version of the same progress reporting is used here.

**Model persistence.** Only the `state_dict` is saved with `torch.save(mynet.state_dict(), "cifar_net.pth")`, and `evaluate.py` rebuilds `MyNet()` and calls `load_state_dict(torch.load(path, map_location=device))`. `map_location` allows a checkpoint trained on the GPU to be loaded on a CPU machine.

**GPU support and evaluation.** `train.py` accepts `--device cuda` and moves both the model and every batch (`data[0].to(device)`, `data[1].to(device)`); `--device cpu` runs the identical code path, so the two timings are directly comparable. `evaluate.py` wraps the loop in `torch.no_grad()` and calls `mynet.eval()`, and computes the per-class accuracy with two ten-element counter lists driven by `torch.max(outputs, 1)`.

**数据规范化。** `transforms.Compose([ToTensor(), Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))])` 把 PIL 图像转换为张量，并将每个通道从 [0, 1] 缩放到 [-1, 1]。只有训练集加载器使用 `shuffle=True`，测试集保持原顺序，两者都设置 `num_workers=2`，使数据读取与前后向计算重叠。

**网络结构与 800/400 笔误。** 任务书中打印的是 `Linear(in_features=800, out_features=120)`，但当输入为 3x32x32 时，进入第一个全连接层的张量大小为 16x5x5 = 400。由于 16·s² = 800 没有整数解，任何方形特征图都不可能得到 800 维特征，因此任务书中的 800 是笔误。`model.py` 采用 `nn.Linear(16*5*5, 120)`（该网络的经典取值）并在文档字符串中说明这一差异，从而保证前向传播在数学上自洽且可运行。

**训练循环。** 每个小批次的顺序为 `optimizer.zero_grad()` → 前向传播 → `criterion(outputs, labels)` → `loss.backward()` → `optimizer.step()`；若忘记 `zero_grad()`，梯度会跨批次累加。损失以 `--log-interval` 个批次的滑动平均形式打印。任务书使用 `tqdm.notebook`，它只能在 Jupyter 中工作，因此这里用等价的 `print` 输出替代。

**模型保存与加载。** 只用 `torch.save(mynet.state_dict(), "cifar_net.pth")` 保存 `state_dict`，`evaluate.py` 重新构造 `MyNet()` 并调用 `load_state_dict(torch.load(path, map_location=device))`；`map_location` 使得在 GPU 上训练的权重也能在 CPU 机器上加载。

**GPU 支持与评估。** `train.py` 接受 `--device cuda`，把模型和每个批次都搬到设备上（`data[0].to(device)`、`data[1].to(device)`）；`--device cpu` 走完全相同的代码路径，因此两次计时可直接比较。`evaluate.py` 用 `torch.no_grad()` 包裹循环并调用 `mynet.eval()`，通过 `torch.max(outputs, 1)` 配合两个长度为 10 的计数器列表统计各类别准确率。

## 8. Results & Discussion / 结果与讨论

After two epochs with `lr=0.001`, `momentum=0.9` and `batch_size=4`, the small network reaches roughly 50-55% overall accuracy on the 10 000 test images. The per-class breakdown is uneven: `ship`, `car`, `plane` and `frog` are usually recognised well above 60%, while `cat` and `dog` stay near 30-40%, because the two animals share fur texture, similar poses and similar colours, and the network has very little capacity to separate them. Two epochs are far from convergence, so the absolute numbers are limited mainly by the training budget rather than by the architecture.

On the cluster, GPU training is clearly faster than CPU training, but the speed-up is only a few times rather than the several tens of times that the raw FLOP ratio would suggest. The reasons are: (1) the batches are tiny (`batch_size=4`), so the GPU is far from saturated and kernel-launch overhead dominates; (2) `num_workers=2` on the data side means data loading and normalisation can become the bottleneck, and the CPU is busy feeding the GPU; (3) every batch has to be copied from host memory to device memory (`data[0].to(device)`), which is pure overhead; and (4) this network is very small (about 62 k parameters), so there is not enough parallel work to hide those costs.

For task 8 the two convolution layers are widened, for example to `conv1_out=12` and `conv2_out=32` (`python train.py --conv1-out 12 --conv2-out 32`). More feature channels increase the accuracy noticeably (typically a few percentage points) at the cost of a longer training time per epoch and a larger checkpoint, which illustrates the usual capacity/accuracy/computation trade-off. Widening only the first layer gives a smaller gain than widening both, since the second layer limits how many distinct features can reach the classifier.

在 `lr=0.001`、`momentum=0.9`、`batch_size=4` 下训练 2 轮后，这个小网络在 1 万张测试图像上的总体准确率约为 50-55%。分类别看差异明显：`ship`、`car`、`plane`、`frog` 通常能超过 60%，而 `cat` 和 `dog` 只有 30-40% 左右，因为这两类动物在毛发纹理、姿态和颜色上非常接近，而网络的容量又很小，难以区分。2 轮训练远未收敛，因此绝对精度主要受训练预算限制，而不是受网络结构限制。

在集群上，GPU 训练明显快于 CPU 训练，但加速比只有几倍，而不是理论浮点算力比所暗示的几十倍。原因有四点：(1) 批大小只有 4，GPU 远未饱和，核函数启动开销占主导；(2) 数据侧 `num_workers=2` 时，数据读取与规范化可能成为瓶颈，CPU 忙于给 GPU 供数；(3) 每个批次都要从主机内存拷贝到显存（`data[0].to(device)`），这部分是纯开销；(4) 该网络非常小（约 6.2 万参数），并行度不足以掩盖这些开销。

任务 8 中我们把两个卷积层加宽，例如设置 `conv1_out=12`、`conv2_out=32`（`python train.py --conv1-out 12 --conv2-out 32`）。增加特征通道能明显提升准确率（通常几个百分点），代价是每轮训练时间变长、模型文件变大，这正是"容量—精度—计算量"之间的典型权衡。只加宽第一层的收益小于同时加宽两层，因为第二层的通道数限制了能送入分类器的特征种类数。

## 9. Reference / 参考资料

- Task book: [Task book PDF](../../docs/01-image-classifier-cifar10.pdf) — 开源深度学习平台作业：设计图像分类器，西安电子科技大学人工智能学院，2023 年 3 月。
- PyTorch tutorial "Training a Classifier": <https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html>
- Model serialization notes: <https://pytorch.org/docs/stable/notes/serialization.html>
- CIFAR-10 dataset: <https://www.cs.toronto.edu/~kriz/cifar.html>
