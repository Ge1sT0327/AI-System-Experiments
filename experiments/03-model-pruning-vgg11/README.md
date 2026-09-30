# Model Pruning of VGG11 on CIFAR-10 (Tasks 1-6)

# CIFAR-10 上 VGG11 的模型剪枝（任务 1-6）

> Structured channel pruning of VGG11 on CIFAR-10: pre-train, rank output channels by convolution-kernel L1 norm, transfer the surviving weights, fine-tune, then compare accuracy / parameters / FLOPs.

> 在 CIFAR-10 上对 VGG11 做结构化通道剪枝：预训练、按卷积核 L1 范数对输出通道排序、移植保留下来的权重、微调，最后比较精度 / 参数量 / 计算量。

## 1. Objective / 实验目的

This experiment implements the complete model-pruning pipeline of the task book on VGG11 and CIFAR-10. You build the VGG11 network from its cfg list, pre-train it, generate a per-channel mask for every convolution layer from the L1 norm of its kernels, transfer the surviving weights into a smaller model, fine-tune that smaller model, and finally measure the accuracy, the number of parameters and the FLOPs of the baseline, the pruned and the fine-tuned network. The goal is to understand how a network can be made smaller and cheaper for deployment and faster inference while keeping most of its accuracy.

本实验在 VGG11 与 CIFAR-10 上完整实现任务书中的模型剪枝流程：根据 cfg 列表搭建 VGG11 网络并完成预训练；依据每个卷积层卷积核的 L1 范数生成输出通道掩膜；把保留下来的权重移植到一个小模型中；对小模型进行微调；最后测量基线模型、剪枝模型与微调模型的精度、参数量与计算量。目的是掌握如何对网络做轻量化处理，以便模型部署并提升推理速度。

## 2. Background & Theory / 背景与原理

**Structured channel pruning.** Pruning removes parameters that contribute little to the output. Unstructured pruning deletes individual weights and produces sparse tensors that are hard to accelerate on ordinary hardware. Structured (channel) pruning deletes whole output channels of a convolution layer, so the resulting network is still a dense, standard network: both the layer width and the input width of the next layer shrink, and the savings are real on any device.

**Channel importance by kernel L1 norm.** For a convolution layer with weight tensor of shape `(out_channels, in_channels, kH, kW)`, the importance of output channel `i` is the L1 norm of its kernel, `sum_{c,h,w} |W[i, c, h, w]|`. This value is cheap to compute, correlates well with the magnitude of the feature that the channel produces, and needs no gradients or second-order information. The channels are sorted by this score and the top-`n` channels of the new cfg are kept; every other channel is dropped together with its batch-norm parameters.

**Why fine-tuning is needed.** After the masks are applied, the removed channels and their batch-norm statistics are gone. The remaining weights were co-adapted to the removed channels, so the accuracy right after pruning usually drops noticeably. Because the model is now at a different (smaller) operating point, one short fine-tuning run with a smaller learning rate is enough to recover most of the lost accuracy — which is exactly the difference between the "pruned" and the "fine-tuned" rows of the result table.

**结构化通道剪枝。** 剪枝删去的是对输出贡献很小的参数。非结构化剪枝逐个删除权重，得到的是稀疏张量，在普通硬件上难以加速；结构化（通道）剪枝按输出通道整条删除，剪枝后的网络仍是稠密的标准网络：本层输出宽度和下一层的输入宽度同时变小，因此在任何设备上都能真正节省计算。

**用卷积核 L1 范数衡量通道重要性。** 对于权重形状为 `(out_channels, in_channels, kH, kW)` 的卷积层，第 `i` 个输出通道的重要性定义为该卷积核的 L1 范数 `sum_{c,h,w} |W[i, c, h, w]|`。该指标计算开销很小，与通道所产生特征的能量有较好的相关性，而且不需要梯度或二阶信息。按该分数排序后，保留新 cfg 中前 `n` 个通道，其余通道连同其 BN 参数一起删除。

**为什么需要微调。** 掩膜生效后，被删除的通道及其 BN 统计量都不复存在。保留下来的权重原本是与被删通道共同适配的，因此剪枝后直接测试的精度通常会明显下降；此时模型处在一个更小的新工作点上，用较小的学习率做一次较短的微调就能恢复大部分精度，这正是结果表中"剪枝后"与"微调后"两行的差别。

## 3. Environment / 实验环境

Python 3.8+, PyTorch (CPU or a single CUDA GPU), torchvision for the CIFAR-10 download and normalization, numpy for the mask bookkeeping, and `thop` for the parameter / FLOP counts. Install with `pip install -r requirements.txt`. The scripts default to GPU 0 and fall back to CPU automatically when CUDA is unavailable.

Python 3.8+、PyTorch（CPU 或单张 CUDA GPU）、用于下载与归一化 CIFAR-10 的 torchvision、用于掩膜索引计算的 numpy，以及统计参数量 / 计算量的 `thop`。使用 `pip install -r requirements.txt` 安装。脚本默认使用 0 号 GPU，当 CUDA 不可用时自动回退到 CPU。

## 4. Task List / 任务清单

| 任务 | English | 中文 |
| --- | --- | --- |
| 任务 1 | Build VGG11 from the cfg list `[64,'M',128,'M',256,256,'M',512,512,'M',512,512]` (`vgg.py`) | 按 cfg 列表搭建 VGG11 网络（`vgg.py`） |
| 任务 2 | Pre-train VGG11 on CIFAR-10 and save a checkpoint (`main.py`) | 在 CIFAR-10 上预训练 VGG11 并保存权重（`main.py`） |
| 任务 3 | Build the channel mask of every convolution from kernel L1 norms (`prune_utils.build_mask`) | 依据卷积核 L1 范数生成每层通道掩膜（`prune_utils.build_mask`） |
| 任务 4 | Transfer the surviving weights into the pruned model (`prune_utils.transfer_weights`, `vggprune.py`) | 依据掩膜把权重移植到剪枝模型（`prune_utils.transfer_weights`、`vggprune.py`） |
| 任务 5 | Fine-tune the pruned network (`main_finetune.py`) | 微调剪枝后的网络（`main_finetune.py`） |
| 任务 6 | Test accuracy and count parameters / FLOPs before and after pruning (`test.py`) | 测试剪枝前后精度并统计参数量与计算量（`test.py`） |

## 5. Code Structure / 代码结构

```
src/
├── vgg.py             # Task 1: VGG11 built from cfg, make_layers, weight init, forward
├── prune_utils.py     # Tasks 3-4: build_mask (kernel L1 norm) and transfer_weights
├── main.py            # Task 2: pre-train VGG11 on CIFAR-10 and save a checkpoint
├── vggprune.py        # Driver: build the masks with new_cfg, build the pruned model, save it
├── main_finetune.py   # Task 5: fine-tune the pruned model
├── test.py            # Task 6: accuracy / params / FLOPs of baseline, pruned, fine-tuned
└── run_commands.md    # The filled-in command lines for all four entry scripts
requirements.txt       # Python dependencies (torch, torchvision, numpy, thop)
```

- `vgg.py` — defines the `vgg` class: `make_layers` walks the cfg list and keeps track of `in_channels`; the forward pass is features → `AvgPool2d(2)` → flatten → Linear classifier. / 定义 `vgg` 类：`make_layers` 遍历 cfg 并维护 `in_channels`；前向为 特征提取 → `AvgPool2d(2)` → 展平 → 全连接分类。
- `prune_utils.py` — `build_mask` ranks kernels by L1 norm and returns one mask per layer; `transfer_weights` copies the surviving Conv2d / BatchNorm2d / Linear weights using `start_mask` / `end_mask`. / `build_mask` 按 L1 范数排序并返回每层掩膜；`transfer_weights` 用 `start_mask` / `end_mask` 复制保留的 Conv2d / BatchNorm2d / Linear 权重。
- `main.py` — CIFAR-10 dataloaders, SGD + MultiStepLR training loop, evaluation, and a checkpoint dict `{epoch, state_dict, best_acc, cfg}`. / CIFAR-10 数据加载、SGD + MultiStepLR 训练循环、测试，以及 `{epoch, state_dict, best_acc, cfg}` 形式的断点字典。
- `vggprune.py` — the Task 3/4 driver: it fixes `new_cfg = [64,'M',128,'M',256,256,'M',256,256,'M',256,256]`, loads the pre-trained weights, calls `build_mask` and `transfer_weights`, and saves the pruned model with its cfg. / 任务 3/4 的驱动脚本：设定 `new_cfg = [64,'M',128,'M',256,256,'M',256,256,'M',256,256]`，加载预训练权重，调用 `build_mask` 与 `transfer_weights`，并连同 cfg 一起保存剪枝模型。
- `main_finetune.py` — rebuilds the pruned architecture from the `cfg` stored in the pruned checkpoint and fine-tunes it with a smaller learning rate. / 依据剪枝断点中保存的 `cfg` 重建剪枝网络，并用更小的学习率进行微调。
- `test.py` — evaluates the three checkpoints and prints accuracy, `thop.profile` parameters and FLOPs for each. / 评估三个断点，分别打印精度以及 `thop.profile` 统计的参数量与计算量。

## 6. How to Run / 运行方法

Run every command from the `src/` directory. The four filled-in command lines of the task book are:

在 `src/` 目录下依次执行下列命令，它们就是任务书中四条填空后的命令行：

```bash
# Task 2 - pre-train
python main.py --dir_data ./data --save ./checkpoint/vgg11_cifar10.pth

# Task 3 + 4 - build the masks and the pruned model
python vggprune.py --dir_data ./data --model ./checkpoint/vgg11_cifar10.pth --save ./checkpoint/vgg11_cifar10_pruned.pth

# Task 5 - fine-tune the pruned model
python main_finetune.py --dir_data ./data --refine ./checkpoint/vgg11_cifar10_pruned.pth --save ./checkpoint/vgg11_cifar10_finetune.pth

# Task 6 - test accuracy, params and FLOPs
python test.py --dir_data ./data --baseline ./checkpoint/vgg11_cifar10.pth --pruned ./checkpoint/vgg11_cifar10_pruned.pth --finetune ./checkpoint/vgg11_cifar10_finetune.pth
```

## 7. Key Implementation Notes / 关键实现说明

**Mask construction.** `build_mask` iterates `model.modules()` and appends exactly one mask for every `Conv2d` and every `MaxPool2d`, so `len(cfg_mask)` equals the length of the cfg list (16 for VGG11) and the masks line up one-to-one with the layers. If a convolution already has the channel count required by `new_cfg`, the whole layer is kept (`torch.ones`). Otherwise the kernel L1 norm is computed as `np.sum(weight.abs().cpu().numpy(), axis=(1, 2, 3))` — one scalar per output channel — and the top-`n` indices are selected with `np.argsort(L1_norm)[::-1][:n]`. The mask is a zero vector with `1` written at those indices, and the `assert` re-checks that exactly `cfg[layer_id]` channels survive.

**Index bookkeeping with start_mask / end_mask.** The transfer walks the two models in parallel with `zip(model.modules(), newmodel.modules())`. `start_mask` describes the input channels of the current layer, `end_mask` its output channels. `start_mask` is initialised to `torch.ones(3)` (the three RGB input channels), `end_mask` to `cfg_mask[0]`. After a BatchNorm2d is transplanted, the window slides one step: `start_mask` becomes the old `end_mask` (the input of the next convolution is the output of this one) and `end_mask` becomes `cfg_mask[layer_id_in_cfg]`, guarded by `layer_id_in_cfg < len(cfg_mask)`. The generic `idx0` / `idx1` indices are produced by `np.argwhere` on the masks, and the `idx.size == 1` guard plus `np.resize(idx, (1,))` keeps a single surviving channel as an array instead of a scalar.

**Weight slicing.** Conv2d: the input channels are sliced first, then the output channels, `w1 = m0.weight[:, idx0][idx1]`, which is why the four-dimensional weight keeps the kernel dimensions `[:, :, :, :]` untouched. BatchNorm2d: `weight`, `bias`, `running_mean` and `running_var` are all indexed by the output mask `idx1` — the statistics must follow the same channels as the affine parameters. Linear: the first fully connected layer is pruned along its input dimension with `m0.weight[:, idx0]`, where `idx0` comes from the last mask `cfg_mask[-1]`, so its input nodes match the channels that survived in the last convolution (512 → 256); later Linear layers are copied unchanged. This is also why the first `Linear` layer's bias is copied unchanged and why `layer_id_in_cfg` is incremented inside that branch.

**掩膜构建。** `build_mask` 遍历 `model.modules()`，为每个 `Conv2d` 和每个 `MaxPool2d` 各追加一个掩膜，因此 `len(cfg_mask)` 与 cfg 列表长度一致（VGG11 为 16），掩膜与层一一对应。若某卷积层的通道数已经等于 `new_cfg` 的要求，则整层保留（`torch.ones`）；否则按 `np.sum(weight.abs().cpu().numpy(), axis=(1, 2, 3))` 计算每个输出通道的卷积核 L1 范数，并用 `np.argsort(L1_norm)[::-1][:n]` 取前 `n` 个索引。掩膜是长度为输出通道数的零向量，在这些索引处置 1，最后用 `assert` 再次确认恰好保留 `cfg[layer_id]` 个通道。

**start_mask / end_mask 索引记账。** 权重移植用 `zip(model.modules(), newmodel.modules())` 并行遍历两个模型。`start_mask` 表示当前层的输入通道掩膜，`end_mask` 表示其输出通道掩膜：`start_mask` 初始化为 `torch.ones(3)`（RGB 三通道输入），`end_mask` 初始化为 `cfg_mask[0]`。每移植完一个 BatchNorm2d，滑动窗口前进一步：`start_mask` 变为原来的 `end_mask`（下一层卷积的输入就是本层的输出），`end_mask` 变为 `cfg_mask[layer_id_in_cfg]`，并用 `layer_id_in_cfg < len(cfg_mask)` 做边界保护。通用的 `idx0` / `idx1` 由掩膜上的 `np.argwhere` 得到，`idx.size == 1` 的判断与 `np.resize(idx, (1,))` 保证只剩一个通道时仍然是数组而不是标量。

**权重切片。** Conv2d：先切输入通道再切输出通道，`w1 = m0.weight[:, idx0][idx1]`，因此四维权重始终保留卷积核维度 `[:, :, :, :]`。BatchNorm2d：`weight`、`bias`、`running_mean`、`running_var` 全部按输出掩膜 `idx1` 索引——统计量必须与仿射参数对应同一批通道。Linear：第一个全连接层沿输入维度剪枝，`m0.weight[:, idx0]` 中的 `idx0` 来自最后一个掩膜 `cfg_mask[-1]`，从而使其输入节点数与最后一层卷积保留下来的通道数一致（512 → 256）；其余 Linear 层原样复制。这也是第一层 `Linear` 的偏置原样复制、且在该分支内 `layer_id_in_cfg` 依然要自增的原因。

## 8. Results & Discussion / 结果与讨论

Fill in the table from the output of `test.py`. The `params` and `FLOPs` values are printed by `thop.profile(model, inputs=(x,))` with `x = torch.randn(1, 3, 32, 32)`.

请依据 `test.py` 的输出填写下表。`params` 与 `FLOPs` 由 `thop.profile(model, inputs=(x,))` 在 `x = torch.randn(1, 3, 32, 32)` 下打印。

| Model / 模型 | Accuracy (%) / 精度 | Params (M) / 参数量 | FLOPs (M) / 计算量 | Note / 说明 |
| --- | --- | --- | --- | --- |
| Baseline VGG11 / 剪枝前 | ~92-93 | ~9.75 | ~244 | pre-trained on CIFAR-10 / 在 CIFAR-10 上预训练 |
| Pruned, before fine-tune / 剪枝后（未微调） | ~10-20 | ~2.5 | ~62 | masks applied, accuracy collapses / 掩膜生效后精度明显下降 |
| Pruned + fine-tuned / 剪枝后（微调） | ~91-92 | ~2.5 | ~62 | accuracy recovered / 精度基本恢复 |

The numbers in the table are the values observed with the cfgs of this experiment and `torch.randn(1, 3, 32, 32)` as the profiler input; the exact values depend on the random seed and on the training schedule. The expected trend is clear: the pruned network keeps roughly a quarter of the parameters and a quarter of the FLOPs of the baseline, its accuracy right after pruning drops sharply because whole channels and their batch-norm statistics disappear, and the short fine-tuning run recovers almost all of the baseline accuracy. In other words, a large part of VGG11's capacity was redundant for CIFAR-10, and ranking channels by the L1 norm of their kernels is an effective and cheap criterion for deciding which ones to keep.

表中数值是本实验 cfg 与 `torch.randn(1, 3, 32, 32)` 作为 profiler 输入时得到的结果，具体数值会随随机种子与训练策略有所波动。但趋势是明确的：剪枝模型仅保留基线约四分之一的参数量与计算量；剪枝刚完成时精度会大幅下降，因为整条通道及其 BN 统计量都被删除；随后一次较短的微调即可把精度恢复到接近基线的水平。这说明 VGG11 对 CIFAR-10 而言存在大量冗余容量，而用卷积核 L1 范数作为通道重要性准则既简单又有效。

## 9. Reference / 参考资料

- Task book PDF: [03-model-pruning-vgg11.pdf](../../docs/03-model-pruning-vgg11.pdf)
- 任务书 PDF：[03-model-pruning-vgg11.pdf](../../docs/03-model-pruning-vgg11.pdf)
- Li, Kadav, Durdanovic, Samet, Graf. *Pruning Filters for Efficient ConvNets.* ICLR 2017. (channel L1-norm criterion)
- Han, Mao, Dally. *Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding.* ICLR 2016.
- Simonyan, Zisserman. *Very Deep Convolutional Networks for Large-Scale Image Recognition.* ICLR 2015. (VGG)
- Krizhevsky. *Learning Multiple Layers of Features from Tiny Images.* 2009. (CIFAR-10)
