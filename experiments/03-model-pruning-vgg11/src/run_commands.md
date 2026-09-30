# Command lines for the VGG11 pruning experiment (Tasks 2 - 6)
# Run every command from the src/ directory.

# ---------------------------------------------------------------------------
# Task 2 - pre-train VGG11 on CIFAR-10 (fills in --dir_data and --save)
# ---------------------------------------------------------------------------
python main.py --dir_data ./data --save ./checkpoint/vgg11_cifar10.pth

# ---------------------------------------------------------------------------
# Task 3 + Task 4 - build the channel masks from kernel L1 norms, build the
# pruned model and save its weights (fills in --dir_data, --model, --save)
# ---------------------------------------------------------------------------
python vggprune.py --dir_data ./data --model ./checkpoint/vgg11_cifar10.pth --save ./checkpoint/vgg11_cifar10_pruned.pth

# ---------------------------------------------------------------------------
# Task 5 - fine-tune the pruned network (fills in --dir_data, --refine, --save)
# ---------------------------------------------------------------------------
python main_finetune.py --dir_data ./data --refine ./checkpoint/vgg11_cifar10_pruned.pth --save ./checkpoint/vgg11_cifar10_finetune.pth

# ---------------------------------------------------------------------------
# Task 6 - test accuracy, params and FLOPs of baseline / pruned / fine-tuned
# (fills in --dir_data, --baseline, --pruned, --finetune)
# ---------------------------------------------------------------------------
python test.py --dir_data ./data --baseline ./checkpoint/vgg11_cifar10.pth --pruned ./checkpoint/vgg11_cifar10_pruned.pth --finetune ./checkpoint/vgg11_cifar10_finetune.pth
