"""Task 6: test accuracy and count parameters / FLOPs for the baseline, the
pruned model and the fine-tuned model.

Example:
python test.py --dir_data ./data \
               --baseline ./checkpoint/vgg11_cifar10.pth \
               --pruned ./checkpoint/vgg11_cifar10_pruned.pth \
               --finetune ./checkpoint/vgg11_cifar10_finetune.pth
"""

import argparse
import os

import thop
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

import vgg

parser = argparse.ArgumentParser(description='VGG11 pruning evaluation')
parser.add_argument('--dir_data', type=str, default='./data', help='dataset root')
parser.add_argument('--baseline', type=str, default='./checkpoint/vgg11_cifar10.pth')
parser.add_argument('--pruned', type=str, default='./checkpoint/vgg11_cifar10_pruned.pth')
parser.add_argument('--finetune', type=str, default='./checkpoint/vgg11_cifar10_finetune.pth')
parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100'])
parser.add_argument('--depth', type=int, default=11)
parser.add_argument('--batch_size', type=int, default=100)
parser.add_argument('--workers', type=int, default=4)
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
args.cuda = torch.cuda.is_available()

# cfg of the pruned network.
cfg = [64, 'M', 128, 'M', 256, 256, 'M', 256, 256, 'M', 256, 256, 'M']


def get_test_loader():
    normalize = transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                                     std=[0.2470, 0.2435, 0.2616])
    data_cls = torchvision.datasets.CIFAR10 if args.dataset == 'cifar10' \
        else torchvision.datasets.CIFAR100
    test_set = data_cls(root=args.dir_data, train=False, download=True,
                        transform=transforms.Compose([transforms.ToTensor(), normalize]))
    return torch.utils.data.DataLoader(test_set, batch_size=args.batch_size,
                                       shuffle=False, num_workers=args.workers)


def test(model):
    """Return the top-1 accuracy (%) of model on the CIFAR test set."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for input, target in test_loader:
            input, target = input.to(device), target.to(device)
            output = model(input)
            correct += output.max(1)[1].eq(target).sum().item()
            total += input.size(0)
    return 100.0 * correct / total


def profile(model, name):
    """Print params and FLOPs of model for a single 3x32x32 input."""
    x = torch.randn(1, 3, 32, 32)
    if args.cuda:
        x = x.cuda()
    model.eval()
    flops, params = thop.profile(model, inputs=(x,))
    print(name)
    print('params:', params)
    print('FLOPs:', flops)
    return params, flops


def main():
    global test_loader
    test_loader = get_test_loader()

    # ---------- baseline VGG11 ----------
    model = vgg.vgg(dataset=args.dataset, depth=args.depth)
    print("=> loading checkpoint '{}'".format(args.baseline))
    checkpoint = torch.load(args.baseline, map_location='cpu')
    model.load_state_dict(checkpoint['state_dict'], strict=False)
    if args.cuda:
        model = model.cuda()
    acc = test(model)
    print('baseline acc: {:.2f}%'.format(acc))
    profile(model, 'before prune:')

    # ---------- pruned model, not yet fine-tuned ----------
    newmodel_pruned = vgg.vgg(dataset=args.dataset, depth=args.depth, cfg=cfg)
    print("=> loading checkpoint '{}'".format(args.pruned))
    checkpoint = torch.load(args.pruned, map_location='cpu')
    newmodel_pruned.load_state_dict(checkpoint['state_dict'], strict=False)
    if args.cuda:
        newmodel_pruned = newmodel_pruned.cuda()
    acc = test(newmodel_pruned)
    print('pruned acc (no finetune): {:.2f}%'.format(acc))
    profile(newmodel_pruned, 'after prune, before finetune:')

    # ---------- pruned model after fine-tuning ----------
    newmodel_finetune = vgg.vgg(dataset=args.dataset, depth=args.depth, cfg=cfg)
    print("=> loading checkpoint '{}'".format(args.finetune))
    checkpoint = torch.load(args.finetune, map_location='cpu')
    newmodel_finetune.load_state_dict(checkpoint['state_dict'], strict=False)
    if args.cuda:
        newmodel_finetune = newmodel_finetune.cuda()
    acc = test(newmodel_finetune)
    print('finetuned acc: {:.2f}%'.format(acc))
    profile(newmodel_finetune, 'after finetune:')


if __name__ == '__main__':
    main()
