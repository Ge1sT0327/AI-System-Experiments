"""Task 5: fine-tune the pruned VGG11 on CIFAR-10.

The pruned checkpoint carries the pruned cfg, so the model is rebuilt exactly
as the pruned one before the weights are loaded.

Example:
python main_finetune.py --dir_data ./data \
                        --refine ./checkpoint/vgg11_cifar10_pruned.pth \
                        --save ./checkpoint/vgg11_cifar10_finetune.pth
"""

import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim

import vgg
import main as train_utils

parser = argparse.ArgumentParser(description='VGG11 fine-tuning after pruning')
parser.add_argument('--dir_data', type=str, default='./data', help='dataset root')
parser.add_argument('--refine', type=str, default='./checkpoint/vgg11_cifar10_pruned.pth',
                    help='pruned model to be fine-tuned')
parser.add_argument('--save', type=str, default='./checkpoint/vgg11_cifar10_finetune.pth',
                    help='path of the fine-tuned checkpoint')
parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100'])
parser.add_argument('--depth', type=int, default=11)
parser.add_argument('--epochs', type=int, default=40, help='fine-tuning epochs')
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--lr', type=float, default=0.01, help='smaller lr than pre-training')
parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--weight_decay', type=float, default=5e-4)
parser.add_argument('--workers', type=int, default=4)
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
train_utils.args = args
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
args.cuda = torch.cuda.is_available()


def main():
    train_loader, test_loader = train_utils.get_dataloader()

    # Rebuild the pruned architecture from the cfg stored in the checkpoint.
    print("=> loading pruned checkpoint '{}'".format(args.refine))
    checkpoint = torch.load(args.refine, map_location='cpu')
    cfg = checkpoint.get('cfg', None)
    model = vgg.vgg(dataset=args.dataset, depth=args.depth, cfg=cfg)
    model.load_state_dict(checkpoint['state_dict'], strict=False)
    if args.cuda:
        model = model.cuda()

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                          weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[20, 30], gamma=0.1)

    best_acc = 0.0
    for epoch in range(args.epochs):
        train_utils.train(train_loader, model, criterion, optimizer, epoch)
        scheduler.step()
        acc, loss = train_utils.test(test_loader, model, criterion)
        print('finetune epoch {} test loss {:.4f} acc {:.2f}%'.format(epoch, loss, acc))
        best_acc = max(best_acc, acc)

    save_dir = os.path.dirname(args.save)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    torch.save({'epoch': args.epochs, 'state_dict': model.state_dict(),
                'best_acc': best_acc, 'cfg': model.cfg}, args.save)
    print('saved fine-tuned model to {} (best acc {:.2f}%)'.format(args.save, best_acc))


if __name__ == '__main__':
    main()
