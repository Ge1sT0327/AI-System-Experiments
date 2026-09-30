"""Task 2: pre-train VGG11 on CIFAR-10 and save a checkpoint.

Example:
python main.py --dir_data ./data --save ./checkpoint/vgg11_cifar10.pth
"""

import argparse
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

import vgg

parser = argparse.ArgumentParser(description='VGG11 CIFAR pre-training')
parser.add_argument('--dir_data', type=str, default='./data', help='dataset root')
parser.add_argument('--save', type=str, default='./checkpoint/vgg11_cifar10.pth',
                    help='path of the pre-trained checkpoint')
parser.add_argument('--model', type=str, default='vgg11', help='model name')
parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100'])
parser.add_argument('--depth', type=int, default=11, help='depth of the network')
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--lr', type=float, default=0.1)
parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--weight_decay', type=float, default=5e-4)
parser.add_argument('--workers', type=int, default=4)
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
args.cuda = torch.cuda.is_available()


def get_dataloader():
    normalize = transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                                     std=[0.2470, 0.2435, 0.2616])
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    test_transform = transforms.Compose([transforms.ToTensor(), normalize])
    data_cls = torchvision.datasets.CIFAR10 if args.dataset == 'cifar10' \
        else torchvision.datasets.CIFAR100
    train_set = data_cls(root=args.dir_data, train=True, download=True,
                         transform=train_transform)
    test_set = data_cls(root=args.dir_data, train=False, download=True,
                        transform=test_transform)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size,
                                               shuffle=True, num_workers=args.workers)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=100,
                                              shuffle=False, num_workers=args.workers)
    return train_loader, test_loader


def train(train_loader, model, criterion, optimizer, epoch):
    model.train()
    for i, (input, target) in enumerate(train_loader):
        input, target = input.to(device), target.to(device)
        output = model(input)
        loss = criterion(output, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i % 100 == 0:
            print('epoch {} iter {} loss {:.4f}'.format(epoch, i, loss.item()))


def test(test_loader, model, criterion):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for input, target in test_loader:
            input, target = input.to(device), target.to(device)
            output = model(input)
            loss_sum += criterion(output, target).item() * input.size(0)
            correct += output.max(1)[1].eq(target).sum().item()
            total += input.size(0)
    return 100.0 * correct / total, loss_sum / total


def main():
    train_loader, test_loader = get_dataloader()
    model = vgg.vgg(dataset=args.dataset, depth=args.depth)
    if args.cuda:
        model = model.cuda()
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                          weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50, 75], gamma=0.1)

    best_acc = 0.0
    for epoch in range(args.epochs):
        start = time.time()
        train(train_loader, model, criterion, optimizer, epoch)
        scheduler.step()
        acc, loss = test(test_loader, model, criterion)
        print('epoch {} test loss {:.4f} acc {:.2f}% time {:.1f}s'.format(
            epoch, loss, acc, time.time() - start))
        best_acc = max(best_acc, acc)

    save_dir = os.path.dirname(args.save)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    torch.save({'epoch': args.epochs, 'state_dict': model.state_dict(),
                'best_acc': best_acc, 'cfg': model.cfg}, args.save)
    print('saved pre-trained model to {} (best acc {:.2f}%)'.format(args.save, best_acc))


if __name__ == '__main__':
    main()
