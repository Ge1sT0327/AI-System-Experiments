"""Tasks 3, 4 and 7: train MyNet on CIFAR-10.

Loss      : classification cross entropy  (nn.CrossEntropyLoss)
Optimizer : SGD, learning rate 0.001, momentum 0.9
Training  : 2 epochs over the whole training set, model saved to cifar_net.pth

Task 7 (GPU) only changes two things: the network is moved with
``mynet.to(device)`` and every batch is moved with ``data[0].to(device)``.
Both are handled below, so ``--device cpu`` and ``--device cuda`` run the
same code and the wall-clock times can be compared directly.
"""

import argparse
import time

import torch
import torch.nn as nn
import torch.optim as optim

from data import get_dataloaders
from model import MyNet


def train(args):
    device = torch.device(args.device)
    print("training on:", device)

    trainloader, _ = get_dataloaders(args.data_dir, args.batch_size,
                                     args.num_workers)

    mynet = MyNet(conv1_out=args.conv1_out, conv2_out=args.conv2_out)
    mynet.to(device)                                    # task 7

    criterion = nn.CrossEntropyLoss()                   # task 3
    optimizer = optim.SGD(mynet.parameters(), lr=args.lr,
                          momentum=args.momentum)       # task 3

    n_batches = args.log_interval                       # batch window for logging
    start = time.time()

    for epoch in range(args.epochs):                    # task 4
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            # data is the list [inputs, labels]
            inputs, labels = data[0].to(device), data[1].to(device)

            optimizer.zero_grad()                       # reset accumulated gradients
            outputs = mynet(inputs)                     # forward pass
            loss = criterion(outputs, labels)           # compute the loss
            loss.backward()                             # back propagation
            optimizer.step()                            # update the parameters

            running_loss += loss.item()
            if (i + 1) % n_batches == 0:
                print("epoch %d batch %5d loss %.4f"
                      % (epoch + 1, i + 1, running_loss / n_batches))
                running_loss = 0.0

    elapsed = time.time() - start
    print("training finished in %.1f s on %s" % (elapsed, device))

    torch.save(mynet.state_dict(), args.out)
    print("model saved to", args.out)
    return elapsed


def main():
    parser = argparse.ArgumentParser(description="Train MyNet on CIFAR-10.")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--log-interval", type=int, default=100,
                        help="batches between two loss printouts")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="cpu or cuda (cuda:0)")
    parser.add_argument("--out", default="cifar_net.pth")
    # Task 8: change the number of feature channels of the two conv layers.
    parser.add_argument("--conv1-out", type=int, default=6)
    parser.add_argument("--conv2-out", type=int, default=16)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
