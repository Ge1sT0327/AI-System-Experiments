"""Task 4 / 5: train a ResNet18 that regresses the target point (x, y).

The last fully connected layer is replaced by a two-output linear layer, so the
network predicts a 2-D point instead of a class.  The best model (lowest test
loss) is written into ./model.

Usage:
    python train.py --data-dir ./dataset/xy_dataset --output-dir ./model --epochs 50
"""

import argparse
import os
import random
import time

import torch
import torchvision

from dataset import XYDataset


def parse_args():
    parser = argparse.ArgumentParser(description='Train the lane-following network')
    parser.add_argument('--data-dir', default='./dataset/xy_dataset', help='annotated dataset folder')
    parser.add_argument('--output-dir', default='./model', help='where the trained model is saved')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--test-split', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=123)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    # change the path of the dataset so that it points at your annotated images
    dataset = XYDataset(args.data_dir, random_hflips=False)
    print('{} annotated images'.format(len(dataset)))

    # create the training set and the test set
    test_size = int(len(dataset) * args.test_split)
    train_size = len(dataset) - test_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # define the output layer of the network
    # hint: the output of the network should be a 2-D coordinate point
    model = torchvision.models.resnet18(pretrained=True)
    model.fc = torch.nn.Linear(512, 2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # number of epochs
    NUM_EPOCHS = args.epochs

    optimizer = torch.optim.Adam(model.fc.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()

    os.makedirs(args.output_dir, exist_ok=True)
    best_loss = float('inf')
    for epoch in range(NUM_EPOCHS):
        start = time.time()
        model.train()
        train_loss = 0.0
        for images, xy in train_loader:
            images, xy = images.to(device), xy.to(device)
            optimizer.zero_grad()
            output = model(images)
            loss = loss_fn(output, xy)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
        train_loss /= max(train_size, 1)

        model.eval()
        test_loss, mae, count = 0.0, 0.0, 0
        with torch.no_grad():
            for images, xy in test_loader:
                images, xy = images.to(device), xy.to(device)
                output = model(images)
                test_loss += loss_fn(output, xy).item() * images.size(0)
                mae += torch.abs(output - xy).mean().item() * images.size(0)
                count += images.size(0)
        test_loss /= max(count, 1)
        mae /= max(count, 1)

        print('epoch {:3d}  train_loss {:.5f}  test_loss {:.5f}  MAE {:.2f}px  score {:.4f}  ({:.1f}s)'.format(
            epoch, train_loss, test_loss, mae, 1.0 / max(mae, 1e-6), time.time() - start))

        if test_loss < best_loss:
            best_loss = test_loss
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_road_following_model.pth'))
            print('  saved new best model')

    print('done, best test loss {:.5f}, model in {}'.format(best_loss, args.output_dir))


if __name__ == '__main__':
    main()
