"""Task 1: load and normalise the CIFAR-10 training and test sets.

The images are 3x32x32 PIL images with pixel values in [0, 1].  A
``transforms.Compose`` pipeline converts them to tensors and normalises
each channel to the [-1, 1] range using mean = std = 0.5.
"""

import argparse

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# The ten CIFAR-10 categories, in the label order used by torchvision.
CLASSES = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')


def build_transform():
    """Return the ToTensor + Normalize pipeline described in the task book."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def get_datasets(data_dir="./data"):
    """Build the CIFAR-10 train/test sets, downloading them on first use."""
    transform = build_transform()
    trainset = datasets.CIFAR10(root=data_dir, train=True,
                                download=True, transform=transform)
    testset = datasets.CIFAR10(root=data_dir, train=False,
                               download=True, transform=transform)
    return trainset, testset


def get_dataloaders(data_dir="./data", batch_size=4, num_workers=2):
    """Return (trainloader, testloader); only the training set is shuffled."""
    trainset, testset = get_datasets(data_dir)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True,
                             num_workers=num_workers)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    return trainloader, testloader


def main():
    parser = argparse.ArgumentParser(description="Inspect the CIFAR-10 loaders.")
    parser.add_argument("--data-dir", default="./data", help="dataset directory")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    trainloader, testloader = get_dataloaders(args.data_dir, args.batch_size,
                                              args.num_workers)
    images, labels = next(iter(trainloader))

    print("training samples:", len(trainloader.dataset),
          "| test samples:", len(testloader.dataset))
    print("train batches:", len(trainloader), "| test batches:", len(testloader))
    print("one batch of images:", tuple(images.shape),
          "| value range: %.2f .. %.2f" % (images.min(), images.max()))
    print("labels:", " ".join(CLASSES[j] for j in labels.tolist()))


if __name__ == "__main__":
    main()
