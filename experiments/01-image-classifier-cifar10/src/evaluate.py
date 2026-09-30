"""Tasks 5 and 6: evaluate a trained MyNet on the CIFAR-10 test set.

Task 5  : overall accuracy over the whole test set.
Task 6  : accuracy of every single class, to see which categories the small
          network handles well and which ones it confuses.
"""

import argparse

import torch

from data import CLASSES, get_dataloaders
from model import MyNet


def evaluate(mynet, testloader, device):
    """Return (overall accuracy, per-class accuracy list, class counts)."""
    correct = 0
    total = 0
    class_correct = [0] * len(CLASSES)
    class_total = [0] * len(CLASSES)

    mynet.eval()
    # No gradients are needed while evaluating.
    with torch.no_grad():
        for data in testloader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = mynet(images)                     # logits of shape (N, 10)
            _, predicted = torch.max(outputs, 1)        # most likely class

            total += labels.size(0)                     # task 5
            correct += (predicted == labels).sum().item()

            for label, prediction in zip(labels, predicted):   # task 6
                class_total[label.item()] += 1
                if label == prediction:
                    class_correct[label.item()] += 1

    per_class = [100.0 * class_correct[i] / class_total[i] if class_total[i] else 0.0
                 for i in range(len(CLASSES))]
    return 100.0 * correct / total, per_class, class_total


def main():
    parser = argparse.ArgumentParser(description="Evaluate MyNet on CIFAR-10.")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--model", default="cifar_net.pth")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--conv1-out", type=int, default=6)
    parser.add_argument("--conv2-out", type=int, default=16)
    args = parser.parse_args()

    device = torch.device(args.device)
    _, testloader = get_dataloaders(args.data_dir, args.batch_size, args.num_workers)

    mynet = MyNet(conv1_out=args.conv1_out, conv2_out=args.conv2_out).to(device)
    mynet.load_state_dict(torch.load(args.model, map_location=device))
    print("loaded model:", args.model, "| device:", device)

    overall, per_class, counts = evaluate(mynet, testloader, device)

    print("\naccuracy of the network on the 10000 test images: %3.1f %%" % overall)

    print("\naccuracy per class:")
    for i, name in enumerate(CLASSES):
        print("  %-5s (%4d samples): %3.1f %%" % (name, counts[i], per_class[i]))


if __name__ == "__main__":
    main()
