"""Task 2: MyNet, a small convolutional network for CIFAR-10.

Architecture required by the task book:

    MyNet(
      (conv1): Conv2d(3, 6, kernel_size=(5, 5), stride=(1, 1))
      (pool):  MaxPool2d(kernel_size=2, stride=2)
      (conv2): Conv2d(6, 16, kernel_size=(5, 5), stride=(1, 1))
      (fc1):   Linear(in_features=800, out_features=120, bias=True)
      (fc2):   Linear(in_features=120, out_features=84, bias=True)
      (fc3):   Linear(in_features=84, out_features=10, bias=True)
    )

Shape check for a 3x32x32 input:
    conv1 (k=5) -> 6x28x28, pool -> 6x14x14,
    conv2 (k=5) -> 16x10x10, pool -> 16x5x5, flatten -> 400.

The task book prints ``Linear(800, 120)``, but 16*s*s = 800 has no integer
solution, so no square feature map can produce 800 features.  The value is a
typo in the assignment; 16*5*5 = 400 is the consistent size and is used here.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MyNet(nn.Module):
    """Two convolution layers followed by three fully connected layers.

    ``conv1_out`` / ``conv2_out`` default to the 6 and 16 of the task book.
    Increasing them is exactly the task 8 experiment (more feature channels);
    the fully connected input size follows automatically.
    """

    def __init__(self, num_classes=10, conv1_out=6, conv2_out=16):
        super().__init__()
        # Layer definitions (task 2).
        self.conv1 = nn.Conv2d(3, conv1_out, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(conv1_out, conv2_out, 5)
        self.fc1 = nn.Linear(conv2_out * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        # 3x32x32 -> conv1 -> pool -> 6x14x14
        x = self.pool(F.relu(self.conv1(x)))
        # 6x14x14 -> conv2 -> pool -> 16x5x5
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)          # -> 400 features per sample
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)               # raw logits


def main():
    mynet = MyNet()
    print(mynet)
    # Sanity check on a dummy batch of the CIFAR-10 image size.
    out = mynet(torch.zeros(4, 3, 32, 32))
    print("output shape:", tuple(out.shape))
    print("trainable parameters:",
          sum(p.numel() for p in mynet.parameters() if p.requires_grad))


if __name__ == "__main__":
    main()
