"""Task 4: the standard convolution module used by the YOLOv5 backbone.

Every Conv of the network is Conv2d -> BatchNorm2d -> SiLU. The convolution
uses bias=False because the following batch-norm layer already carries a
learnable bias.
"""

import torch.nn as nn


def autopad(k, p=None):
    """Return the padding that keeps the spatial size for a stride of one."""
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """Standard convolution block: convolution, batch norm, activation."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        # c1: input channels, c2: output channels, k: kernel size,
        # s: stride, p: padding, g: groups
        super(Conv, self).__init__()
        # Convolution layer
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        # Batch normalisation layer
        self.bn = nn.BatchNorm2d(c2)
        # Activation layer
        self.act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        """Forward pass: convolution, then batch norm, then activation."""
        return self.act(self.bn(self.conv(x)))

    def fuseforward(self, x):
        """Forward pass used after the batch norm has been fused into conv."""
        return self.act(self.conv(x))
