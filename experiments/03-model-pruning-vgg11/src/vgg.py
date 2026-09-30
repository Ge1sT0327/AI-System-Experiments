"""VGG11 for CIFAR-10 / CIFAR-100 (Task 1).

The network is built from a configuration (cfg) list. Numbers in cfg are the
output channels of a 3x3 convolution layer, the string 'M' is a 2x2 max-pool.
For CIFAR images the classifier is a single Linear layer. The four max-pools
turn a 32x32 input into a 2x2 feature map, and the AvgPool2d(2) of the forward
pass turns that into the 1x1 map that the single Linear layer expects, so the
classifier takes 512 * 2 * 2 = 2048 inputs. This is the CIFAR-10 variant of
VGG11 and it is the reading that makes the forward pass of the task book run
(removing the last max-pool is what the "M" after the last convolution block
does in the reference implementation).
"""

import torch
import torch.nn as nn

defaultcfg = {
    11: [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512],
}


class vgg(nn.Module):
    def __init__(self, dataset='cifar10', depth=11, init_weights=True, cfg=None):
        super(vgg, self).__init__()
        if cfg is None:
            cfg = defaultcfg[depth]
        self.cfg = cfg
        # Feature extraction module.
        self.feature = self.make_layers(cfg, True)
        if dataset == 'cifar100':
            num_classes = 100
        elif dataset == 'cifar10':
            num_classes = 10
        else:
            raise ValueError('unknown dataset: {}'.format(dataset))
        # Classification module. The feature module leaves a 2x2 map and the
        # forward pass applies AvgPool2d(2), so the flattened feature count is
        # (last channel count) * 2 * 2.
        last_channels = [v for v in cfg if v != 'M'][-1]
        self.classifier = nn.Linear(last_channels * 4, num_classes)
        if init_weights:
            self._initialize_weights()

    def make_layers(self, cfg, batch_norm=False):
        layers = []
        in_channels = 3  # CIFAR images have 3 input channels
        for v in cfg:
            if v == 'M':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1, bias=False)
                if batch_norm:
                    layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                else:
                    layers += [conv2d, nn.ReLU(inplace=True)]
                # The next convolution reads the channels produced by this one.
                in_channels = v
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.feature(x)
        x = nn.AvgPool2d(2)(x)
        x = x.view(x.size(0), -1)
        y = self.classifier(x)
        return y

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


def vgg11(dataset='cifar10', cfg=None):
    """Convenience constructor used by the entry scripts."""
    return vgg(dataset=dataset, depth=11, cfg=cfg)
