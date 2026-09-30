"""Task 5: optimizer and parameter groups of the training script.

The model parameters are split into three groups:
  g0: batch-norm weights, no weight decay
  g1: ordinary weights (convolutions, linear layers), weight decay applied
  g2: biases, no weight decay

Run:  python optimizer.py --lr0 0.01 --epochs 300
"""

import argparse
import math

import torch.nn as nn
from torch.optim import Adam, SGD, lr_scheduler


def build_optimizer(model, hyp, opt):
    """Create the optimizer (SGD or Adam) and its learning-rate scheduler."""
    g0, g1, g2 = [], [], []  # optimizer parameter groups
    for k, v in model.named_modules():
        if hasattr(v, 'bias') and isinstance(v.bias, nn.Parameter):
            g2.append(v.bias)  # biases
        if isinstance(v, nn.BatchNorm2d):
            g0.append(v.weight)  # bn parameters, no decay
        elif hasattr(v, 'weight') and isinstance(v.weight, nn.Parameter):
            g1.append(v.weight)  # ordinary weights, apply decay

    # Build the optimizer on g0 and set the learning rate of that group
    if opt.adam:
        optimizer = Adam(g0, lr=hyp['lr0'], betas=(hyp['momentum'], 0.999))
    else:
        optimizer = SGD(g0, lr=hyp['lr0'], momentum=hyp['momentum'], nesterov=True)

    # g1 uses weight decay, g2 (the biases) does not
    optimizer.add_param_group({'params': g1, 'weight_decay': hyp['weight_decay']})
    optimizer.add_param_group({'params': g2})

    # Cosine learning-rate schedule from lr0 down to lr0 * lrf
    lf = lambda x: ((1 + math.cos(x * math.pi / opt.epochs)) / 2) * (1 - hyp['lrf']) + hyp['lrf']
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    return optimizer, scheduler


def parse_opt():
    parser = argparse.ArgumentParser(description='Build the optimizer of task 5')
    parser.add_argument('--adam', action='store_true', help='use Adam instead of SGD')
    parser.add_argument('--lr0', type=float, default=0.01, help='initial learning rate')
    parser.add_argument('--momentum', type=float, default=0.937, help='SGD momentum / Adam beta1')
    parser.add_argument('--weight-decay', type=float, default=5e-4, help='L2 penalty on g1')
    parser.add_argument('--lrf', type=float, default=0.01, help='final learning rate factor')
    parser.add_argument('--epochs', type=int, default=300, help='total training epochs')
    return parser.parse_args()


def main():
    opt = parse_opt()
    hyp = {'lr0': opt.lr0, 'momentum': opt.momentum,
           'weight_decay': opt.weight_decay, 'lrf': opt.lrf}
    # Small stand-in for the detector: only the parameter layout matters here
    model = nn.Sequential(nn.Conv2d(3, 8, 3, 2), nn.BatchNorm2d(8), nn.SiLU(),
                          nn.Conv2d(8, 16, 3, 2), nn.BatchNorm2d(16), nn.SiLU())
    optimizer, scheduler = build_optimizer(model, hyp, opt)
    print('%s with %d parameter groups' % (type(optimizer).__name__,
                                           len(optimizer.param_groups)))
    for i, pg in enumerate(optimizer.param_groups):
        print('  g%d: %d tensors, weight_decay=%s' % (i, len(pg['params']), pg['weight_decay']))
    print('  learning rate: %s' % [pg['lr'] for pg in optimizer.param_groups])
    print('  scheduler: %s' % type(scheduler).__name__)


if __name__ == '__main__':
    main()
