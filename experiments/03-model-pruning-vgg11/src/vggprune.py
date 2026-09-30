"""Driver for Tasks 3 and 4: build the channel masks, build the pruned VGG11
and save its weights.

Example:
python vggprune.py --dir_data ./data --model ./checkpoint/vgg11_cifar10.pth \
                   --save ./checkpoint/vgg11_cifar10_pruned.pth
"""

import argparse
import os

import torch

import vgg
import prune_utils

parser = argparse.ArgumentParser(description='VGG11 channel pruning')
parser.add_argument('--dir_data', type=str, default='./data', help='dataset root')
parser.add_argument('--model', type=str, default='./checkpoint/vgg11_cifar10.pth',
                    help='pre-trained model to be pruned')
parser.add_argument('--save', type=str, default='./checkpoint/vgg11_cifar10_pruned.pth',
                    help='path of the pruned checkpoint')
parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100'])
parser.add_argument('--depth', type=int, default=11)
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
args.cuda = torch.cuda.is_available()

# cfg of the original VGG11 and the cfg of the pruned network.
cfg = [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M']
new_cfg = [64, 'M', 128, 'M', 256, 256, 'M', 256, 256, 'M', 256, 256, 'M']


def main():
    # Build the original model and load the pre-trained weights.
    model = vgg.vgg(dataset=args.dataset, depth=args.depth)
    print("=> loading checkpoint '{}'".format(args.model))
    checkpoint = torch.load(args.model, map_location='cpu')
    model.load_state_dict(checkpoint['state_dict'], strict=False)
    if args.cuda:
        model = model.cuda()
    model.eval()

    # Task 3: one channel mask per convolution, ranked by kernel L1 norm.
    print('building masks for the new cfg: {}'.format(new_cfg))
    cfg_mask = prune_utils.build_mask(model, new_cfg)
    for i, mask in enumerate(cfg_mask):
        print('layer {}: {} channels kept'.format(i, int(mask.sum().item())))

    # Task 4: build the pruned model with new_cfg and transfer the weights.
    newmodel = vgg.vgg(dataset=args.dataset, depth=args.depth, cfg=new_cfg)
    if args.cuda:
        newmodel = newmodel.cuda()
    prune_utils.transfer_weights(model, newmodel, cfg_mask)

    old_num = sum(p.numel() for p in model.parameters())
    new_num = sum(p.numel() for p in newmodel.parameters())
    print('parameters: {} -> {}'.format(old_num, new_num))

    save_dir = os.path.dirname(args.save)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    torch.save({'state_dict': newmodel.state_dict(), 'cfg': newmodel.cfg}, args.save)
    print('saved pruned model to {}'.format(args.save))


if __name__ == '__main__':
    main()
