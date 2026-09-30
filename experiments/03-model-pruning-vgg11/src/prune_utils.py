"""Channel mask construction and weight transfer (Tasks 3 and 4).

build_mask      : rank the output channels of every convolution by the L1 norm
                  of its kernel and keep the n largest ones (n comes from the
                  new cfg).
transfer_weights: copy the surviving weights of the original model into the
                  pruned model, tracking which input / output channels survive
                  with start_mask / end_mask.
"""

import numpy as np
import torch
import torch.nn as nn


def build_mask(model, new_cfg):
    """Return the list of per-layer channel masks described by new_cfg.

    One mask is appended for every Conv2d and every MaxPool2d, so len(cfg_mask)
    equals len(model.cfg). A mask value of 1 means "keep this channel".
    """
    cfg_mask = []
    layer_id = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            out_channels = m.weight.data.shape[0]
            # Same channel count in the new cfg: keep the whole layer.
            if out_channels == new_cfg[layer_id]:
                cfg_mask.append(torch.ones(out_channels))
                layer_id += 1
                continue
            # L1 norm of every output kernel: sum over in_channels, kH, kW.
            weight_copy = m.weight.data.abs().clone()
            weight_copy = weight_copy.cpu().numpy()
            L1_norm = np.sum(weight_copy, axis=(1, 2, 3))
            # Sort the norms and take the n largest output channel indices.
            arg_max = np.argsort(L1_norm)
            arg_max_rev = arg_max[::-1][:new_cfg[layer_id]]
            assert arg_max_rev.size == new_cfg[layer_id]
            mask = torch.zeros(out_channels)
            mask[arg_max_rev.tolist()] = 1
            cfg_mask.append(mask)
            layer_id += 1
        elif isinstance(m, nn.MaxPool2d):
            cfg_mask.append(torch.ones(1))
            layer_id += 1
    assert layer_id == len(model.cfg), 'mask / cfg length mismatch'
    return cfg_mask


def transfer_weights(model, newmodel, cfg_mask):
    """Copy the surviving weights of model into newmodel."""
    # start_mask describes the input channels of the current layer. The first
    # convolution reads the 3 RGB channels, so every channel starts out kept.
    first_conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            first_conv = m
            break
    assert first_conv is not None, 'model has no convolution layer'
    start_mask = torch.ones(first_conv.weight.data.shape[1])
    layer_id_in_cfg = 0
    # end_mask is the mask of the output channels of the current layer.
    end_mask = cfg_mask[layer_id_in_cfg]
    for m0, m1 in zip(model.modules(), newmodel.modules()):
        if isinstance(m0, nn.BatchNorm2d):
            # Channels kept by the current layer's output mask.
            idx1 = np.squeeze(np.argwhere(np.asarray(end_mask.cpu().numpy())))
            if idx1.size == 1:
                idx1 = np.resize(idx1, (1,))
            m1.weight.data = m0.weight.data[idx1.tolist()].clone()
            m1.bias.data = m0.bias.data[idx1.tolist()].clone()
            m1.running_mean = m0.running_mean[idx1.tolist()].clone()
            m1.running_var = m0.running_var[idx1.tolist()].clone()
            # This layer is done: shift the sliding window forward.
            layer_id_in_cfg += 1
            start_mask = end_mask.clone()
            if layer_id_in_cfg < len(cfg_mask):
                end_mask = cfg_mask[layer_id_in_cfg]
        elif isinstance(m0, nn.Conv2d):
            # idx0: input channels to keep, idx1: output channels to keep.
            idx0 = np.squeeze(np.argwhere(np.asarray(start_mask.cpu().numpy())))
            idx1 = np.squeeze(np.argwhere(np.asarray(end_mask.cpu().numpy())))
            print('In shape: {:d}, Out shape {:d}.'.format(idx0.size, idx1.size))
            if idx0.size == 1:
                idx0 = np.resize(idx0, (1,))
            if idx1.size == 1:
                idx1 = np.resize(idx1, (1,))
            # Slice input channels first, then output channels.
            w1 = m0.weight.data[:, idx0.tolist(), :, :].clone()
            w1 = w1[idx1.tolist(), :, :, :].clone()
            m1.weight.data = w1.clone()
        elif isinstance(m0, nn.Linear):
            # The first Linear layer keeps only the surviving feature nodes.
            if layer_id_in_cfg == len(cfg_mask):
                # Surviving channels of the last convolution ...
                idx0 = np.squeeze(np.argwhere(np.asarray(cfg_mask[-1].cpu().numpy())))
                if idx0.size == 1:
                    idx0 = np.resize(idx0, (1,))
                # The pruned classifier input follows the surviving channels:
                # old_features / old_channels is the spatial fold of a feature
                # node, and it must stay the same for the pruned model.
                old_channels = int(cfg_mask[-1].sum().item())
                fold = m0.weight.data.shape[1] // old_channels
                new_features = int(newmodel.classifier.in_features)
                assert new_features % fold == 0, 'pruned classifier size mismatch'
                w1 = m0.weight.data[:, idx0.tolist(), :, :].clone()
                m1.weight.data = w1.reshape(
                    [m1.weight.data.shape[0], new_features]).contiguous().clone()
                m1.bias.data = m0.bias.data.clone()
                layer_id_in_cfg += 1
                continue
            # Any other Linear layer is copied unchanged.
            m1.weight.data = m0.weight.data.clone()
            m1.bias.data = m0.bias.data.clone()
