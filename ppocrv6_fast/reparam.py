"""Lossless structural reparameterization of PP-OCRv6_medium_det.

Each RepLKFPN IntraclassBlock sums 3 parallel convs per group
(symmetric KxK + vertical Kx1 + horizontal 1xK). They share input/output shape, so
they fuse EXACTLY into a single KxK conv (smaller kernels zero-padded to KxK, weights
+ biases summed). 9 convs/block -> 3. Output is identical up to float accumulation order.
"""
import torch
import torch.nn as nn


def _pad_to(w, K):
    oc, ic, h, wd = w.shape
    out = torch.zeros(oc, ic, K, K, dtype=w.dtype, device=w.device)
    t, l = (K - h) // 2, (K - wd) // 2
    out[:, :, t:t + h, l:l + wd] = w
    return out


def _fuse_group(sym, ver, hor):
    K = sym.weight.shape[2]
    W = _pad_to(sym.weight.data, K) + _pad_to(ver.weight.data, K) + _pad_to(hor.weight.data, K)
    b = None
    for c in (sym, ver, hor):
        if c.bias is not None:
            b = c.bias.data.clone() if b is None else b + c.bias.data
    conv = nn.Conv2d(W.shape[1], W.shape[0], K, padding=K // 2, bias=b is not None)
    conv.weight.data.copy_(W)
    if b is not None:
        conv.bias.data.copy_(b)
    return conv.eval()


class FusedIntraclassBlock(nn.Module):
    def __init__(self, blk):
        super().__init__()
        self.conv_reduce_channel = blk.conv_reduce_channel
        self.long = _fuse_group(blk.symmetric_conv_long_longratio,
                                blk.vertical_long_to_small_conv_longratio,
                                blk.horizontal_small_to_long_conv_longratio)
        self.mid = _fuse_group(blk.symmetric_conv_long_midratio,
                               blk.vertical_long_to_small_conv_midratio,
                               blk.horizontal_small_to_long_conv_midratio)
        self.short = _fuse_group(blk.symmetric_conv_long_shortratio,
                                 blk.vertical_long_to_small_conv_shortratio,
                                 blk.horizontal_small_to_long_conv_shortratio)
        self.conv_final = blk.conv_final

    def forward(self, x):
        residual = x
        h = self.conv_reduce_channel(x)
        h = self.long(h)
        h = self.mid(h)
        h = self.short(h)
        h = self.conv_final(h)
        return residual + h


@torch.no_grad()
def reparameterize(model):
    """Fuse RepLKFPN IntraclassBlocks (medium tier). No-op for tiers without them
    (e.g. small/tiny use a simpler neck) — OpenVINO still folds Conv+BN."""
    neck = model.model.neck
    blocks = getattr(neck, "intraclass_blocks", None)
    if blocks is None:
        return model.eval()
    for i in range(len(blocks)):
        blocks[i] = FusedIntraclassBlock(blocks[i].eval())
    return model.eval()
