"""Inference-only network definitions, checkpoint loading and the class tables.

Vendored from `ReefWatch/segmentation/train/standalone_train.py` (ConvBNAct, up2_cascade, DAPPM,
DAPPMFPNSeg, load_ckpt) and, for the old 4-class ResNet-18 model, from CoralCapstone's
`coral.models.TimmEncoderSeg` (FPN decoder branch). Module and attribute names are unchanged
on purpose: checkpoint keys are derived from them and every load is `strict=True`, so a
checkpoint that loads here was trained with exactly this definition. The forward passes are
copied operation for operation (verified bit-identical logits against both sources, see
docs/PORT_LOG.md). Training-only code (the `pooled=False` ablation control, init helpers,
losses) is not carried over.

Supported checkpoints (the `model` field of the .pt):
    fpn_resnet34_dappm   ResNet-34 + DAPPM on C5 + FPN-lite (the milestone model, 7 classes)
    fpn_resnet18         ResNet-18 + FPN-lite (the earlier deployed 4-class model)
    fpn_resnet34         ResNet-34 + FPN-lite
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# =============================================================================== networks
class ConvBNAct(nn.Sequential):
    """Conv(k x k, no bias) -> BatchNorm -> ReLU (or Identity with act=False)."""

    def __init__(self, cin, cout, k=3, s=1, groups=1, act=True):
        super().__init__(
            nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True) if act else nn.Identity())


#: (kernel, stride) of the three pooled DAPPM branches
POOLS = ((5, 2), (9, 4), (17, 8))


def up2_cascade(factor):
    """`factor`x bilinear upsampling as a stack of 2x steps (the DPU compiles 2x, not 4x/8x)."""
    n = int(factor).bit_length() - 1
    assert 2 ** n == int(factor), "upsample factor must be a power of two, got %r" % (factor,)
    return nn.Sequential(*[nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False)
                           for _ in range(n)])


class DAPPM(nn.Module):
    """Deep Aggregation Pyramid Pooling Module (DDRNet), Conv->BN->ReLU order for the DPU.

    Five views of C5 (1x1, three average pools, global pool), cascaded coarse into fine with a
    3x3 conv each, concatenated, compressed, plus a shortcut and a ReLU. The input map's sides
    must be multiples of 8, i.e. the network input's sides multiples of 256.
    """

    def __init__(self, cin, branch_ch=96, cout=None):
        super().__init__()
        cout = cin if cout is None else cout
        self.cin, self.branch_ch, self.cout = cin, branch_ch, cout
        self.scale0 = ConvBNAct(cin, branch_ch, 1)
        self.scale = nn.ModuleList(
            [nn.Sequential(nn.AvgPool2d(k, s, k // 2), ConvBNAct(cin, branch_ch, 1))
             for k, s in POOLS])
        self.scale_global = nn.Sequential(nn.AdaptiveAvgPool2d(1), ConvBNAct(cin, branch_ch, 1))
        self.up = nn.ModuleList([up2_cascade(s) for _, s in POOLS])
        self.process = nn.ModuleList([ConvBNAct(branch_ch, branch_ch, 3) for _ in range(4)])
        self.compression = ConvBNAct(branch_ch * 5, cout, 1, act=False)
        self.shortcut = ConvBNAct(cin, cout, 1, act=False)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x):
        h, w = x.shape[-2:]
        assert h % 8 == 0 and w % 8 == 0, (
            "DAPPM: the pooled map must have both sides divisible by 8 (got %dx%d), i.e. an "
            "input whose sides are multiples of 256." % (h, w))
        ys = [self.scale0(x)]
        for i in range(3):
            ys.append(self.process[i](self.up[i](self.scale[i](x)) + ys[-1]))
        g = self.scale_global(x)
        g = F.interpolate(g, size=(h, w), mode="nearest")     # 1x1 -> broadcast
        ys.append(self.process[3](g + ys[-1]))
        return self.act(self.compression(torch.cat(ys, 1)) + self.shortcut(x))


class FPNSeg(nn.Module):
    """timm `features_only` encoder + FPN-lite decoder (coral.models.TimmEncoderSeg, 'fpn').

    Each stride-4..32 feature -> 1x1 to `dch`, coarse-to-fine bilinear upsample-add, 3x3
    Conv-BN-ReLU, 1x1 to the classes, bilinear resize to the input size.
    """

    def __init__(self, num_classes=4, backbone="resnet18", dch=64):
        super().__init__()
        import timm
        self.enc = timm.create_model(backbone, pretrained=False, features_only=True,
                                     out_indices=(1, 2, 3, 4))
        chs = self.enc.feature_info.channels()
        self.decoder_type = "fpn"
        self.lat = nn.ModuleList([nn.Conv2d(c, dch, 1) for c in chs])
        self.smooth = ConvBNAct(dch, dch)
        self.head = nn.Conv2d(dch, num_classes, 1)
        self.num_classes = num_classes

    def context(self, c5):            # no context head in the plain FPN
        return c5

    def forward(self, x):
        H, W = x.shape[-2:]
        feats = list(self.enc(x))
        feats[-1] = self.context(feats[-1])
        f = [l(t) for l, t in zip(self.lat, feats)]
        y = f[-1]
        for t in reversed(f[:-1]):
            y = F.interpolate(y, size=t.shape[-2:], mode="bilinear", align_corners=False) + t
        y = self.head(self.smooth(y))
        return F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)


class DAPPMFPNSeg(FPNSeg):
    """ResNet-34 encoder + DAPPM on C5 + FPN-lite decoder (standalone_train.DAPPMFPNSeg)."""

    def __init__(self, num_classes=4, backbone="resnet34", dch=64, branch_ch=96):
        super().__init__(num_classes, backbone, dch)
        c5 = self.enc.feature_info.channels()[-1]
        self.dappm = DAPPM(c5, branch_ch, c5)

    def context(self, c5):
        return self.dappm(c5)


#: checkpoint `model` name -> (constructor, input-side multiple the network needs)
MODELS = {
    "fpn_resnet34_dappm": (lambda nc: DAPPMFPNSeg(nc, "resnet34", dch=64, branch_ch=96), 256),
    "fpn_resnet18": (lambda nc: FPNSeg(nc, "resnet18", dch=64), 32),
    "fpn_resnet34": (lambda nc: FPNSeg(nc, "resnet34", dch=64), 32),
}


# =============================================================================== classes
#: the 4 health classes: CLASS_FRAC order on the wire, map ids, HUD legend
HEALTH_NAMES = ("LIVE", "BLEACHED", "DEGRADED", "OTHER")
#: HUD palette (AAUVHUD CoralHudPalette), index = health id, alpha 255
HEALTH_PALETTE_RGBA = np.array([(0, 200, 80, 255), (255, 255, 255, 255),
                                (200, 60, 40, 255), (60, 60, 200, 255)], np.uint8)

#: 7-class milestone head (standalone_train.SEVEN_NAMES order)
SEVEN_NAMES = ("BLEACHED", "DEAD", "ALIVE", "ROCK", "OCEAN", "SAND", "OTHER")
#: label-editor colours (labeling_kit build_pilot_review.py CLASSES), alpha 255
SEVEN_HEX = {"BLEACHED": "#f4ec75", "DEAD": "#ea7979", "ALIVE": "#67d88d", "ROCK": "#6b4f3a",
             "OCEAN": "#68b9ef", "SAND": "#f38400", "OTHER": "#e591d6"}
SEVEN_PALETTE_RGBA = np.array([[int(SEVEN_HEX[n][i:i + 2], 16) for i in (1, 3, 5)] + [255]
                               for n in SEVEN_NAMES], np.uint8)
#: 7-class id -> health id
SEVEN_TO_HEALTH = {"health": (1, 2, 0, 2, 3, 3, 3),    # DEAD + ROCK -> DEGRADED (default)
                   "readme": (1, 2, 0, 3, 3, 3, 3)}    # ROCK -> OTHER


@dataclass
class ClassScheme:
    """What the model's class ids mean and how they reach the wire.

    `to_health[native_id]` gives the health id used for CLASS_FRAC, the map and (with
    `mask_classes='4'`) the mask colours. `mask_palette[id]` colours the returned mask; it is
    indexed by native ids, or by health ids when `mask_uses_health` is set.
    """
    native_names: tuple
    to_health: np.ndarray                  # (C,) uint8
    bleached_idx: int                      # native index whose softmax is mean_p_bleached
    mask_palette: np.ndarray               # (K, 4) uint8
    mask_uses_health: bool
    meta: dict = field(default_factory=dict)

    @property
    def num_classes(self):
        return len(self.native_names)


def class_scheme(num_classes, seven_to_health="health", mask_classes="4"):
    """The scheme for a 4- or 7-class checkpoint.

    7-class: CLASS_FRAC, p_bleached's class and the map ids are collapsed to the 4 health
    classes; the mask is coloured either in the 4 HUD colours (`mask_classes='4'`, what the
    Unreal HUD legend shows) or in the 7 label-editor colours (`'native'`).
    4-class: everything is native; `mask_classes` changes nothing.
    """
    if str(mask_classes) not in ("native", "4"):
        raise ValueError(f"mask_classes must be 'native' or '4', got {mask_classes!r}")
    if num_classes == 7:
        lut = np.asarray(SEVEN_TO_HEALTH[seven_to_health], np.uint8)
        mask4 = str(mask_classes) == "4"
        return ClassScheme(SEVEN_NAMES, lut, SEVEN_NAMES.index("BLEACHED"),
                           HEALTH_PALETTE_RGBA if mask4 else SEVEN_PALETTE_RGBA, mask4,
                           dict(seven_to_health=seven_to_health,
                                mask_classes=4 if mask4 else 7))
    if num_classes == 4:
        return ClassScheme(HEALTH_NAMES, np.arange(4, dtype=np.uint8), 1, HEALTH_PALETTE_RGBA,
                           False, dict(mask_classes=4))
    raise ValueError(f"unsupported class count {num_classes} (4 or 7)")


# =============================================================================== checkpoints
def load_checkpoint(path, device="cpu"):
    """Rebuild the network named in the checkpoint and load it strictly.

    Returns `(model.eval() on device, meta dict, required input-side multiple)`.
    """
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    name = ck.get("model")
    if name not in MODELS:
        raise ValueError(f"{path}: model {name!r} is not one of {sorted(MODELS)}")
    build, multiple = MODELS[name]
    num_classes = int(ck["num_classes"])
    model = build(num_classes)
    keys = model.load_state_dict(ck["state_dict"], strict=True)
    assert not keys.missing_keys and not keys.unexpected_keys, keys
    meta = {k: ck.get(k) for k in ("model", "num_classes", "res", "epoch", "val_miou")
            if isinstance(ck.get(k), (int, float, str))}
    return model.to(device).eval(), meta, multiple
