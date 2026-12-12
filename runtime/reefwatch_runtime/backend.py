"""Inference backends: the seam where a different accelerator (the Kria KV260) plugs in.

A backend turns one RGB frame into per-pixel class ids in the MODEL's own class space
(7 classes for the milestone model). Everything after that - the 7->4 health collapse, the
palette mask, class fractions, the health map - is done by the server and does not depend
on the backend. See docs/FPGA_INTERFACE.md.

    backend.predict(rgb_uint8 (H, W, 3)) -> (H, W) uint8 class ids
    backend.predict_with_stats(rgb)      -> (ids, stats3 | None)
        stats3 = float32 [mean max softmax, mean entropy (nats), mean softmax of BLEACHED];
        a backend that cannot produce probabilities returns None and the wire carries zeros.
"""
from __future__ import annotations

import time

import numpy as np

from . import model as M


class Backend:
    """Interface. Subclasses set `num_classes`, `bleached_idx` and implement `predict`."""

    name = "base"
    num_classes = 0
    bleached_idx = 0

    def predict(self, rgb):                               # pragma: no cover - interface
        raise NotImplementedError

    def predict_with_stats(self, rgb):
        return self.predict(rgb), None

    def warmup(self, width, height):
        """Run one throw-away frame at this shape (cuDNN autotuning, allocator growth)."""
        self.predict(np.zeros((height, width, 3), np.uint8))

    def staging(self, nbytes):
        """A writable uint8 buffer the server can `recv_into` and then hand to `predict`."""
        return np.empty(nbytes, np.uint8)

    def describe(self) -> dict:
        return dict(backend=self.name)


class TorchBackend(Backend):
    """PyTorch on CUDA or CPU. The preprocessing chain of the original live server:

    uint8 RGB -> float/255 -> (x - ImageNet mean) / std -> reflect-pad bottom/right to the
    model's multiple (replicate when the pad would exceed the image) -> forward (optionally
    under fp16 autocast) -> crop the logits back -> softmax -> argmax + stats.
    """

    name = "torch"

    def __init__(self, ckpt, device=None, pad_multiple=None, fp16=False, bleached_idx=None,
                 cudnn_benchmark=False, stream_priority=False):
        import torch
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.is_cuda = self.device.type == "cuda"
        # the input shape is fixed (one capture size), so let cuDNN pick its fastest kernels
        # once at warm-up; costs nothing per frame
        self.cudnn_benchmark = bool(cudnn_benchmark and self.is_cuda)
        if self.cudnn_benchmark:
            torch.backends.cudnn.benchmark = True
        # a high-priority CUDA stream only orders work INSIDE this process (there is nothing
        # else on it); cross-process GPU sharing with Unreal is the WDDM scheduler's job, see
        # server.set_process_priority
        self.stream = None
        if stream_priority and self.is_cuda:
            lo, hi = torch.cuda.Stream.priority_range()
            self.stream = torch.cuda.Stream(device=self.device, priority=hi)
        self.model, self.ckpt_meta, required = M.load_checkpoint(ckpt, self.device)
        self.ckpt_path = str(ckpt)
        self.num_classes = int(self.ckpt_meta["num_classes"])
        if bleached_idx is None:
            bleached_idx = (M.SEVEN_NAMES.index("BLEACHED") if self.num_classes == 7 else
                            M.HEALTH_NAMES.index("BLEACHED"))
        self.bleached_idx = int(bleached_idx)
        pm = int(pad_multiple) if pad_multiple else required
        if pm % required:
            print(f"[seg] {self.ckpt_meta['model']}: --pad-multiple {pm} -> {required} "
                  f"(input sides must be multiples of {required})", flush=True)
            pm = required
        self.pad_multiple = pm
        self.fp16 = bool(fp16 and self.is_cuda)
        self.mean = torch.tensor(M.IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(M.IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self._pinned = {}
        self._warmed = set()

    # ------------------------------------------------------------------ buffers
    def staging(self, nbytes):
        """Page-locked host buffer (numpy view), so the upload is a straight DMA."""
        t = self._pinned.get(nbytes)
        if t is None:
            if len(self._pinned) >= 6:
                self._pinned.pop(max(self._pinned), None)
            t = self.torch.empty(nbytes, dtype=self.torch.uint8, pin_memory=self.is_cuda)
            self._pinned[nbytes] = t
        return t.numpy()

    # ------------------------------------------------------------------ inference
    def _logits(self, rgb, fp16):
        """(H, W, 3) uint8 -> (1, C, H, W) float32 logits at the input resolution."""
        torch = self.torch
        F = torch.nn.functional
        h, w = rgb.shape[:2]
        a = np.ascontiguousarray(rgb).reshape(h, w, 3)
        if not a.flags.writeable:            # e.g. np.asarray(PIL image); torch wants writable
            a = a.copy()
        dev = torch.from_numpy(a).to(self.device, non_blocking=True)
        x = dev.permute(2, 0, 1)[None].float().div_(255.0)
        x = (x - self.mean) / self.std
        pm = self.pad_multiple
        if pm > 1:
            ph, pw = (pm - h % pm) % pm, (pm - w % pm) % pm
            if ph or pw:
                mode = "reflect" if (ph < h and pw < w) else "replicate"
                x = F.pad(x, (0, pw, 0, ph), mode=mode)
        with torch.autocast(self.device.type, enabled=fp16):
            logits = self.model(x)
        return logits.float()[..., :h, :w]

    def predict(self, rgb):
        return self.predict_with_stats(rgb)[0]

    def predict_with_stats(self, rgb):
        if self.stream is not None:
            with self.torch.cuda.stream(self.stream):
                return self._predict_with_stats(rgb)
        return self._predict_with_stats(rgb)

    def _predict_with_stats(self, rgb):
        torch = self.torch
        with torch.inference_mode():
            prob = torch.softmax(self._logits(rgb, self.fp16), dim=1)[0]      # (C, h, w)
            maxp, pred = prob.max(0)
            pc = prob.clamp_min(1e-8)
            ent = -(pc * pc.log()).sum(0)
            stats3 = torch.stack([maxp.mean(), ent.mean(), prob[self.bleached_idx].mean()])
            ids = pred.to(torch.uint8).cpu().numpy()          # fresh array, safe to keep
            stats = stats3.cpu().numpy().astype(np.float32)
        return ids, stats

    def warmup(self, width, height):
        if (width, height) in self._warmed:
            return
        self._warmed.add((width, height))
        self.predict(self.staging(width * height * 3).reshape(height, width, 3))
        if self.is_cuda:
            self.torch.cuda.synchronize()

    # ------------------------------------------------------------------ fp16 gate
    def fp16_agreement(self, rgb):
        """Fraction of pixels whose argmax is identical in fp32 and fp16 autocast."""
        torch = self.torch
        with torch.inference_mode():
            a = self._logits(rgb, False).argmax(1)
            b = self._logits(rgb, True).argmax(1)
            return float((a == b).float().mean().item())

    def describe(self) -> dict:
        return dict(backend=self.name, device=str(self.device), fp16=self.fp16,
                    pad_multiple=self.pad_multiple, cudnn_benchmark=self.cudnn_benchmark,
                    high_priority_stream=self.stream is not None, ckpt=self.ckpt_path,
                    **self.ckpt_meta)


def timed_predict(backend, rgb):
    """`predict_with_stats` plus wall time in ms (the `infer_ms` the protocol reports)."""
    t0 = time.perf_counter()
    ids, stats = backend.predict_with_stats(rgb)
    return ids, stats, (time.perf_counter() - t0) * 1000.0
