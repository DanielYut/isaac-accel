"""Image storage that goes where this computer has room: VRAM, RAM or disk."""
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from .hardware import free_ram, free_vram


class FrameStore:
    """Fixed-capacity uint8 frames; ``batch`` returns float32 in [0, 1] on the training device.

    ``place`` is "auto", "vram", "ram" or "disk". Auto takes the first of those
    whose free space, times the given fraction, holds all frames.
    """

    def __init__(self, frames, shape, place="auto", cuda=None, vram_fraction=0.8, ram_fraction=0.5, directory=None):
        self.cuda = torch.cuda.is_available() if cuda is None else cuda
        self.shape = (frames, *shape)
        self.bytes = math.prod(self.shape)
        self._dir = None
        self._staging = self._event = None
        self.count = 0
        if place == "auto":
            if self.cuda and self.bytes <= free_vram() * vram_fraction:
                place = "vram"
            else:
                place = "ram" if self.bytes <= free_ram() * ram_fraction else "disk"
        self.place = place
        if place == "vram":
            self._data = torch.empty(self.shape, dtype=torch.uint8, device="cuda")
        elif place == "ram":
            self._data = np.empty(self.shape, np.uint8)
        elif place == "disk":
            root = Path(directory or tempfile.gettempdir())
            if shutil.disk_usage(root).free < self.bytes * 1.1:
                raise OSError(f"{root} has no room for {self.bytes / 1e9:.1f} GB of frames")
            self._dir = tempfile.mkdtemp(prefix="isaac_accel_", dir=root)
            self._data = np.memmap(Path(self._dir) / "frames.bin", np.uint8, "w+", shape=self.shape)
        else:
            raise ValueError(f"unknown place {place!r}")

    def append(self, frames):
        """Add frames of shape (N, *shape), dtype uint8, as numpy or torch."""
        if tuple(frames.shape[1:]) != self.shape[1:] or str(frames.dtype).split(".")[-1] != "uint8":
            raise ValueError(f"expected uint8 (N, {self.shape[1:]}), got {frames.dtype} {tuple(frames.shape)}")
        end = self.count + len(frames)
        if end > self.shape[0]:
            raise IndexError(f"store holds {self.shape[0]} frames, {end} needed")
        if self.place == "vram":
            self._data[self.count:end] = torch.as_tensor(frames).cuda()
        else:
            self._data[self.count:end] = frames.cpu().numpy() if isinstance(frames, torch.Tensor) else frames
        self.count = end

    def batch(self, index):
        index = np.asarray(index)
        if index.size and (index.min() < 0 or index.max() >= self.count):
            raise IndexError(f"index out of range, store has {self.count} frames")
        if self.place == "vram":
            x = self._data[torch.from_numpy(index).cuda()]
        elif not self.cuda:
            x = torch.from_numpy(self._data[index])
        else:
            x = self._upload(index)
        return x.float().div_(255)

    def _upload(self, index):
        shape = (len(index), *self.shape[1:])
        if self._event:
            self._event.synchronize()  # the previous copy still reads the staging buffer
        if self._staging is None or len(self._staging) < len(index):
            self._staging = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
        part = self._staging[:len(index)]
        np.take(self._data, index, axis=0, out=part.numpy(), mode="clip")
        x = part.cuda(non_blocking=True)
        self._event = torch.cuda.Event()
        self._event.record()
        return x

    def close(self):
        self._data = self._staging = None
        if self._dir:
            shutil.rmtree(self._dir)
            self._dir = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
