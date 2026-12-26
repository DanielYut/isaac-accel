"""depth_to_points: depth images [m], (N, H, W) -> camera-frame points [m], (N, H, W, 3).

Static arguments: fx, fy, cx, cy [pixels]. Axes: x right, y down, z forward.
"""
import numpy as np
import torch

from ..registry import register

OP = "depth_to_points"


def _out_bytes(static, arrays):
    return arrays[0].size * 12


@register(OP, "numpy", "cpu")
class NumpyDepth:
    def __init__(self, fx, fy, cx, cy):
        self.k = fx, fy, cx, cy

    def __call__(self, depth):
        fx, fy, cx, cy = self.k
        _, h, w = depth.shape
        x = (np.arange(w, dtype=np.float32) - np.float32(cx)) / np.float32(fx)
        y = (np.arange(h, dtype=np.float32) - np.float32(cy)) / np.float32(fy)
        out = np.empty((*depth.shape, 3), np.float32)
        out[..., 0] = depth * x
        out[..., 1] = depth * y[:, None]
        out[..., 2] = depth
        return out


class _Torch:
    device = "cpu"

    def __init__(self, fx, fy, cx, cy):
        self.k = fx, fy, cx, cy

    def __call__(self, depth):
        fx, fy, cx, cy = self.k
        d = torch.as_tensor(depth)
        _, h, w = d.shape
        x = (torch.arange(w, device=d.device, dtype=torch.float32) - cx) / fx
        y = (torch.arange(h, device=d.device, dtype=torch.float32) - cy) / fy
        out = torch.empty((*d.shape, 3), device=d.device)
        torch.mul(d, x, out=out[..., 0])
        torch.mul(d, y[:, None], out=out[..., 1])
        out[..., 2] = d
        return out


register(OP, "torch-cpu", "cpu")(_Torch)  # multi-threaded
register(OP, "torch-cuda", "cuda", vram=_out_bytes)(_Torch)


@register(OP, "warp-cuda", "cuda", needs=("warp",), vram=_out_bytes)
class WarpDepth:
    def __init__(self, fx, fy, cx, cy):
        import warp as wp

        from . import _kernels
        wp.init()  # from_torch fails before this
        self.kernel = _kernels.unproject
        self.k = [1.0 / fx, 1.0 / fy, float(cx), float(cy)]

    def __call__(self, depth):
        import warp as wp
        src = wp.from_torch(depth)
        # Allocate with torch: its cache keeps freed VRAM, Warp's pool returns it to the driver.
        out = torch.empty((*depth.shape, 3), device=depth.device)
        wp.launch(self.kernel, src.shape, inputs=[src, *self.k],
                  outputs=[wp.from_torch(out, dtype=wp.vec3)], device=src.device)
        return out
