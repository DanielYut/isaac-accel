"""raycast: origins [m] and unit directions, both (N, 3) -> hit distance [m], (N,).

Static arguments: points (V, 3) [m], triangles (T, 3), max_dist [m]. A miss returns max_dist.
"""
import numpy as np
import torch

from ..registry import register

OP = "raycast"


class _WarpRaycast:
    device = "cpu"

    def __init__(self, points, triangles, max_dist=100.0):
        import warp as wp

        from . import _kernels
        self.kernel, self.max_dist = _kernels.raycast, float(max_dist)
        self.mesh = wp.Mesh(
            wp.array(np.asarray(points, np.float32), dtype=wp.vec3, device=self.device),
            wp.array(np.asarray(triangles, np.int32).ravel(), dtype=wp.int32, device=self.device))

    def _run(self, org, dirs):
        import warp as wp
        out = torch.empty(len(org), device=self.device)  # torch caches freed VRAM, Warp does not
        wp.launch(self.kernel, len(org), inputs=[self.mesh.id, self.max_dist, org, dirs],
                  outputs=[wp.from_torch(out)], device=self.device)
        return out


@register(OP, "warp-cpu", "cpu", needs=("warp",))
class CpuRaycast(_WarpRaycast):
    def __call__(self, origins, directions):
        import warp as wp
        return self._run(*(wp.array(x, dtype=wp.vec3, device="cpu") for x in (origins, directions)))


def _vram(static, arrays):
    # Rays and result, plus mesh and BVH (generous estimate: 200 bytes per triangle).
    return len(arrays[0]) * 28 + len(static["triangles"]) * 200


@register(OP, "warp-cuda", "cuda", needs=("warp",), vram=_vram)
class CudaRaycast(_WarpRaycast):
    device = "cuda:0"

    def __call__(self, origins, directions):
        import warp as wp
        return self._run(*(wp.from_torch(x.contiguous(), dtype=wp.vec3) for x in (origins, directions)))
