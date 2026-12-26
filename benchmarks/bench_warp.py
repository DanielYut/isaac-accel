"""Test NVIDIA Warp as an acceleration layer for Isaac Sim style workloads.

1. depth:   depth images -> 3D points (simple per-pixel math)
2. raycast: LiDAR rays against a terrain mesh (BVH traversal)

Every variant is checked against a reference before its time is reported.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--envs", type=int, default=64)
p.add_argument("--size", type=int, nargs=2, default=[320, 240], metavar=("W", "H"))
p.add_argument("--rays", type=int, default=1024, help="rays per environment")
p.add_argument("--grid", type=int, default=64, help="terrain cells per side")
p.add_argument("--iters", type=int, default=30)
p.add_argument("--out", type=Path)
a = p.parse_args()

wp.config.log_level = wp.LOG_WARNING
wp.init()
assert torch.cuda.is_available(), "a CUDA GPU is required"
GPU = "cuda:0"
W, H = a.size
FX = float(W)
rng = np.random.default_rng(0)
rows = []


@wp.kernel
def unproject(depth: wp.array3d(dtype=wp.float32), fx: float, cx: float, cy: float,
              out: wp.array3d(dtype=wp.vec3)):
    e, v, u = wp.tid()
    d = depth[e, v, u]
    out[e, v, u] = wp.vec3((float(u) - cx) * d / fx, (float(v) - cy) * d / fx, d)


@wp.kernel
def raycast(mesh: wp.uint64, org: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3),
            out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, org[i], dirs[i], 100.0)
    out[i] = wp.where(q.result, q.t, 100.0)


def sync():
    wp.synchronize()
    torch.cuda.synchronize()


def measure(test, name, fn, ref, iters=None, atol=1e-3):
    """Time ``fn`` and record the extra GPU memory it needs beyond its inputs."""
    torch.cuda.empty_cache()
    result = fn()
    got = result if isinstance(result, np.ndarray) else result.cpu().numpy()
    err = float(np.abs(got.reshape(ref.shape) - ref).max())
    assert err < atol, f"{test}/{name} is wrong: max error {err}"
    del result, got
    ts = []
    for _ in range(iters or a.iters):
        sync()
        t = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t) * 1e3)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    fn()
    sync()
    rows.append(dict(test=test, method=name, ms_median=round(float(np.median(ts)), 3),
                     ms_p95=round(float(np.percentile(ts, 95)), 3), max_error=err,
                     torch_extra_mb=round((torch.cuda.max_memory_allocated() - before) / 2**20, 1)))
    print(rows[-1], flush=True)


# --- 1. depth to points -----------------------------------------------------
depth = rng.uniform(0.3, 5.0, (a.envs, H, W)).astype(np.float32)
u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))


def np_depth():
    return np.stack([(u - W / 2) * depth / FX, (v - H / 2) * depth / FX, depth], -1)


ref = np_depth()
measure("depth", "numpy", np_depth, ref, 10)

t_depth = torch.from_numpy(depth).to(GPU)
t_u, t_v = torch.from_numpy(u).to(GPU), torch.from_numpy(v).to(GPU)
measure("depth", "torch cuda", lambda: torch.stack(
    [(t_u - W / 2) * t_depth / FX, (t_v - H / 2) * t_depth / FX, t_depth], -1), ref)


def warp_depth(device, src, out):
    wp.launch(unproject, src.shape, inputs=[src, FX, W / 2, H / 2], outputs=[out], device=device)


c_in = wp.array(depth, dtype=wp.float32, device="cpu")
c_out = wp.empty(depth.shape, dtype=wp.vec3, device="cpu")


def warp_cpu_depth():
    warp_depth("cpu", c_in, c_out)
    return c_out.numpy()


measure("depth", "warp cpu", warp_cpu_depth, ref, 10)

g_in = wp.from_torch(t_depth)  # shares memory with torch, no copy
g_out = wp.empty(depth.shape, dtype=wp.vec3, device=GPU)
t_out = wp.to_torch(g_out)


def warp_gpu_depth():
    warp_depth(GPU, g_in, g_out)
    return t_out


def warp_gpu_roundtrip():
    warp_depth(GPU, wp.array(depth, dtype=wp.float32, device=GPU), g_out)
    return g_out.numpy()


measure("depth", "warp cuda, zero-copy", warp_gpu_depth, ref)
measure("depth", "warp cuda, via CPU", warp_gpu_roundtrip, ref)

# --- 2. raycast ---------------------------------------------------------------
n = a.grid + 1
gx, gy = np.meshgrid(np.linspace(-10, 10, n), np.linspace(-10, 10, n), indexing="ij")
pts = np.stack([gx, gy, 0.5 * np.sin(gx) * np.cos(gy)], -1).reshape(-1, 3).astype(np.float32)
i0 = (np.arange(a.grid)[:, None] * n + np.arange(a.grid)[None]).ravel()
tri = np.concatenate([np.stack([i0, i0 + n, i0 + 1], -1),
                      np.stack([i0 + 1, i0 + n, i0 + n + 1], -1)]).astype(np.int32)
N = a.envs * a.rays
org = np.column_stack([rng.uniform(-5, 5, (N, 2)), np.full(N, 2.0)]).astype(np.float32)
dirs = np.column_stack([rng.uniform(-1, 1, (N, 2)), np.full(N, -1.0)])
dirs = (dirs / np.linalg.norm(dirs, axis=1, keepdims=True)).astype(np.float32)


def make_raycast(device):
    mesh = wp.Mesh(wp.array(pts, dtype=wp.vec3, device=device), wp.array(tri.ravel(), dtype=wp.int32, device=device))
    o, d = (wp.array(x, dtype=wp.vec3, device=device) for x in (org, dirs))
    out = wp.empty(N, dtype=wp.float32, device=device)

    def run():
        wp.launch(raycast, N, inputs=[mesh.id, o, d], outputs=[out], device=device)
        return wp.to_torch(out)
    return run


t_tri = torch.from_numpy(pts[tri]).to(GPU)
t_org, t_dir = torch.from_numpy(org).to(GPU), torch.from_numpy(dirs).to(GPU)


def torch_brute(chunk=1024):
    """Moller-Trumbore on every ray/triangle pair, chunked to fit in VRAM."""
    a0, e1, e2 = t_tri[:, 0], t_tri[:, 1] - t_tri[:, 0], t_tri[:, 2] - t_tri[:, 0]
    res = []
    for o, d in zip(t_org.split(chunk), t_dir.split(chunk)):
        q = torch.linalg.cross(d[:, None], e2[None])
        det = (e1 * q).sum(-1)
        s = o[:, None] - a0
        uu = (s * q).sum(-1) / det
        r = torch.linalg.cross(s, e1[None].expand_as(s))
        vv = (d[:, None] * r).sum(-1) / det
        t = (e2 * r).sum(-1) / det
        eps = 1e-5
        hit = (uu >= -eps) & (vv >= -eps) & (uu + vv <= 1 + eps) & (t > 0)
        res.append(torch.where(hit, t, 100.0).amin(1))
    return torch.cat(res)


ref = torch_brute().cpu().numpy()  # independent of Warp's BVH
assert (ref < 100).mean() > 0.99, "rays should hit the terrain"
measure("raycast", "torch cuda, brute force", torch_brute, ref, 5)
measure("raycast", "warp cpu", make_raycast("cpu"), ref, 10)
measure("raycast", "warp cuda", make_raycast(GPU), ref)

info = dict(gpu=torch.cuda.get_device_name(0), cpu=platform.processor(), warp=wp.__version__,
            torch=torch.__version__, envs=a.envs, size=a.size, rays=N, triangles=len(tri), iters=a.iters)
print(info)
if a.out:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(info=info, rows=rows), indent=1), encoding="utf-8")
