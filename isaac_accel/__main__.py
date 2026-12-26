"""python -m isaac_accel [info | tune]"""
import argparse
from dataclasses import asdict

import numpy as np

from . import Accelerator
from .hardware import free_ram, free_vram


def workloads():
    """Small to large, so that the CPU/GPU crossover of this computer shows up."""
    rng = np.random.default_rng(0)
    for n, h, w in [(1, 48, 64), (1, 480, 640), (64, 240, 320)]:
        yield ("depth_to_points", dict(fx=w, fy=w, cx=w / 2, cy=h / 2),
               (rng.uniform(0.3, 5, (n, h, w)).astype(np.float32),), f"{n} x {w}x{h}")
    k = 65
    x, y = np.meshgrid(np.linspace(-10, 10, k), np.linspace(-10, 10, k), indexing="ij")
    pts = np.stack([x, y, 0.5 * np.sin(x) * np.cos(y)], -1).reshape(-1, 3).astype(np.float32)
    i = (np.arange(k - 1)[:, None] * k + np.arange(k - 1)).ravel()
    tri = np.concatenate([np.stack([i, i + k, i + 1], -1), np.stack([i + 1, i + k, i + k + 1], -1)])
    for n in (16, 1024, 65536):
        o = np.column_stack([rng.uniform(-5, 5, (n, 2)), np.full(n, 2.0)]).astype(np.float32)
        d = np.column_stack([rng.uniform(-1, 1, (n, 2)), np.full(n, -1.0)])
        yield ("raycast", dict(points=pts, triangles=tri),
               (o, (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)), f"{n} rays")


p = argparse.ArgumentParser(prog="python -m isaac_accel")
p.add_argument("command", choices=["info", "tune"])
p.add_argument("--cpu-only", action="store_true")
a = p.parse_args()
acc = Accelerator(use_gpu=not a.cpu_only)
for k, v in asdict(acc.hw).items():
    print(f"{k:10} {v}")
print(f"{'free':10} RAM {free_ram() >> 20} MB, VRAM {free_vram() >> 20 if acc.hw.cuda else 0} MB\nprofile    {acc.profile_path}")
if a.command == "tune":
    acc.profile = {}  # measure again, even if this computer was tuned before
    for name, static, arrays, label in workloads():
        for where in ("cpu", "cuda") if acc.hw.cuda else ("cpu",):
            if where == "cuda":
                import torch
                arrays = tuple(torch.from_numpy(x).cuda() for x in arrays)
            op = acc.op(name, **static)
            op(*arrays)
            (key, best), = op.choices.items()
            ms = "  ".join(f"{k} {v:.3f}" for k, v in acc.profile[key]["ms"].items())
            print(f"{name:16} {label:14} data on {where:4} -> {best:10} | ms: {ms}")
