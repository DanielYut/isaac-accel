"""End-to-end test in Isaac Sim: depth cameras -> point clouds on the GPU.

--launch   default: plain headless SimulationApp   tuned: isaac_accel.launch_config
--pipeline numpy: CPU readback, numpy, upload      auto:  CameraRig and isaac_accel's pick
"""
import argparse
import json
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--launch", choices=["default", "tuned"], default="tuned")
p.add_argument("--pipeline", choices=["numpy", "auto"], default="auto")
p.add_argument("--cameras", type=int, default=2)
p.add_argument("--size", type=int, nargs=2, default=[640, 480], metavar=("W", "H"))
p.add_argument("--frames", type=int, default=200)
p.add_argument("--out", type=Path)
a = p.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaacsim import SimulationApp

if a.launch == "tuned":
    import isaac_accel as ia
    app = SimulationApp(ia.launch_config(ia.detect()))
else:
    app = SimulationApp({"headless": True})

import numpy as np
import omni.replicator.core as rep
import omni.timeline
import omni.usd
import psutil
import torch
import warp as wp
from pxr import Gf, UsdGeom, UsdLux

import isaac_accel as ia

stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(600)
ground = UsdGeom.Cube.Define(stage, "/World/Ground")
ground.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
ground.AddScaleOp().Set(Gf.Vec3f(10, 10, 0.05))
boxes = []
for i in range(100):
    c = UsdGeom.Cube.Define(stage, f"/World/C{i}")
    boxes.append((c.AddTranslateOp(), (i % 10 - 4.5) * 0.6, (i // 10 - 4.5) * 0.6))
    c.AddScaleOp().Set(Gf.Vec3f(0.15))

w, h = a.size
acc = ia.Accelerator()
for k in range(a.cameras):
    rep.create.camera(position=(5 * np.cos(k), 5 * np.sin(k), 3), look_at=(0, 0, 0))
cameras = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Camera) and "/Replicator" in str(p.GetPath())]
if a.pipeline == "auto":
    rig = ia.CameraRig(cameras, (w, h), data="depth")
else:
    annotators = []
    for c in cameras:
        ann = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane", device="cpu", do_array_copy=False)
        ann.attach(rep.create.render_product(c, (w, h)))
        annotators.append(ann)
omni.timeline.get_timeline_interface().play()  # annotators stay empty until the timeline plays

k = ia.intrinsics(cameras[0], (w, h))
to_points = acc.op("depth_to_points", **k)
u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))


def process():
    if a.pipeline == "auto":
        return to_points(rig.read()["depth"], out="cuda")
    depth = np.stack([np.asarray(ann.get_data()).reshape(h, w) for ann in annotators])
    x, y = (u - k["cx"]) * depth / k["fx"], (v - k["cy"]) * depth / k["fy"]
    return torch.from_numpy(np.stack([x, y, depth], -1).astype(np.float32)).cuda()


def step(i):
    for j, (op, x, y) in enumerate(boxes[:20]):
        op.Set(Gf.Vec3d(x, y, 0.15 + 0.4 * abs(np.sin(i / 10 + j))))
    app.update()


for i in range(60):
    step(i)
process()  # tunes here, outside the timed part
proc = psutil.Process()
frame, work, means = [], [], []
cpu0, wall0 = proc.cpu_times(), time.perf_counter()
for i in range(a.frames):
    t0 = time.perf_counter()
    step(i)
    t1 = time.perf_counter()
    pts = process()
    torch.cuda.synchronize()
    wp.synchronize()
    t2 = time.perf_counter()
    frame.append(t2 - t0)
    work.append(t2 - t1)
    if i % max(1, a.frames // 10) == 0:
        z = pts[..., 2]
        means.append(float(z[torch.isfinite(z)].mean()))
cpu1, wall = proc.cpu_times(), time.perf_counter() - wall0
assert 3 < np.mean(means) < 10 and len(set(means)) > 5, f"depth looks wrong or stale: {means}"
free, total = torch.cuda.mem_get_info()
row = dict(launch=a.launch, pipeline=a.pipeline, cameras=a.cameras, size=a.size,
           frame_ms=round(float(np.median(frame)) * 1e3, 2), frame_ms_p95=round(float(np.percentile(frame, 95)) * 1e3, 2),
           process_ms=round(float(np.median(work)) * 1e3, 2),
           cpu_ms_per_frame=round((cpu1.user + cpu1.system - cpu0.user - cpu0.system) * 1e3 / a.frames, 1),
           ram_mb=proc.memory_info().rss >> 20, gpu_used_mb=(total - free) >> 20,
           mean_depth=round(float(np.mean(means)), 3), choice=list(to_points.choices.values()))
print("ROW", json.dumps(row), flush=True)
if a.out:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(row, indent=1), encoding="utf-8")
app.close()
