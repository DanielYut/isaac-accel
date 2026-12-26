"""Isaac Sim frame time: ordinary render products vs isaac_accel.CameraRig.

Measures one method per process, because render settings and shader state carry
over within a process. Run one at a time, with the plain method first and last.
"""
import argparse
import json
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--method", choices=["plain", "rig", "rig-fast"], default="rig")
p.add_argument("--data", choices=["rgb", "depth"], default="depth")
p.add_argument("--cameras", type=int, default=4)
p.add_argument("--size", type=int, nargs=2, default=[640, 480], metavar=("W", "H"))
p.add_argument("--frames", type=int, default=200)
p.add_argument("--out", type=Path)
a = p.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import isaac_accel as ia
from isaacsim import SimulationApp

app = SimulationApp(ia.launch_config(ia.detect()))
import numpy as np
import omni.replicator.core as rep
import omni.timeline
import omni.usd
import torch
import warp as wp
from pxr import Gf, UsdGeom, UsdLux

stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(400)
ground = UsdGeom.Cube.Define(stage, "/World/Ground")
ground.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
ground.AddScaleOp().Set(Gf.Vec3f(10, 10, 0.05))
rng = np.random.default_rng(0)
boxes = []
for i in range(100):
    c = UsdGeom.Cube.Define(stage, f"/World/C{i}")
    c.CreateDisplayColorAttr([Gf.Vec3f(*map(float, rng.random(3)))])
    boxes.append((c.AddTranslateOp(), (i % 10 - 4.5) * 0.6, (i // 10 - 4.5) * 0.6))
    c.AddScaleOp().Set(Gf.Vec3f(0.15))
for k in range(a.cameras):
    rep.create.camera(position=(5 * np.cos(k), 5 * np.sin(k), 3), look_at=(0, 0, 0))
cams = [str(q.GetPath()) for q in stage.Traverse() if q.IsA(UsdGeom.Camera) and "/Replicator" in str(q.GetPath())]
w, h = a.size
if a.method == "plain":
    anns = []
    for c in cams:
        ann = rep.AnnotatorRegistry.get_annotator({"rgb": "rgb", "depth": "distance_to_image_plane"}[a.data],
                                                  device="cuda", do_array_copy=False)
        ann.attach(rep.create.render_product(c, (w, h)))
        anns.append(ann)
    read = lambda: torch.stack([wp.to_torch(x.get_data()).reshape(h, w, -1) for x in anns])
else:
    rig = ia.CameraRig(cams, (w, h), data=a.data, quality="fast" if a.method == "rig-fast" else "full")
    read = lambda: rig.read()[a.data]
omni.timeline.get_timeline_interface().play()


def step(i):
    for j, (op, x, y) in enumerate(boxes[:20]):
        op.Set(Gf.Vec3d(x, y, 0.15 + 0.4 * abs(np.sin(i / 10 + j))))
    app.update()


for i in range(60):
    step(i)
ts, means = [], []
for i in range(a.frames):
    t = time.perf_counter()
    step(i)
    x = read()
    torch.cuda.synchronize()
    wp.synchronize()
    ts.append((time.perf_counter() - t) * 1e3)
    if i % max(1, a.frames // 10) == 0:
        x = x[..., :3].float() if a.data == "rgb" else x
        assert float(x[torch.isfinite(x)].std()) > 0.1, "blank image"
        means.append(float(x[torch.isfinite(x)].mean()))
assert len(set(means)) > 5, f"stale images: {means}"
free, total = torch.cuda.mem_get_info()
row = dict(method=a.method, data=a.data, cameras=a.cameras, size=a.size, ms_median=round(float(np.median(ts)), 2),
           ms_p95=round(float(np.percentile(ts, 95)), 2), gpu_used_mb=(total - free) >> 20, mean=round(float(np.mean(means)), 3))
print("ROW", json.dumps(row), flush=True)
if a.out:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(row, indent=1), encoding="utf-8")
app.close()
