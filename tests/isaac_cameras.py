"""CameraRig checks that need Isaac Sim. Run with its Python: python.bat tests/isaac_cameras.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import isaac_accel as ia
from isaacsim import SimulationApp

app = SimulationApp(ia.launch_config(ia.detect()))
import omni.replicator.core as rep
import omni.timeline
import omni.usd
import torch
import warp as wp
from pxr import Gf, UsdGeom, UsdLux

failed = []


def check(name, ok, detail=""):
    print("CHECK", "ok  " if ok else "FAIL", name, detail, flush=True)
    if not ok:
        failed.append(name)


stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(400)


def cube(path, pos, scale, color):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    c.AddTranslateOp().Set(Gf.Vec3d(*pos))
    c.AddScaleOp().Set(Gf.Vec3f(*scale))


cube("/World/Ground", (0, 0, -0.05), (10, 10, 0.05), (0.5, 0.5, 0.5))
cube("/World/Red", (0, 0, 0.5), (0.5, 0.5, 0.5), (0.9, 0.05, 0.05))
# Straight-down cameras at different heights: camera k must see the box top (z = 1) at height - 1.
heights = [3.0, 4.0, 5.0, 6.0, 7.0]
cams = []
for k, z in enumerate(heights):
    c = UsdGeom.Camera.Define(stage, f"/World/Cam{k}")
    c.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
    c.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000))
    cams.append(f"/World/Cam{k}")
W, H = 320, 240


def updates(n=30):
    for _ in range(n):
        app.update()


rig = ia.CameraRig(cams, (W, H), data="depth")
try:
    rig.read()
    check("read before play is refused", False)
except RuntimeError as e:
    check("read before play is refused", "play()" in str(e))
omni.timeline.get_timeline_interface().play()

for n in (5, 3, 1):  # uneven tile grids and a single camera
    rig.close()
    rig = ia.CameraRig(cams[:n], (W, H), data="depth")
    updates()
    d = rig.read()["depth"]
    centre = d[:, H // 2, W // 2].tolist()
    check(f"{n} cameras: shape and order", tuple(d.shape) == (n, H, W) and
          all(abs(c - (z - 1)) < 1e-3 for c, z in zip(centre, heights)), str([round(c, 4) for c in centre]))
rig.close()
rig = ia.CameraRig(cams[4:], (W, H), data="depth")  # high enough to see the whole box
updates()
d = rig.read()["depth"]
k = ia.intrinsics(cams[4], (W, H))
pts = ia.Accelerator(cache_dir=Path(__file__).parent / ".cache").op("depth_to_points", **k)(d)
top = pts[0][(d[0] - 6.0).abs() < 1e-3]
width = tuple(float(v) for v in (top.amax(0) - top.amin(0))[:2])
check("points have true size (1 m box)", all(abs(v - 1) < 0.03 for v in width), str(width))
kept = d.clone()
updates(3)
check("results stay valid after more frames", torch.equal(kept, d))

rig.close()
rig = ia.CameraRig(cams[:2], (W, H), data=("rgb", "depth"))
updates(60)
out = rig.read()
r, g, b = out["rgb"][0, H // 2, W // 2].tolist()
check("full color after a depth-only rig", r > 60 and r > 2 * g, f"rgb {(r, g, b)}, mean {out['rgb'].float().mean():.1f}")
check("rgb shape", tuple(out["rgb"].shape) == (2, H, W, 3) and out["rgb"].dtype == torch.uint8)
check("depth alongside color", abs(float(out["depth"][1, H // 2, W // 2]) - 3) < 1e-3)

second = ia.CameraRig(cams[2:5], (200, 160), data="depth")  # must not take color away from the first rig
updates(60)
check("two rigs, different sizes", rig.read()["rgb"][0, H // 2, W // 2, 0] > 60 and
      abs(float(second.read()["depth"][2, 80, 100]) - 6) < 1e-3)
second.close()
rig.close()
rig = ia.CameraRig(cams[:2], (W, H), quality="fast")
updates()
r, g, b = rig.read()["rgb"][0, H // 2, W // 2].tolist()
check("fast color", r > 60 and r > 2 * g, f"rgb {(r, g, b)}")
rig.close()
# Isaac Sim draws a whole tiled image with the first camera's lens, so mixed lenses need separate images.
mixed = []
for i, focal in enumerate((50.0, 25.0, 50.0, 25.0)):
    c = UsdGeom.Camera.Define(stage, f"/World/Lens{i}")
    c.AddTranslateOp().Set(Gf.Vec3d(0, 0, 6.0 + i))
    c.CreateFocalLengthAttr(focal)
    c.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000))
    mixed.append(f"/World/Lens{i}")
rig = ia.CameraRig(mixed, (W, H), data="depth")
updates()
d = rig.read()["depth"]
seen, want = [], []
for i, c in enumerate(mixed):
    seen.append(int(((d[i, H // 2] - (5.0 + i)).abs() < 1e-3).sum()))
    want.append(ia.intrinsics(c, (W, H))["fx"] / (5.0 + i))  # pixels across the 1 m box
check("mixed lenses keep their own zoom", all(abs(s - w) <= 2 for s, w in zip(seen, want)), f"{seen} px, expected {[round(w) for w in want]}")
rig.close()
for bad in (dict(cameras=[], size=(W, H)), dict(cameras=["/World/Red"], size=(W, H)), dict(cameras=cams, size=(W, H), data="x")):
    try:
        ia.CameraRig(**bad)
        check(f"rejects {bad}", False)
    except ValueError:
        check("rejects bad arguments", True)
# Same depth as an ordinary render product, up to float rounding (about 1e-6 m). The names are unique because
# a reused product name keeps showing the previous product's cameras.
rig = ia.CameraRig(cams, (W, H), data="depth")
updates()
fast = rig.read()["depth"]
rig.close()
for i, c in enumerate(cams):
    ann = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane", device="cuda")
    ann.attach(rep.create.render_product(c, (W, H), name=f"plain_{i}"))
    updates(10)
    plain = wp.to_torch(ann.get_data()).reshape(H, W)
    check(f"depth equals default renderer, camera {i}", torch.allclose(plain, fast[i], rtol=0, atol=1e-5))
print("RESULT", "FAILED: " + ", ".join(failed) if failed else "ALL PASSED", flush=True)
app.close()
