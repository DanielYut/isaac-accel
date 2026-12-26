"""Fast multi-camera capture for Isaac Sim (needs a running SimulationApp)."""
import itertools

import torch

_warm = False
_IDS = itertools.count()
_RIGS = []  # render settings are global, so they must satisfy every open rig
_ANNOTATORS = {"rgb": "rgb", "depth": "distance_to_image_plane"}


def _apply_settings():
    import carb

    s = carb.settings.get_settings()
    color = any("rgb" in r.data for r in _RIGS)
    full = any("rgb" in r.data and r.quality == "full" for r in _RIGS)
    s.set("/rtx/sdg/force/disableColorRender", bool(_RIGS) and not color)
    # /rtx/minimal/mode is never written: once set, even to 0, RealTimePathTracing colors turn black.
    s.set("/rtx/rendermode", "MinimalRendering" if _RIGS and not full else "RealTimePathTracing")



def _warm_up(camera):
    """Draw a few small color frames, once per process (about 0.2 s).

    Without a first frame, depth stays infinite. Without a first color frame,
    colors turn white for good after several depth-only rigs.
    """
    global _warm
    if _warm:
        return
    import omni.kit.app
    import omni.replicator.core as rep

    app = omni.kit.app.get_app()
    app.update()
    product = rep.create.render_product(camera, (64, 64), name="isaac_accel_warm_up")
    ann = rep.AnnotatorRegistry.get_annotator("rgb", device="cuda", do_array_copy=False)
    ann.attach(product)
    for _ in range(3):
        app.update()
    ann.detach()
    product.destroy()
    _warm = True


def _lens(cam):
    names = ("focalLength", "horizontalAperture", "verticalAperture", "horizontalApertureOffset", "verticalApertureOffset",
             "clippingRange", "projection")
    return tuple(str(cam.GetPrim().GetAttribute(n).Get()) for n in names)


class CameraRig:
    """Render same-sized cameras as tiled images and read them on the GPU.

    Cameras with equal lens settings share one image, because Isaac Sim draws a whole
    tiled image with its first camera's lens. Fewer different lenses are faster.

    cameras: USD prim paths.
    data: any of "rgb" and "depth". Depth alone is much faster, since no color is computed.
    quality: "full" keeps the normal renderer. "fast" simplifies the lighting, so
        colors look different: do not mix it with data recorded in "full".

    Render settings are global: an open depth-only or "fast" rig also changes the
    Isaac Sim viewport. ``close`` restores the default renderer after the last rig.
    """

    def __init__(self, cameras, size, data=("rgb",), quality="full"):
        self.cameras, (self.width, self.height) = [str(c) for c in cameras], size
        self.data = (data,) if isinstance(data, str) else tuple(data)
        self.quality = quality
        if not self.cameras:
            raise ValueError("no cameras given")
        if not self.data or set(self.data) - set(_ANNOTATORS):
            raise ValueError(f"data must be chosen from {sorted(_ANNOTATORS)}, got {self.data}")
        if quality not in ("full", "fast"):
            raise ValueError(f"quality must be 'full' or 'fast', not {quality!r}")
        import omni.replicator.core as rep
        import omni.usd
        from pxr import UsdGeom

        stage = omni.usd.get_context().get_stage()
        for c in self.cameras:
            if not stage.GetPrimAtPath(c).IsA(UsdGeom.Camera):
                raise ValueError(f"{c} is not a camera prim")
        _warm_up(self.cameras[0])
        _RIGS.append(self)
        _apply_settings()
        groups = {}
        for i, c in enumerate(self.cameras):
            groups.setdefault(_lens(UsdGeom.Camera(stage.GetPrimAtPath(c))), []).append(i)
        self._tiles = [self._open(rep, ids) for ids in groups.values()]

    def _open(self, rep, ids):
        # A reused product name keeps showing the previous product's cameras, so never reuse one.
        product = rep.create.render_product_tiled(cameras=[self.cameras[i] for i in ids],
                                                  tile_resolution=(self.width, self.height), name=f"isaac_accel_rig_{next(_IDS)}")
        annotators = {}
        for d in self.data:
            annotators[d] = rep.AnnotatorRegistry.get_annotator(_ANNOTATORS[d], device="cuda", do_array_copy=False)
            annotators[d].attach(product)
        return ids, product, annotators

    def read(self):
        """Latest frames as CUDA tensors: "rgb" uint8 (N, H, W, 3), "depth" float32 [m] (N, H, W).

        Call after ``app.update()``. The tensors are copies and stay valid.
        As with any Isaac Sim camera, a change in the scene shows up after the second update.
        Pixels that see nothing have infinite depth.
        """
        out = {}
        for d in self.data:
            parts = [self._read_tiles(ids, annotators[d], d) for ids, _, annotators in self._tiles]
            if len(parts) == 1:
                out[d] = parts[0].clone(memory_format=torch.contiguous_format)
                continue
            out[d] = parts[0].new_empty((len(self.cameras), *parts[0].shape[1:]))
            for (ids, *_), x in zip(self._tiles, parts):
                out[d][ids] = x
        return out

    def _read_tiles(self, ids, annotator, d):
        import warp as wp

        raw = annotator.get_data()
        if raw is None or 0 in raw.shape:
            raise RuntimeError("no camera data yet: start the timeline with "
                               "omni.timeline.get_timeline_interface().play() and call app.update() a few times")
        x = wp.to_torch(raw)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        rows, cols = x.shape[0] // self.height, x.shape[1] // self.width
        if rows * cols < len(ids):
            raise RuntimeError(f"unexpected tiled image {tuple(x.shape)} for {len(ids)} cameras")
        x = x[..., :3] if d == "rgb" else x[..., :1]
        x = x.reshape(rows, self.height, cols, self.width, -1).transpose(1, 2).flatten(0, 1)[:len(ids)]
        return x if d == "rgb" else x[..., 0]

    def close(self):
        if self in _RIGS:
            for _, product, annotators in self._tiles:
                for ann in annotators.values():
                    ann.detach()
                product.destroy()
            _RIGS.remove(self)
            _apply_settings()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def intrinsics(camera, size):
    """fx, fy, cx, cy [pixels] of a USD camera prim, ready for ``acc.op("depth_to_points", **k)``."""
    import omni.usd
    from pxr import UsdGeom

    cam = UsdGeom.Camera(omni.usd.get_context().get_stage().GetPrimAtPath(str(camera)))
    w, h = size
    # RTX renders square pixels from the horizontal aperture and ignores the vertical one.
    f = w * cam.GetFocalLengthAttr().Get() / cam.GetHorizontalApertureAttr().Get()
    return dict(fx=f, fy=f, cx=w / 2, cy=h / 2)
