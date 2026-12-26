"""Choose implementations by measuring them on the caller's own data."""
import json
import math
import os
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import ops  # noqa: F401
from .hardware import Hardware, detect, free_vram
from .registry import implementations
from .store import FrameStore

MAX_RUNS, MAX_SECONDS = 9, 0.3  # per implementation


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x if isinstance(x, np.ndarray) else x.numpy()  # Warp arrays


def _to_cuda(x):
    if isinstance(x, np.ndarray):
        x = np.ascontiguousarray(x)
        return torch.from_numpy(x if x.flags.writeable else x.copy()).cuda()
    if not isinstance(x, torch.Tensor):
        import warp as wp
        x = wp.to_torch(x)
    return x.detach().cuda()


def _on_cuda(x):
    return not isinstance(x, np.ndarray) and "cuda" in str(x.device)


def _bucket(n):
    return round(math.log2(max(n, 1)))


class _View:
    """Shape information handed to VRAM estimates, the same for every array type."""

    def __init__(self, x):
        self.shape = tuple(x.shape)
        self.size = math.prod(self.shape)

    def __len__(self):
        return self.shape[0]


class Op:
    """A tuned operation. Tunes itself the first time it sees a new input size or device."""

    def __init__(self, acc, name, static):
        self.acc, self.name, self.static = acc, name, static
        self._live = {}  # implementation name -> instance
        self._chosen = {}  # key -> Impl
        self._static_key = ",".join(f"{k}{_bucket(np.size(v))}" for k, v in sorted(static.items()) if np.ndim(v))

    def __call__(self, *arrays, out=None):
        """Run the op. ``out`` is "cpu" (numpy) or "cuda" (torch); default: where the first input is."""
        out = out or ("cuda" if _on_cuda(arrays[0]) else "cpu")
        if out not in ("cpu", "cuda"):
            raise ValueError(f"out must be 'cpu' or 'cuda', not {out!r}")
        if out == "cuda" and not self.acc.hw.cuda:
            raise RuntimeError("out='cuda' needs a CUDA GPU")
        sizes = ",".join(f"{'g' if _on_cuda(x) else 'c'}{_bucket(math.prod(x.shape))}" for x in arrays)
        key = f"{self.name}|{self._static_key}|{sizes}|{out}"
        if key not in self._chosen:
            self._chosen[key] = self._load(key, arrays) or self._tune(key, arrays, out)
        return self._run(self._chosen[key], arrays, out)

    @property
    def choices(self):
        return {k: i.name for k, i in self._chosen.items()}

    def _candidates(self, arrays):
        views = [_View(x) for x in arrays]
        budget = free_vram() * self.acc.vram_fraction if self.acc.hw.cuda else 0
        return [i for i in implementations(self.name) if i.available(self.acc.hw.cuda) and
                (i.vram is None or i.name in self._live or i.vram(self.static, views) <= budget)]

    def _load(self, key, arrays):
        saved = self.acc.profile.get(key)
        return next((i for i in self._candidates(arrays) if saved and i.name == saved["best"]), None)

    def _run(self, impl, arrays, out):
        if impl.name not in self._live:
            self._live[impl.name] = impl.factory(**self.static)
        convert = _to_numpy if impl.device == "cpu" else _to_cuda
        result = self._live[impl.name](*map(convert, arrays))
        return (_to_numpy if out == "cpu" else _to_cuda)(result)

    def _tune(self, key, arrays, out):
        cands = self._candidates(arrays)
        if not cands:
            raise RuntimeError(f"no implementation of {self.name} can run here")
        ref_impl = implementations(self.name)[0]
        ref, times = None, {}
        if ref_impl in cands:
            ref = _to_numpy(self._run(ref_impl, arrays, "cpu"))
        else:
            warnings.warn(f"{self.name}: reference {ref_impl.name} unavailable, results are not checked")
        for impl in cands:
            try:
                got = _to_numpy(self._run(impl, arrays, out))  # also the warm-up run
                if ref is not None and not (got.shape == ref.shape and
                                            np.allclose(got, ref, rtol=1e-4, atol=1e-4, equal_nan=True)):
                    warnings.warn(f"{self.name}/{impl.name} disagrees with {ref_impl.name}, not used")
                    continue
                runs = []
                while len(runs) < MAX_RUNS and sum(runs) < MAX_SECONDS:
                    self._sync()
                    t = time.perf_counter()
                    self._run(impl, arrays, out)
                    self._sync()
                    runs.append(time.perf_counter() - t)
                times[impl.name] = float(np.median(runs)) * 1e3
            except Exception as e:  # one broken backend must not take the others down
                warnings.warn(f"{self.name}/{impl.name} failed, not used: {e}")
                self._live.pop(impl.name, None)
        if not times:
            raise RuntimeError(f"every implementation of {self.name} failed")
        best = min(times, key=times.get)
        self.acc._save(key, {"best": best, "ms": {k: round(v, 4) for k, v in times.items()}})
        keep = {best} | {i.name for i in self._chosen.values()}
        self._live = {k: v for k, v in self._live.items() if k in keep}  # losers give their memory back
        return next(i for i in cands if i.name == best)

    def _sync(self):
        if self.acc.hw.cuda:
            torch.cuda.synchronize()
            if self.acc.hw.warp:
                import warp as wp
                wp.synchronize()


class Accelerator:
    """Entry point. Tuning results are kept per computer in ``cache_dir``."""

    def __init__(self, use_gpu=True, vram_fraction=0.8, ram_fraction=0.5, cache_dir=None, hardware: Hardware = None):
        self.hw = hardware or detect(use_gpu)
        self.vram_fraction, self.ram_fraction = vram_fraction, ram_fraction
        root = cache_dir or os.environ.get("ISAAC_ACCEL_CACHE") or Path.home() / ".isaac_accel"
        self.profile_path = Path(root) / f"{self.hw.fingerprint}.json"
        self.profile = {}
        try:
            self.profile = json.loads(self.profile_path.read_text(encoding="utf-8"))["choices"]
        except FileNotFoundError:
            pass
        except (ValueError, KeyError, TypeError):
            warnings.warn(f"ignoring damaged profile {self.profile_path}")

    def op(self, name, **static) -> Op:
        implementations(name)  # fail early on a typo
        return Op(self, name, static)

    def frame_store(self, frames, shape, **kw) -> FrameStore:
        return FrameStore(frames, shape, cuda=self.hw.cuda, vram_fraction=self.vram_fraction,
                          ram_fraction=self.ram_fraction, **kw)

    def _save(self, key, entry):
        self.profile[key] = entry
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.profile_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"hardware": asdict(self.hw), "choices": self.profile}, indent=1), encoding="utf-8")
        tmp.replace(self.profile_path)
