"""RAM, CPU and GPU cost of feeding stored images to a model on the GPU.

Each variant runs in its own process so that memory numbers do not mix.
All variants must produce the same batches (checked by checksum).
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

VARIANTS = {
    "float32 in RAM": "baseline: normalised images, float32",
    "uint8, convert on CPU": "store bytes, normalise on the CPU",
    "uint8, convert on GPU": "store bytes, send bytes, normalise on the GPU",
    "uint8 pinned, convert on GPU": "same, through one reused pinned staging buffer",
    "uint8 memmap, convert on GPU": "same, but the images stay on disk (warm file cache)",
}
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--frames", type=int, default=1000)
p.add_argument("--size", type=int, nargs=2, default=[320, 240], metavar=("W", "H"))
p.add_argument("--batch", type=int, default=64)
p.add_argument("--iters", type=int, default=60)
p.add_argument("--out", type=Path)
p.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
a = p.parse_args()
SHAPE = (a.frames, a.size[1], a.size[0], 3)


def worker(name, file):
    import psutil
    import torch
    torch.zeros(1, device="cuda")  # start CUDA before taking the memory baseline
    proc = psutil.Process()
    private = lambda: proc.memory_info().private if hasattr(proc.memory_info(), "private") else proc.memory_full_info().uss
    ram0 = private()
    disk = np.load(file, mmap_mode="r")
    if name == "float32 in RAM":
        store = np.empty(SHAPE, np.float32)
        for i in range(a.frames):  # frame by frame: no temporary full copy
            store[i] = disk[i] / np.float32(255)
    elif "memmap" in name:
        store = disk
    else:
        store = np.array(disk)
    staging = torch.empty((a.batch, *SHAPE[1:]), dtype=torch.uint8, pin_memory=True) if "pinned" in name else None

    def batch(idx):
        if staging is not None:
            np.take(store, idx, axis=0, out=staging.numpy(), mode="clip")
            x = staging.cuda(non_blocking=True)
        else:
            x = store[idx]
            if name == "uint8, convert on CPU":
                x = x / np.float32(255)
            x = torch.from_numpy(x).cuda()
        return x.float().div_(255) if x.dtype == torch.uint8 else x

    rng = np.random.default_rng(0)
    idx = [rng.integers(0, a.frames, a.batch) for _ in range(a.iters)]
    checksum = float(batch(idx[0]).double().mean())
    for i in idx[:5]:
        batch(i)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts, c0 = [], time.process_time()
    for i in idx:
        t = time.perf_counter()
        batch(i)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    print("ROW" + json.dumps(dict(
        method=name, ram_mb=round((private() - ram0) / 2**20), batch_ms_median=round(float(np.median(ts)), 2),
        batch_ms_p95=round(float(np.percentile(ts, 95)), 2),
        cpu_ms_per_batch=round((time.process_time() - c0) * 1e3 / a.iters, 1),
        gpu_peak_mb=round(torch.cuda.max_memory_allocated() / 2**20), checksum=round(checksum, 5))))


if a.worker:
    worker(*a.worker)
    sys.exit()

rows = []
with tempfile.TemporaryDirectory() as d:
    file = Path(d) / "frames.npy"
    m = np.lib.format.open_memmap(file, "w+", np.uint8, SHAPE)
    rng = np.random.default_rng(0)
    for i in range(a.frames):
        m[i] = rng.integers(0, 256, SHAPE[1:], np.uint8)
    m.flush()
    del m
    for name in VARIANTS:
        r = subprocess.run([sys.executable, __file__, "--frames", str(a.frames), "--size", *map(str, a.size),
                            "--batch", str(a.batch), "--iters", str(a.iters), "--worker", name, str(file)],
                           capture_output=True, text=True)
        line = [x for x in r.stdout.splitlines() if x.startswith("ROW")]
        if r.returncode or not line:
            sys.exit(f"{name} failed:\n{r.stderr}")
        rows.append(json.loads(line[0][3:]))
        print(rows[-1], flush=True)
assert max(r["checksum"] for r in rows) - min(r["checksum"] for r in rows) < 1e-4, "variants disagree"
if a.out:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(shape=SHAPE, batch=a.batch, iters=a.iters, rows=rows), indent=1), encoding="utf-8")
