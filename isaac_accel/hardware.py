"""What this computer has, and how much of it is free right now."""
import hashlib
import json
import os
import platform
from dataclasses import asdict, dataclass

import psutil
import torch


@dataclass(frozen=True)
class Hardware:
    cpu: str
    cores: int
    ram_mb: int
    gpu: str | None  # None: no usable CUDA GPU
    vram_mb: int
    system: str
    torch: str
    warp: str | None

    @property
    def cuda(self) -> bool:
        return self.gpu is not None

    @property
    def fingerprint(self) -> str:
        """Changes when the hardware or a library changes, which makes old tuning results invalid."""
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


def detect(use_gpu: bool = True) -> Hardware:
    try:
        import warp
        warp_version = warp.__version__
    except ImportError:
        warp_version = None
    gpu, vram = None, 0
    if use_gpu and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu, vram = props.name, props.total_memory >> 20
    return Hardware(
        cpu=platform.processor() or platform.machine(),
        cores=psutil.cpu_count(logical=False) or os.cpu_count() or 1,
        ram_mb=psutil.virtual_memory().total >> 20,
        gpu=gpu, vram_mb=vram, system=platform.system(), torch=torch.__version__, warp=warp_version)


def free_ram() -> int:
    """Available RAM in bytes."""
    return psutil.virtual_memory().available


def free_vram() -> int:
    """Free VRAM in bytes, counting what torch has cached but is not using.

    Always compare against this instead of waiting for an out-of-memory error:
    Windows may silently spill VRAM into system RAM, which is slow but does not fail.
    """
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.mem_get_info(0)[0] + torch.cuda.memory_reserved(0) - torch.cuda.memory_allocated(0)
