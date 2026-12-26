"""Operations and their interchangeable implementations."""
import importlib.util
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Impl:
    op: str
    name: str
    device: str  # "cpu": called with numpy arrays, "cuda": called with torch CUDA tensors
    factory: Callable  # factory(**static) -> callable(*arrays)
    needs: tuple[str, ...] = ()
    vram: Callable[..., int] | None = None  # vram(static, arrays) -> extra bytes

    def available(self, cuda: bool) -> bool:
        return (cuda or self.device == "cpu") and all(importlib.util.find_spec(m) for m in self.needs)


_IMPLS: dict[str, list[Impl]] = {}


def register(op: str, name: str, device: str, needs: tuple[str, ...] = (), vram: Callable[..., int] | None = None):
    """Class or function decorator that adds an implementation of ``op``.

    The first one registered for an op is the reference that the others are
    checked against, so make it the simplest CPU version.
    """
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu' or 'cuda', not {device!r}")

    def add(factory):
        impls = _IMPLS.setdefault(op, [])
        if any(i.name == name for i in impls):
            raise ValueError(f"{op}/{name} is already registered")
        if not impls and device != "cpu":
            raise ValueError(f"the first implementation of {op} is the reference and must run on the CPU")
        impls.append(Impl(op, name, device, factory, needs, vram))
        return factory
    return add


def implementations(op: str) -> list[Impl]:
    if op not in _IMPLS:
        raise KeyError(f"unknown op {op!r}; registered: {sorted(_IMPLS)}")
    return _IMPLS[op]
