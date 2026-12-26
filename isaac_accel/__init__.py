"""Pick the fastest correct implementation for the computer it runs on."""
from .hardware import Hardware, detect
from .isaac import launch_config
from .registry import Impl, register
from .store import FrameStore
from .tuner import Accelerator

__all__ = ["Accelerator", "FrameStore", "Hardware", "Impl", "detect", "launch_config", "register"]
