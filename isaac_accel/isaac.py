"""Isaac Sim start-up settings."""
from .hardware import Hardware


def launch_config(hw: Hardware, headless: bool = True) -> dict:
    """Settings for ``SimulationApp``. Headless runs stop drawing the unused viewport and drop the frame-rate cap."""
    cfg = {"headless": headless, "limit_cpu_threads": min(16, hw.cores)}
    if headless:
        cfg |= {"disable_viewport_updates": True, "extra_args": ["--/app/runLoops/main/rateLimitEnabled=false"]}
    return cfg
