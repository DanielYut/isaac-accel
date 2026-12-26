"""Settings for Isaac Sim and Isaac Lab."""
import math

from .hardware import Hardware


def launch_config(hw: Hardware, headless: bool = True) -> dict:
    """Settings for ``SimulationApp``. Headless runs stop drawing the unused viewport and drop the frame-rate cap."""
    cfg = {"headless": headless, "limit_cpu_threads": min(16, hw.cores)}
    if headless:
        cfg |= {"disable_viewport_updates": True, "extra_args": ["--/app/runLoops/main/rateLimitEnabled=false"]}
    return cfg


def stop_viewport() -> bool:
    """Stop drawing the main viewport. Returns whether there was one.

    Isaac Lab keeps a hidden 1280x720 viewport in headless camera runs and draws it on every
    step. Cameras are not affected. Call it once the app runs; with a window open, the view freezes.
    """
    try:
        from omni.kit.viewport.utility import get_active_viewport
    except ImportError:
        return False
    v = get_active_viewport()
    if not v:
        return False
    v.updates_enabled = False
    return True


def physx_buffers(num_envs: int, contacts_per_env: int = 2048) -> dict:
    """GPU buffer sizes for Isaac Lab's ``PhysxCfg(**physx_buffers(n))``. Its defaults suit thousands of environments.

    Raise ``contacts_per_env`` for scenes with many touching objects. If a buffer is too small, PhysX
    writes an error to the log and drops contacts, so check the log after changing the scene.
    """
    if num_envs < 1 or contacts_per_env < 1:
        raise ValueError("num_envs and contacts_per_env must be positive")

    def up(x, low):
        return 2 ** max(low, math.ceil(math.log2(x)))

    n = num_envs * contacts_per_env
    return dict(gpu_max_rigid_contact_count=up(n, 16), gpu_max_rigid_patch_count=up(n / 4, 15),
                gpu_found_lost_pairs_capacity=up(n, 16), gpu_found_lost_aggregate_pairs_capacity=up(n * 4, 18),
                gpu_total_aggregate_pairs_capacity=up(n, 16), gpu_collision_stack_size=up(n * 128, 23),
                gpu_heap_capacity=up(n * 64, 23), gpu_temp_buffer_capacity=up(n * 32, 22),
                gpu_max_soft_body_contacts=2**10, gpu_max_particle_contacts=2**10)
