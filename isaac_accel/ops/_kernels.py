"""Warp kernels, imported only when Warp is installed."""
import warp as wp


@wp.kernel
def unproject(depth: wp.array3d(dtype=wp.float32), ifx: float, ify: float, cx: float, cy: float,
              out: wp.array3d(dtype=wp.vec3)):
    n, v, u = wp.tid()
    d = depth[n, v, u]
    out[n, v, u] = wp.vec3(d * ((float(u) - cx) * ifx), d * ((float(v) - cy) * ify), d)


@wp.kernel
def raycast(mesh: wp.uint64, max_dist: float, org: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3),
            out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, org[i], dirs[i], max_dist)
    out[i] = wp.where(q.result, q.t, max_dist)
