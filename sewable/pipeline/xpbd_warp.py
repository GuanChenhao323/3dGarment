"""D3 XPBD solver on NVIDIA Warp (GPU). Mirrors the numpy reference in xpbd.py constraint by constraint.

Not exercised in CI here (Warp is not installed in the build container); every kernel is written against
the Warp >= 1.7 Python kernel API and is kept syntactically valid. `tests/test_pipeline_xpbd.py` runs the
numpy-vs-Warp parity test when `import warp` succeeds (see docs/pipeline.md §6 for the parity plan).

Correspondence with the numpy reference (same ConstraintSet from `xpbd.build_constraints`):

    numpy                         Warp kernel
    ---------------------------   -------------------------------------------
    gravity/damping/predict       k_integrate
    distance_project (+ scatter)  k_solve_distance  (stretch, shear, sewing; Jacobi accumulation via atomics)
    bend_project (+ scatter)      k_solve_bend      (Bridson dihedral gradients, same sign convention)
    x += ω acc / max(cnt, 1)      k_apply_deltas
    body SDF + Coulomb friction   k_body_collision  (trilinear SDF grid; the numpy backend uses the same grid
                                                     when the body has no analytic SDF)
    self_collision_project        k_self_vertex_triangle (wp.HashGrid over vertices, queried per triangle)
                                  k_self_vertex_vertex   (wp.HashGrid, CSR neighbour exclusion)
    v = (x - x_start) / h         k_update_velocity

Differences that are intentional and documented: atomics make the Jacobi accumulation order-nondeterministic
(float summation order), so parity is checked with tolerances (positions within 1 mm, seam alignment within
0.5 mm, static frame within ±10 %) rather than bitwise.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

try:  # optional dependency
    import warp as wp  # type: ignore
except Exception:  # noqa: BLE001 - ImportError or CUDA init failures
    wp = None


if wp is not None:  # pragma: no cover - requires warp

    @wp.func
    def _grid_sample(values: wp.array3d(dtype=float), origin: wp.vec3, h: float, p: wp.vec3) -> float:
        nx = values.shape[0]
        ny = values.shape[1]
        nz = values.shape[2]
        hi = origin + wp.vec3(float(nx - 1), float(ny - 1), float(nz - 1)) * h
        pc = wp.vec3(wp.clamp(p[0], origin[0], hi[0]), wp.clamp(p[1], origin[1], hi[1]), wp.clamp(p[2], origin[2], hi[2]))
        q = (pc - origin) * (1.0 / h)
        fx = wp.clamp(q[0], 0.0, float(nx - 1) - 1.0e-6)
        fy = wp.clamp(q[1], 0.0, float(ny - 1) - 1.0e-6)
        fz = wp.clamp(q[2], 0.0, float(nz - 1) - 1.0e-6)
        i0 = int(wp.floor(fx))
        j0 = int(wp.floor(fy))
        k0 = int(wp.floor(fz))
        tx = fx - float(i0)
        ty = fy - float(j0)
        tz = fz - float(k0)
        i1 = wp.min(i0 + 1, nx - 1)
        j1 = wp.min(j0 + 1, ny - 1)
        k1 = wp.min(k0 + 1, nz - 1)
        c00 = values[i0, j0, k0] * (1.0 - tx) + values[i1, j0, k0] * tx
        c10 = values[i0, j1, k0] * (1.0 - tx) + values[i1, j1, k0] * tx
        c01 = values[i0, j0, k1] * (1.0 - tx) + values[i1, j0, k1] * tx
        c11 = values[i0, j1, k1] * (1.0 - tx) + values[i1, j1, k1] * tx
        c0 = c00 * (1.0 - ty) + c10 * ty
        c1 = c01 * (1.0 - ty) + c11 * ty
        return c0 * (1.0 - tz) + c1 * tz + wp.length(p - pc)

    @wp.func
    def _grid_grad(grad: wp.array3d(dtype=wp.vec3), origin: wp.vec3, h: float, p: wp.vec3) -> wp.vec3:
        nx = grad.shape[0]
        ny = grad.shape[1]
        nz = grad.shape[2]
        hi = origin + wp.vec3(float(nx - 1), float(ny - 1), float(nz - 1)) * h
        pc = wp.vec3(wp.clamp(p[0], origin[0], hi[0]), wp.clamp(p[1], origin[1], hi[1]), wp.clamp(p[2], origin[2], hi[2]))
        if wp.length(p - pc) > 0.0:
            return wp.normalize(p - pc)
        q = (pc - origin) * (1.0 / h)
        fx = wp.clamp(q[0], 0.0, float(nx - 1) - 1.0e-6)
        fy = wp.clamp(q[1], 0.0, float(ny - 1) - 1.0e-6)
        fz = wp.clamp(q[2], 0.0, float(nz - 1) - 1.0e-6)
        i0 = int(wp.floor(fx))
        j0 = int(wp.floor(fy))
        k0 = int(wp.floor(fz))
        tx = fx - float(i0)
        ty = fy - float(j0)
        tz = fz - float(k0)
        i1 = wp.min(i0 + 1, nx - 1)
        j1 = wp.min(j0 + 1, ny - 1)
        k1 = wp.min(k0 + 1, nz - 1)
        c00 = grad[i0, j0, k0] * (1.0 - tx) + grad[i1, j0, k0] * tx
        c10 = grad[i0, j1, k0] * (1.0 - tx) + grad[i1, j1, k0] * tx
        c01 = grad[i0, j0, k1] * (1.0 - tx) + grad[i1, j0, k1] * tx
        c11 = grad[i0, j1, k1] * (1.0 - tx) + grad[i1, j1, k1] * tx
        c0 = c00 * (1.0 - ty) + c10 * ty
        c1 = c01 * (1.0 - ty) + c11 * ty
        g = c0 * (1.0 - tz) + c1 * tz
        gl = wp.length(g)
        if gl < 1.0e-12:
            return wp.vec3(0.0, 1.0, 0.0)
        return g / gl

    @wp.kernel
    def k_integrate(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), inv_mass: wp.array(dtype=float),
                    gravity: wp.vec3, damp: float, max_speed: float, h: float,
                    x_start: wp.array(dtype=wp.vec3)):
        i = wp.tid()
        vi = v[i]
        if inv_mass[i] > 0.0:
            vi = vi + gravity * h
        vi = vi * damp
        sp = wp.length(vi)
        if sp > max_speed:
            vi = vi * (max_speed / sp)
        if inv_mass[i] == 0.0:
            vi = wp.vec3(0.0, 0.0, 0.0)
        v[i] = vi
        x_start[i] = x[i]
        x[i] = x[i] + vi * h

    @wp.kernel
    def k_solve_distance(x: wp.array(dtype=wp.vec3), inv_mass: wp.array(dtype=float),
                         ii: wp.array(dtype=int), jj: wp.array(dtype=int), rest: wp.array(dtype=float),
                         alpha: wp.array(dtype=float), alpha_mul: float, clamp_c: float,
                         lam: wp.array(dtype=float), delta: wp.array(dtype=wp.vec3), count: wp.array(dtype=float)):
        c = wp.tid()
        i = ii[c]
        j = jj[c]
        d = x[i] - x[j]
        l = wp.length(d)
        wsum = inv_mass[i] + inv_mass[j]
        at = alpha[c] * alpha_mul
        den = wsum + at
        if den <= 0.0 or l <= 1.0e-12:
            return
        n = d / l
        C = l - rest[c]
        if clamp_c > 0.0:
            C = wp.clamp(C, -clamp_c, clamp_c)
        dl = (-C - at * lam[c]) / den
        lam[c] = lam[c] + dl
        wp.atomic_add(delta, i, n * (inv_mass[i] * dl))
        wp.atomic_add(delta, j, n * (-inv_mass[j] * dl))
        wp.atomic_add(count, i, 1.0)
        wp.atomic_add(count, j, 1.0)

    @wp.kernel
    def k_solve_bend(x: wp.array(dtype=wp.vec3), inv_mass: wp.array(dtype=float),
                     qa: wp.array(dtype=int), qb: wp.array(dtype=int), qc: wp.array(dtype=int), qd: wp.array(dtype=int),
                     rest: wp.array(dtype=float), alpha: wp.array(dtype=float), alpha_mul: float,
                     lam: wp.array(dtype=float), delta: wp.array(dtype=wp.vec3), count: wp.array(dtype=float)):
        q = wp.tid()
        a = qa[q]
        b = qb[q]
        c = qc[q]
        d = qd[q]
        x1 = x[c]
        x2 = x[d]
        x3 = x[a]
        x4 = x[b]
        E = x4 - x3
        El = wp.length(E)
        N1 = wp.cross(x1 - x3, x1 - x4)
        N2 = wp.cross(x2 - x4, x2 - x3)
        n1sq = wp.max(wp.dot(N1, N1), 1.0e-30)
        n2sq = wp.max(wp.dot(N2, N2), 1.0e-30)
        if El < 1.0e-18:
            return
        n1 = N1 / wp.sqrt(n1sq)
        n2 = N2 / wp.sqrt(n2sq)
        e = E / El
        theta = wp.atan2(wp.dot(wp.cross(n1, n2), e), wp.dot(n1, n2))
        sgn = -1.0  # _BEND_SIGN in xpbd.py
        u1 = N1 * (El / n1sq) * sgn
        u2 = N2 * (El / n2sq) * sgn
        u3 = (N1 * (wp.dot(x1 - x4, E) / El / n1sq) + N2 * (wp.dot(x2 - x4, E) / El / n2sq)) * sgn
        u4 = (N1 * (-wp.dot(x1 - x3, E) / El / n1sq) - N2 * (wp.dot(x2 - x3, E) / El / n2sq)) * sgn
        wa = inv_mass[a]
        wb = inv_mass[b]
        wc = inv_mass[c]
        wd = inv_mass[d]
        at = alpha[q] * alpha_mul
        den = wa * wp.dot(u3, u3) + wb * wp.dot(u4, u4) + wc * wp.dot(u1, u1) + wd * wp.dot(u2, u2) + at
        if den <= 1.0e-30:
            return
        C = theta - rest[q]
        dl = (-C - at * lam[q]) / den
        lam[q] = lam[q] + dl
        wp.atomic_add(delta, a, u3 * (wa * dl))
        wp.atomic_add(delta, b, u4 * (wb * dl))
        wp.atomic_add(delta, c, u1 * (wc * dl))
        wp.atomic_add(delta, d, u2 * (wd * dl))
        wp.atomic_add(count, a, 1.0)
        wp.atomic_add(count, b, 1.0)
        wp.atomic_add(count, c, 1.0)
        wp.atomic_add(count, d, 1.0)

    @wp.kernel
    def k_apply_deltas(x: wp.array(dtype=wp.vec3), delta: wp.array(dtype=wp.vec3), count: wp.array(dtype=float),
                       relaxation: float):
        i = wp.tid()
        x[i] = x[i] + delta[i] * (relaxation / wp.max(count[i], 1.0))
        delta[i] = wp.vec3(0.0, 0.0, 0.0)
        count[i] = 0.0

    @wp.kernel
    def k_body_collision(x: wp.array(dtype=wp.vec3), x_start: wp.array(dtype=wp.vec3), inv_mass: wp.array(dtype=float),
                         values: wp.array3d(dtype=float), grad: wp.array3d(dtype=wp.vec3), origin_mm: wp.vec3,
                         h_mm: float, margin: float, mu_s: float, mu_k: float, friction: int,
                         contacts: wp.array(dtype=int)):
        i = wp.tid()
        if inv_mass[i] == 0.0:
            return
        p_mm = x[i] * 1000.0
        d = _grid_sample(values, origin_mm, h_mm, p_mm) * 0.001
        if d >= margin:
            return
        n = _grid_grad(grad, origin_mm, h_mm, p_mm)
        depth = margin - d
        xi = x[i] + n * depth
        if friction == 1:
            dp = xi - x_start[i]
            dt = dp - n * wp.dot(dp, n)
            tl = wp.length(dt)
            if tl < mu_s * depth:
                xi = xi - dt
            else:
                xi = xi - dt * wp.min(1.0, mu_k * depth / wp.max(tl, 1.0e-18))
        x[i] = xi
        wp.atomic_add(contacts, 0, 1)

    @wp.kernel
    def k_self_vertex_triangle(x: wp.array(dtype=wp.vec3), x_start: wp.array(dtype=wp.vec3),
                               inv_mass: wp.array(dtype=float), f0: wp.array(dtype=int), f1: wp.array(dtype=int),
                               f2: wp.array(dtype=int), node: wp.array(dtype=int), grid: wp.uint64,
                               radius: float, thickness: float,
                               delta: wp.array(dtype=wp.vec3), count: wp.array(dtype=float),
                               contacts: wp.array(dtype=int)):
        t = wp.tid()
        ia = f0[t]
        ib = f1[t]
        ic = f2[t]
        A = x[ia]
        B = x[ib]
        C = x[ic]
        nrm = wp.cross(B - A, C - A)
        nn = wp.length(nrm)
        if nn < 1.0e-14:
            return
        nh = nrm / nn
        A0 = x_start[ia]
        n0 = wp.cross(x_start[ib] - A0, x_start[ic] - A0)
        lo = wp.min(wp.min(A, B), C) - wp.vec3(thickness, thickness, thickness)
        hi = wp.max(wp.max(A, B), C) + wp.vec3(thickness, thickness, thickness)
        cen = (A + B + C) / 3.0
        query = wp.hash_grid_query(grid, cen, radius)
        p = int(0)
        while wp.hash_grid_query_next(query, p):
            xp = x[p]
            if xp[0] < lo[0] or xp[1] < lo[1] or xp[2] < lo[2] or xp[0] > hi[0] or xp[1] > hi[1] or xp[2] > hi[2]:
                continue
            if node[p] == node[ia] or node[p] == node[ib] or node[p] == node[ic]:
                continue
            s = wp.dot(xp - A, nh)
            s0 = wp.dot(x_start[p] - A0, n0)
            side = 1.0
            if s0 < 0.0:
                side = -1.0
            if s * side >= thickness:
                continue
            qp = xp - nh * s
            v0 = B - A
            v1 = C - A
            v2 = qp - A
            d00 = wp.dot(v0, v0)
            d01 = wp.dot(v0, v1)
            d11 = wp.dot(v1, v1)
            d20 = wp.dot(v2, v0)
            d21 = wp.dot(v2, v1)
            den = d00 * d11 - d01 * d01
            if wp.abs(den) < 1.0e-30:
                den = 1.0e-30
            bv = (d11 * d20 - d01 * d21) / den
            bw = (d00 * d21 - d01 * d20) / den
            bu = 1.0 - bv - bw
            if bu <= -0.02 or bv <= -0.02 or bw <= -0.02:
                continue
            wp_ = inv_mass[p]
            wa = inv_mass[ia]
            wb = inv_mass[ib]
            wc = inv_mass[ic]
            den2 = wp_ + bu * bu * wa + bv * bv * wb + bw * bw * wc
            if den2 <= 0.0:
                continue
            dl = (side * thickness - s) / den2
            wp.atomic_add(delta, p, nh * (wp_ * dl))
            wp.atomic_add(delta, ia, nh * (-bu * wa * dl))
            wp.atomic_add(delta, ib, nh * (-bv * wb * dl))
            wp.atomic_add(delta, ic, nh * (-bw * wc * dl))
            wp.atomic_add(count, p, 1.0)
            wp.atomic_add(count, ia, 1.0)
            wp.atomic_add(count, ib, 1.0)
            wp.atomic_add(count, ic, 1.0)
            wp.atomic_add(contacts, 0, 1)

    @wp.func
    def _is_neighbor(i: int, j: int, offsets: wp.array(dtype=int), nbrs: wp.array(dtype=int)) -> int:
        for k in range(offsets[i], offsets[i + 1]):
            if nbrs[k] == j:
                return 1
        return 0

    @wp.kernel
    def k_self_vertex_vertex(x: wp.array(dtype=wp.vec3), inv_mass: wp.array(dtype=float), node: wp.array(dtype=int),
                             offsets: wp.array(dtype=int), nbrs: wp.array(dtype=int), grid: wp.uint64,
                             thickness: float, delta: wp.array(dtype=wp.vec3), count: wp.array(dtype=float),
                             contacts: wp.array(dtype=int)):
        i = wp.tid()
        xi = x[i]
        query = wp.hash_grid_query(grid, xi, thickness)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            if j <= i:
                continue
            if node[i] == node[j]:
                continue
            if _is_neighbor(i, j, offsets, nbrs) == 1:
                continue
            d = xi - x[j]
            l = wp.length(d)
            if l >= thickness or l <= 1.0e-12:
                continue
            wsum = inv_mass[i] + inv_mass[j]
            if wsum <= 0.0:
                continue
            n = d / l
            dl = (thickness - l) / wsum
            wp.atomic_add(delta, i, n * (inv_mass[i] * dl))
            wp.atomic_add(delta, j, n * (-inv_mass[j] * dl))
            wp.atomic_add(count, i, 1.0)
            wp.atomic_add(count, j, 1.0)
            wp.atomic_add(contacts, 0, 1)

    @wp.kernel
    def k_close_seams(x: wp.array(dtype=wp.vec3), ids: wp.array(dtype=int), offsets: wp.array(dtype=int),
                      weights: wp.array(dtype=float)):
        g=wp.tid()
        common=wp.vec3(0.0,0.0,0.0)
        for k in range(offsets[g],offsets[g+1]):
            common=common+x[ids[k]]*weights[k]
        for k in range(offsets[g],offsets[g+1]):
            x[ids[k]]=common

    @wp.kernel
    def k_project_free_line(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3),
                            ids: wp.array(dtype=int), rest: wp.array(dtype=float),
                            masses: wp.array(dtype=float)):
        # One ordered line. Read each original point before replacing it by its rebuilt position.
        last = x[ids[0]]
        acc = wp.vec3(0.0, 0.0, 0.0)
        shift = last * masses[0]
        total = masses[0]
        x[ids[0]] = acc
        for j in range(1, ids.shape[0]):
            current = x[ids[j]]
            d = current - last
            if wp.length(d) <= 1e-12:
                d = x0[ids[j]] - x0[ids[j - 1]]
            acc = acc + wp.normalize(d) * rest[j - 1]
            shift = shift + (current - acc) * masses[j]
            total = total + masses[j]
            x[ids[j]] = acc
            last = current
        shift = shift / total
        for j in range(ids.shape[0]):
            x[ids[j]] = x[ids[j]] + shift

    @wp.kernel
    def k_update_velocity(x: wp.array(dtype=wp.vec3), x_start: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3),
                          inv_mass: wp.array(dtype=float), v: wp.array(dtype=wp.vec3), h: float):
        i = wp.tid()
        if inv_mass[i] == 0.0:
            x[i] = x0[i]
        v[i] = (x[i] - x_start[i]) / h


def _csr_neighbors(n: int, keys: np.ndarray):
    i, j = keys // n, keys % n
    a = np.concatenate([i, j])
    b = np.concatenate([j, i])
    order = np.argsort(a, kind="stable")
    a, b = a[order], b[order]
    offsets = np.zeros(n + 1, np.int32)
    np.add.at(offsets, a + 1, 1)
    return np.cumsum(offsets).astype(np.int32), b.astype(np.int32)


def simulate_warp(mesh, body, cfg, callback: Optional[Callable] = None,
                  pinned: Optional[Sequence[int]] = None, free_line=None, step_filter=None):  # pragma: no cover - requires warp + device
    """Warp backend with the numpy reference's schedule. Returns xpbd.SimResult."""
    if wp is None:
        raise ImportError("warp is not installed: pip install warp-lang>=1.7 (see docs/pipeline.md)")
    from .xpbd import (build_constraints, gravity_scale_at, material_compliance_scale, sew_alpha_at, settle_frame, seam_alignment, _finish)
    t_start = time.time()
    wp.init()
    device = cfg.device or wp.get_preferred_device()
    cs = build_constraints(mesh, cfg, pinned)
    N = cs.n
    h = cfg.h
    f32 = np.float32

    def arr(a, dtype=float):
        return wp.array(np.ascontiguousarray(a, dtype=f32 if dtype is float else np.int32), dtype=dtype, device=device)

    def varr(a):
        return wp.array(np.ascontiguousarray(a, dtype=f32), dtype=wp.vec3, device=device)

    x0 = cs.x0.copy()
    if cfg.jitter_mm > 0:
        rng = np.random.default_rng(cfg.seed)
        x0 = x0 + rng.normal(0, cfg.jitter_mm * 1e-3, x0.shape) * (cs.inv_mass > 0)[:, None]
    if step_filter is not None:
        x0 = step_filter.initialize(cs, x0)
    x = varr(x0)
    x_pin = varr(cs.x0)
    v = varr(np.zeros_like(x0))
    xs = varr(x0)
    w = arr(cs.inv_mass)
    line = None
    closed = None
    if cfg.closed_seams:
        from .xpbd import closed_seam_groups
        groups_data=closed_seam_groups(cs)
        if groups_data is not None:
            ids,offsets,weights=groups_data
            closed=[x,arr(ids,int),arr(offsets,int),arr(weights)]
    if free_line is not None:
        from .xpbd import free_line_data
        ids, rest, masses = free_line_data(mesh, cs, free_line)
        line = [x, x_pin, arr(ids, int), arr(rest), arr(masses)]
    delta = varr(np.zeros_like(x0))
    count = arr(np.zeros(N))
    contacts = wp.zeros(1, dtype=int, device=device)
    groups = []
    for name, idx, rest, alpha in (("stretch", cs.stretch_idx, cs.stretch_rest, cs.stretch_alpha),
                                   ("shear", cs.shear_idx, cs.shear_rest, cs.shear_alpha),
                                   ("sew", cs.sew_idx, np.zeros(len(cs.sew_idx)), np.ones(len(cs.sew_idx)))):
        if len(idx):
            groups.append((name, "dist", [arr(idx[:, k], int) for k in range(2)], arr(rest), arr(alpha),
                           wp.zeros(len(idx), dtype=float, device=device)))
    if len(cs.bend_idx):
        groups.append(("bend", "bend", [arr(cs.bend_idx[:, k], int) for k in range(4)], arr(cs.bend_rest),
                       arr(cs.bend_alpha), wp.zeros(len(cs.bend_idx), dtype=float, device=device)))
    order = {"stretch": 0, "shear": 1, "bend": 2, "sew": 3}
    groups.sort(key=lambda g: order[g[0]])
    F = [arr(cs.faces[:, k], int) for k in range(3)]
    node = arr(cs.node, int)
    offs, nbrs = _csr_neighbors(N, cs.neighbor_keys)
    offs, nbrs = arr(offs, int), arr(nbrs, int)
    grid = wp.HashGrid(128, 128, 128, device=device)
    have_body = body is not None
    if have_body:
        G = body.ensure_grid()
        sdf_v = wp.array(G.values.astype(f32), dtype=float, device=device)
        sdf_g = wp.array(G.grad.astype(f32), dtype=wp.vec3, device=device)
        origin = wp.vec3(*[float(c) for c in G.origin])
    margin = cfg.collision_margin_mm * 1e-3
    thick = cfg.self_thickness_mm * 1e-3
    damp = max(0.0, 1.0 - cfg.damping * h)
    rec_pos, rec_frames = [], []
    hist = {"moving_fraction": [], "seam_mean_mm": [], "body_contacts": [], "self_contacts": []}
    x_frame = x0.copy()
    static_frame, consec, settle = None, 0, settle_frame(cfg)
    stopped_by = "frame_cap"
    frame = 0
    for frame in range(cfg.frame_cap):
        gs = gravity_scale_at(frame, cfg)
        sew_a = sew_alpha_at(frame, cfg)
        material_scale = material_compliance_scale(frame,cfg)
        clamp = cfg.sew_max_step_mm * 1e-3 if frame < cfg.sew_ramp_frames else -1.0
        for sub in range(cfg.substeps):
            wp.launch(k_integrate, N, [x, v, w, wp.vec3(*(np.asarray(cfg.gravity) * gs)), damp, cfg.max_speed, h, xs],
                      device=device)
            for _, _, _, _, _, lam in groups:
                lam.zero_()
            for it in range(cfg.iterations):
                for name, kind, ids, rest, alpha, lam in groups:
                    mul = (sew_a if name == "sew" else material_scale) / (h * h)
                    if kind == "dist":
                        wp.launch(k_solve_distance, len(rest), [x, w, ids[0], ids[1], rest, alpha, mul,
                                                                clamp if name == "sew" else -1.0, lam, delta, count],
                                  device=device)
                    else:
                        wp.launch(k_solve_bend, len(rest), [x, w, ids[0], ids[1], ids[2], ids[3], rest, alpha, mul,
                                                            lam, delta, count], device=device)
                    wp.launch(k_apply_deltas, N, [x, delta, count, cfg.relaxation], device=device)
                if line is not None:
                    wp.launch(k_project_free_line, 1, line, device=device)
                if have_body:
                    wp.launch(k_body_collision, N, [x, xs, w, sdf_v, sdf_g, origin, float(G.h), margin,
                                                    cfg.friction_static, cfg.friction_kinetic,
                                                    1 if it == cfg.iterations - 1 else 0, contacts], device=device)
                if cfg.self_collision and sub % max(1, cfg.self_collision_every) == 0:
                    tri_r = float(mesh.quality.get("max_edge_mm", 50.0)) * 1e-3 + thick
                    grid.build(x, tri_r)
                    wp.launch(k_self_vertex_triangle, len(cs.faces), [x, xs, w, F[0], F[1], F[2], node, grid.id,
                                                                     tri_r, thick, delta, count, contacts], device=device)
                    wp.launch(k_apply_deltas, N, [x, delta, count, 1.0], device=device)
                    grid.build(x, thick)
                    wp.launch(k_self_vertex_vertex, N, [x, w, node, offs, nbrs, grid.id, thick, delta, count, contacts],
                              device=device)
                    wp.launch(k_apply_deltas, N, [x, delta, count, 1.0], device=device)
                if closed is not None:
                    wp.launch(k_close_seams,len(offsets)-1,closed,device=device)
            if step_filter is not None:
                x.assign(step_filter.accept(x.numpy()))
            wp.launch(k_update_velocity, N, [x, xs, x_pin, w, v, h], device=device)
        xh = x.numpy().astype(float)
        moved = np.sqrt(((xh - x_frame) ** 2).sum(1)) > cfg.static_move_mm * 1e-3
        frac = float(moved.mean())
        x_frame = xh
        xm = xh * 1e3
        sm, _ = seam_alignment(xm, mesh)
        hist["moving_fraction"].append(frac)
        hist["seam_mean_mm"].append(float(np.mean(sm)) if sm else 0.0)
        hist["body_contacts"].append(int(contacts.numpy()[0]))
        hist["self_contacts"].append(0)
        contacts.zero_()
        if frame % max(1, cfg.record_every) == 0:
            rec_pos.append(xm.astype(np.float32))
            rec_frames.append(frame)
        if callback is not None and callback(frame, xm, {"moving_fraction": frac}):
            stopped_by = "callback"
            break
        if not np.isfinite(xh).all():
            stopped_by = "diverged"
            break
        if frame >= settle:
            consec = consec + 1 if frac < cfg.static_fraction else 0
            if consec >= cfg.static_consecutive and static_frame is None:
                static_frame = frame
                if cfg.stop_at_static:
                    stopped_by = "static"
                    break
        if time.time() - t_start > cfg.time_cap_s:
            stopped_by = "time_cap"
            break
    return _finish(mesh, body, cfg, x_frame * 1e3, rec_pos, rec_frames, static_frame, frame + 1, hist, t_start,
                   "warp", stopped_by, cs)
