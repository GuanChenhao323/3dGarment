"""Estimate a common rigid pose from single-view person points outside the sleeve."""

import numpy as np
import igl
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from test_visible_cap_scan import distances


def align(points, region, trees, rotate):
    moved = points.copy()
    for _ in range(32):
        far = moved[region.query(moved)[0] > 100]
        if len(far) < 6:
            return None
        residual, target = [], []
        for tree in trees:
            d, i = tree.query(far)
            residual.append(d)
            target.append(tree.data[i])
        d = np.mean(residual, axis=0)
        valid = d <= np.quantile(d, .75)
        x, y = far[valid], np.mean(target, axis=0)[valid]
        cx, cy = x.mean(axis=0), y.mean(axis=0)
        rot = np.eye(3)
        if rotate:
            u, _, vt = np.linalg.svd((x - cx).T @ (y - cy))
            if np.linalg.det(u @ vt) < 0:
                u[:, -1] *= -1
            rot = u @ vt
        updated = (moved - cx) @ rot + cy
        change = np.linalg.norm(updated - moved, axis=1).max()
        moved = updated
        if change < .02:
            break
    return moved


def refine_on_avatar(initial, region, garments, body_mesh):
    far = initial[region.query(initial)[0] > 100]
    if not len(far):
        return initial, 0
    separated = np.minimum(*(distances(far, mesh) for mesh in garments)) > 20
    selected = separated & (distances(far, body_mesh) < 8)
    if selected.sum() < 24:
        return initial, int(selected.sum())
    fit, all_points = far[selected].copy(), initial.copy()
    vertices, faces = body_mesh
    for _ in range(12):
        squared, idx, closest = igl.point_mesh_squared_distance(fit, vertices, faces)
        good = squared <= np.quantile(squared, .8)
        x = fit[good]
        d = closest[good] - x
        normal = np.cross(vertices[faces[idx[good], 1]] - vertices[faces[idx[good], 0]],
                          vertices[faces[idx[good], 2]] - vertices[faces[idx[good], 0]])
        normal /= np.maximum(1e-12, np.linalg.norm(normal, axis=1, keepdims=True))
        center = x.mean(axis=0)
        scale = max(1, np.sqrt(np.mean(np.sum((x - center) ** 2, axis=1))))
        jac = np.column_stack((np.cross(x - center, normal) / scale, normal))
        step, _, rank, _ = np.linalg.lstsq(jac, np.sum(d * normal, axis=1), rcond=1e-4)
        if rank != 6:
            break
        angle = step[:3] / scale
        gain = min(1, np.deg2rad(2) / max(np.linalg.norm(angle), 1e-12),
                   5 / max(np.linalg.norm(step[3:]), 1e-12))
        rot = Rotation.from_rotvec(gain * angle).as_matrix().T
        update = (fit - center) @ rot + center + gain * step[3:]
        if np.linalg.norm(update - fit, axis=1).max() < .005:
            break
        fit = update
        all_points = (all_points - center) @ rot + center + gain * step[3:]
    return all_points, int(selected.sum())


def rotated_scores(points, meshes, sites, body_mesh, use_avatar=False):
    center = points.mean(axis=0)
    rows = {}
    for j in range(2):
        keys = ["repair" + str(j), "keep" + str(j)]
        if not all(k in sites for k in keys):
            continue
        region = cKDTree(np.vstack([sites[k] for k in keys]))
        trees = [cKDTree(np.vstack((body_mesh[0], meshes[k][0]))) for k in keys]
        for sign in (-1, 0, 1):
            yaw = Rotation.from_euler("y", sign * 5, degrees=True).as_matrix()
            observed = (points - center) @ yaw.T + center + sign * np.array([10., 0., 10.])
            poses = {"raw": observed, "translation": align(observed, region, trees, False),
                     "rigid": align(observed, region, trees, True)}
            n_body = 0
            if use_avatar:
                initial = poses["rigid"]
                poses["avatar"], n_body = ((None, 0) if initial is None else
                    refine_on_avatar(initial, region, [meshes[k] for k in keys], body_mesh))
            for method, moved in poses.items():
                margin, residual, n = None, None, 0
                if moved is not None:
                    # The aligned original is used only to evaluate pose error.
                    residual = float(np.sqrt(np.mean(np.sum((moved - points) ** 2, axis=1))))
                    local = moved[region.query(moved)[0] <= 50]
                    n = len(local)
                    if n:
                        body = distances(local, body_mesh)
                        keep_costs = [np.minimum(distances(local, meshes[k]), body) for k in keys]
                        margin = float(np.mean(keep_costs[0] - keep_costs[1]))
                rows.setdefault(j, {})[f"yaw{sign}/{method}"] = {
                    "margin_mm": margin, "pose_rms_mm": residual, "points": n}
                if method == "avatar":
                    rows[j][f"yaw{sign}/{method}"]["body_points"] = n_body
    return rows
