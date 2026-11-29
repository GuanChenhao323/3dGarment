"""Estimate a common rigid pose from single-view person points outside the sleeve."""

import numpy as np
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


def rotated_scores(points, meshes, sites, body_mesh):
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
            for method in ("raw", "translation", "rigid"):
                moved = observed if method == "raw" else align(observed, region, trees, method == "rigid")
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
    return rows
