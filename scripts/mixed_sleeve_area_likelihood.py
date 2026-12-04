"""Compare plain and gathered sleeves by their calibrated pair of log-area residuals."""

import numpy as np
from scipy.special import logsumexp

QUAD_NODES, QUAD_WEIGHTS = np.polynomial.legendre.leggauss(32)


def residual_models(rows):
    cases = {}
    for row in rows:
        role = cases.setdefault(int(row["rank"]), {})
        if row["half"] in role:
            raise ValueError("Duplicate half in material calibration")
        role[row["half"]] = [
            float(row[k]) for k in ("plain_drape_rest", "gathered_drape_rest")
        ]
    if len(cases) != 16 or any(set(r) != {"front", "back"} for r in cases.values()):
        raise ValueError("Expected 16 paired development observations")
    samples = np.log([[r["front"], r["back"]] for r in cases.values()])

    def model(mean, cov):
        cov = 0.5 * cov + 0.5 * np.diag(np.diag(cov)) + np.eye(2) * 1e-8
        return mean, np.linalg.inv(cov), np.linalg.slogdet(cov)[1]

    role = tuple(
        model(a.mean(axis=0), np.cov(a, rowvar=False))
        for a in (samples[:, :, 0], samples[:, :, 1])
    )
    shared = np.concatenate((samples[:, :, 0], samples[:, :, 1]))
    pooled = model(shared.mean(axis=0), np.cov(shared, rowvar=False))
    return {"pooled": (pooled, pooled), "by_role": role}


def log_density(residual, model):
    mean, precision, log_det = model
    e = residual - mean
    return -0.5 * (np.einsum("...i,ij,...j->...", e, precision, e) + log_det)


def predict_side(grid, observed, models):
    if grid[0][1] is None or not np.all(np.asarray(observed) > 0):
        return None, None
    observed = np.log(observed)
    plain, gathered = models
    log_plain = log_density(observed - np.log(grid[0][1]), plain)
    masses = []
    best = None
    for (lo, a), (hi, b) in zip(grid, grid[1:]):
        if a is None or b is None:
            continue
        base = np.log(a)
        slope = np.log(b) - base
        delta = observed - base
        ts = (QUAD_NODES + 1) / 2
        # Uniform prior density in fullness, including the interval width in the integration.
        log_weight = np.log(QUAD_WEIGHTS * (hi - lo) / (2 * (grid[-1][0] - grid[0][0])))
        masses.extend(log_weight + log_density(delta - ts[:, None] * slope, gathered))
        mean, precision, _ = gathered
        denom = slope @ precision @ slope
        t = (
            float(np.clip(slope @ precision @ (delta - mean) / denom, 0, 1))
            if denom > 1e-14
            else 0
        )
        value = min(hi, max(np.nextafter(1.0, 2.0), lo + t * (hi - lo)))
        score = float(log_density(delta - t * slope, gathered))
        if best is None or score > best[0]:
            best = score, value
    if not masses:
        return None, None
    log_gather = logsumexp(masses)
    posterior = float(np.exp(log_gather - np.logaddexp(log_plain, log_gather)))
    return (best[1] if posterior > 0.5 else 1.0), posterior
