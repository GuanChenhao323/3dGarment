"""Statistics for the reliability study (E4), the main comparison (E1) and the physical study (E5).

Agreement: Cohen's kappa, PABAK, Fleiss' kappa. Paired binary tests: McNemar exact (two-sided binomial),
mid-p, and chi-square with and without continuity correction. Intervals: Wilson (proportions) and percentile
bootstrap (any statistic, optionally paired / clustered). SSR re-definition: :func:`threshold_sweep`
recomputes simulation success from stored per-frame diagnostics under alternative definitions (vertex-motion
threshold, static fraction, collision counts, frame cap). Test–retest across seeds, cross-simulator agreement
matrix, association of simulation success with SPR, McNemar power / sample size (Connor 1987), a small IRLS
logistic regression (fallback for the E5 model when statsmodels is absent) and the pre-registration writer.

Only numpy / scipy / stdlib are used here.
"""
from __future__ import annotations

import datetime as _dt
import itertools
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats as _st

__all__ = ["confusion", "kappa", "pabak", "fleiss_kappa", "mcnemar", "wilson_ci", "bootstrap_ci",
           "SSR_DEFINITIONS", "ssr_success", "threshold_sweep", "test_retest", "cross_simulator_matrix",
           "association", "mcnemar_power", "mcnemar_sample_size", "logit_irls", "write_prereg"]


# ----------------------------------------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------------------------------------
def confusion(a: Sequence[Any], b: Sequence[Any], labels: Optional[Sequence[Any]] = None) -> Tuple[np.ndarray, List[Any]]:
    """k x k contingency table of paired labels (rows = a, cols = b). Pairs with a None/NaN side are dropped."""
    pairs = [(x, y) for x, y in zip(a, b) if not _missing(x) and not _missing(y)]
    if labels is None:
        labels = sorted({x for x, _ in pairs} | {y for _, y in pairs}, key=lambda v: (str(type(v)), v))
        if set(labels) <= {True, False, 0, 1}:
            labels = [False, True] if any(isinstance(v, (bool, np.bool_)) for v in labels) else [0, 1]
    idx = {v: i for i, v in enumerate(labels)}
    T = np.zeros((len(labels), len(labels)), dtype=float)
    for x, y in pairs:
        T[idx[x], idx[y]] += 1
    return T, list(labels)


def _missing(x: Any) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _as_table(a: Any, b: Any = None) -> np.ndarray:
    if b is None:
        T = np.asarray(a, dtype=float)
        if T.ndim != 2 or T.shape[0] != T.shape[1]:
            raise ValueError("expected a square contingency table or two label sequences")
        return T
    return confusion(a, b)[0]


# ----------------------------------------------------------------------------------------------------------
# agreement
# ----------------------------------------------------------------------------------------------------------
def kappa(a: Any, b: Any = None) -> float:
    """Cohen's kappa from two paired label sequences or a k x k table. NaN when undefined (pe == 1)."""
    T = _as_table(a, b)
    n = T.sum()
    if n == 0:
        return float("nan")
    po = np.trace(T) / n
    pe = float((T.sum(axis=1) * T.sum(axis=0)).sum()) / (n * n)
    if abs(1.0 - pe) < 1e-12:
        return float("nan")
    return float((po - pe) / (1.0 - pe))


def pabak(a: Any, b: Any = None) -> float:
    """Prevalence- and bias-adjusted kappa, (k po - 1) / (k - 1); 2 po - 1 for binary outcomes."""
    T = _as_table(a, b)
    n, k = T.sum(), T.shape[0]
    if n == 0 or k < 2:
        return float("nan")
    po = np.trace(T) / n
    return float((k * po - 1.0) / (k - 1.0))


def fleiss_kappa(ratings: Any, counts: bool = True) -> float:
    """Fleiss' kappa. ``counts=True``: ``ratings`` is (n_items, n_categories) counts with equal row sums.
    ``counts=False``: ``ratings`` is (n_items, n_raters) category labels."""
    R = np.asarray(ratings)
    if not counts:
        cats = sorted({v for v in R.ravel().tolist()}, key=str)
        R = np.array([[sum(1 for v in row if v == c) for c in cats] for row in R.tolist()], dtype=float)
    R = R.astype(float)
    N, _ = R.shape
    n = R.sum(axis=1)[0]
    if n < 2:
        return float("nan")
    p = R.sum(axis=0) / (N * n)
    P = ((R * R).sum(axis=1) - n) / (n * (n - 1))
    Pbar, Pe = P.mean(), (p * p).sum()
    return float((Pbar - Pe) / (1 - Pe)) if abs(1 - Pe) > 1e-12 else float("nan")


def mcnemar(a: Any, b: Any = None, *, n01: Optional[int] = None, n10: Optional[int] = None) -> Dict[str, float]:
    """McNemar test for paired binary outcomes.

    Input: two paired boolean sequences, a 2x2 table [[both0, a0b1], [a1b0, both1]], or the discordant counts
    via ``n01`` (a=0,b=1) and ``n10`` (a=1,b=0). Returns the discordant counts, the exact two-sided binomial
    p-value, the mid-p value, chi-square statistics with and without continuity correction with their p-values,
    and the paired difference in proportions p(a) - p(b) when the full table is known."""
    out: Dict[str, float] = {}
    if n01 is None or n10 is None:
        if b is None:
            T = np.asarray(a, dtype=float)
        else:
            aa = [bool(x) for x, y in zip(a, b) if not _missing(x) and not _missing(y)]
            bb = [bool(y) for x, y in zip(a, b) if not _missing(x) and not _missing(y)]
            T = np.zeros((2, 2))
            for x, y in zip(aa, bb):
                T[int(x), int(y)] += 1
        n01, n10 = int(T[0, 1]), int(T[1, 0])
        n = T.sum()
        out.update({"n": float(n), "p_a": float(T[1].sum() / n) if n else float("nan"),
                    "p_b": float(T[:, 1].sum() / n) if n else float("nan")})
        out["diff"] = out["p_a"] - out["p_b"]
    nd = n01 + n10
    out.update({"n01": float(n01), "n10": float(n10), "n_discordant": float(nd)})
    if nd == 0:
        out.update({"p_exact": 1.0, "p_midp": 1.0, "chi2": 0.0, "p_chi2": 1.0, "chi2_cc": 0.0, "p_chi2_cc": 1.0})
        return out
    k = min(n01, n10)
    p_exact = min(1.0, 2.0 * _st.binom.cdf(k, nd, 0.5))
    p_mid = p_exact - _st.binom.pmf(k, nd, 0.5) if n01 != n10 else 1.0 - _st.binom.pmf(k, nd, 0.5)
    chi2 = (n01 - n10) ** 2 / nd
    chi2_cc = (max(abs(n01 - n10) - 1.0, 0.0)) ** 2 / nd
    out.update({"p_exact": float(p_exact), "p_midp": float(min(1.0, p_mid)), "chi2": float(chi2),
                "p_chi2": float(_st.chi2.sf(chi2, 1)), "chi2_cc": float(chi2_cc), "p_chi2_cc": float(_st.chi2.sf(chi2_cc, 1))})
    return out


# ----------------------------------------------------------------------------------------------------------
# intervals
# ----------------------------------------------------------------------------------------------------------
def wilson_ci(k: float, n: float, alpha: float = 0.05) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = _st.norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(data: Any, stat: Callable[..., float] = np.mean, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0, clusters: Optional[Sequence[Any]] = None) -> Dict[str, float]:
    """Percentile bootstrap interval of ``stat(sample)``.

    ``data`` is a 1-D sequence, a 2-D array (rows resampled jointly, i.e. paired data, ``stat`` receives the
    resampled array) or a tuple of equally long arrays (resampled jointly, ``stat`` receives them unpacked).
    ``clusters`` resamples whole clusters (e.g. garments) instead of rows."""
    rng = np.random.default_rng(seed)
    tup = isinstance(data, tuple)
    arrs = [np.asarray(x) for x in data] if tup else [np.asarray(data)]
    n = len(arrs[0])

    def apply(idx):
        sub = [x[idx] for x in arrs]
        return float(stat(*sub)) if tup else float(stat(sub[0]))

    est = apply(np.arange(n))
    if clusters is not None:
        cl = np.asarray(clusters)
        uniq = np.unique(cl)
        members = {u: np.flatnonzero(cl == u) for u in uniq}
    boots = np.empty(n_boot)
    for i in range(n_boot):
        if clusters is None:
            idx = rng.integers(0, n, n)
        else:
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([members[u] for u in pick])
        boots[i] = apply(idx)
    boots = boots[np.isfinite(boots)]
    lo, hi = (np.quantile(boots, [alpha / 2, 1 - alpha / 2]) if len(boots) else (float("nan"), float("nan")))
    return {"estimate": est, "lo": float(lo), "hi": float(hi), "n_boot": int(len(boots)), "alpha": alpha}


# ----------------------------------------------------------------------------------------------------------
# simulation-success re-definition (E4)
# ----------------------------------------------------------------------------------------------------------
# A diagnostic record (one simulation run) is a dict:
#   {"id": str, "sim": str, "seed": int, "crashed": bool (NaN, explosion, exception),
#    "motion_grid_mm": [m_1 < ... < m_K],               per-vertex per-frame displacement thresholds
#    "moving_frac": [[f_t,1 ... f_t,K] for each frame t], fraction of vertices moving more than m_k at frame t
#    "body_collisions": [c_t] or int, "self_collisions": [c_t] or int  (per frame, or final counts)}
# The fraction moving more than an arbitrary threshold m is interpolated linearly between grid columns
# (it is non-increasing in m, so the interpolation preserves monotonicity of SSR in m).
SSR_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    # project XPBD default (docs/INTERFACES.md, pipeline): fewer than 1.5 % of vertices move > 0.3 mm per frame,
    # frame cap 2400. Collision counts are reported, not thresholded.
    "ours_xpbd": {"motion_mm": 0.3, "static_frac": 0.015, "frame_cap": 2400, "max_body_collisions": None,
                  "max_self_collisions": None, "source": "docs/INTERFACES.md (XPBDConfig)"},
    # GarmentCodeData [2]: static when < 1.5 % of vertices move, bounded collision counts, 2400 frames.
    # VERIFY the motion threshold and the two collision bounds against the GCD simulation config
    # (pygarment sim props: static_threshold, max_body_collisions, max_self_collisions).
    "gcd_threshold_triple": {"motion_mm": 0.3, "static_frac": 0.015, "frame_cap": 2400,
                             "max_body_collisions": 0, "max_self_collisions": 0,
                             "source": "GarmentCodeData (Korosteleva et al. 2024) §sim QC; numbers VERIFY"},
    # PatternGSL [15]: fixed Warp protocol sim_fps=60, sim_substeps=10, max_sim_steps=2400; success = passes
    # the protocol (completes). Expressed here as: not crashed within the frame cap, no static requirement.
    "patterngsl_fixed_warp": {"motion_mm": None, "static_frac": None, "frame_cap": 2400,
                              "max_body_collisions": None, "max_self_collisions": None,
                              "source": "PatternGSL §5 (fixed Warp protocol)"},
    # Garment Particles [17]: 'completing the draping simulation without errors' -> not crashed.
    "particles_completes": {"motion_mm": None, "static_frac": None, "frame_cap": None,
                            "max_body_collisions": None, "max_self_collisions": None,
                            "source": "Garment Particles (completes without errors)"},
}
# Definitions that cannot be recomputed from diagnostics (recorded for docs/eval.md):
NON_COMPUTABLE_SSR = {
    "design2garmentcode_ratio": "ratio of 'successfully simulated garments' (no predicate given) [8]",
    "garmagenet_observational": "draping 'without observable self-collision, body-collision, sliding errors' [14]",
    "garmentweaver_successfully_simulated": "'successfully simulated' (no predicate) [13]",
    "chatgarment_stitching_failure": "'stitching failure rate' (no predicate) [7]",
}


def _series(x: Any, n_frames: int) -> Optional[np.ndarray]:
    if x is None:
        return None
    a = np.atleast_1d(np.asarray(x, dtype=float))
    if a.size == 1 and n_frames > 1:
        return np.full(n_frames, float(a[0]))
    return a


def _moving_frac_at(rec: Mapping[str, Any], motion_mm: float) -> np.ndarray:
    grid = np.asarray(rec["motion_grid_mm"], dtype=float)
    F = np.asarray(rec["moving_frac"], dtype=float)
    if F.ndim == 1:
        F = F[:, None]
    if motion_mm <= grid[0]:
        return F[:, 0]
    if motion_mm >= grid[-1]:
        return F[:, -1]
    k = int(np.searchsorted(grid, motion_mm) - 1)
    w = (motion_mm - grid[k]) / (grid[k + 1] - grid[k])
    return (1 - w) * F[:, k] + w * F[:, k + 1]


def ssr_success(rec: Mapping[str, Any], motion_mm: Optional[float] = 0.3, static_frac: Optional[float] = 0.015,
                frame_cap: Optional[int] = 2400, max_body_collisions: Optional[float] = None,
                max_self_collisions: Optional[float] = None, **_: Any) -> Optional[bool]:
    """Success of one run under one SSR definition. None if the record lacks the needed diagnostics.

    Success = not crashed and there is a frame t < frame_cap at which (if a static rule is given) the fraction
    of vertices moving more than ``motion_mm`` is below ``static_frac`` and (if bounds are given) the collision
    counts at t are within bounds. Without a static rule the last frame within the cap is used, and the run must
    have reached it (``n_frames`` or len(moving_frac) >= frame_cap) or have terminated normally (``completed``)."""
    if rec.get("crashed"):
        return False
    has_static = motion_mm is not None and static_frac is not None
    if has_static and ("moving_frac" not in rec or "motion_grid_mm" not in rec):
        return None
    if "moving_frac" in rec:
        n_frames = len(rec["moving_frac"])
    else:
        n_frames = int(rec.get("n_frames", 1))
    cap = n_frames if frame_cap is None else min(int(frame_cap), n_frames)
    bc = _series(rec.get("body_collisions"), n_frames)
    sc = _series(rec.get("self_collisions"), n_frames)

    def coll_ok(t: int) -> bool:
        if max_body_collisions is not None:
            if bc is None:
                return False
            if bc[min(t, len(bc) - 1)] > max_body_collisions:
                return False
        if max_self_collisions is not None:
            if sc is None:
                return False
            if sc[min(t, len(sc) - 1)] > max_self_collisions:
                return False
        return True

    if has_static:
        frac = _moving_frac_at(rec, float(motion_mm))[:cap]
        for t in np.flatnonzero(frac < static_frac):
            if coll_ok(int(t)):
                return True
        return False
    if cap <= 0:
        return False
    return coll_ok(cap - 1) and (bool(rec.get("completed", True)))


def _expand_thresholds(thresholds: Any) -> List[Dict[str, Any]]:
    if isinstance(thresholds, Mapping):
        if all(isinstance(v, Mapping) for v in thresholds.values()):  # named definitions
            return [dict(v, name=k) for k, v in thresholds.items()]
        keys = list(thresholds)
        vals = [v if isinstance(v, (list, tuple)) else [v] for v in thresholds.values()]
        out = []
        for combo in itertools.product(*vals):
            d = dict(zip(keys, combo))
            d["name"] = ",".join(f"{k}={v}" for k, v in d.items())
            out.append(d)
        return out
    out = []
    for i, d in enumerate(thresholds):
        d = dict(d)
        d.setdefault("name", d.get("name") or ",".join(f"{k}={v}" for k, v in d.items() if k != "source") or f"def{i}")
        out.append(d)
    return out


def threshold_sweep(diagnostics: Sequence[Mapping[str, Any]], thresholds: Any, alpha: float = 0.05) -> Dict[str, Any]:
    """Recompute SSR under alternative definitions.

    ``thresholds`` is a list of definition dicts (keys of :func:`ssr_success`), a dict of named definitions
    (e.g. :data:`SSR_DEFINITIONS`), or a grid ``{"motion_mm": [...], "frame_cap": [...], ...}`` (cartesian
    product). Returns ``rows`` (one per definition: n evaluable, n success, SSR, Wilson CI) and ``success``
    (definition name -> list of True/False/None aligned with ``diagnostics``)."""
    defs = _expand_thresholds(thresholds)
    rows, success = [], {}
    for d in defs:
        params = {k: v for k, v in d.items() if k not in ("name", "source")}
        res = [ssr_success(r, **params) for r in diagnostics]
        ev = [x for x in res if x is not None]
        k, n = sum(bool(x) for x in ev), len(ev)
        lo, hi = wilson_ci(k, n, alpha) if n else (float("nan"), float("nan"))
        rows.append(dict(params, name=d["name"], n=n, n_success=k, ssr=k / n if n else float("nan"), ci_lo=lo, ci_hi=hi,
                         n_not_evaluable=len(res) - n))
        success[d["name"]] = res
    return {"rows": rows, "success": success}


# ----------------------------------------------------------------------------------------------------------
# reliability summaries
# ----------------------------------------------------------------------------------------------------------
def _pair_stats(x: Sequence[Any], y: Sequence[Any]) -> Dict[str, float]:
    keep = [(bool(a), bool(b)) for a, b in zip(x, y) if not _missing(a) and not _missing(b)]
    if not keep:
        return {"n": 0, "agreement": float("nan"), "kappa": float("nan"), "pabak": float("nan"), "p_mcnemar": float("nan")}
    a, b = zip(*keep)
    T, _ = confusion(list(a), list(b), labels=[False, True])
    mc = mcnemar(T)
    return {"n": int(T.sum()), "agreement": float(np.trace(T) / T.sum()), "kappa": kappa(T), "pabak": pabak(T),
            "p_mcnemar": mc["p_exact"], "n01": mc["n01"], "n10": mc["n10"],
            "rate_a": float(T[1].sum() / T.sum()), "rate_b": float(T[:, 1].sum() / T.sum())}


def test_retest(success_by_seed: Any) -> Dict[str, Any]:
    """Agreement of one simulator with itself across seeds. Input (n_patterns, n_seeds) of bool/None.

    Returns pairwise seed agreement / kappa / PABAK / McNemar, Fleiss' kappa across seeds (complete rows),
    the fraction of patterns with a unanimous outcome, and per-seed SSR."""
    M = [list(r) for r in success_by_seed]
    n_seeds = len(M[0]) if M else 0
    pairs = {}
    for i, j in itertools.combinations(range(n_seeds), 2):
        pairs[f"{i}-{j}"] = _pair_stats([r[i] for r in M], [r[j] for r in M])
    complete = [r for r in M if not any(_missing(v) for v in r)]
    fk = fleiss_kappa(np.array([[sum(1 for v in r if not v), sum(1 for v in r if v)] for r in complete], dtype=float)) if complete and n_seeds >= 2 else float("nan")
    unanimous = float(np.mean([len(set(bool(v) for v in r)) == 1 for r in complete])) if complete else float("nan")
    per_seed = [float(np.mean([bool(r[s]) for r in M if not _missing(r[s])])) if any(not _missing(r[s]) for r in M) else float("nan")
                for s in range(n_seeds)]
    return {"pairs": pairs, "fleiss_kappa": fk, "unanimous_frac": unanimous, "ssr_per_seed": per_seed,
            "n_complete": len(complete)}


def cross_simulator_matrix(outcomes: Mapping[str, Sequence[Any]]) -> Dict[str, Any]:
    """Pairwise agreement of simulators on the same patterns. ``outcomes`` maps simulator name to an aligned
    sequence of True/False/None (None = not run, e.g. Sim B on a subset). Returns ``pairs`` and square
    ``kappa`` / ``pabak`` / ``agreement`` / ``n`` matrices (dict of dicts)."""
    names = list(outcomes)
    mats = {k: {a: {} for a in names} for k in ("kappa", "pabak", "agreement", "n", "p_mcnemar")}
    pairs = {}
    for a in names:
        for b in names:
            st = _pair_stats(outcomes[a], outcomes[b])
            if a < b:
                pairs[f"{a}|{b}"] = st
            for k in mats:
                mats[k][a][b] = st.get(k, float("nan"))
    return dict(mats, pairs=pairs, simulators=names)


def association(sim_success: Sequence[Any], spr_pass: Sequence[Any], score: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """How simulation success relates to sewability on the same patterns.

    2x2 table (rows sim fail/success, cols SPR fail/pass), phi coefficient, kappa, McNemar, and the cell that
    motivates E4: ``sim_success_but_spr_fail`` (the simulator absorbed a sewability failure). With a continuous
    ``score`` (e.g. worst plain |ΔL|) also Spearman rho and point-biserial r against sim success."""
    keep = [(bool(a), bool(b), (score[i] if score is not None else None)) for i, (a, b) in enumerate(zip(sim_success, spr_pass))
            if not _missing(a) and not _missing(b)]
    if not keep:
        return {"n": 0}
    a, b, s = zip(*keep)
    T, _ = confusion(list(a), list(b), labels=[False, True])
    n = T.sum()
    den = math.sqrt(max(T[0].sum() * T[1].sum() * T[:, 0].sum() * T[:, 1].sum(), 0.0))
    phi = float((T[1, 1] * T[0, 0] - T[1, 0] * T[0, 1]) / den) if den > 0 else float("nan")
    out = {"n": int(n), "table": T.tolist(), "phi": phi, "kappa": kappa(T), "pabak": pabak(T),
           "mcnemar": mcnemar(T), "sim_success_but_spr_fail": int(T[1, 0]), "sim_fail_but_spr_pass": int(T[0, 1]),
           "frac_sim_success_given_spr_fail": float(T[1, 0] / T[:, 0].sum()) if T[:, 0].sum() else float("nan")}
    if score is not None:
        sv = np.asarray(s, dtype=float)
        ok = np.isfinite(sv)
        if ok.sum() > 2:
            rho, p = _st.spearmanr(sv[ok], np.asarray(a, dtype=float)[ok])
            r, pr = _st.pointbiserialr(np.asarray(a, dtype=float)[ok], sv[ok])
            out.update({"spearman_rho": float(rho), "spearman_p": float(p), "pointbiserial_r": float(r), "pointbiserial_p": float(pr)})
    return out


# ----------------------------------------------------------------------------------------------------------
# power (Connor 1987, paired proportions)
# ----------------------------------------------------------------------------------------------------------
def mcnemar_power(n: int, p10: float, p01: float, alpha: float = 0.05) -> float:
    """Approximate power of the two-sided McNemar test with n pairs and discordant probabilities p10, p01."""
    psi, delta = p10 + p01, p10 - p01
    if psi <= 0 or abs(delta) < 1e-12:
        return alpha
    za = _st.norm.ppf(1 - alpha / 2)
    var = psi - delta * delta
    if var <= 0:
        return 1.0
    zb = (math.sqrt(n) * abs(delta) - za * math.sqrt(psi)) / math.sqrt(var)
    return float(_st.norm.cdf(zb))


def mcnemar_sample_size(p10: float, p01: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Pairs needed for the two-sided McNemar test (Connor 1987)."""
    psi, delta = p10 + p01, p10 - p01
    if abs(delta) < 1e-12:
        return int(1e9)
    za, zb = _st.norm.ppf(1 - alpha / 2), _st.norm.ppf(power)
    n = (za * math.sqrt(psi) + zb * math.sqrt(psi - delta * delta)) ** 2 / (delta * delta)
    return int(math.ceil(n))


# ----------------------------------------------------------------------------------------------------------
# logistic regression fallback (E5 analysis without statsmodels)
# ----------------------------------------------------------------------------------------------------------
def logit_irls(X: Any, y: Any, names: Optional[Sequence[str]] = None, max_iter: int = 100, tol: float = 1e-8,
               ridge: float = 1e-6) -> Dict[str, Any]:
    """Maximum-likelihood logistic regression by IRLS. X must include an intercept column if wanted.

    Used by the E5 fallback analysis (garment fixed effects as dummy columns, i.e. an unconditional
    fixed-effects logit). A tiny ridge keeps separated designs finite; separation is reported."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = np.zeros(X.shape[1])
    converged = False
    for it in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        w = np.clip(mu * (1 - mu), 1e-10, None)
        H = X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1])
        g = X.T @ (y - mu) - ridge * beta
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    eta = np.clip(X @ beta, -30, 30)
    mu = 1 / (1 + np.exp(-eta))
    w = np.clip(mu * (1 - mu), 1e-10, None)
    cov = np.linalg.pinv(X.T @ (X * w[:, None]))
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    z = np.where(se > 0, beta / np.where(se > 0, se, 1), np.nan)
    p = 2 * _st.norm.sf(np.abs(z))
    ll = float(np.sum(y * np.log(np.clip(mu, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - mu, 1e-12, 1))))
    names = list(names) if names is not None else [f"x{i}" for i in range(X.shape[1])]
    return {"names": names, "coef": beta.tolist(), "se": se.tolist(), "z": z.tolist(), "p": p.tolist(),
            "odds_ratio": np.exp(beta).tolist(), "loglik": ll, "converged": converged, "iterations": it + 1,
            "separation_suspected": bool(np.any(np.abs(beta) > 15))}


# ----------------------------------------------------------------------------------------------------------
# pre-registration
# ----------------------------------------------------------------------------------------------------------
PREREG_DEFAULTS: Dict[str, Any] = {
    "title": "Constrained-sketch sewing patterns: pre-registered evaluation (E1 primary endpoint, E4 SSR reliability)",
    "n": 2000, "alpha": 0.05, "power": 0.8,
    "treatment": "ours (geometry + constraints + solver)", "control": "geometry-only base model",
    "assumed_p10": 0.15, "assumed_p01": 0.03,
    "endpoint": "T2 pass (SewCheck T2 seams by declared intent, no fail)",
    "e4": {"n_patterns": 1000, "seeds": 3, "simulators": ["Sim A (GarmentCode Warp fork)", "Sim B (C-IPC subset)", "Sim C (our XPBD)"],
           "triage": 200},
}


def write_prereg(cfg: Optional[Mapping[str, Any]], path: Union[str, Path]) -> Path:
    """Write the pre-registration markdown (hypotheses, primary endpoint, alpha, power, exclusions, analysis).

    ``cfg`` overrides :data:`PREREG_DEFAULTS` (``n``, ``alpha``, ``assumed_p10``/``assumed_p01`` discordant
    probabilities treatment-pass/control-fail and the reverse, arm names, versions, ``date``)."""
    c = dict(PREREG_DEFAULTS)
    c.update(dict(cfg or {}))
    e4 = dict(PREREG_DEFAULTS["e4"])
    e4.update(dict((cfg or {}).get("e4", {}) or {}))
    n, alpha = int(c["n"]), float(c["alpha"])
    p10, p01 = float(c["assumed_p10"]), float(c["assumed_p01"])
    pw = mcnemar_power(n, p10, p01, alpha)
    n_req = mcnemar_sample_size(p10, p01, alpha, float(c["power"]))
    date = c.get("date") or _dt.date.today().isoformat()
    versions = c.get("versions", {})
    vtxt = "\n".join(f"- `{k}` = {v}" for k, v in versions.items()) or "- (filled in at freeze: SOLVER_VERSION, HARVEST_VERSION, COMPILE_VERSION, SewCheck config hash, git commit)"
    md = f"""# Pre-registration: {c['title']}

Registered: {date}. This document is frozen before any test-set outcome of the primary endpoint is computed.
Deviations are reported in the paper with their reason.

## 1. Hypotheses
- **H1 (primary, E1).** Patterns produced by **{c['treatment']}** pass SewCheck T2 more often than patterns produced
  by **{c['control']}** on the same test inputs.
- H2 (secondary, E1). SPR = pass(T1 ∧ T2) is higher for the treatment arm; fidelity (Hungarian 2D IoU) is not worse by
  more than 2 IoU points (non-inferiority margin, reported descriptively with a bootstrap CI).
- H3 (E4). Simulation success (SSR) under the GarmentCodeData definition does not identify T2 failures: among patterns
  with a T2 fail, the fraction that simulates successfully is ≥ 50 %.
- H4 (E4). SSR is definition-sensitive: changing the vertex-motion threshold, collision bounds or frame cap within
  published ranges changes SSR of at least one arm by ≥ 5 points.
- H5 (E4). Test–retest agreement of Sim A across {e4['seeds']} seeds and cross-simulator agreement are reported with
  κ and PABAK; no directional hypothesis (agreement and disagreement are both reported).

## 2. Primary endpoint and test
- Endpoint: {c['endpoint']}, one binary outcome per test input and arm.
- Design: paired; both arms receive the identical {n} test inputs (split by GarmentCodeData design id and body id,
  CONVENTIONS §6), identical SewCheck version and configuration, identical compile profile.
- Test: two-sided **exact McNemar** (binomial on discordant pairs), α = {alpha}. The mid-p and continuity-corrected
  chi-square p-values are reported as sensitivity analyses only.
- Effect size: paired difference in pass proportions with a Wilson interval per arm and a bootstrap interval for the
  difference (2000 resamples, seed 0).
- Sample size: n = {n}. Under assumed discordant probabilities p10 = {p10} (treatment pass, control fail) and
  p01 = {p01}, Connor's approximation gives power {pw:.3f}; the n required for power {c['power']} is {n_req}.

## 3. Exclusion rules (fixed in advance)
1. Inputs whose ground truth fails harvest self-consistency (> 0.5 mm) are excluded from both arms before generation.
2. A generator output that cannot be parsed counts as **fail** for that arm (not excluded).
3. A pattern rejected at the schema level (stitch without seam relation, missing stitches) counts as **fail**.
4. Solver non-convergence counts as **fail**; the unsolvable-set rate is reported separately.
5. No input is excluded after outcomes are seen. Infrastructure crashes (job killed, out of memory) are re-run once
   with the same seed; if they recur the pair is excluded and listed.

## 4. Secondary analyses
- SPR, T1 pass, CAD seam-length check (n ≥ 600 per arm), Hungarian 2D IoU / Chamfer, stitch F1, 3D Chamfer after draping.
- Stratification by garment category and panel count (fixed bins 2–4, 5–8, 9–14, ≥ 15 panels).
- Compact mirror mode, geometry-only + projection repair, template arm (ChatGarment) as additional arms; all
  pairwise comparisons beyond H1 are exploratory (Holm-adjusted p-values reported).

## 5. E4 simulation-success reliability
- {e4['n_patterns']} fixed patterns, same bodies and placement; simulators: {', '.join(e4['simulators'])}.
- Sim A run with {e4['seeds']} seeds; thresholds swept offline from stored per-frame diagnostics (vertex-motion
  threshold, static fraction, collision bounds, frame cap); every published definition that has a predicate is
  recomputed, the others are listed as non-computable.
- Statistics: per-definition SSR with Wilson CI, pairwise κ / PABAK / exact McNemar between seeds and simulators,
  Fleiss' κ across seeds, association (φ, Spearman) between simulation success and SPR / worst plain |ΔL|.
- Expert triage: {e4['triage']} patterns sampled stratified over the four (sim success × SPR) cells.

## 6. Software and versions
{vtxt}

## 7. What is not claimed
Sewability (declared relations hold within 0.1 mm), not assemblability or fit. A null result on H1 is reported.
"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(md)
    return path
