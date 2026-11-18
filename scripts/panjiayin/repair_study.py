#!/usr/bin/env python
"""Synthetic repair study for the constraint solver (work package B, mid-term report).

Scope: parametric SYNTHETIC garments only (sewable.core.synth + solver fixtures). No GarmentCodeData, no
simulation. Every number this script writes is a synthetic-garment result and must be labelled as such.

Two arms, both CPU-only:
  repair  inject 1..k seam-length errors into a sewable garment, repair with B0/B1/B2/GN-global/GN-local,
          measure constraint residuals (recomputed independently), displacement, locality, shape recovery,
          SewCheck T2 and runtime.
  wrong   inject one seam error AND corrupt the declared constraint graph (four corruption types), solve with
          GN-local, record whether the solver rejects it (and why) and whether SewCheck T0/T2 catches it.

Usage (from the repo root):
    python scripts/panjiayin/repair_study.py --config configs/panjiayin/repair_study.yaml --out /abs/new_dir
    python scripts/panjiayin/repair_study.py --config ... --out ... --workers 8
    python scripts/panjiayin/repair_study.py --selftest            # quick invariants, ~10 s

Outputs in --out (must not exist): manifest.json (config, git commit, versions, argv), garments/*.json (every
clean garment + graph actually used), runs.jsonl (one record per run), repair.csv, wrong.csv, summary.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from sewable.core.constraints import Constraint, ConstraintGraph, Quantity  # noqa: E402
from sewable.core.pattern import Pattern  # noqa: E402
from sewable.core.synth import bodice_with_sleeves, gathered_skirt, inject_seam_error  # noqa: E402
from sewable.solver import SOLVER_VERSION, SolverConfig, accepted, residuals, solve  # noqa: E402
from sewable.solver.baselines import solve_global_lsq, solve_independent_rules  # noqa: E402
from sewable.solver.fixtures import MIRROR_AXIS, _graph_from_stitches, _presolve  # noqa: E402
from sewable.solver.variables import make_mirrored_panel  # noqa: E402

UNTOUCHED_TOL_MM = 0.01      # a point "moved" if displaced by more than this (diagnostic threshold, not a project gate)
INJECT_TOL_MM = 1e-9
METHODS = ("B0", "B1", "B2", "GN_global", "GN_local")
WRONG_KINDS = ("gather_for_plain", "intent_swap", "drop_relation", "contradiction")

DEFAULT_CONFIG: Dict[str, Any] = {
    "seed": 0,
    "garments_per_family": 25,
    "families": ["bodice", "bodice_ease", "skirt", "mirror"],
    "repair": {"magnitudes_mm": [2, 5, 10], "n_defects": [1, 2], "signs": [1, -1], "draws_per_cell": 1,
               "methods": list(METHODS)},
    "wrong": {"kinds": list(WRONG_KINDS), "magnitude_mm": 5, "draws_per_kind": 1},
    "solver": {"max_move_mm": 5.0, "move_budget": "fail"},
}


# ------------------------------------------------------------------------------------------------
# garments
# ------------------------------------------------------------------------------------------------
def _dim(g: ConstraintGraph, name: str, ref: Tuple[str, int], value: float, soft: bool = False) -> None:
    g.quantities[name] = Quantity(name, "edge_length", [ref])
    c = Constraint("dimension", {"quantity": name, "value": float(value)}, "configured", soft=soft)
    c.id = f"h:{len(g.constraints)}"
    g.add(c)


def _bodice_params(rng: np.random.Generator) -> Dict[str, float]:
    body_w = rng.uniform(200, 300)
    side_h = rng.uniform(180, 260)
    shoulder_h = side_h + rng.uniform(150, 210)
    neck_h = shoulder_h + rng.uniform(10, 30)
    return dict(body_w=body_w, side_h=side_h, shoulder_h=shoulder_h,
                shoulder_x=body_w * rng.uniform(0.62, 0.78), neck_x=rng.uniform(55, 85), neck_h=neck_h,
                cf_h=neck_h - rng.uniform(50, 90), cb_h=neck_h - rng.uniform(10, 30),
                sleeve_len=rng.uniform(200, 600), wrist_w=rng.uniform(180, 260))


def make_garment(family: str, rng: np.random.Generator) -> Tuple[Pattern, ConstraintGraph, Dict[str, Any]]:
    """One sewable synthetic garment (hard residuals < 1e-3 mm) with its declared constraint graph."""
    if family in ("bodice", "mirror"):
        prm = _bodice_params(rng)
        raw = bodice_with_sleeves(**prm)
        g = _graph_from_stitches(raw)
        p = _presolve(raw, g)
        _dim(g, "front_hem", ("front", 0), p.panels["front"].edges[0].length())
        _dim(g, "back_hem", ("back", 0), p.panels["back"].edges[0].length())
        _dim(g, "sleeve_hem", ("sleeve", 0), p.panels["sleeve"].edges[0].length())
        if family == "mirror":
            p.panels["front_r"] = make_mirrored_panel(p.panels["front"], MIRROR_AXIS, "front_r")
            c = Constraint("mirror", {"panel_a": "front", "panel_b": "front_r", "axis": dict(MIRROR_AXIS)},
                           "harvested")
            c.id = f"h:{len(g.constraints)}"
            g.add(c)
    elif family == "bodice_ease":
        prm = _bodice_params(rng)
        prm["ease"] = float(rng.uniform(0.01, 0.025))
        raw = bodice_with_sleeves(ease_type="ease", **prm)
        long_b = {2: "b", 3: "b"}
        g0 = _graph_from_stitches(raw, ease_r_max=prm["ease"] * 0.75, ease_long=long_b)
        p = _presolve(raw, g0)                     # ratio lands inside [1, 1+r_max] ...
        g = _graph_from_stitches(raw, ease_r_max=0.03, ease_long=long_b)   # ... strictly inside the declared bound
    elif family == "skirt":
        prm = dict(waist=rng.uniform(300, 420), gather_ratio=rng.uniform(1.2, 2.0), length=rng.uniform(400, 800),
                   flare=rng.uniform(50, 200))
        p = gathered_skirt(**prm)
        g = _graph_from_stitches(p)
        _dim(g, "band_waist", ("band_f", 0), p.panels["band_f"].edges[0].length())
    else:
        raise ValueError(family)
    worst = max((abs(v) for k, v in residuals(p, g).items()), default=0.0)
    if worst >= 1e-3:
        raise RuntimeError(f"clean {family} garment not sewable: {worst:.3g} mm")
    return p, g, {k: float(v) for k, v in prm.items()}


def copy_graph(g: ConstraintGraph) -> ConstraintGraph:
    return ConstraintGraph.from_json(json.loads(json.dumps(g.to_json())))


# ------------------------------------------------------------------------------------------------
# point bookkeeping (vertices + interior control points, the solver's variables)
# ------------------------------------------------------------------------------------------------
def points(p: Pattern) -> Dict[Tuple[str, str, int, int], np.ndarray]:
    out = {}
    for name in sorted(p.panels):
        pan = p.panels[name]
        for i, v in enumerate(pan.vertices):
            out[(name, "v", i, 0)] = np.asarray(v, float)
        for e, edge in enumerate(pan.edges):
            for k, c in enumerate(edge.pts[1:-1]):
                out[(name, "c", e, k)] = np.asarray(c, float)
    return out


def _dist(A, B, keys) -> np.ndarray:
    return np.array([float(np.linalg.norm(A[k] - B[k])) for k in keys]) if keys else np.zeros(0)


def geometry_metrics(clean: Pattern, inp: Pattern, out: Pattern) -> Dict[str, Any]:
    C, I, O = points(clean), points(inp), points(out)
    keys = sorted(set(C) & set(I) & set(O))
    if len(keys) != len(C) or len(keys) != len(O):
        return {"topology_changed": True}
    d_in = _dist(I, C, keys)                       # injected error vs clean
    inj = [k for k, d in zip(keys, d_in) if d > INJECT_TOL_MM]
    unt = [k for k, d in zip(keys, d_in) if d <= INJECT_TOL_MM]
    move = _dist(O, I, keys)                       # repair displacement vs input
    err = _dist(O, C, keys)                        # remaining shape error vs clean
    e_in_inj, e_out_inj = _dist(I, C, inj), _dist(O, C, inj)
    m_unt = _dist(O, I, unt)
    before = float(e_in_inj.max(initial=0.0))
    after = float(e_out_inj.max(initial=0.0))
    return {
        "topology_changed": False,
        "n_points": len(keys), "n_injected_points": len(inj), "n_untouched_points": len(unt),
        "move_mean_mm": float(move.mean()), "move_max_mm": float(move.max(initial=0.0)),
        "shape_err_mean_mm": float(err.mean()), "shape_err_max_mm": float(err.max(initial=0.0)),
        "inj_err_before_mm": before, "inj_err_after_mm": after,
        # 1 = injected points fully restored, 0 = untouched, <0 = moved further away
        "inj_recovery": (1.0 - after / before) if before > 0 else float("nan"),
        "untouched_moved": int((m_unt > UNTOUCHED_TOL_MM).sum()),
        "untouched_moved_frac": float((m_unt > UNTOUCHED_TOL_MM).mean()) if len(m_unt) else 0.0,
        "untouched_move_max_mm": float(m_unt.max(initial=0.0)),
        "max_move_on_untouched": bool(len(m_unt) and m_unt.max() >= move.max() - 1e-9 and move.max() > 0),
    }


def residual_metrics(p: Pattern, g: ConstraintGraph) -> Dict[str, Any]:
    """Recomputed with sewable.solver.residuals on the returned pattern, independent of SolveResult."""
    res = residuals(p, g)
    soft = {c.id for c in g.constraints if c.soft}
    hard_v = [abs(v) for k, v in res.items() if k not in soft]
    soft_v = [abs(v) for k, v in res.items() if k in soft]
    return {"hard_max_mm": max(hard_v, default=0.0), "soft_max_mm": max(soft_v, default=0.0),
            "hard_ok": max(hard_v, default=0.0) < 0.1}


def check_metrics(p: Pattern, g: ConstraintGraph) -> Dict[str, Any]:
    from sewable.check import check_pattern
    rep = check_pattern(p, g)
    return {"T0_pass": rep.passed("T0"), "T1_pass": rep.passed("T1"), "T2_pass": rep.passed("T2"),
            "T0_fails": sorted({i.check for i in rep.failures("T0")}),
            "T2_fails": len(rep.failures("T2")), "SPR": bool(rep.spr())}


def ring_metrics(result) -> Dict[str, Any]:
    groups, global_pass = [], False
    for rec in result.log or []:
        if rec.get("event") == "neighbourhood":
            groups = rec.get("groups", [])
    for rec in result.log or []:
        tag = str(rec.get("tag", ""))
        if tag == "global":
            global_pass = True
    acc = [g for g in groups if g.get("accepted")]
    return {"n_groups": len(acc), "max_ring": max((g["ring"] for g in acc), default=-1),
            "ring_trials": len(groups), "global_pass": global_pass}


# ------------------------------------------------------------------------------------------------
# runs
# ------------------------------------------------------------------------------------------------
def solver_cfg(cfg: Dict[str, Any], local_first: bool = True) -> SolverConfig:
    s = cfg["solver"]
    return SolverConfig(max_move_mm=float(s["max_move_mm"]), move_budget=s["move_budget"], local_first=local_first)


def run_method(method: str, inp: Pattern, g: ConstraintGraph, cfg: Dict[str, Any]):
    if method == "B0":
        return None
    if method == "B1":
        return solve_independent_rules(inp, g, solver_cfg(cfg))
    if method == "B2":
        return solve_global_lsq(inp, g, solver_cfg(cfg))
    if method == "GN_global":
        return solve(inp, g, solver_cfg(cfg, local_first=False))
    if method == "GN_local":
        return solve(inp, g, solver_cfg(cfg, local_first=True))
    raise ValueError(method)


def seam_constraint_ids(g: ConstraintGraph) -> List[str]:
    return [c.id for c in g.by_type("seam_equal", "ease", "gather")]


def inject(clean: Pattern, defects: List[Dict[str, Any]]) -> Pattern:
    q = clean
    for d in defects:
        q = inject_seam_error(q, d["stitch"], d["delta_mm"], d["side"])
    return q


def corrupt_graph(g: ConstraintGraph, kind: str, rng: np.random.Generator) -> Tuple[ConstraintGraph, Dict]:
    g = copy_graph(g)
    seams = g.by_type("seam_equal", "ease", "gather")
    plain = g.by_type("seam_equal")
    if kind == "gather_for_plain":
        if not plain:
            return g, {"skipped": "no seam_equal"}
        c = plain[int(rng.integers(len(plain)))]
        c.type, c.args = "gather", {"a": c.args["a"], "b": c.args["b"], "r": 1.2}
        return g, {"target": c.id, "what": "seam_equal -> gather r=1.2"}
    if kind == "intent_swap":
        c = seams[int(rng.integers(len(seams)))]
        if c.type == "seam_equal":
            c.type, c.args = "ease", {"a": c.args["a"], "b": c.args["b"], "r_max": 0.03}
            return g, {"target": c.id, "what": "seam_equal -> ease r_max=0.03"}
        old = c.type
        c.type, c.args = "seam_equal", {"a": c.args["a"], "b": c.args["b"]}
        return g, {"target": c.id, "what": f"{old} -> seam_equal"}
    if kind == "drop_relation":
        c = seams[int(rng.integers(len(seams)))]
        g.constraints = [x for x in g.constraints if x.id != c.id]
        return g, {"target": c.id, "what": "seam relation removed"}
    if kind == "contradiction":
        if not plain:
            return g, {"skipped": "no seam_equal"}
        c = plain[int(rng.integers(len(plain)))]
        x = Constraint("gather", {"a": c.args["a"], "b": c.args["b"], "r": 1.5}, "configured")
        x.id = f"x:{len(g.constraints)}"
        g.constraints.append(x)               # bypass add(): validate() may refuse a second relation on a pair
        return g, {"target": c.id, "what": "gather r=1.5 added on a seam_equal pair"}
    raise ValueError(kind)


def make_jobs(cfg: Dict[str, Any], garments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(cfg["seed"] + 1)
    jobs = []
    for gm in garments:
        n_st = gm["n_stitches"]
        rc = cfg["repair"]
        for mag in rc["magnitudes_mm"]:
            for k in rc["n_defects"]:
                if k > n_st:
                    continue
                for draw in range(int(rc.get("draws_per_cell", 1))):
                    stitches = rng.choice(n_st, size=k, replace=False).tolist()
                    defects = [{"stitch": int(s), "side": str(rng.choice(["a", "b"])),
                                "delta_mm": float(mag) * float(rng.choice(rc["signs"]))} for s in stitches]
                    jobs.append({"arm": "repair", "garment": gm["id"], "family": gm["family"], "magnitude_mm": mag,
                                 "n_defects": k, "draw": draw, "defects": defects})
        wc = cfg["wrong"]
        for kind in wc["kinds"]:
            for draw in range(int(wc.get("draws_per_kind", 1))):
                s = int(rng.integers(n_st))
                jobs.append({"arm": "wrong", "garment": gm["id"], "family": gm["family"], "kind": kind, "draw": draw,
                             "corrupt_seed": int(rng.integers(2**31)),
                             "defects": [{"stitch": s, "side": str(rng.choice(["a", "b"])),
                                          "delta_mm": float(wc["magnitude_mm"]) * float(rng.choice([1, -1]))}]})
    for i, j in enumerate(jobs):
        j["job"] = i
    return jobs


def _load(gdir: Path, gid: str) -> Tuple[Pattern, ConstraintGraph]:
    d = json.loads((gdir / f"{gid}.json").read_text())
    return Pattern.from_json(d["pattern"]), ConstraintGraph.from_json(d["graph"])


def run_job(job: Dict[str, Any], cfg: Dict[str, Any], gdir: str) -> List[Dict[str, Any]]:
    clean, g = _load(Path(gdir), job["garment"])
    base = {k: v for k, v in job.items() if k != "defects"}
    base["defects"] = json.dumps(job["defects"])
    try:
        inp = inject(clean, job["defects"])
    except Exception as e:  # noqa: BLE001
        return [dict(base, status="error", error=f"inject: {e!r}")]
    rows = []
    if job["arm"] == "repair":
        in_res = residual_metrics(inp, g)
        for m in cfg["repair"]["methods"]:
            row = dict(base, method=m, input_hard_max_mm=in_res["hard_max_mm"])
            try:
                t0 = time.perf_counter()
                r = run_method(m, inp, g, cfg)
                wall = time.perf_counter() - t0
                out = inp if r is None else r.pattern
                row.update(status="ok", reason="none" if r is None else r.reason,
                           accepted=False if r is None else bool(accepted(r)),
                           iterations=0 if r is None else int(r.iterations),
                           runtime_s=0.0 if r is None else float(r.runtime_s), wall_s=wall,
                           exceeded_move_budget=False if r is None else bool(getattr(r, "exceeded_move_budget", False)))
                row.update(residual_metrics(out, g))
                row.update(geometry_metrics(clean, inp, out))
                row.update({k: v for k, v in check_metrics(out, g).items() if k in ("T2_pass", "T2_fails", "SPR")})
                if m == "GN_local" and r is not None:
                    row.update(ring_metrics(r))
            except Exception as e:  # noqa: BLE001
                row.update(status="error", error=repr(e), tb=traceback.format_exc(limit=3))
            rows.append(row)
    else:
        rng = np.random.default_rng(job["corrupt_seed"])
        g_bad, info = corrupt_graph(g, job["kind"], rng)
        row = dict(base, method="GN_local", corruption=json.dumps(info))
        if "skipped" in info:
            return [dict(row, status="skipped")]
        try:
            r = solve(inp, g_bad, solver_cfg(cfg))
            row.update(status="ok", reason=r.reason, accepted=bool(accepted(r)), runtime_s=float(r.runtime_s),
                       unsolvable=json.dumps(list(r.unsolvable or [])),
                       unsolvable_hits_target=info.get("target") in (r.unsolvable or []))
            # residuals of the TRUE (uncorrupted) graph on whatever the solver returned
            true_res = residual_metrics(r.pattern, g)
            row.update(true_hard_max_mm=true_res["hard_max_mm"], true_sewable=true_res["hard_ok"])
            chk = check_metrics(r.pattern, g_bad)        # what SewCheck sees with the (wrong) declared graph
            row.update(T0_pass=chk["T0_pass"], T0_fails=json.dumps(chk["T0_fails"]), T2_pass=chk["T2_pass"])
            row.update({k: v for k, v in geometry_metrics(clean, inp, r.pattern).items()
                        if k in ("move_max_mm", "shape_err_max_mm")})
            row["outcome"] = wrong_outcome(row)
        except Exception as e:  # noqa: BLE001
            row.update(status="error", error=repr(e), tb=traceback.format_exc(limit=3))
        rows.append(row)
    return rows


def wrong_outcome(row: Dict[str, Any]) -> str:
    """Where a corrupted declaration is stopped, first layer wins."""
    if row["reason"] == "unsolvable":
        return "solver_unsolvable"
    if row["reason"] == "moved_too_much":
        return "solver_move_budget"
    if not row["accepted"]:
        return f"solver_{row['reason']}"
    if not row["T0_pass"]:
        return "sewcheck_T0"
    if not row["T2_pass"]:
        return "sewcheck_T2"
    return "accepted_undetected"


# ------------------------------------------------------------------------------------------------
# summary
# ------------------------------------------------------------------------------------------------
def _fmt(x, nd=3):
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        return f"{x:.{nd}e}" if (x != 0 and abs(x) < 10 ** (-nd)) else f"{x:.{nd}f}"
    return str(x)


def summarise(rows: List[Dict[str, Any]], cfg: Dict[str, Any], n_garments: int) -> str:
    ok = [r for r in rows if r.get("status") == "ok"]
    rep = [r for r in ok if r["arm"] == "repair"]
    wr = [r for r in ok if r["arm"] == "wrong"]
    L = ["# Synthetic repair study", "",
         f"Synthetic garments only ({n_garments} garments, families {cfg['families']}). Not GarmentCodeData; "
         "no simulation; no physical sewing. Repeats are different injected defects, not independent garments.", "",
         f"Errors/skips: {sum(r.get('status') == 'error' for r in rows)} errors, "
         f"{sum(r.get('status') == 'skipped' for r in rows)} skipped.", ""]
    if rep:
        L += ["## Repair arm", "",
              "Medians over runs (per method). `hard_ok` = every hard residual < 0.1 mm, recomputed independently. "
              "`inj_recovery` = 1 - remaining/injected error at the injected points.", "",
              "| method | n | accepted | hard_ok | T2 pass | move max (mm) | shape err max (mm) | inj_recovery | "
              "untouched moved frac | max move on untouched | runtime (ms) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in cfg["repair"]["methods"]:
            R = [r for r in rep if r["method"] == m and not r.get("topology_changed")]
            if not R:
                continue
            med = lambda k: float(np.nanmedian([r[k] for r in R]))  # noqa: E731
            mean = lambda k: float(np.mean([bool(r[k]) for r in R]))  # noqa: E731
            L.append(f"| {m} | {len(R)} | {mean('accepted'):.3f} | {mean('hard_ok'):.3f} | {mean('T2_pass'):.3f} | "
                     f"{med('move_max_mm'):.3f} | {med('shape_err_max_mm'):.3f} | {med('inj_recovery'):.3f} | "
                     f"{med('untouched_moved_frac'):.3f} | {mean('max_move_on_untouched'):.3f} | "
                     f"{1e3 * med('runtime_s'):.2f} |")
        L += ["", "### GN_local vs GN_global, paired by run (local minus global)", ""]
        key = lambda r: (r["job"],)  # noqa: E731
        loc = {key(r): r for r in rep if r["method"] == "GN_local"}
        glo = {key(r): r for r in rep if r["method"] == "GN_global"}
        both = [(loc[k], glo[k]) for k in loc if k in glo and loc[k]["accepted"] and glo[k]["accepted"]]
        if both:
            L += ["| metric | median diff | local better | tie | global better |", "|---|---|---|---|---|"]
            for k in ("untouched_moved_frac", "shape_err_mean_mm", "move_max_mm", "inj_recovery"):
                d = np.array([a[k] - b[k] for a, b in both])
                sgn = -1 if k != "inj_recovery" else 1
                better = int((sgn * d > 1e-9).sum()); worse = int((sgn * d < -1e-9).sum())
                L.append(f"| {k} | {np.median(d):+.4f} | {better} | {len(d) - better - worse} | {worse} |")
            L += ["", f"Pairs where both accepted: {len(both)}."]
        L += ["", "### GN_local by family and magnitude", "",
              "| family | magnitude | n | accepted | inj_recovery median [IQR] | shape err max (median) |",
              "|---|---|---|---|---|---|"]
        for fam in cfg["families"]:
            for mag in cfg["repair"]["magnitudes_mm"]:
                R = [r for r in rep if r["method"] == "GN_local" and r["family"] == fam and r["magnitude_mm"] == mag]
                if R:
                    L.append(f"| {fam} | {mag} | {len(R)} | {np.mean([r['accepted'] for r in R]):.3f} | "
                             f"{np.nanmedian([r['inj_recovery'] for r in R]):.3f} "
                             f"[{np.nanpercentile([r['inj_recovery'] for r in R], 25):.3f}, "
                             f"{np.nanpercentile([r['inj_recovery'] for r in R], 75):.3f}] | "
                             f"{np.median([r['shape_err_max_mm'] for r in R]):.3f} |")
        rej = {}
        for r in rep:
            if r["method"] != "B0" and not r["accepted"]:
                rej.setdefault(r["method"], {}).setdefault(r["reason"], 0)
                rej[r["method"]][r["reason"]] += 1
        L += ["", f"Rejections by method and reason: `{json.dumps(rej)}`"]
    if wr:
        L += ["", "## Wrong-declaration arm (GN_local)", "",
              "Outcome = first layer that stops the corrupted declaration.", "",
              "| corruption | n | " + " | ".join(OUTCOMES) + " |", "|---|---|" + "---|" * len(OUTCOMES)]
        for kind in cfg["wrong"]["kinds"]:
            R = [r for r in wr if r["kind"] == kind]
            if R:
                cells = [str(sum(r["outcome"] == o for r in R)) for o in OUTCOMES]
                L.append(f"| {kind} | {len(R)} | " + " | ".join(cells) + " |")
        L += ["", "### By corruption detail", "", "| corruption | detail | family | n | outcome counts |",
              "|---|---|---|---|---|"]
        det: Dict[Tuple[str, str, str], Dict[str, int]] = {}
        for r in wr:
            k = (r["kind"], json.loads(r["corruption"]).get("what", ""), r["family"])
            det.setdefault(k, {}).setdefault(r["outcome"], 0)
            det[k][r["outcome"]] += 1
        for (kind, what, fam), cnt in sorted(det.items()):
            L.append(f"| {kind} | {what} | {fam} | {sum(cnt.values())} | `{json.dumps(cnt)}` |")
        L += ["", "`solver_move_budget` means the corruption was stopped by the displacement budget, not "
              "recognised as a wrong declaration."]
    return "\n".join(L) + "\n"


OUTCOMES = ("solver_unsolvable", "solver_move_budget", "solver_degenerate", "solver_stalled", "solver_max_iter",
            "solver_diverged", "sewcheck_T0", "sewcheck_T2", "accepted_undetected")


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    cols: List[str] = []
    for r in rows:
        for k in r:
            if k not in cols and k != "tb":
                cols.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def provenance(argv) -> Dict[str, Any]:
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    import scipy
    return {"argv": list(argv), "repo": str(ROOT), "git_commit": git("rev-parse", "HEAD") or "not a git checkout",
            "git_dirty": bool(git("status", "--porcelain")), "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "scipy": scipy.__version__, "solver_version": SOLVER_VERSION,
            "script_sha256": __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest(),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def build_garments(cfg: Dict[str, Any], gdir: Path) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(cfg["seed"])
    gdir.mkdir(parents=True)
    out = []
    for fam in cfg["families"]:
        made, tries = 0, 0
        while made < int(cfg["garments_per_family"]):
            tries += 1
            if tries > 20 * int(cfg["garments_per_family"]):
                raise RuntimeError(f"could not build {fam} garments")
            try:
                p, g, prm = make_garment(fam, rng)
            except Exception:  # noqa: BLE001 - rejected parameter draw, logged as a retry
                continue
            gid = f"{fam}_{made:03d}"
            (gdir / f"{gid}.json").write_text(json.dumps({"id": gid, "family": fam, "params": prm,
                                                          "pattern": p.to_json(), "graph": g.to_json()}))
            out.append({"id": gid, "family": fam, "n_stitches": len(p.stitches), "params": prm, "draws": tries})
            made += 1
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.out:
        ap.error("--out is required")
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if a.config:
        import yaml
        user = yaml.safe_load(Path(a.config).read_text()) or {}
        for k, v in user.items():
            if isinstance(v, dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    out = Path(a.out).resolve()
    if out.exists():
        print(f"refusing to write into existing {out}; use a new directory", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    man = {"config": cfg, "provenance": provenance(sys.argv), "workers": a.workers}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    garments = build_garments(cfg, out / "garments")
    jobs = make_jobs(cfg, garments)
    print(f"{len(garments)} garments, {len(jobs)} jobs", flush=True)
    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    with (out / "runs.jsonl").open("w") as fh:
        def take(rs):
            for r in rs:
                fh.write(json.dumps(r, default=str) + "\n")
            fh.flush()
            rows.extend(rs)
            if len(rows) and (r["job"] % 50 == 0):
                print(f"  job {r['job']}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
        if a.workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(a.workers) as ex:
                for rs in ex.map(run_job, jobs, [cfg] * len(jobs), [str(out / "garments")] * len(jobs), chunksize=4):
                    take(rs)
        else:
            for j in jobs:
                take(run_job(j, cfg, str(out / "garments")))
    write_csv(out / "repair.csv", [r for r in rows if r["arm"] == "repair"])
    write_csv(out / "wrong.csv", [r for r in rows if r["arm"] == "wrong"])
    (out / "summary.md").write_text(summarise(rows, cfg, len(garments)))
    man["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    man["n_rows"] = len(rows)
    man["n_errors"] = sum(r.get("status") == "error" for r in rows)
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print((out / "summary.md").read_text())
    return 1 if man["n_errors"] else 0


# ------------------------------------------------------------------------------------------------
def selftest() -> int:
    """Invariants the study relies on. Exit code 0 only if all hold."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    rng = np.random.default_rng(123)
    fails = []
    for fam in cfg["families"]:
        p, g, _ = make_garment(fam, rng)
        # 1. clean garment: zero move, zero residual
        r = solve(p, g, solver_cfg(cfg))
        gm = geometry_metrics(p, p, r.pattern)
        if not (accepted(r) and gm["move_max_mm"] < 1e-9):
            fails.append(f"{fam}: clean garment moved {gm['move_max_mm']}")
        # 2. idempotence: solving the repaired pattern again moves nothing
        q = inject(p, [{"stitch": 0, "side": "a", "delta_mm": 3.0}])
        r1 = solve(q, g, solver_cfg(cfg))
        if accepted(r1):
            r2 = solve(r1.pattern, g, solver_cfg(cfg))
            d = geometry_metrics(p, r1.pattern, r2.pattern)["move_max_mm"]
            if d > 1e-6:
                fails.append(f"{fam}: second solve moved {d}")
            if residual_metrics(r1.pattern, g)["hard_max_mm"] >= 0.1:
                fails.append(f"{fam}: accepted but hard residual >= 0.1")
        # 3. the injection is visible and localised
        gm = geometry_metrics(p, q, q)
        if not (gm["n_injected_points"] >= 1 and abs(gm["inj_err_before_mm"] - 3.0) < 1e-6):
            fails.append(f"{fam}: injection bookkeeping {gm['n_injected_points']} {gm['inj_err_before_mm']}")
        print(f"{fam}: ok" if not any(f.startswith(fam) for f in fails) else f"{fam}: FAIL")
    for f in fails:
        print("FAIL", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
