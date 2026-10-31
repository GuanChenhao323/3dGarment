"""E0–E5 evaluation harnesses (thin orchestrators, docs/eval.md, proposal §4.8).

Each ``run_*`` takes a config (dict or YAML path, ``configs/eval_e*.yaml``), calls the other packages through LATE
imports (``sewable.harvest``, ``sewable.solver``, ``sewable.check``, ``sewable.compile``, ``sewable.pipeline``,
``sewable.gen`` are optional here), degrades gracefully with an explicit message when a package or a data path is
missing, and writes CSV/JSON results plus ``summary.md`` into ``cfg['out_dir']``. Every run returns a dict with
``out_dir``, ``messages`` (what was skipped and why) and the main numbers.

``synthetic`` configs exercise the harness end to end on ``sewable.core.synth`` garments; their numbers are smoke
tests of the code path, never results.
"""
from __future__ import annotations

import copy
import importlib
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from sewable.core import Constraint, ConstraintGraph, Pattern, load_garmentcode, seam_relations_from_stitches
from sewable.core.pattern import UnitError, batch_median_extent, is_extent_tail, median_extent

from . import report as rep
from .baselines import baseline_graph, get_loader
from .metrics import chamfer_3d, evaluate_pair
from .sewability import (aggregate_spr, census_summary, intent_transfer, rejection_census, relation_residual, run_sewcheck,
                         schema_rejection, seam_relation_residuals, seam_rows, spr_from_report, t2_from_report, t2_proxy)
from .stats import (SSR_DEFINITIONS, association, cross_simulator_matrix, logit_irls, mcnemar, test_retest,
                    threshold_sweep, wilson_ci, write_prereg, bootstrap_ci)

__all__ = ["load_config", "run_e0_spike", "run_e1", "run_e2_editing", "run_e3_solver", "run_e4_reliability",
           "run_e5_forms", "analyse_e5", "constraint_pr_fallback", "iter_patterns"]

CfgLike = Union[str, Path, Mapping[str, Any], None]


# ==========================================================================================================
# config, late imports, data sources
# ==========================================================================================================
def load_config(cfg: CfgLike, defaults: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    if cfg is None:
        d: Dict[str, Any] = {}
    elif isinstance(cfg, (str, Path)):
        import yaml
        d = yaml.safe_load(Path(cfg).read_text()) or {}
    else:
        d = copy.deepcopy(dict(cfg))
    out = copy.deepcopy(dict(defaults or {}))
    for k, v in d.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


class _Run:
    def __init__(self, name: str, cfg: Mapping[str, Any]):
        self.name = name
        self.cfg = cfg
        self.out = Path(cfg.get("out_dir") or f"results/{name}")
        self.out.mkdir(parents=True, exist_ok=True)
        self.messages: List[str] = []
        self.t0 = time.time()

    def msg(self, m: str) -> None:
        self.messages.append(m)

    def late(self, module: str, attr: Optional[str] = None) -> Any:
        try:
            mod = importlib.import_module(module)
            return getattr(mod, attr) if attr else mod
        except Exception as e:  # noqa: BLE001
            self.msg(f"{module}{'.' + attr if attr else ''} unavailable ({e.__class__.__name__}: {e}); dependent step skipped")
            return None

    def finish(self, title: str, sections: List[Tuple[str, Any]], result: Dict[str, Any]) -> Dict[str, Any]:
        sections = list(sections) + [("Messages (skipped steps, missing data)", "\n".join(f"- {m}" for m in self.messages) or "- none"),
                                     ("Run", {"config": json.dumps(_jsonable_cfg(self.cfg))[:2000], "runtime_s": round(time.time() - self.t0, 2)})]
        rep.write_markdown(self.out / "summary.md", title, sections)
        result.update({"out_dir": str(self.out), "messages": self.messages})
        rep.write_json(self.out / "result.json", result)
        return result


def _jsonable_cfg(c: Any) -> Any:
    return json.loads(json.dumps(c, default=str))


def _sample_id(path: Path) -> str:
    n = path.name.split(".")[0]
    return n[: -len("_specification")] if n.endswith("_specification") else n


def iter_patterns(src: Optional[Mapping[str, Any]], run: Optional[_Run] = None) -> Iterator[Dict[str, Any]]:
    """Yield {"id", "pattern", "graph", "meta", "error"} from a data-source spec:

    {"synthetic": {"n": 10, "seed": 0}}                       clean synthetic garments (+ stitch-derived graphs)
    {"jsonl": path}                                           dataset shards (CONVENTIONS §9)
    {"spec_dir": path}                                        GarmentCode *_specification.json (no graph)
    {"dir": path, "loader": "aipparel", "glob": "*"}          baseline outputs (graph = plain seam relations)
    {"dir": path, "loader": "ours"}                           *.pattern.json + sibling *.constraints.json
    ``limit`` caps the count; ``split`` filters jsonl rows."""
    if not src:
        return
    limit = int(src.get("limit") or 10 ** 9)
    n = 0

    def miss(p):
        if run:
            run.msg(f"data path not found: {p}")

    if "synthetic" in src:
        from .fixtures import synthetic_garments
        s = src["synthetic"] or {}
        for p, g in synthetic_garments(int(s.get("n", 10)), int(s.get("seed", 0)))[:limit]:
            cat = "skirt" if any("skirt" in k for k in p.panels) else "top"
            yield {"id": p.name, "pattern": p, "graph": g, "meta": {"category": cat}, "error": None}
        return
    if "jsonl" in src:
        paths = src["jsonl"] if isinstance(src["jsonl"], list) else [src["jsonl"]]
        for path in paths:
            path = Path(path)
            files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
            if not path.exists():
                miss(path)
                continue
            for f in files:
                for line in f.read_text().splitlines():
                    if n >= limit:
                        return
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    if src.get("split") and d.get("split") != src["split"]:
                        continue
                    try:
                        p = Pattern.from_json(d["pattern"])
                        g = ConstraintGraph.from_json(d["constraints"]) if d.get("constraints") else None
                        err = None
                    except Exception as e:  # noqa: BLE001
                        p, g, err = None, None, repr(e)
                    n += 1
                    yield {"id": str(d.get("id")), "pattern": p, "graph": g, "error": err,
                           "meta": {k: d.get(k) for k in ("design_id", "body_id", "split", "category") if k in d}}
        return
    if "spec_dir" in src:
        path = Path(src["spec_dir"])
        if not path.exists():
            miss(path)
            return
        for f in sorted(path.rglob("*_specification.json")):
            if n >= limit:
                return
            n += 1
            try:
                yield {"id": _sample_id(f), "pattern": load_garmentcode(f), "graph": None, "meta": {}, "error": None}
            except Exception as e:  # noqa: BLE001
                yield {"id": _sample_id(f), "pattern": None, "graph": None, "meta": {}, "error": repr(e)}
        return
    if "dir" in src:
        path = Path(src["dir"])
        if not path.exists():
            miss(path)
            return
        loader_name = str(src.get("loader", "ours")).lower()
        if loader_name in ("ours", "gslm-lite", "pattern"):
            for f in sorted(path.glob(src.get("glob", "*.pattern.json"))):
                if n >= limit:
                    return
                n += 1
                sid = f.name[: -len(".pattern.json")] if f.name.endswith(".pattern.json") else _sample_id(f)
                try:
                    p = Pattern.load(f)
                    gf = f.with_name(sid + ".constraints.json")
                    g = ConstraintGraph.load(gf) if gf.exists() else None
                    yield {"id": sid, "pattern": p, "graph": g, "meta": {}, "error": None}
                except Exception as e:  # noqa: BLE001
                    yield {"id": sid, "pattern": None, "graph": None, "meta": {}, "error": repr(e)}
            return
        loader = get_loader(loader_name)
        for f in sorted(path.glob(src.get("glob", "*"))):
            if f.name.startswith(".") or n >= limit:
                continue
            n += 1
            try:
                p = loader(f)
                yield {"id": _sample_id(f), "pattern": p, "graph": baseline_graph(p), "meta": {}, "error": None}
            except Exception as e:  # noqa: BLE001 - a parse failure is an outcome (counts as fail), not a crash
                yield {"id": _sample_id(f), "pattern": None, "graph": None, "meta": {}, "error": repr(e)}
        return
    raise ValueError(f"unknown data source {dict(src)}")


def _check(run: _Run, p: Pattern, g: Optional[ConstraintGraph]) -> Dict[str, Any]:
    """SewCheck when available, else the seam-length T2 proxy (labelled)."""
    r, m = run_sewcheck(p, g)
    if r is not None:
        return {"sewcheck": "sewable.check", "spr": spr_from_report(r), "t2": t2_from_report(r), "report": r}
    note = m + " -> T2 seam-length proxy used, SPR not computed"
    if "unavailable" in m and note not in run.messages:
        run.msg(note)
    elif "raised" in m:
        run.msg(m)
    return {"sewcheck": "t2_proxy", "spr": float("nan"), "t2": t2_proxy(p, g), "report": None}


# ==========================================================================================================
# constraint P/R fallback (sewable.gen.metrics.constraint_pr is preferred)
# ==========================================================================================================
def _ckey(c) -> Tuple:
    a = c.args
    if c.type in ("seam_equal", "ease", "gather", "notch_pair"):
        return (c.type, frozenset([tuple(a["a"]), tuple(a["b"])]))
    if c.type == "dart":
        return (c.type, frozenset([tuple(a["leg1"]), tuple(a["leg2"])]))
    if c.type == "mirror":
        return (c.type, frozenset([a["panel_a"], a["panel_b"]]))
    if c.type == "dimension":
        return (c.type, a["quantity"])
    if c.type == "tangent":
        return (c.type, a["panel"], int(a["vertex"]))
    if c.type == "fold":
        return (c.type, a["panel"], int(a["edge"]))
    return (c.type, a.get("panel"))


def constraint_pr_fallback(pred: ConstraintGraph, gt: ConstraintGraph) -> Dict[str, Any]:
    """Per-type and micro precision / recall / F1 on (type, referenced entities) keys; values are not compared."""
    from collections import Counter
    P, G = Counter(_ckey(c) for c in pred.constraints), Counter(_ckey(c) for c in gt.constraints)
    out: Dict[str, Any] = {"per_type": {}}
    for t in sorted({k[0] for k in P} | {k[0] for k in G}):
        p = Counter({k: v for k, v in P.items() if k[0] == t})
        g = Counter({k: v for k, v in G.items() if k[0] == t})
        tp = sum((p & g).values())
        np_, ng = sum(p.values()), sum(g.values())
        pr, rc = (tp / np_ if np_ else float("nan")), (tp / ng if ng else float("nan"))
        out["per_type"][t] = {"tp": tp, "n_pred": np_, "n_gt": ng, "precision": pr, "recall": rc}
    tp = sum((P & G).values())
    np_, ng = sum(P.values()), sum(G.values())
    pr, rc = (tp / np_ if np_ else 0.0), (tp / ng if ng else 0.0)
    out.update({"tp": tp, "n_pred": np_, "n_gt": ng, "precision": pr, "recall": rc,
                "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0})
    return out


# ==========================================================================================================
# E0 spike
# ==========================================================================================================
E0_DEFAULTS = {
    "out_dir": "results/e0", "synthetic": False,
    "harvest": {"n": 200, "consistency_tol_mm": 0.5},
    "gt": {"limit": 5000},
    "pilot": {},
    "arms": [],
    # D-007: GT solved with its harvested graph (move_budget='report'); reported only, never a gate or ground truth
    "gt_projected": {"enabled": True, "limit": 2000},
    # D-001: coverage gate on harvested relations only; D-002: micro + five-type macro recall double gate;
    # D-007: relative census gate (free-form >= min AND >= ratio x GT declared-intent fail fraction, GT n >= gt_min_patterns)
    "gates": {"harvest_seam_coverage": 0.90, "pilot_recall": 0.80, "pilot_macro_recall": 0.60,
              "pilot_macro_types": ["ease", "gather", "mirror", "dart", "dimension"], "pilot_perturbed_weak": 0.40,
              "freeform_plain_gt3_min": 0.10, "freeform_vs_gt_ratio": 3.0, "gt_min_patterns": 2000,
              "gt_plain_gt3_max": 0.02,
              # D-007 point 4, harvest freeze criteria (non-gating block `harvest_freeze` in gates.json)
              # D-017 point 3 freeze criteria (reported, non-gating)
              "freeze_family_b_mm": 5.0, "freeze_b2_max": 0.005, "freeze_coincidence_min": 0.95,
              "freeze_interface_warn_mm": 3.0, "freeze_uncertain_max": 0.01},
}
SEAM_TYPES = ("seam_equal", "ease", "gather")

SLEEVE_WORDS = ("sleeve",)
SLEEVE_EXCLUDE = ("cuff",)


def _is_sleeve_cap(s) -> bool:
    """Sleeve cap / armhole seam: exactly one side on a sleeve panel, cuffs excluded. Panel names come from the
    GarmentCode programs (`right_sleeve_f`, `right_ftorso`, `sl_right_cuff_f`, ...)."""
    names = [str(s.a[0]).lower(), str(s.b[0]).lower()]
    if any(x in n for n in names for x in SLEEVE_EXCLUDE):
        return False
    sl = [any(w in n for w in SLEEVE_WORDS) for n in names]
    return sl[0] != sl[1]


def _constraint_stats(items: List[Dict[str, Any]], tol: float, consistency_fn=None,
                      freeze: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Harvest statistics for E0. Coverage is reported twice (D-001): ``seam_coverage_harvested`` (the gate value: the
    stitch's seam relation has provenance 'harvested') and ``seam_coverage_any`` (any provenance; 1.0 by construction
    when the harvest fills uncovered stitches with derived seam_equal). Also a type x provenance count table and the
    signed sleeve-cap / armhole length differences (D-005, harvest server checklist item 7). ``freeze_criteria``
    holds the D-007 harvest-correctness criteria (:func:`_freeze_criteria`, ``freeze`` = the E0 gates); its
    per-family residual table is returned as ``family_rows``."""
    counts: Dict[str, int] = {}
    by_prov: Dict[str, Dict[str, int]] = {}
    n_st = n_cov = n_cov_h = n_cons = n_eval = 0
    per, sleeve = [], []
    for it in items:
        p, g = it["pattern"], it["graph"]
        if p is None or g is None:
            continue
        for t, k in g.summary().items():
            counts[t] = counts.get(t, 0) + k
        for c in g.constraints:
            row = by_prov.setdefault(c.type, {})
            row[c.provenance] = row.get(c.provenance, 0) + 1
        cov = cov_h = 0
        for s in p.stitches:
            rel = g.seam_relation_for_stitch(s.a, s.b)
            cov += rel is not None
            cov_h += rel is not None and rel.provenance == "harvested"
            if _is_sleeve_cap(s):
                sl, ot = (s.a, s.b) if "sleeve" in str(s.a[0]).lower() else (s.b, s.a)
                try:
                    Ls, Lo = p.edge(sl).length(), p.edge(ot).length()
                except (KeyError, IndexError):
                    continue
                sleeve.append({"id": it["id"], "sleeve_edge": f"{sl[0]}:{sl[1]}", "body_edge": f"{ot[0]}:{ot[1]}",
                               "dL_sleeve_minus_body_mm": Ls - Lo, "ratio": Ls / Lo if Lo else float("nan"),
                               "relation": rel.type if rel else None, "provenance": rel.provenance if rel else None})
        n_st += len(p.stitches)
        n_cov += cov
        n_cov_h += cov_h
        if consistency_fn is not None:
            try:
                res = consistency_fn(p, g, tol_mm=tol)
                # harvest.consistency returns 'all_pass' (reading only 'pass' / 'ok' scored every garment inconsistent)
                ok = bool(res.get("all_pass", res.get("pass", res.get("ok", False))))
                mx = res.get("max_residual_mm")
            except Exception as e:  # noqa: BLE001
                ok, mx = False, f"error {e!r}"
        else:
            r = seam_relation_residuals(p, g)
            mx = max(r.values()) if r else 0.0
            ok = mx <= tol
        n_eval += 1
        n_cons += ok
        per.append({"id": it["id"], "n_stitches": len(p.stitches), "covered": cov, "covered_harvested": cov_h,
                    "consistent": ok, "max_residual_mm": mx, **{f"n_{t}": k for t, k in g.summary().items()}})
    cov_any = n_cov / n_st if n_st else float("nan")
    cov_h_all = n_cov_h / n_st if n_st else float("nan")
    fz, family_rows = _freeze_criteria(items, tol, cov_h_all, {**E0_DEFAULTS["gates"], **(freeze or {})})
    return {"n_patterns": n_eval, "type_counts": counts, "type_provenance_counts": by_prov,
            "type_mean_per_pattern": {t: k / n_eval for t, k in counts.items()} if n_eval else {},
            "seam_coverage_harvested": cov_h_all,
            "seam_coverage_any": cov_any, "seam_coverage": cov_any, "n_stitches": n_st,
            "self_consistency_rate": n_cons / n_eval if n_eval else float("nan"), "freeze_criteria": fz,
            "rows": per, "sleeve_rows": sleeve, "family_rows": family_rows}


def _panel_family(name: Any) -> str:
    """Panel-name family: digits and left_/right_ prefixes removed (`right_sleeve_f` -> `sleeve_f`)."""
    n = re.sub(r"(?:^|(?<=_))(?:left|right)_", "", str(name).lower())
    n = re.sub(r"\d+", "", n)
    return re.sub(r"_+", "_", n).strip("_") or str(name)


def _design_family(meta: Any) -> Dict[str, Any]:
    """GarmentCode design family: `meta['design']['meta'][k]['v']` for k in upper / wb / bottom, None when absent."""
    dm = (meta or {}).get("design") if isinstance(meta, Mapping) else None
    dm = dm.get("meta") if isinstance(dm, Mapping) else None
    out: Dict[str, Any] = {}
    for k in ("upper", "wb", "bottom"):
        v = dm.get(k) if isinstance(dm, Mapping) else None
        out[k] = v.get("v") if isinstance(v, Mapping) else v
    return out


def _reinstantiation(p: Pattern, g: ConstraintGraph) -> Mapping[str, Any]:
    """`meta.reinstantiation` of the graph, else of the pattern ({} when the harvest did not record it)."""
    r = (getattr(g, "meta", None) or {}).get("reinstantiation") or (p.meta or {}).get("reinstantiation")
    return r if isinstance(r, Mapping) else {}


TAXONOMY = ("ok", "A", "A_body", "A_drift", "B1", "program_mismatch_unexplained", "B_unresolved", "B2", "B2_legacy")


EDGE_DRIFT_TOL_MM = 0.5


def _taxon(c: Constraint, r: float, tol: float, a_max: float = 3.0) -> str:
    """Residual taxonomy of one seam relation on the stored geometry (D-013, D-017 revised, D-020). B1: the program's
    proportional factor is resolved through design-parameter lineage (`meta.declared_via`);
    program_mismatch_unexplained: the declaration does not fit, the program's own interfaces mismatch > 3 mm and no
    lineage declares the factor (a property of GCD); B_unresolved: the declaration does not fit and nothing explains
    it (`meta.intent_uncertain`, cause 'residual'; freeze criterion (iv)); uncertain relations whose cause is
    stored-run drift count as A_drift; B2: residual > a_max although the program's own interfaces agree (|program_mismatch_mm| <= 3) AND both edges
    kept their length in the re-run (`meta.edge_drift_mm` <= 0.5) - a label error; A_drift: residual > tol on an edge
    whose stored length drifted from the re-run (stored-run drift); A_body: residual > tol on an interface the program
    itself mismatches without a declared factor (body-derived construction imprecision); A: other residuals up to
    a_max; B2_legacy: residual > a_max otherwise (the earlier B2 definition, reported for comparison); ok: within tol."""
    m = c.meta or {}
    if m.get("declared_via") == "program_geometry":
        return "B1"
    if m.get("program_mismatch_unexplained"):
        return "program_mismatch_unexplained"
    if m.get("intent_uncertain"):
        return "A_drift" if m.get("uncertain_cause") == "stored_run_drift" else "B_unresolved"
    if r <= tol:
        return "ok"
    drift = m.get("edge_drift_mm")
    if drift is not None and float(drift) > EDGE_DRIFT_TOL_MM:
        return "A_drift"
    if m.get("program_factor_unexplained"):
        return "A_body"
    if r <= a_max:
        return "A"
    mm = m.get("program_mismatch_mm")
    if drift is not None and (mm is None or abs(float(mm)) <= 3.0):
        return "B2"
    return "B2_legacy"


def _mirror_residual(p: Pattern, c: Constraint) -> Optional[float]:
    """Max deviation (mm) of panel_b from the reflection of panel_a about the declared axis (`compile.geom`); None when
    a panel is missing (`relation_residual` covers seam relations and darts only)."""
    from sewable.compile.geom import mirror_residual
    try:
        pa, pb = p.panels[c.args["panel_a"]], p.panels[c.args["panel_b"]]
    except KeyError:
        return None
    return float(mirror_residual(pa, pb, c.args["axis"])["max_mm"])


def _pr(inter: int, n_pred: int, n_true: int) -> Tuple[float, float]:
    return (inter / n_pred if n_pred else float("nan")), (inter / n_true if n_true else float("nan"))


def _interface_residual(p: Pattern, rels: List[Constraint]) -> Optional[float]:
    """Stored-geometry counterpart of pygarment's interface check for one stitching rule: |sum len/coeff on side 1 -
    sum len/coeff on side 2| (mm). Coefficients are the interface ruffles recorded in `meta.ruffle` (1 when absent);
    the harvest put the int2 edge first when the declared pair ratio (r1/r2 times any lineage factor) was below 1."""
    l1 = l2 = 0.0
    for c in rels:
        m = c.meta or {}
        r1, r2 = (m.get("ruffle") or [1.0, 1.0])[:2]
        rf = float(r1) / float(r2) * float(m.get("program_factor") or 1.0)
        a_on_1 = not (abs(rf - 1.0) > 1e-6 and rf < 1.0)
        try:
            la, lb = p.edge(tuple(c.args["a"])).length(), p.edge(tuple(c.args["b"])).length()
        except (KeyError, IndexError):
            return None
        e1, e2 = (la, lb) if a_on_1 else (lb, la)
        l1 += e1 / float(r1)
        l2 += e2 / float(r2)
    return abs(l1 - l2)


def _freeze_criteria(items: List[Dict[str, Any]], tol: float, coverage: float,
                     G: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Harvest correctness for the freeze (D-017 point 3, replacing D-007 point 4; reported, never an E0 gate):

    (1) harvested seam coverage >= ``harvest_seam_coverage``;
    (2) B2 share < ``freeze_b2_max`` (0.5 %): seam relations with residual > 3 mm although the program's interfaces
        agree (|program_mismatch_mm| <= 3) and both edges kept their length in the re-run (edge_drift_mm <= 0.5), i.e.
        label errors (`_taxon`); the earlier "> 5 mm" share and the legacy B2 are reported for comparison;
    (3) like-for-like warning coincidence on re-instantiation-matched garments, per stitching rule and excluding rules
        with a B2 relation: our interface residual on the stored geometry > 3 mm (`_interface_residual`) vs pygarment's
        own warning (|program_mismatch_mm| > 3 mm); precision and recall >= ``freeze_coincidence_min``;
    (4) intent_uncertain share of seam relations < ``freeze_uncertain_max`` (1 %).
    Family A (with the A_body / A_drift subclasses) is reported per garment family and seam role, without threshold."""
    b_mm = float(G["freeze_family_b_mm"])
    warn = float(G.get("freeze_interface_warn_mm", 3.0))
    n_rel = n_b = n_matched = n_legacy = 0       # n_legacy: D-013 B2 (residual > 3 mm, not B1 / uncertain)
    per_type: Dict[str, List[int]] = {}
    fam: Dict[Tuple, Dict[str, Any]] = {}
    taxa: Dict[str, int] = {t: 0 for t in TAXONOMY}
    b1_residual: List[float] = []
    mirror_asym = n_mirror = 0
    tp = fp = fn = n_rules = n_rules_b2 = n_rules_noinfo = 0
    for it in items:
        p, g = it["pattern"], it["graph"]
        if p is None or g is None:
            continue
        matched = bool(_reinstantiation(p, g).get("match"))
        n_matched += matched
        dfam = _design_family(p.meta)
        rules: Dict[Any, List[Constraint]] = {}
        b2_rules: set = set()
        for c in g.constraints:
            if c.type == "mirror":    # D-011: mirror residual = stored left/right asymmetry (family A), not a label test
                rm = _mirror_residual(p, c)
                if rm is not None and np.isfinite(rm):
                    n_mirror += 1
                    mirror_asym += rm > tol
            if c.type not in SEAM_TYPES:
                continue
            r = relation_residual(p, c)
            n_rel += 1
            n_b += r > b_mm
            pt = per_type.setdefault(c.type, [0, 0])
            pt[0] += 1
            pt[1] += r <= tol
            pf = "|".join(sorted({_panel_family(c.args["a"][0]), _panel_family(c.args["b"][0])}))
            fr = fam.setdefault((dfam["upper"], dfam["wb"], dfam["bottom"], pf),
                                {"n": 0, "res": [], **{f"n_{t}": 0 for t in TAXONOMY}})
            fr["n"] += 1
            tx = _taxon(c, r, tol)
            taxa[tx] += 1
            fr[f"n_{tx}"] += 1
            if tx == "B1":
                b1_residual.append(r)
            n_legacy += r > 3.0 and tx not in ("B1", "B_unresolved")
            if r > tol:
                fr["res"].append(r)
            seq = (c.meta or {}).get("rule_seq")
            if matched and seq is not None:
                rules.setdefault(seq, []).append(c)
                if tx == "B2":
                    b2_rules.add(seq)
        for seq, rels in rules.items():
            if seq in b2_rules:
                n_rules_b2 += 1
                continue
            mm = (rels[0].meta or {}).get("program_mismatch_mm")
            ir = _interface_residual(p, rels)
            if mm is None or ir is None:
                n_rules_noinfo += 1
                continue
            n_rules += 1
            ours, prog = ir > warn, abs(float(mm)) > warn
            tp += ours and prog
            fp += prog and not ours
            fn += ours and not prog
    prec, rec = _pr(tp, tp + fp, tp + fn)
    cmin = float(G["freeze_coincidence_min"])
    share = lambda k: taxa[k] / n_rel if n_rel else float("nan")

    def crit(values: Sequence[float], ok: bool) -> str:
        return "unknown" if not all(np.isfinite(v) for v in values) else ("met" if ok else "not-met")

    b2, unc = share("B2"), share("B_unresolved")
    c1 = {"value": coverage, "threshold": G["harvest_seam_coverage"],
          "status": crit([coverage], coverage >= G["harvest_seam_coverage"])}
    c2 = {"value": b2, "threshold": G["freeze_b2_max"], "n_b2": taxa["B2"], "n_relations": n_rel,
          "b2_legacy_share": n_legacy / n_rel if n_rel else float("nan"),
          "share_residual_gt_mm": {f"{b_mm:g}": n_b / n_rel if n_rel else float("nan")},
          "status": crit([b2], b2 < G["freeze_b2_max"])}
    c3 = {"precision": prec, "recall": rec, "threshold": cmin, "interface_warn_mm": warn, "unit": "stitching rule",
          "n_rules": n_rules, "n_rules_excluded_b2": n_rules_b2, "n_rules_without_info": n_rules_noinfo,
          "tp": tp, "fp": fp, "fn": fn, "n_matched_garments": n_matched,
          "status": crit([prec, rec], prec >= cmin and rec >= cmin)}
    c4 = {"value": unc, "threshold": G["freeze_uncertain_max"], "n_uncertain": taxa["B_unresolved"],
          "status": crit([unc], unc < G["freeze_uncertain_max"])}
    sts = [c1["status"], c2["status"], c3["status"], c4["status"]]
    status = "unknown" if "unknown" in sts else ("met" if all(x == "met" for x in sts) else "not-met")
    rk, bk = f"n_residual_gt_{tol:g}mm", f"n_residual_gt_{b_mm:g}mm"
    family_rows = [{"upper": k[0], "wb": k[1], "bottom": k[2], "panel_family": k[3], "n_relations": v["n"],
                    rk: len(v["res"]), bk: sum(1 for x in v["res"] if x > b_mm),
                    "median_residual_mm": float(np.median(v["res"])) if v["res"] else float("nan"),
                    "max_residual_mm": float(max(v["res"])) if v["res"] else float("nan"),
                    **{f"n_{t}": v[f"n_{t}"] for t in TAXONOMY}}
                   for k, v in sorted(fam.items(), key=lambda kv: (-len(kv[1]["res"]), str(kv[0])))]
    return {"status": status, "gating": False, "decision": "D-017 point 3", "coverage_harvested": c1,
            "b2_share": c2, "warning_coincidence": c3, "uncertain_share": c4,
            "taxonomy": {"counts": taxa, "n_relations": n_rel, "shares": {t: share(t) for t in taxa},
                         "b1_residual_p95_mm": float(np.percentile(b1_residual, 95)) if b1_residual else float("nan"),
                         "b1_frac_residual_le_tol": (float(np.mean(np.asarray(b1_residual) <= tol))
                                                     if b1_residual else float("nan")),
                         "mirror_asymmetry": {"n_mirror": n_mirror, "n_gt_tol": mirror_asym},
                         "rule": _taxon.__doc__.split("(D-013, D-017 revised, D-020).")[1].strip()},
            "per_type_pass_rate": {t: {"n": v[0], f"pass_{tol:g}mm": v[1] / v[0] if v[0] else float("nan")}
                                   for t, v in sorted(per_type.items())},
            "n_family_a_groups": sum(1 for r in family_rows if r[rk])}, family_rows


def batch_unit_check(items: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """D-019 point 2 for E0 inputs: per input directory (the pattern's GCD `meta.batch`, else '-'), the median over
    garments of the per-garment median panel extent, with bounds, status and the D-019 point 3 tail count."""
    groups: Dict[str, List[float]] = {}
    for it in items:
        p = it.get("pattern")
        if p is None or not p.panels:
            continue
        groups.setdefault(str((p.meta or {}).get("batch") or "-"), []).append(median_extent(p.panels))
    return {k: {**batch_median_extent(v), "n_extent_tail": sum(map(is_extent_tail, v))} for k, v in sorted(groups.items())}


def _raise_on_unit_failure(checks: Mapping[str, Mapping[str, Any]], what: str) -> None:
    failed = {b: r for b, r in checks.items() if r["status"] == "fail"}
    if failed:
        raise UnitError(f"E0 {what}: batch unit check failed for {sorted(failed)} ("
                        + "; ".join(f"{b} median {r['median_of_medians_mm']} mm" for b, r in sorted(failed.items()))
                        + f", bounds {next(iter(failed.values()))['bounds_mm']} mm; D-019)")


def _synthetic_harvest(n: int, backend: str) -> List[Dict[str, Any]]:
    """Synthetic harvest stand-ins for the smoke test. 'stitch': stitch-derived graphs (legacy stand-in);
    'none': the no-pygarment fallback (provenance 'derived'; D-001 check: harvested coverage 0);
    'fake': FakePygarment hooks (the real harvest code path on the stub)."""
    if backend == "stitch":
        return list(iter_patterns({"synthetic": {"n": n, "seed": 0}}))
    from sewable.harvest.reinstantiate import fallback_graph, harvest_design
    from sewable.harvest.stub import FakePygarment, sample_body, sample_design
    rng = np.random.default_rng(0)
    kinds = ("shirt", "gathered_skirt", "dart_skirt")
    out = []
    for i in range(n):
        design, body = sample_design(kinds[i % len(kinds)], rng), sample_body(rng)
        p, g = harvest_design(design, body, pygarment=FakePygarment(), name=f"syn{i:03d}")
        if backend == "none":
            for s in p.stitches:   # the fallback only sees the stored spec: no program intent on the stitches
                s.type = "unknown"
            g = fallback_graph(p, design)
        out.append({"id": p.name, "pattern": p, "graph": g, "meta": {}, "error": None})
    return out


def _pooled_pr(pairs: List[Tuple[ConstraintGraph, ConstraintGraph]], pr_fn, macro_types: Sequence[str]) -> Dict[str, Any]:
    """Pool per-sample constraint P/R into micro counts (sum tp / sum n) per type and overall, plus the D-002 macro
    recall over ``macro_types`` (a type without ground truth is listed as nan and left out of the mean)."""
    tot: Dict[str, List[float]] = {}
    per_sample = []
    for pg, gg in pairs:
        r = pr_fn(pg, gg)
        for t, v in (r.get("per_type") or {}).items():
            acc = tot.setdefault(t, [0.0, 0.0, 0.0])
            acc[0] += float(v.get("tp", 0))
            acc[1] += float(v.get("n_pred", 0))
            acc[2] += float(v.get("n_gt", 0))
        o = r.get("overall", r) if isinstance(r.get("overall"), Mapping) else r
        per_sample.append(float(o["recall"]) if o.get("recall") is not None else float("nan"))
    per_type = {t: {"tp": a[0], "n_pred": a[1], "n_gt": a[2], "precision": a[0] / a[1] if a[1] else float("nan"),
                    "recall": a[0] / a[2] if a[2] else float("nan")} for t, a in sorted(tot.items())}
    TP, NP, NG = (sum(a[i] for a in tot.values()) for i in range(3))
    macro = {t: per_type.get(t, {}).get("recall", float("nan")) for t in macro_types}
    fin = [v for v in macro.values() if np.isfinite(v)]
    return {"n": len(pairs), "precision": TP / NP if NP else float("nan"), "recall": TP / NG if NG else float("nan"),
            "recall_sample_mean": float(np.nanmean(per_sample)) if per_sample else float("nan"),
            "macro_recall": float(np.mean(fin)) if fin else float("nan"), "macro_recall_per_type": macro,
            "per_type": per_type}


def _sleeve_summary(rows: List[Dict[str, Any]], png: Optional[Path] = None) -> Dict[str, Any]:
    """Distribution of signed sleeve-cap minus armhole length per seam relation type (D-005). A sleeve cap labelled
    seam_equal with a systematically positive difference means the program's ease was not harvested."""
    out: Dict[str, Any] = {"n": len(rows)}
    by: Dict[str, List[float]] = {}
    for r in rows:
        by.setdefault(f"{r['relation']}/{r['provenance']}", []).append(float(r["dL_sleeve_minus_body_mm"]))
    for k, v in sorted(by.items()):
        a = np.asarray(v)
        out[k] = {"n": int(a.size), "median_mm": float(np.median(a)), "p05_mm": float(np.percentile(a, 5)),
                  "p95_mm": float(np.percentile(a, 95)), "frac_abs_gt_1mm": float(np.mean(np.abs(a) > 1.0)),
                  "frac_abs_gt_3mm": float(np.mean(np.abs(a) > 3.0))}
    if png is not None and rows:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 3.5))
            for k, v in sorted(by.items()):
                ax.hist(v, bins=40, alpha=0.6, label=f"{k} (n={len(v)})")
            ax.set_xlabel("sleeve-side minus body-side seam length (mm)")
            ax.set_ylabel("seams")
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(png, dpi=120)
            plt.close(fig)
        except ImportError:
            pass
    return out


def _trivial_prediction(p: Pattern) -> ConstraintGraph:
    """D-002 floor: every stitch labelled seam_equal (declared intent erased first), provenance 'predicted' so that
    constraint_pr scores it like a model output (derived constraints are excluded from scoring)."""
    q = p.copy()
    for s in q.stitches:
        s.type = "unknown"
    return seam_relations_from_stitches(q, provenance="predicted")


def _constrained_arm(arm: Mapping[str, Any]) -> bool:
    """Arm whose outputs declare their own seam relations (our generator): D-026 schema rejection applies. Free-form
    arms (default) get intent by transfer instead. Config: ``constrained: true``, or ``freeform: false``."""
    return bool(arm.get("constrained", not arm.get("freeform", True)))


def _rows_for_item(rows: List[Dict[str, Any]], sid: str) -> List[Dict[str, Any]]:
    """E0 census rows keyed by the sample id: `pattern.name` is the design id, so the default-body and random-body
    garments of one design would collapse into one pattern. The design id is kept in the `design` column."""
    for r in rows:
        r["design"], r["pattern"] = r.get("pattern"), sid
    return rows


def _gt_projected(run: _Run, gt_items: List[Dict[str, Any]], pc: Mapping[str, Any]) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """D-007 GT-projected arm (reported only, never ground truth, never a gate): every GT item with a (harvested)
    graph is solved with `SolverConfig(move_budget='report')`; per pattern: acceptance (`solver.accepted`), the seam
    census of the projected pattern under the same rules (fail fraction, expected 0) and
    `displacement_stats(result, original=pattern)`. Returns (summary or None, per-pattern rows, census rows)."""
    if not pc.get("enabled", True):
        run.msg("gt_projected: disabled in config")
        return None, [], []
    todo = [it for it in gt_items if it["pattern"] is not None and it["graph"] is not None][: int(pc.get("limit") or 10 ** 9)]
    if not todo:
        run.msg("gt_projected: no GT item carries a harvested graph; arm skipped")
        return None, [], []
    solver = run.late("sewable.solver")
    if solver is None:
        run.msg("gt_projected: sewable.solver unavailable; arm skipped")
        return None, [], []
    scfg = solver.SolverConfig(move_budget="report")
    per: List[Dict[str, Any]] = []
    crows: List[Dict[str, Any]] = []
    for it in todo:
        sid, p, g = str(it["id"]), it["pattern"], it["graph"]
        t0 = time.time()
        try:
            res = solver.solve(p, g, scfg)
        except Exception as e:  # noqa: BLE001 - a solver crash on one pattern is an outcome, not a batch abort
            per.append({"id": sid, "accepted": False, "reason": f"error {e.__class__.__name__}: {e}"})
            continue
        ok = bool(solver.accepted(res))
        d = solver.displacement_stats(res, original=p)
        rows = _rows_for_item(seam_rows(res.pattern, g, "gt_projected"), sid)
        for r in rows:
            r["accepted"] = ok
        crows += rows
        dc = [r for r in rows if r.get("intent_source") == "declared"]
        per.append({"id": sid, "accepted": ok, "reason": res.reason, "converged": bool(res.converged),
                    "exceeded_move_budget": bool(getattr(res, "exceeded_move_budget", False)), "n_seams": len(rows),
                    "n_fail": sum(r["status"] == "fail" for r in rows), "n_declared": len(dc),
                    "n_fail_declared": sum(r["status"] == "fail" for r in dc),
                    **{f"disp_{k}": v for k, v in d.items()}, "runtime_s": round(time.time() - t0, 4)})
    solved = [r for r in per if "disp_n" in r]
    acc = [r for r in per if r["accepted"]]
    disp = [r for r in solved if r["disp_n"]]
    summ = census_summary(crows)
    summ.update({"report_only": True, "freeform": False, "decision": "D-007 point 3", "n": len(per),
                 "n_solver_error": len(per) - len(solved), "n_accepted": len(acc),
                 "acceptance_rate": len(acc) / len(per) if per else float("nan"),
                 "frac_fail_all": float(np.mean([r["status"] == "fail" for r in crows])) if crows else float("nan"),
                 "frac_fail_declared_accepted": (lambda dc: float(np.mean([r["status"] == "fail" for r in dc])) if dc else float("nan"))(
                     [r for r in crows if r["accepted"] and r.get("intent_source") == "declared"]),
                 "displacement": {"median_of_median_mm": float(np.median([r["disp_median_mm"] for r in disp])) if disp else float("nan"),
                                  "p95_of_p95_mm": float(np.percentile([r["disp_p95_mm"] for r in disp], 95)) if disp else float("nan"),
                                  "max_mm": float(max(r["disp_max_mm"] for r in disp)) if disp else float("nan"),
                                  "n_patterns": len(disp)},
                 "reasons": {k: sum(1 for r in per if r["reason"] == k) for k in sorted({r["reason"] for r in per})}})
    return summ, per, crows


def run_e0_spike(cfg: CfgLike = None) -> Dict[str, Any]:
    """E0 (weeks 1–2, go/no-go): harvest coverage + self-consistency, constraint-prediction pilot P/R, seam census
    on ground truth and on free-form generators' outputs; evaluates the three go criteria."""
    c = load_config(cfg, E0_DEFAULTS)
    run = _Run("e0", c)
    tol = float(c["harvest"].get("consistency_tol_mm", 0.5))

    # ---- 1. harvesting --------------------------------------------------------------------------------
    harvest_items: List[Dict[str, Any]] = []
    if c.get("synthetic"):
        sb = str(c["harvest"].get("synthetic_backend", "fake"))
        harvest_items = _synthetic_harvest(int(c["harvest"].get("n", 20)), sb)
        run.msg(f"synthetic mode: harvest stand-ins from backend '{sb}', smoke test only")
        cons_fn = run.late("sewable.harvest.consistency", "check_consistency") if sb != "stitch" else None
    else:
        hsrc = c["harvest"].get("source")
        harvest_design = run.late("sewable.harvest.reinstantiate", "harvest_design") if c["harvest"].get("designs_dir") else None
        cons_fn = run.late("sewable.harvest.consistency", "check_consistency")
        if hsrc:  # already harvested shards / graphs
            harvest_items = list(iter_patterns(hsrc, run))
        elif harvest_design is not None:
            harvest_items = _harvest_designs(run, harvest_design, c["harvest"])
        else:
            run.msg("harvest: neither harvest.source (shards) nor harvest.designs_dir + sewable.harvest available; skipped")
    units = {"harvest": batch_unit_check(harvest_items)} if not c.get("synthetic") else {}
    if units:
        _raise_on_unit_failure(units["harvest"], "harvest source")
    cstats = _constraint_stats(harvest_items, tol, cons_fn, c["gates"])
    cstats["batch_unit_check"] = units.get("harvest")
    rep.write_csv(run.out / "harvest_per_pattern.csv", cstats.pop("rows"))
    rep.write_csv(run.out / "family_a_table.csv", cstats.pop("family_rows"))
    sleeve_rows = cstats.pop("sleeve_rows")
    rep.write_csv(run.out / "sleeve_cap_residuals.csv", sleeve_rows)
    cstats["sleeve_cap"] = _sleeve_summary(sleeve_rows, run.out / "sleeve_cap_residuals.png")
    rep.write_json(run.out / "constraint_stats.json", cstats)

    # ---- 2. pilot constraint prediction ---------------------------------------------------------------
    pilot = None
    pc = {} if c.get("synthetic") else (c.get("pilot") or {})
    macro_types = list(c["gates"].get("pilot_macro_types") or E0_DEFAULTS["gates"]["pilot_macro_types"])
    if pc.get("pred") and pc.get("gt"):
        pr_fn = run.late("sewable.gen.metrics", "constraint_pr") or constraint_pr_fallback
        preds = {it["id"]: it for it in iter_patterns(pc["pred"], run)}
        gts = {it["id"]: it for it in iter_patterns(pc["gt"], run)} if preds else {}
        if not preds:
            run.msg("pilot: no predictions loaded; recall gate unknown (not scored as recall 0)")
        gts = {k: g for k, g in gts.items() if g["graph"] is not None}
        rows, pairs, floor_pairs = [], [], []
        for k, g in gts.items():
            pg = preds.get(k, {}).get("graph") or ConstraintGraph()
            pairs.append((pg, g["graph"]))
            if g["pattern"] is not None:
                floor_pairs.append((_trivial_prediction(g["pattern"]), g["graph"]))
            r = pr_fn(pg, g["graph"])
            r = r.get("overall", r) if isinstance(r.get("overall"), Mapping) else r   # gen.metrics nests micro under 'overall'
            rows.append({"id": k, **{m: float(r[m]) if r.get(m) is not None else float("nan") for m in ("precision", "recall", "f1")}})
        if rows:
            pilot = _pooled_pr(pairs, pr_fn, macro_types)
            pilot["trivial_floor"] = _pooled_pr(floor_pairs, pr_fn, macro_types) if floor_pairs else None
            # D-026: schema rejection rate and graded rate of the constrained predictions, one denominator (report only)
            pilot["schema_rejection"] = rejection_census(list(preds.values()), "pilot_clean")[0]
            rep.write_csv(run.out / "pilot_pr.csv", rows)
            rep.write_csv(run.out / "pilot_pr_per_type.csv", [
                {"condition": cond, "type": t, **v} for cond, res in (("clean", pilot), ("trivial_floor", pilot["trivial_floor"]))
                if res for t, v in res["per_type"].items()])
            # D-002 perturbed-geometry condition: same GT, predictions of the LoRA trained/tested on perturbed inputs
            if pc.get("perturbed_pred"):
                pp = {it["id"]: it for it in iter_patterns(pc["perturbed_pred"], run)}
                if pp:
                    pilot["perturbed"] = _pooled_pr([(pp.get(k, {}).get("graph") or ConstraintGraph(), g["graph"])
                                                     for k, g in gts.items()], pr_fn, macro_types)
                    pilot["perturbed"]["schema_rejection"] = rejection_census(list(pp.values()), "pilot_perturbed")[0]
                else:
                    run.msg("pilot: perturbed_pred given but empty; perturbed condition not scored")
    else:
        run.msg("pilot: no pilot.pred / pilot.gt predictions given (4B fine-tune runs on the cluster); recall gate unknown")

    # ---- 3. seam census -------------------------------------------------------------------------------
    census_rows: List[Dict[str, Any]] = []
    summaries: Dict[str, Dict[str, Any]] = {}
    gt_src = {"synthetic": {"n": int(c["gt"].get("n", 30)), "seed": 1}} if c.get("synthetic") else c.get("gt_source") or (
        {k: v for k, v in c["gt"].items() if k in ("jsonl", "spec_dir", "dir", "loader", "limit", "split", "glob")} or None)
    gt_items = list(iter_patterns(gt_src, run)) if gt_src else []
    if not gt_items:
        run.msg("census: no ground-truth source")
    elif not c.get("synthetic"):
        units["ground_truth"] = batch_unit_check(gt_items)
        _raise_on_unit_failure(units["ground_truth"], "ground-truth source")
    rows = [r for it in gt_items if it["pattern"] is not None
            for r in _rows_for_item(seam_rows(it["pattern"], it["graph"], "ground_truth"), str(it["id"]))]
    census_rows += rows
    summaries["ground_truth"] = census_summary(rows)
    if gt_items and not np.isfinite(summaries["ground_truth"].get("frac_fail_declared", float("nan"))):
        run.msg("census: no GT seam carries declared intent (spec_dir GT has no graph); D-007 needs the harvested "
                "pattern + graph pairs as GT source, census gate unknown")
    arms = [] if c.get("synthetic") else list(c.get("arms") or [])
    # D-003: free-form outputs borrow the declared intent of the matched GT seam. GT with declared intent = harvested
    # graphs (by sample id, else design id), else GT items that carry a graph.
    gt_lookup: Dict[str, Tuple[Pattern, ConstraintGraph]] = {}
    for it in list(gt_items) + list(harvest_items):
        if it["pattern"] is not None and it["graph"] is not None:
            gt_lookup[str(it["id"])] = (it["pattern"], it["graph"])
            # baseline outputs are named by design id; harvested ids are <batch>__<body_folder>__<design_id> (D-012)
            did = (it["pattern"].meta or {}).get("design_id") or str(it["id"]).split("__")[0]
            gt_lookup.setdefault(str(did), (it["pattern"], it["graph"]))

    def transferred_rows(pred: Pattern, sid: str, name: str) -> List[Dict[str, Any]]:
        ref = gt_lookup.get(sid) or gt_lookup.get(sid.split("__")[-1]) or gt_lookup.get(sid.split("__")[0])
        if ref is None:   # no GT counterpart: every seam stays unverifiable (intent_missing)
            return _rows_for_item(seam_rows(pred, baseline_graph(pred), name), sid)
        g, _info = intent_transfer(pred, ref[0], ref[1])
        return _rows_for_item(seam_rows(pred, g, name), sid)

    if c.get("synthetic"):
        from .fixtures import perturb_pattern
        for sigma in (1.0, 3.0):
            name = f"freeform_synthetic_sigma{sigma:g}"
            rows = []
            for i, it in enumerate(gt_items):
                q = perturb_pattern(it["pattern"], sigma, seed=i)
                for s in q.stitches:   # a baseline declares no intent
                    s.type = "unknown"
                rows += transferred_rows(q, str(it["id"]), name)
            census_rows += rows
            summaries[name] = census_summary(rows)
            summaries[name]["freeform"] = True
    for arm in arms:
        items = list(iter_patterns(arm, run))
        if not items:
            run.msg(f"census arm {arm['name']}: no outputs found, arm skipped")
            continue
        if _constrained_arm(arm):   # D-026: own declarations, schema rejections counted, never graded as plain
            rsum, rows = rejection_census(items, arm["name"])
            census_rows += rows
            summaries[arm["name"]] = {**census_summary(rows), "schema_rejection": {k: v for k, v in rsum.items() if k != "graded_census"}}
        else:
            rows = [r for it in items if it["pattern"] is not None for r in transferred_rows(it["pattern"], str(it["id"]), arm["name"])]
            census_rows += rows
            summaries[arm["name"]] = census_summary(rows)
        summaries[arm["name"]]["freeform"] = bool(arm.get("freeform", True))
        summaries[arm["name"]]["n_parse_fail"] = sum(1 for it in items if it["pattern"] is None)
    # D-007 point 3: GT-projected arm (report only; kept out of every gate)
    proj, proj_rows, proj_census = _gt_projected(run, gt_items, c.get("gt_projected") or {})
    if proj is not None:
        census_rows += proj_census
        summaries["gt_projected"] = proj
        rep.write_csv(run.out / "gt_projected.csv", proj_rows)
    rep.write_csv(run.out / "seam_census.csv", census_rows)
    rep.write_json(run.out / "census_summary.json", summaries)

    # ---- 4. gates -------------------------------------------------------------------------------------
    G = c["gates"]
    gates = {}
    cov = cstats["seam_coverage_harvested"]
    gates["harvest_seam_coverage"] = {"value": cov, "threshold": G["harvest_seam_coverage"],
                                      "seam_coverage_any": cstats["seam_coverage_any"], "basis": "harvested provenance (D-001)",
                                      "status": "unknown" if not np.isfinite(cov) else ("go" if cov >= G["harvest_seam_coverage"] else "no-go")}
    # D-002: GO needs micro recall AND five-type macro recall on the clean condition; perturbed macro < weak -> weak go
    rc = pilot["recall"] if pilot else float("nan")
    mrc = pilot["macro_recall"] if pilot else float("nan")
    if not (np.isfinite(rc) and np.isfinite(mrc)):
        st = "unknown"
    else:
        st = "go" if (rc >= G["pilot_recall"] and mrc >= G["pilot_macro_recall"]) else "no-go"
    prc = (pilot or {}).get("perturbed", {}).get("macro_recall", float("nan"))
    if st == "go" and np.isfinite(prc) and prc < G["pilot_perturbed_weak"]:
        st = "weak-go"
    gates["pilot_recall"] = {"value": rc, "threshold": G["pilot_recall"], "macro_recall": mrc,
                             "macro_threshold": G["pilot_macro_recall"], "macro_types": macro_types,
                             "macro_recall_per_type": (pilot or {}).get("macro_recall_per_type"),
                             "trivial_floor_recall": ((pilot or {}).get("trivial_floor") or {}).get("recall"),
                             "perturbed_macro_recall": prc, "perturbed_weak_threshold": G["pilot_perturbed_weak"],
                             "status": st}
    # D-007: relative census gate. Free-form value = D-003 number 2 (fail fraction among seams whose intent was
    # transferred from the matched GT seam); GT value = fail fraction among GT seams judged by their declared
    # (harvested) intent, same CONVENTIONS §4 rule. The absolute GT plain > 3 mm limit is reported, never a no-go.
    gsum = summaries["ground_truth"]
    gt3 = gsum.get("frac_plain_gt_3mm", float("nan"))
    gt_fail = gsum.get("frac_fail_declared", float("nan"))
    gt_n = int(gsum.get("n_patterns", 0))
    ff = {k: v.get("frac_fail_transferred", float("nan")) for k, v in summaries.items() if v.get("freeform")}
    ff_ok = {k: v for k, v in ff.items() if np.isfinite(v)}
    ratio, ff_min, n_min = float(G["freeform_vs_gt_ratio"]), float(G["freeform_plain_gt3_min"]), int(G["gt_min_patterns"])
    passing = sorted(k for k, v in ff_ok.items() if np.isfinite(gt_fail) and v >= ff_min and v >= ratio * gt_fail)
    note = ""
    if gt_n < n_min:
        st, note = "unknown", f"GT census has {gt_n} patterns < gt_min_patterns {n_min}: gate not judged (D-007)"
    elif not np.isfinite(gt_fail):
        st, note = "unknown", "no GT seam with declared intent: GT fail fraction undefined"
    elif not ff_ok:
        st, note = "unknown", "no free-form arm with a transferred-intent value"
    else:
        st = "go" if passing else "no-go"
    if note:
        run.msg(f"seam_census gate: {note}")
    gates["seam_census"] = {"value": max(ff_ok.values()) if ff_ok else float("nan"), "status": st, "note": note,
                            "gt_frac_fail_declared": gt_fail, "gt_n_patterns": gt_n, "gt_min_patterns": n_min,
                            "freeform_frac_fail_transferred": ff, "freeform_min": ff_min, "freeform_vs_gt_ratio": ratio,
                            "required_freeform_value": max(ff_min, ratio * gt_fail) if np.isfinite(gt_fail) else float("nan"),
                            "passing_arms": passing,
                            "gt_frac_plain_gt3": gt3, "gt_plain_gt3_reported": G["gt_plain_gt3_max"],
                            "gt_exceeds_reported_max": bool(np.isfinite(gt3) and gt3 >= G["gt_plain_gt3_max"]),
                            "freeform_frac_plain_gt3_all_plain": {k: v.get("frac_plain_gt_3mm") for k, v in summaries.items() if v.get("freeform")},
                            "freeform_frac_unverifiable": {k: v.get("frac_unverifiable") for k, v in summaries.items() if v.get("freeform")},
                            "freeform_frac_unexplainable": {k: v.get("frac_unexplainable") for k, v in summaries.items() if v.get("freeform")},
                            "rule": (f"GO when some free-form arm's transferred-intent fail fraction >= {ff_min:g} AND >= "
                                     f"{ratio:g} x the GT fail fraction among seams judged by declared intent (CONVENTIONS §4: "
                                     f"plain > 3 mm, ease / gather out of range), on >= {n_min} GT patterns (else unknown); "
                                     f"GT plain > 3 mm vs {G['gt_plain_gt3_max']:g} reported only, never a no-go (D-003, D-004, D-007)")}
    sts = [g["status"] for g in gates.values() if g.get("gating", True)]
    if "no-go" in sts:
        overall = "no-go"
    elif all(s in ("go", "weak-go") for s in sts):
        overall = "weak-go" if "weak-go" in sts else "go"   # weak go: 8B training must use the perturbed curriculum
    else:
        overall = "incomplete"
    gates["overall"] = overall
    # D-007 point 4: harvest-correctness criteria for the freeze, reported next to the gates, never gating
    gates["harvest_freeze"] = cstats["freeze_criteria"]
    rep.write_json(run.out / "gates.json", gates)
    rep.write_json(run.out / "batch_unit_check.json", units)

    csum_rows = [{"source": k, **{kk: v.get(kk) for kk in ("n_patterns", "n_seams", "n_plain", "frac_plain_gt_1mm",
                                                           "frac_plain_gt_3mm", "frac_fail_declared", "frac_fail_transferred", "frac_unverifiable", "frac_unexplainable", "dL_median_mm", "dL_p95_mm", "dL_max_mm",
                                                           "frac_intent_missing")}} for k, v in summaries.items()]
    gate_rows = [{"gate": k, "status": v["status"], "value": v.get("value", v.get("gt_frac_plain_gt3")),
                  "threshold": v.get("threshold", v.get("rule"))} for k, v in gates.items() if isinstance(v, dict)]
    return run.finish("E0 spike (go/no-go)", [
        ("Gates", gate_rows), ("Overall", f"**{overall}**" + (" (synthetic smoke test, not a decision)" if c.get("synthetic") else "")),
        ("Harvest constraint statistics", {k: v for k, v in cstats.items()}),
        ("Pilot constraint prediction", pilot or "not run"),
        ("Seam census (plain seams |ΔL|)", csum_rows),
        ("GT-projected arm (report only, D-007)", {k: v for k, v in (proj or {}).items()
                                                    if k in ("n", "n_accepted", "acceptance_rate", "frac_fail_declared",
                                                             "frac_fail_all", "displacement", "reasons")} or "not run")],
        {"gates": gates, "constraint_stats": cstats, "census": summaries, "pilot": pilot, "gt_projected": proj})


def _harvest_designs(run: _Run, harvest_design, hc: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Re-instantiate GarmentCodeData designs. Expected layout (VERIFY against the GCD release): one folder per
    sample holding ``design_params.yaml`` (or ``*design_params*.yaml``) and ``body_measurements.yaml``."""
    import yaml
    root = Path(hc["designs_dir"])
    if not root.exists():
        run.msg(f"harvest.designs_dir not found: {root}")
        return []
    out = []
    folders = sorted(p for p in root.iterdir() if p.is_dir())[: int(hc.get("n", 200))]
    for f in folders:
        dp = next(iter(sorted(f.glob("*design_params*.yaml"))), None)
        bp = next(iter(sorted(f.glob("*body_measurements*.yaml"))), None)
        if dp is None:
            out.append({"id": f.name, "pattern": None, "graph": None, "meta": {}, "error": "no design params"})
            continue
        try:
            design = yaml.safe_load(dp.read_text())
            body = yaml.safe_load(bp.read_text()) if bp else {}
            p, g = harvest_design(design, body)
            out.append({"id": f.name, "pattern": p, "graph": g, "meta": {}, "error": None})
        except Exception as e:  # noqa: BLE001
            out.append({"id": f.name, "pattern": None, "graph": None, "meta": {}, "error": repr(e)})
    n_err = sum(1 for o in out if o["error"])
    if n_err:
        run.msg(f"harvest: {n_err}/{len(out)} designs failed to re-instantiate")
    return out


# ==========================================================================================================
# E1 main comparison
# ==========================================================================================================
E1_DEFAULTS = {"out_dir": "results/e1", "gt": None, "arms": [], "primary": {"treatment": "ours", "control": "base", "endpoint": "t2"},
               "coverage": {}, "sim3d": {}, "strata": {"category_key": "category"}, "metric_kw": {"res_mm": 2.0}}


def run_e1(cfg: CfgLike = None) -> Dict[str, Any]:
    """E1 fidelity × sewability × coverage. Arms are data sources (see :func:`iter_patterns`) paired to the ground
    truth by sample id. A missing or unparsable output counts as a fail (pre-registration rule 2)."""
    c = load_config(cfg, E1_DEFAULTS)
    run = _Run("e1", c)
    if c.get("synthetic"):
        c = _e1_synthetic(c, run)
    gt = {it["id"]: it for it in iter_patterns(c.get("gt"), run) if it["pattern"] is not None}
    if not gt:
        run.msg("E1: no ground truth loaded")
    rows: List[Dict[str, Any]] = []
    cat_key = c["strata"].get("category_key", "category")
    for arm in c.get("arms", []):
        name = arm["name"]
        preds = {it["id"]: it for it in (arm["_items"] if "_items" in arm else iter_patterns(arm, run))}
        if not preds:
            run.msg(f"E1 arm {name}: no outputs found, arm skipped (not scored as all-fail)")
            continue
        for sid, g in gt.items():
            row: Dict[str, Any] = {"arm": name, "id": sid, "category": g["meta"].get(cat_key, "unknown"),
                                   "n_panels_gt": len(g["pattern"].panels),
                                   "panel_bin": rep.panel_count_bin(len(g["pattern"].panels))}
            it = preds.get(sid)
            if it is None or it["pattern"] is None:
                row.update({"parsed": False, "error": None if it is None else it["error"], "t2": False, "spr": False,
                            "iou_mean": 0.0})
                rows.append(row)
                continue
            p = it["pattern"]
            try:
                m = evaluate_pair(p, g["pattern"], **c.get("metric_kw", {}))
            except Exception as e:  # noqa: BLE001
                m = {"metric_error": repr(e)}
            chk = _check(run, p, it["graph"])
            rejected = bool(schema_rejection(p, it["graph"])) if _constrained_arm(arm) else False
            if rejected:   # D-026: a schema rejection never passes T2 / SPR; it stays in the denominator
                chk = {**chk, "t2": False, "spr": False}
            row["schema_rejected"] = rejected
            row.update({"parsed": True, **{k: m.get(k) for k in ("iou_mean", "iou_matched_mean", "cd_mm_mean", "panel_count_acc",
                                                                   "edge_count_acc", "stitch_precision", "stitch_recall", "stitch_f1")},
                        "t2": chk["t2"], "spr": chk["spr"], "sewcheck": chk["sewcheck"],
                        "worst_plain_dL_mm": max([r["dL_mm"] for r in seam_rows(p, it["graph"]) if r["intent"] == "plain"] or [0.0])})
            s3 = c.get("sim3d") or {}
            if s3.get(name) and s3.get("gt"):
                fa, fb = Path(s3[name]) / f"{sid}.npy", Path(s3["gt"]) / f"{sid}.npy"
                if fa.exists() and fb.exists():
                    row["chamfer3d_mm"] = chamfer_3d(np.load(fa), np.load(fb))
            rows.append(row)
    rep.write_csv(run.out / "per_sample.csv", rows)

    # ---- per arm --------------------------------------------------------------------------------------
    cov = _load_coverage(c.get("coverage") or {}, run)
    arms_tab = []
    for arm in [a["name"] for a in c.get("arms", [])]:
        R = [r for r in rows if r["arm"] == arm]
        n = len(R)
        if not n:
            continue
        t2 = [bool(r["t2"]) for r in R]
        sprv = [r["spr"] for r in R if isinstance(r["spr"], bool) or (isinstance(r["spr"], float) and np.isfinite(r["spr"]))]
        row = {"arm": arm, "n": n, "parsed_rate": float(np.mean([r["parsed"] for r in R])) if n else float("nan"),
               "fidelity": float(np.mean([r.get("iou_mean") or 0.0 for r in R])) if n else float("nan"),
               "cd_mm": float(np.nanmean([r["cd_mm_mean"] for r in R if r.get("cd_mm_mean") is not None])) if any(r.get("cd_mm_mean") is not None for r in R) else float("nan"),
               "stitch_f1": float(np.mean([r.get("stitch_f1") or 0.0 for r in R])) if n else float("nan"),
               "t2_rate": float(np.mean(t2)) if n else float("nan"),
               "t2_ci": wilson_ci(sum(t2), n) if n else None,
               "spr": float(np.mean([bool(v) for v in sprv])) if sprv else float("nan"),
               "schema_rejection_rate": float(np.mean([bool(r.get("schema_rejected")) for r in R])),
               "coverage": cov.get(arm, float("nan"))}
        row["sewability"] = row["spr"] if np.isfinite(row["spr"]) else row["t2_rate"]
        arms_tab.append(row)
    rep.write_csv(run.out / "arms.csv", arms_tab)
    if arms_tab:
        rep.pareto_plot(arms_tab, run.out / "pareto.png", x="fidelity", y="sewability", z="coverage")

    # ---- primary endpoint -----------------------------------------------------------------------------
    pr = c.get("primary") or {}
    primary = None
    tr, co = pr.get("treatment"), pr.get("control")
    ep = pr.get("endpoint", "t2")
    if tr and co and any(r["arm"] == tr for r in rows) and any(r["arm"] == co for r in rows):
        a = {r["id"]: bool(r[ep]) if not (isinstance(r[ep], float) and math.isnan(r[ep])) else False for r in rows if r["arm"] == tr}
        b = {r["id"]: bool(r[ep]) if not (isinstance(r[ep], float) and math.isnan(r[ep])) else False for r in rows if r["arm"] == co}
        ids = sorted(set(a) & set(b))
        primary = mcnemar([a[i] for i in ids], [b[i] for i in ids])
        primary.update({"treatment": tr, "control": co, "endpoint": ep, "n_pairs": len(ids),
                        "diff_bootstrap": bootstrap_ci((np.array([a[i] for i in ids], float), np.array([b[i] for i in ids], float)),
                                                       lambda x, y: float(np.mean(x) - np.mean(y)), n_boot=1000)})
        rep.write_json(run.out / "primary_mcnemar.json", primary)
    else:
        run.msg(f"primary endpoint: arms {tr!r} and/or {co!r} not present")

    strat_cat = rep.stratified_table([r for r in rows], ["arm", "category"], ["iou_mean", "stitch_f1", "t2"])
    strat_pan = rep.stratified_table([r for r in rows], ["arm", "panel_bin"], ["iou_mean", "stitch_f1", "t2"])
    rep.write_csv(run.out / "strata_category.csv", strat_cat)
    rep.write_csv(run.out / "strata_panels.csv", strat_pan)
    return run.finish("E1 main comparison", [
        ("Arms", [{k: v for k, v in r.items() if k != "t2_ci"} for r in arms_tab]),
        ("Primary endpoint (paired exact McNemar)", {k: v for k, v in (primary or {"status": "not computed"}).items() if k != "diff_bootstrap"}),
        ("By category", strat_cat), ("By panel count", strat_pan)],
        {"arms": arms_tab, "primary": primary, "n_rows": len(rows)})


def _load_coverage(cc: Mapping[str, Any], run: _Run) -> Dict[str, float]:
    """Coverage per arm from ``{"values": {arm: x}}`` or ``{"file": path}`` (JSON {arm: {design: {representable, valid}}})."""
    if cc.get("values"):
        return {k: float(v) for k, v in cc["values"].items()}
    if cc.get("file"):
        f = Path(cc["file"])
        if not f.exists():
            run.msg(f"coverage file not found: {f}")
            return {}
        d = json.loads(f.read_text())
        out = {}
        for arm, des in d.items():
            vals = [bool(v.get("representable")) and bool(v.get("valid", True)) if isinstance(v, Mapping) else bool(v) for v in des.values()]
            out[arm] = float(np.mean(vals)) if vals else float("nan")
        return out
    return {}


def _e1_synthetic(c: Dict[str, Any], run: _Run) -> Dict[str, Any]:
    from .fixtures import perturb_pattern
    n = int((c.get("synthetic") or {}).get("n", 12)) if isinstance(c.get("synthetic"), Mapping) else 12
    run.msg("synthetic mode: arms are the ground truth ('ours') and vertex-noise perturbations ('base'); smoke test only")
    gt_items = list(iter_patterns({"synthetic": {"n": n, "seed": 3}}, run))
    c["gt"] = {"synthetic": {"n": n, "seed": 3}}
    ours = [dict(it) for it in gt_items]
    base = []
    for i, it in enumerate(gt_items):
        q = perturb_pattern(it["pattern"], 4.0, seed=i)
        base.append({"id": it["id"], "pattern": q, "graph": baseline_graph(q), "meta": {}, "error": None})
    c["arms"] = [{"name": "ours", "_items": ours}, {"name": "base", "_items": base}]
    c.setdefault("coverage", {}).setdefault("values", {"ours": 1.0, "base": 1.0})
    return c


# ==========================================================================================================
# E2 editing
# ==========================================================================================================
E2_DEFAULTS = {"out_dir": "results/e2", "patterns": None, "n_edits": 50, "seed": 0, "edits": None, "regeneration": {}}


def _result_pattern(res: Any) -> Optional[Pattern]:
    if isinstance(res, Pattern):
        return res
    return getattr(res, "pattern", None) if res is not None else None


def _moved(a: Pattern, b: Optional[Pattern]) -> Tuple[float, float]:
    if b is None:
        return float("nan"), float("nan")
    d = [np.linalg.norm(b.panels[k].vertices - v.vertices, axis=1) for k, v in a.panels.items()
         if k in b.panels and b.panels[k].vertices.shape == v.vertices.shape]
    if not d:
        return float("nan"), float("nan")
    x = np.concatenate(d)
    return float(x.mean()), float(x.max())


def run_e2_editing(cfg: CfgLike = None) -> Dict[str, Any]:
    """E2: edits on harvested ground-truth patterns via ``sewable.solver.edit.apply_edit``; success = all constraints
    preserved and SPR (or T2 proxy) pass; geometric change and runtime. Regeneration arms (ChatGarment, AIpparel)
    are read from precomputed outputs keyed by edit id."""
    c = load_config(cfg, E2_DEFAULTS)
    run = _Run("e2", c)
    src = c.get("patterns") or ({"synthetic": {"n": 20}} if c.get("synthetic") else None)
    items = [it for it in iter_patterns(src, run) if it["pattern"] is not None and it["graph"] is not None]
    apply_edit = run.late("sewable.solver.edit", "apply_edit")
    edits = c.get("edits")
    if edits is None:
        mk = run.late("sewable.solver.benchmark", "make_edit_benchmark")
        if mk is not None and items:
            try:
                edits = mk([it["pattern"] for it in items], n=int(c["n_edits"]), seed=int(c["seed"]))
            except Exception as e:  # noqa: BLE001
                run.msg(f"make_edit_benchmark raised {e!r}")
    rows = []
    if apply_edit is None or not edits or not items:
        run.msg("E2 not run: needs sewable.solver (apply_edit, make_edit_benchmark) and patterns with graphs")
    else:
        tol = float(c.get("tol_mm", 0.1))
        for k, ed in enumerate(edits):
            pi = ed.get("pattern_index", ed.get("pattern", k % len(items)))
            if isinstance(pi, str):
                pi = next((i for i, it in enumerate(items) if it["id"] == pi), k % len(items))
            it = items[int(pi) % len(items)]
            edit = ed.get("edit", ed)
            t = time.time()
            try:
                res = apply_edit(it["pattern"], it["graph"], edit)
                err = None
            except Exception as e:  # noqa: BLE001
                res, err = None, repr(e)
            dt = time.time() - t
            q = _result_pattern(res)
            conv = bool(getattr(res, "converged", q is not None))
            uns = list(getattr(res, "unsolvable", []) or [])
            if q is not None:
                resid = seam_relation_residuals(q, it["graph"])
                preserved = (max(resid.values()) if resid else 0.0) <= tol and conv and not uns
                chk = _check(run, q, it["graph"])
                sew = chk["spr"] if isinstance(chk["spr"], bool) else chk["t2"]
            else:
                preserved, sew = False, False
            mean_mv, max_mv = _moved(it["pattern"], q)
            rows.append({"edit": ed.get("id", k), "pattern": it["id"], "kind": edit.get("kind"), "converged": conv,
                         "unsolvable": len(uns), "constraints_preserved": preserved, "sewable": sew,
                         "success": bool(preserved and sew), "mean_move_mm": mean_mv, "max_move_mm": max_mv,
                         "runtime_s": dt, "error": err})
    regen_rows = []
    for name, src2 in (c.get("regeneration") or {}).items():
        for it in iter_patterns(src2, run):
            if it["pattern"] is None:
                regen_rows.append({"arm": name, "edit": it["id"], "parsed": False, "sewable": False})
                continue
            resid = seam_relation_residuals(it["pattern"], it["graph"])
            regen_rows.append({"arm": name, "edit": it["id"], "parsed": True, "sewable": t2_proxy(it["pattern"], it["graph"]),
                               "max_seam_residual_mm": max(resid.values()) if resid else 0.0})
    rep.write_csv(run.out / "edits.csv", rows)
    rep.write_csv(run.out / "regeneration.csv", regen_rows)
    summ = {"n_edits": len(rows)}
    if rows:
        k = sum(r["success"] for r in rows)
        summ.update({"success_rate": k / len(rows), "success_ci": wilson_ci(k, len(rows)),
                     "median_runtime_s": float(np.median([r["runtime_s"] for r in rows])),
                     "median_max_move_mm": float(np.nanmedian([r["max_move_mm"] for r in rows]))})
    by_kind = rep.stratified_table(rows, "kind", ["success", "constraints_preserved", "runtime_s", "max_move_mm"]) if rows else []
    by_arm = rep.stratified_table(regen_rows, "arm", ["parsed", "sewable"]) if regen_rows else []
    return run.finish("E2 editing study", [("Summary", summ), ("By edit kind", by_kind), ("Regeneration arms", by_arm)],
                      {"summary": summ})


# ==========================================================================================================
# E3 solver study
# ==========================================================================================================
E3_DEFAULTS = {"out_dir": "results/e3", "patterns": None, "methods": ["B0", "B1", "B2", "B3"],
               "defects": {"seam_error_mm": [2.0, 5.0, 10.0], "per_pattern": 1, "seed": 0}, "budget": {}, "tol_mm": 0.1}


def run_e3_solver(cfg: CfgLike = None) -> Dict[str, Any]:
    """E3: B0 (unmodified) / B1 (iterated independent rules) / B2 (global optimisation) / B3 (dependency-neighbourhood
    solver) on defect-injected patterns under matched budgets: joint pass rate, introduced defects, deviation,
    runtime, unsolvable-set rate."""
    from sewable.core.synth import inject_seam_error
    c = load_config(cfg, E3_DEFAULTS)
    run = _Run("e3", c)
    src = c.get("patterns") or ({"synthetic": {"n": 6}} if c.get("synthetic") else None)
    items = [it for it in iter_patterns(src, run) if it["pattern"] is not None and it["graph"] is not None]
    solver = run.late("sewable.solver")
    bl = run.late("sewable.solver.baselines") if solver is not None else None
    budget = dict(c.get("budget") or {})
    tol = float(c["tol_mm"])

    def call(fn, p, g):
        if fn is None:
            return None, "unavailable"
        try:
            return fn(p, g, **budget), None
        except TypeError:
            return fn(p, g), None

    methods = {"B0": lambda p, g: (p, None)}
    if solver is not None:
        def b3(p, g):
            cfgc = getattr(solver, "SolverConfig", None)
            if cfgc is not None and budget:
                try:
                    return solver.solve(p, g, cfgc(**budget)), None
                except TypeError:
                    pass
            return solver.solve(p, g), None
        methods["B3"] = b3
    if bl is not None:
        methods["B1"] = lambda p, g: call(getattr(bl, "solve_independent_rules", None), p, g)
        methods["B2"] = lambda p, g: call(getattr(bl, "solve_global_lsq", None), p, g)
    rng = np.random.default_rng(int(c["defects"].get("seed", 0)))
    rows = []
    for it in items:
        p0, g = it["pattern"], it["graph"]
        for d in range(int(c["defects"].get("per_pattern", 1))):
            if not p0.stitches:
                continue
            k = int(rng.integers(len(p0.stitches)))
            mag = float(rng.choice(c["defects"]["seam_error_mm"]))
            pd = inject_seam_error(p0, k, mag)
            before = seam_relation_residuals(pd, g)
            for mname in c["methods"]:
                if mname not in methods:
                    continue
                t = time.time()
                try:
                    res, err = methods[mname](pd, g)
                except Exception as e:  # noqa: BLE001
                    res, err = None, repr(e)
                dt = time.time() - t
                q = _result_pattern(res)
                if q is None:
                    rows.append({"pattern": it["id"], "defect": f"stitch{k}+{mag}mm", "method": mname, "error": err,
                                 "joint_pass": False, "runtime_s": dt})
                    continue
                after = seam_relation_residuals(q, g)
                introduced = sum(1 for cid, r in after.items() if r > tol and before.get(cid, 0.0) <= tol)
                chk = _check(run, q, g)
                mean_mv, max_mv = _moved(pd, q)
                uns = list(getattr(res, "unsolvable", []) or [])
                rows.append({"pattern": it["id"], "defect": f"stitch{k}+{mag}mm", "method": mname, "error": err,
                             "max_residual_mm": max(after.values()) if after else 0.0,
                             "joint_pass": bool((max(after.values()) if after else 0.0) <= tol and chk["t2"]),
                             "introduced_defects": introduced, "mean_move_mm": mean_mv, "max_move_mm": max_mv,
                             "runtime_s": dt, "unsolvable": bool(uns), "sewcheck": chk["sewcheck"]})
    missing = [m for m in c["methods"] if m not in methods]
    if missing:
        run.msg(f"methods not available: {missing}")
    rep.write_csv(run.out / "solver_runs.csv", rows)
    tab = rep.stratified_table(rows, "method", ["joint_pass", "introduced_defects", "mean_move_mm", "max_move_mm",
                                                "runtime_s", "unsolvable"]) if rows else []
    rep.write_csv(run.out / "solver_summary.csv", tab)
    return run.finish("E3 solver study", [("By method (matched budget)", tab)], {"summary": tab})


# ==========================================================================================================
# E4 simulation-success reliability
# ==========================================================================================================
E4_DEFAULTS = {"out_dir": "results/e4", "diagnostics": {}, "reference_definition": "ours_xpbd",
               "definitions": "published", "sweep": {"motion_mm": [0.1, 0.3, 1.0], "static_frac": [0.005, 0.015, 0.05],
                                                    "frame_cap": [600, 1200, 2400]},
               "sewability": {}, "triage": {"n": 200, "seed": 0}, "prereg": {}}


def _read_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def run_e4_reliability(cfg: CfgLike = None) -> Dict[str, Any]:
    """E4: SSR under published and swept definitions, test–retest across seeds, cross-simulator agreement,
    association with SPR, 200-pattern expert triage list, and the pre-registration document."""
    c = load_config(cfg, E4_DEFAULTS)
    run = _Run("e4", c)
    # diagnostics[sim] = list of jsonl paths (one per seed)
    diag: Dict[str, List[List[Dict[str, Any]]]] = {}
    spr: Dict[str, Dict[str, Any]] = {}
    if c.get("synthetic"):
        from .fixtures import synthetic_sim_diagnostics
        n = int((c["synthetic"] or {}).get("n", 120)) if isinstance(c["synthetic"], Mapping) else 120
        diag["simA"] = [synthetic_sim_diagnostics(n, n_frames=300, seed=s, sim="simA") for s in range(3)]
        diag["simC"] = [synthetic_sim_diagnostics(n, n_frames=300, seed=10, sim="simC")]
        rng = np.random.default_rng(5)
        for i in range(n):
            w = float(rng.exponential(1.5))
            spr[f"p{i:04d}"] = {"spr": w <= 3.0, "worst_dl_mm": w}
        run.msg("synthetic mode: diagnostics and SPR are random; smoke test only")
    else:
        for sim, paths in (c.get("diagnostics") or {}).items():
            paths = paths if isinstance(paths, list) else [paths]
            runs = []
            for pth in paths:
                if Path(pth).exists():
                    runs.append(_read_jsonl(pth))
                else:
                    run.msg(f"diagnostics not found: {pth}")
            if runs:
                diag[sim] = runs
        spr = _load_spr(c.get("sewability") or {}, run)
    if not diag:
        run.msg("E4: no simulation diagnostics; only the pre-registration is written")
    defs = dict(SSR_DEFINITIONS) if c.get("definitions") == "published" else dict(c.get("definitions") or {})
    ref = c["reference_definition"]
    sweep_rows, success = [], {}
    for sim, runs in diag.items():
        for s, recs in enumerate(runs):
            for th in (defs, c.get("sweep") or {}):
                if not th:
                    continue
                res = threshold_sweep(recs, th)
                for r in res["rows"]:
                    sweep_rows.append({"sim": sim, "seed_run": s, **{k: v for k, v in r.items()}})
                for name, v in res["success"].items():
                    success[(sim, s, name)] = {rec["id"]: v_ for rec, v_ in zip(recs, v)}
    rep.write_csv(run.out / "ssr_sweep.csv", sweep_rows)
    ids = sorted({i for d in success.values() for i in d})
    # test–retest (reference definition)
    retest = {}
    for sim, runs in diag.items():
        if len(runs) >= 2:
            M = [[success.get((sim, s, ref), {}).get(i) for s in range(len(runs))] for i in ids]
            retest[sim] = test_retest(M)
    # cross-simulator (first run of each sim)
    outcomes = {sim: [success.get((sim, 0, ref), {}).get(i) for i in ids] for sim in diag}
    cross = cross_simulator_matrix(outcomes) if len(outcomes) >= 2 else None
    # association with SPR
    assoc = {}
    if spr:
        for sim in diag:
            ss = success.get((sim, 0, ref), {})
            common = [i for i in ids if i in spr and ss.get(i) is not None]
            assoc[sim] = association([ss[i] for i in common], [bool(spr[i]["spr"]) for i in common],
                                     [spr[i].get("worst_dl_mm", np.nan) for i in common])
    # triage list: stratified over (sim success, SPR) cells, blinded order
    tri = []
    if spr and diag:
        sim0 = next(iter(diag))
        ss = success.get((sim0, 0, ref), {})
        cells: Dict[Tuple[bool, bool], List[str]] = {}
        for i in ids:
            if i in spr and ss.get(i) is not None:
                cells.setdefault((bool(ss[i]), bool(spr[i]["spr"])), []).append(i)
        rng = random.Random(int(c["triage"].get("seed", 0)))
        per = max(1, int(c["triage"].get("n", 200)) // max(1, len(cells)))
        for cell, lst in sorted(cells.items()):
            pick = rng.sample(lst, min(per, len(lst)))
            tri += [{"pattern": i, "_cell_sim_success": cell[0], "_cell_spr": cell[1]} for i in pick]
        rng.shuffle(tri)
        for k, t in enumerate(tri):
            t["order"] = k + 1
            t["triage_code"] = f"TRI{k + 1:04d}"
        rep.write_csv(run.out / "triage_key_sealed.csv", tri)
        rep.write_csv(run.out / "triage_form.csv", [{"order": t["order"], "triage_code": t["triage_code"], "pattern": t["pattern"],
                                                   "sewable_judgement": "", "defect_location": "", "comment": ""} for t in tri])
    write_prereg(c.get("prereg") or {}, run.out / "preregistration.md")
    rep.write_json(run.out / "reliability.json", {"test_retest": retest, "cross_simulator": cross, "association": assoc})
    sec = [("SSR by definition (first run of each simulator)",
            [r for r in sweep_rows if r["seed_run"] == 0 and r["name"] in defs]),
           ("Test–retest (reference definition: %s)" % ref,
            [{"sim": k, "fleiss_kappa": v["fleiss_kappa"], "unanimous_frac": v["unanimous_frac"], "ssr_per_seed": v["ssr_per_seed"]}
             for k, v in retest.items()]),
           ("Cross-simulator agreement", [{"pair": k, **{kk: vv for kk, vv in v.items() if kk in ("n", "agreement", "kappa", "pabak", "p_mcnemar")}}
                                          for k, v in (cross or {}).get("pairs", {}).items()] if cross else "fewer than two simulators"),
           ("Simulation success vs SPR", [{"sim": k, **{kk: v.get(kk) for kk in ("n", "phi", "kappa", "sim_success_but_spr_fail",
                                                                                  "frac_sim_success_given_spr_fail", "spearman_rho")}}
                                          for k, v in assoc.items()] if assoc else "no sewability data")]
    return run.finish("E4 simulation-success reliability", sec,
                      {"n_patterns": len(ids), "test_retest": {k: v["fleiss_kappa"] for k, v in retest.items()},
                       "association": {k: v.get("phi") for k, v in assoc.items()}, "n_triage": len(tri)})


def _load_spr(sc: Mapping[str, Any], run: _Run) -> Dict[str, Dict[str, Any]]:
    """SPR per pattern from ``spr_csv`` (columns id, spr, [worst_dl_mm]) or ``reports_dir`` (*.report.json)."""
    out: Dict[str, Dict[str, Any]] = {}
    if sc.get("spr_csv"):
        import csv
        f = Path(sc["spr_csv"])
        if not f.exists():
            run.msg(f"spr_csv not found: {f}")
            return out
        with f.open() as fh:
            for r in csv.DictReader(fh):
                out[r["id"]] = {"spr": str(r["spr"]).lower() in ("1", "true", "yes", "pass"),
                                "worst_dl_mm": float(r["worst_dl_mm"]) if r.get("worst_dl_mm") not in (None, "") else np.nan}
    elif sc.get("reports_dir"):
        d = Path(sc["reports_dir"])
        if not d.exists():
            run.msg(f"reports_dir not found: {d}")
            return out
        for f in sorted(d.glob("*.report.json")):
            r = json.loads(f.read_text())
            out[f.name[: -len(".report.json")]] = {"spr": spr_from_report(r), "worst_dl_mm": np.nan}
    return out


# ==========================================================================================================
# E5 study forms + analysis
# ==========================================================================================================
E5_DEFAULTS = {"out_dir": "results/e5", "designs": ["D1", "D2", "D3", "D4"], "arms": ["base", "ours"],
               "tailors": ["TA", "TB"], "seed": 2026, "seams_per_garment": 20, "patterns": {},
               "expert": {"n_patterns": 150, "raters": ["R1", "R2", "R3"], "seed": 7, "patterns": None,
                          "checks": ["T1:closure", "T1:simple_polygon", "T1:spike", "T1:spacing", "T2:seam_length",
                                     "T2:ease_ratio", "T2:gather_ratio", "T2:dart_legs", "T2:corner_continuity"]}}

INTERVENTION_CODES = {0: "none (sewn as cut)", 1: "eased in by hand (< 3 mm)", 2: "eased / stretched (>= 3 mm)",
                      3: "trimmed one side", 4: "re-cut / re-marked", 5: "seam could not be closed"}
PUCKER_SCALE = {1: "none", 2: "slight, disappears on pressing", 3: "visible after pressing", 4: "pronounced", 5: "severe / tuck"}
CRF_COLUMNS = ["garment_code", "tailor", "sew_order", "seam_id", "stitch_ref", "predicted_mismatch_mm", "declared_intent",
               "walked_mismatch_paper_mm", "walked_mismatch_fabric_mm", "intervention_code", "pucker_rating",
               "time_s", "coder", "notes"]


def run_e5_forms(cfg: CfgLike = None) -> Dict[str, Any]:
    """E5: write the physical-study and expert-calibration forms.

    Design: designs × arms garments (default 4 × 2 = 8), each tailor sews every design once and two garments per arm
    (balanced, arms alternate across designs and are swapped between tailors), sewing order randomised per tailor
    with a recorded seed. Garments get opaque codes; the code -> arm key is written to ``blinding_key_SEALED.json``.
    Predicted mismatch and declared intent per seam go to ``seam_predictions_SEALED.csv`` (the coder records them
    from the pattern sheet only after outcome coding, so the coder is not cued to the arm), the CRF holds the
    outcome columns. Also: expert calibration form (≥ 150 stratified patterns × raters, randomised order per rater),
    blinding log, codebook and the analysis script ``analyse_e5.py``."""
    c = load_config(cfg, E5_DEFAULTS)
    run = _Run("e5", c)
    rng = random.Random(int(c["seed"]))
    designs, arms, tailors = list(c["designs"]), list(c["arms"]), list(c["tailors"])
    if len(arms) != 2 or len(tailors) != 2:
        run.msg("balanced allocation implemented for 2 arms × 2 tailors; others fall back to round-robin")
    garments = []
    codes = rng.sample(range(100, 1000), len(designs) * len(arms))
    gi = 0
    for di, d in enumerate(designs):
        for ai, a in enumerate(arms):
            t = tailors[(di + ai) % len(tailors)]
            garments.append({"garment_code": f"G{codes[gi]}", "design": d, "arm": a, "tailor": t})
            gi += 1
    for t in tailors:
        mine = [g for g in garments if g["tailor"] == t]
        rng.shuffle(mine)
        for k, g in enumerate(mine):
            g["sew_order"] = k + 1
    rand_rows = [{"garment_code": g["garment_code"], "design": g["design"], "tailor": g["tailor"], "sew_order": g["sew_order"],
                  "seed": c["seed"]} for g in sorted(garments, key=lambda g: (g["tailor"], g["sew_order"]))]
    rep.write_csv(run.out / "randomisation.csv", rand_rows)
    rep.write_json(run.out / "blinding_key_SEALED.json", {"seed": c["seed"], "key": {g["garment_code"]: g["arm"] for g in garments},
                                                         "note": "keep sealed until outcome coding is complete"})
    rep.write_csv(run.out / "blinding_log.csv", [{"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "person": "harness",
                                                  "action": "key generated and sealed", "garment_codes_seen": "", "notes": ""}])
    # seams
    crf, preds = [], []
    pats = c.get("patterns") or {}
    for g in sorted(garments, key=lambda g: (g["tailor"], g["sew_order"])):
        src = (pats.get(g["design"]) or {}).get(g["arm"]) if isinstance(pats.get(g["design"]), Mapping) else None
        seams = []
        if src:
            try:
                p = Pattern.load(src) if str(src).endswith(".pattern.json") else get_loader("garmentcode")(src)
                gpath = Path(str(src).replace(".pattern.json", ".constraints.json"))
                gr = ConstraintGraph.load(gpath) if gpath.exists() else None
                seams = [(r["a"] + "|" + r["b"], r["dL_mm"], r["intent"]) for r in seam_rows(p, gr)]
            except Exception as e:  # noqa: BLE001
                run.msg(f"pattern for {g['design']}/{g['arm']} not loaded: {e!r}")
        if not seams:
            seams = [("", None, "") for _ in range(int(c["seams_per_garment"]))]
        for k, (ref, dl, intent) in enumerate(seams):
            sid = f"{g['garment_code']}-S{k + 1:02d}"
            crf.append({col: "" for col in CRF_COLUMNS} | {"garment_code": g["garment_code"], "tailor": g["tailor"],
                                                           "sew_order": g["sew_order"], "seam_id": sid, "stitch_ref": ref,
                                                           "predicted_mismatch_mm": "", "declared_intent": ""})
            preds.append({"seam_id": sid, "predicted_mismatch_mm": dl if dl is not None else "", "declared_intent": intent})
    rep.write_csv(run.out / "crf_seams.csv", crf)
    rep.write_csv(run.out / "seam_predictions_SEALED.csv", preds)
    if not pats:
        run.msg(f"no patterns given: CRF has {c['seams_per_garment']} placeholder seams per garment; fill stitch_ref from the cut files")
    # expert calibration form
    ex = c["expert"]
    erng = random.Random(int(ex.get("seed", 7)))
    plist = list(ex.get("patterns") or [f"P{i + 1:03d}" for i in range(int(ex["n_patterns"]))])
    ekey = dict(zip([f"X{n}" for n in erng.sample(range(1000, 10000), len(plist))], plist))
    rep.write_json(run.out / "expert_key_SEALED.json", ekey)
    eform = []
    for r in ex["raters"]:
        order = list(ekey)
        erng.shuffle(order)
        for k, code in enumerate(order):
            for chk in ex["checks"]:
                eform.append({"rater": r, "order": k + 1, "pattern_code": code, "check": chk, "defect_present": "",
                              "panel": "", "edge": "", "severity_0_3": "", "comment": ""})
    rep.write_csv(run.out / "expert_form.csv", eform)
    (run.out / "codebook.md").write_text(_codebook())
    (run.out / "analyse_e5.py").write_text(_ANALYSIS_SCRIPT)
    n_seams = len(crf)
    if n_seams < 150:
        run.msg(f"only {n_seams} seams planned (< 150 target)")
    return run.finish("E5 study forms", [
        ("Allocation", [{k: v for k, v in g.items() if k != "arm"} for g in garments]),
        ("Counts", {"garments": len(garments), "seams": n_seams, "expert_patterns": len(plist),
                    "expert_rows": len(eform), "raters": len(ex["raters"])}),
        ("Files", "randomisation.csv, blinding_key_SEALED.json, blinding_log.csv, crf_seams.csv, seam_predictions_SEALED.csv, "
                  "expert_form.csv, expert_key_SEALED.json, codebook.md, analyse_e5.py")],
        {"n_garments": len(garments), "n_seams": n_seams, "n_expert_rows": len(eform)})


def _codebook() -> str:
    ic = "\n".join(f"| {k} | {v} |" for k, v in INTERVENTION_CODES.items())
    pk = "\n".join(f"| {k} | {v} |" for k, v in PUCKER_SCALE.items())
    return f"""# E5 codebook

## Roles and blinding
- Tailors sew from knife-cut pieces compiled with an identical profile; garments carry opaque codes only.
- A third person (coder) fills `crf_seams.csv`. `predicted_mismatch_mm` and `declared_intent` are copied from
  `seam_predictions_SEALED.csv` only after the outcome columns of a garment are complete (prevents cueing).
- `blinding_key_SEALED.json` (garment -> arm) is opened after all CRFs are locked; every access goes in `blinding_log.csv`.

## CRF columns
- `walked_mismatch_paper_mm`: the two pattern edges walked against each other on paper, end offset in mm.
- `walked_mismatch_fabric_mm`: same on the cut fabric pieces before sewing.
- `intervention_code`: see table. `pucker_rating`: see table. `time_s`: sewing time of the seam.

| intervention_code | meaning |
|---|---|
{ic}

| pucker_rating | meaning |
|---|---|
{pk}

## Primary seam outcome for the analysis
`needs_intervention = intervention_code >= 2` (binary). Model: logit P(needs_intervention) ~ arm + predicted
mismatch + tailor + (1 | garment). See `analyse_e5.py`.
"""


_ANALYSIS_SCRIPT = '''#!/usr/bin/env python
"""E5 analysis: mixed-effects logistic regression with garment random intercepts.

Usage: python analyse_e5.py --crf crf_seams.csv --key blinding_key_SEALED.json --pred seam_predictions_SEALED.csv
       [--randomisation randomisation.csv] [--out e5_analysis.json]

Outcome: needs_intervention = intervention_code >= 2.
Primary model (statsmodels available): BinomialBayesMixedGLM, fixed effects arm + predicted mismatch + tailor,
variance component garment (random intercept).
Fallback (no statsmodels): garment-level fixed effects cannot be used because arm is a garment-level factor (it would
be absorbed); the fallback fits a logistic GLM with DESIGN fixed effects (each design is sewn in both arms, so the arm
contrast is within design, the conditional analogue at the design level) plus tailor, by IRLS
(sewable.eval.stats.logit_irls), and reports a garment-cluster bootstrap CI for the arm coefficient.
"""
import argparse, json, sys
from sewable.eval.protocols import analyse_e5

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--crf", required=True); ap.add_argument("--key", required=True); ap.add_argument("--pred", required=True)
    ap.add_argument("--randomisation", default=None); ap.add_argument("--out", default="e5_analysis.json")
    a = ap.parse_args()
    res = analyse_e5(a.crf, a.key, a.pred, a.randomisation)
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("method", "n_seams", "n_garments", "arm_effect")}, indent=1, default=str))
'''


def analyse_e5(crf: Union[str, Path, Sequence[Mapping[str, Any]]], key: Union[str, Path, Mapping[str, Any]],
               pred: Union[str, Path, Sequence[Mapping[str, Any]]], randomisation: Optional[Union[str, Path]] = None,
               treatment: str = "ours", n_boot: int = 500) -> Dict[str, Any]:
    """Fit the E5 seam-outcome model. Returns {"method", "n_seams", "n_garments", "arm_effect", "fit"}."""
    import csv as _csv

    def rows_of(x):
        if isinstance(x, (str, Path)):
            with open(x) as fh:
                return list(_csv.DictReader(fh))
        return [dict(r) for r in x]

    C, P = rows_of(crf), {r["seam_id"]: r for r in rows_of(pred)}
    K = json.loads(Path(key).read_text()) if isinstance(key, (str, Path)) else dict(key)
    K = K.get("key", K)
    R = {r["garment_code"]: r for r in rows_of(randomisation)} if randomisation else {}
    data = []
    for r in C:
        if r.get("intervention_code") in (None, ""):
            continue
        g = r["garment_code"]
        pm = P.get(r["seam_id"], {}).get("predicted_mismatch_mm", "")
        data.append({"garment": g, "arm": int(K.get(g) == treatment), "tailor": r.get("tailor", ""),
                     "design": R.get(g, {}).get("design", r.get("design", g[:2])),
                     "pred_mm": float(pm) if pm not in ("", None) else 0.0,
                     "y": int(float(r["intervention_code"]) >= 2)})
    out: Dict[str, Any] = {"n_seams": len(data), "n_garments": len({d["garment"] for d in data})}
    if not data:
        out.update({"method": "none", "arm_effect": None, "fit": None})
        return out
    tailors = sorted({d["tailor"] for d in data})
    designs = sorted({d["design"] for d in data})
    try:
        import pandas as pd
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
        df = pd.DataFrame(data)
        m = BinomialBayesMixedGLM.from_formula("y ~ arm + pred_mm + C(tailor)", {"garment": "0 + C(garment)"}, df)
        fit = m.fit_vb()
        names = list(m.exog_names)
        i = names.index("arm")
        out.update({"method": "statsmodels BinomialBayesMixedGLM (VB), garment random intercept",
                    "arm_effect": {"coef": float(fit.fe_mean[i]), "sd": float(fit.fe_sd[i]),
                                   "odds_ratio": float(np.exp(fit.fe_mean[i]))},
                    "fit": {"names": names, "fe_mean": list(map(float, fit.fe_mean)), "fe_sd": list(map(float, fit.fe_sd))}})
        return out
    except Exception as e:  # noqa: BLE001 - statsmodels absent or failing: documented fallback
        out["statsmodels"] = f"unavailable ({e.__class__.__name__})"

    def design_matrix(rows):
        names = ["intercept", "arm", "pred_mm"] + [f"tailor[{t}]" for t in tailors[1:]] + [f"design[{d}]" for d in designs[1:]]
        X = [[1.0, r["arm"], r["pred_mm"]] + [float(r["tailor"] == t) for t in tailors[1:]] + [float(r["design"] == d) for d in designs[1:]]
             for r in rows]
        return np.array(X), np.array([r["y"] for r in rows], float), names

    X, y, names = design_matrix(data)
    fit = logit_irls(X, y, names)
    garments = np.array([d["garment"] for d in data])
    bs = bootstrap_ci(np.arange(len(data)), lambda idx: logit_irls(*design_matrix([data[i] for i in idx])[:2])["coef"][1],
                      n_boot=n_boot, clusters=garments, seed=0)
    out.update({"method": "fallback: logistic GLM (IRLS) with design fixed effects + tailor, garment-cluster bootstrap",
                "arm_effect": {"coef": fit["coef"][1], "se": fit["se"][1], "p": fit["p"][1], "odds_ratio": fit["odds_ratio"][1],
                               "bootstrap_lo": bs["lo"], "bootstrap_hi": bs["hi"]},
                "fit": fit})
    return out
