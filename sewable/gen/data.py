"""SFT data builder: harvest shards + renders + captions (+ edit pairs) -> chat-format JSONL per split.

Inputs (CONVENTIONS §9)
- shards_dir: `*.jsonl`, one garment per line {"id", "design_id", "body_id", "pattern" (gslm-lite),
  "constraints" (constraint-graph), "split"}.
- renders_dir: GCD-MM style images, found by garment id: `<id>.png|jpg`, `<id>_<view>.png|jpg` or `<id>/*.png`.
- captions_jsonl: {"id" | "design_id", "caption" | "captions": [...]} per line (GCD-MM / our captioner).
- cfg["edits_jsonl"] (optional): {"source_id", "target_id", "instruction"} per line.

Tasks (mixture weights in cfg["tasks"]):
    img2pat     image                    -> full SGSL
    txt2pat     caption                  -> full SGSL
    imgtxt2pat  image + caption          -> full SGSL
    geo2con     (image +) SGSL geometry  -> {"constraints", "quantities"}   (E0 pilot target)
    edit        SGSL source + instruction -> full SGSL of the edited garment
Full targets use compact mirror mode with probability cfg["compact_mirror_prob"]; the prompt states the mode.

Target types (D-005): constraints are serialised into targets only for `target_type_set(cfg)`, i.e.
cfg["target_types"] (None = all ten) minus cfg["exclude_types"] (default grain and fold, which stay compile-time
`configured` until the vocabulary freeze). The grammar / schema still accept all ten types.

Perturbed geo2con input (D-002): with cfg["perturb_geometry"]["enabled"] the geo2con INPUT geometry (never the
target) gets seam-length errors in the style of `core.synth.inject_seam_error` on a random subset of stitches
plus bounded vertex noise, seeded per sample from (seed, sample id); see `perturb_pattern`. Every row carries
`meta.perturb_geometry` (null when off) and `meta.target_types`.

Split hygiene (CONVENTIONS §6): the shard split is kept, missing splits are assigned by a hash of the design
id; a design seen in several splits is moved to the most restrictive one (test > val > train); a body id seen
in test/val is removed from the less restrictive splits (bodies listed in cfg["body_split_exempt"], e.g. a
shared default body, are exempt); edit pairs crossing splits are dropped. Everything is reported.

Output: `<out>.train.jsonl`, `<out>.val.jsonl`, `<out>.test.jsonl` and `<out>.stats.json`.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from ..core.constraints import ALL_TYPES, ConstraintGraph
from ..core.pattern import Pattern
from ..core.synth import inject_seam_error
from .schema import (FORMAT_VERSION, constraints_text, estimate_tokens, geometry_text, pattern_to_text,
                     schema_violations, text_to_pattern)

SPLITS = ("train", "val", "test")
_RESTRICT = {"train": 0, "val": 1, "test": 2}
TASKS = ("img2pat", "txt2pat", "imgtxt2pat", "geo2con", "edit")
FULL_TARGET_TASKS = ("img2pat", "txt2pat", "imgtxt2pat", "edit")

TARGET_COMPLETENESS = ("legacy", "exclude_garment", "carry_declared")

SYSTEM_PROMPT = (
    "You are a pattern maker. You draw sewing patterns as SGSL JSON: panels with rough geometry in mm "
    "(counter-clockwise loops, straight edges without parameters, curve parameters relative to the edge "
    "endpoints), stitches as pairs of [panel, edge index], and the constraint graph that a solver enforces: "
    "seam_equal, ease, gather, mirror, dart, dimension, tangent, notch_pair, grain, fold. Every stitch carries "
    "exactly one seam relation (seam_equal, ease or gather). Output compact JSON only.")

DEFAULT_CFG: Dict[str, Any] = {
    "seed": 0,
    "tasks": {"img2pat": 0.35, "txt2pat": 0.15, "imgtxt2pat": 0.2, "geo2con": 0.2, "edit": 0.1},
    "samples_per_garment": 1,
    "compact_mirror_prob": 0.5,
    "geo2con_with_image": True,
    "require_image": False,
    # harvest_index.jsonl (or a list of them) whose lines carry the GCD garment `dir`: images are then taken from
    # `<dir>/*_render_front.png` (+ back) of that exact garment. GCD stores default- and random-body renders in
    # folders with the same design-id name, so an index by name cannot tell them apart.
    "gcd_index": None,
    # D-010 geometry-only base arm: full-target tasks (img2pat, ...) emit panels + stitches without the constraint
    # list ("geometry_only"); the stitches still carry no intent, exactly like a free-form generator
    "target_format": "full",
    "include_program_mismatch_unexplained": False,   # D-020: GCD relations the program itself sews mismatched
                                                     # (declared intent kept); the 20 Nov ablation decides
    # D-029 (iron rule 2 on targets): 'legacy' = the D-019 behaviour (excluded relations leave their stitch bare;
    # counted, never refused); 'exclude_garment' = filter as legacy, then refuse every target with a schema violation
    # (variant i); 'carry_declared' = keep every excluded relation (intent_uncertain, program_mismatch_unexplained) with
    # its declared type and factor, its label only in the record meta, and refuse what is still incomplete (variant ii)
    "target_completeness": "legacy",
    "limit": None,                      # max TRAIN garments (seeded random subset, after hygiene), e.g. 10000 for
                                        # the E0 pilot; val / test are never truncated
    "max_target_tokens": 16000,         # estimated tokens; longer targets are dropped (reported)
    "split_ratios": {"train": 0.9, "val": 0.05, "test": 0.05},
    "body_split_exempt": ["", "default", "mean", "mean_all", "neutral"],
    "edits_jsonl": None,
    "include_roles": True,
    "include_placement": True,
    "stitch_lengths_in_input": False,   # F1 (D-030 §4): geo2con input stitches carry both edge arc lengths in mm
    "system_prompt": SYSTEM_PROMPT,
    "target_types": None,               # None = all ten types (ALL_TYPES); otherwise the allowed list
    "exclude_types": ["grain", "fold"],  # D-005: not targets before the vocabulary freeze (compile-time configured)
    "perturb_geometry": {               # D-002: perturbed geo2con input geometry (targets unchanged)
        "enabled": False,
        "seam_err_mm": [2.0, 10.0],     # |delta| ~ U[lo, hi], random sign, random side (a | b)
        "p_stitch": 0.5,                # each stitch gets a seam error with this probability
        "min_stitches": 1,              # at least this many stitches get one (if the pattern has stitches)
        "vertex_noise_mm": 3.0,         # per-coordinate noise bound in mm
        "noise": "uniform",             # uniform: U[-b, b]; gaussian: N(0, (b/2)^2) clipped to [-b, b]
        "seed": 0,
    },
}


# =============================================================================================
# prompts (shared with infer.py so train and inference prompts are identical)
# =============================================================================================
def _mode_line(compact: bool) -> str:
    return ("Mirror mode: compact (omit panels that are mirror images, state them with mirror constraints)."
            if compact else "Mirror mode: full (write every panel).")


def build_messages(task: str, *, image: Optional[str] = None, caption: Optional[str] = None,
                   geometry: Optional[str] = None, source_text: Optional[str] = None,
                   instruction: Optional[str] = None, compact: bool = False, target: Optional[str] = None,
                   system: str = SYSTEM_PROMPT, with_image: bool = True) -> List[Dict[str, Any]]:
    """Chat messages (Qwen-VL content-list format). `target` adds the assistant turn (training)."""
    user: List[Dict[str, Any]] = []
    if image is not None and with_image:
        user.append({"type": "image", "image": image})
    if task == "img2pat":
        txt = f"Draw the sewing pattern of the garment in the image as SGSL. {_mode_line(compact)}"
    elif task == "txt2pat":
        txt = f"Draw the sewing pattern for this garment as SGSL: {caption}. {_mode_line(compact)}"
    elif task == "imgtxt2pat":
        txt = (f"Draw the sewing pattern of the garment in the image as SGSL. Description: {caption}. "
               f"{_mode_line(compact)}")
    elif task == "geo2con":
        txt = ("Here is the geometry of a sewing pattern in SGSL:\n" + str(geometry) +
               "\nState its constraint graph. Output only {\"constraints\":[...],\"quantities\":[...]}.")
    elif task == "edit":
        txt = ("Here is a sewing pattern in SGSL:\n" + str(source_text) + f"\nApply this edit: {instruction}. "
               f"Output the complete edited pattern as SGSL. {_mode_line(compact)}")
    else:
        raise ValueError(f"unknown task {task}")
    user.append({"type": "text", "text": txt})
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": user}]
    if target is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": target}]})
    return msgs


# =============================================================================================
# IO helpers
# =============================================================================================
def _hash01(s: str, salt: str = "") -> float:
    h = hashlib.sha1((salt + s).encode("utf-8")).hexdigest()
    return int(h[:12], 16) / float(16 ** 12)


def split_for(design_id: str, ratios: Dict[str, float]) -> str:
    """Deterministic split from the design id (used only when the shard carries none)."""
    u = _hash01(str(design_id), "split")
    acc = 0.0
    tot = sum(ratios.values())
    for s in SPLITS:
        acc += ratios.get(s, 0.0) / tot
        if u < acc:
            return s
    return "train"


def read_shards(shards_dir: str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    recs, bad = [], {"parse_error": 0, "missing_field": 0}
    files = sorted(Path(shards_dir).glob("*.jsonl")) if Path(shards_dir).is_dir() else [Path(shards_dir)]
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    bad["parse_error"] += 1
                    continue
                if not all(k in d for k in ("id", "pattern", "constraints")):
                    bad["missing_field"] += 1
                    continue
                d.setdefault("design_id", d["id"])
                d.setdefault("body_id", "")
                recs.append(d)
    return recs, bad


def index_renders(renders_dir: Optional[str]) -> Dict[str, List[str]]:
    idx: Dict[str, List[str]] = {}
    if not renders_dir or not Path(renders_dir).exists():
        return idx
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    for root, _, files in os.walk(renders_dir):
        for fn in sorted(files):
            p = Path(root) / fn
            if p.suffix.lower() not in exts:
                continue
            path = str(p.resolve())
            rel_parent = Path(root).resolve()
            keys = {p.stem}
            if "_" in p.stem:
                keys.add(p.stem.rsplit("_", 1)[0])
            if rel_parent != Path(renders_dir).resolve():
                keys.add(rel_parent.name)
            for k in keys:
                idx.setdefault(k, []).append(path)
    return idx


def gcd_images_by_id(index_paths: Any) -> Dict[str, List[str]]:
    """{sample id: [front render, back render]} from harvest_index.jsonl lines with a `dir` field."""
    out: Dict[str, List[str]] = {}
    for path in ([index_paths] if isinstance(index_paths, (str, Path)) else list(index_paths or [])):
        p = Path(path)
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if not d.get("dir"):
                continue
            imgs = sorted(Path(d["dir"]).glob("*_render_front.png")) + sorted(Path(d["dir"]).glob("*_render_back.png"))
            if imgs:
                out[str(d["id"])] = [str(x) for x in imgs]
    return out


def read_captions(path: Optional[str]) -> Dict[str, List[str]]:
    caps: Dict[str, List[str]] = {}
    if not path or not Path(path).exists():
        return caps
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = d.get("id") or d.get("design_id")
            vals = d.get("captions") or ([d["caption"]] if d.get("caption") else [])
            if key and vals:
                caps.setdefault(str(key), []).extend(str(v) for v in vals)
    return caps


def read_edits(path: Optional[str]) -> List[Dict[str, str]]:
    out = []
    if not path or not Path(path).exists():
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    d = json.loads(line)
                    if all(k in d for k in ("source_id", "target_id", "instruction")):
                        out.append(d)
                except json.JSONDecodeError:
                    pass
    return out


# =============================================================================================
# split hygiene
# =============================================================================================
def enforce_split_hygiene(recs: List[Dict[str, Any]], ratios: Dict[str, float],
                          body_exempt: Iterable[str] = ()) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    exempt = set(body_exempt)
    rep: Dict[str, Any] = {"assigned_missing_split": 0, "designs_moved": 0, "records_moved": 0,
                           "dropped_body_overlap": 0}
    for r in recs:
        if r.get("split") not in SPLITS:
            r["split"] = split_for(r["design_id"], ratios)
            rep["assigned_missing_split"] += 1
    by_design: Dict[str, str] = {}
    for r in recs:
        s = by_design.get(r["design_id"])
        if s is None or _RESTRICT[r["split"]] > _RESTRICT[s]:
            by_design[r["design_id"]] = r["split"]
    moved_designs = set()
    for r in recs:
        tgt = by_design[r["design_id"]]
        if r["split"] != tgt:
            r["split"] = tgt
            rep["records_moved"] += 1
            moved_designs.add(r["design_id"])
    rep["designs_moved"] = len(moved_designs)
    by_body: Dict[str, int] = {}
    for r in recs:
        b = str(r.get("body_id", ""))
        if b in exempt:
            continue
        by_body[b] = max(by_body.get(b, 0), _RESTRICT[r["split"]])
    keep = []
    for r in recs:
        b = str(r.get("body_id", ""))
        if b not in exempt and _RESTRICT[r["split"]] < by_body[b]:
            rep["dropped_body_overlap"] += 1
            continue
        keep.append(r)
    rep.update(check_split_hygiene(keep, exempt))
    return keep, rep


def check_split_hygiene(recs: Iterable[Dict[str, Any]], body_exempt: Iterable[str] = ()) -> Dict[str, Any]:
    """Count design / body ids that occur in more than one split (both must be 0)."""
    exempt = set(body_exempt)
    d: Dict[str, set] = {}
    b: Dict[str, set] = {}
    for r in recs:
        d.setdefault(str(r["design_id"]), set()).add(r["split"])
        bid = str(r.get("body_id", ""))
        if bid not in exempt:
            b.setdefault(bid, set()).add(r["split"])
    return {"design_overlap": sum(len(s) > 1 for s in d.values()),
            "body_overlap": sum(len(s) > 1 for s in b.values())}


# =============================================================================================
# target types (D-005) and perturbed input geometry (D-002)
# =============================================================================================
def target_type_set(cfg: Optional[Dict[str, Any]] = None) -> Tuple[str, ...]:
    """Constraint types serialised into training targets: cfg["target_types"] (None = ALL_TYPES) minus
    cfg["exclude_types"], in ALL_TYPES order. Pass it as `types=` to `metrics.constraint_pr` to score the same set."""
    c = _merge_cfg(cfg)
    allowed = set(c.get("target_types") or ALL_TYPES)
    excluded = set(c.get("exclude_types") or ())
    unknown = (allowed | excluded) - set(ALL_TYPES)
    if unknown:
        raise ValueError(f"unknown constraint types {sorted(unknown)}")
    return tuple(t for t in ALL_TYPES if t in allowed and t not in excluded)


def filter_graph(graph: ConstraintGraph, types: Iterable[str], drop_uncertain: bool = True,
                 include_program_mismatch_unexplained: bool = False) -> ConstraintGraph:
    """Copy of `graph` with only the constraints of `types` (quantities and meta kept; same object if unchanged).
    D-013: relations flagged `meta.intent_uncertain` (the program sews proportionally but no design parameter declares
    the factor) are not training targets either; SewCheck still evaluates them as declared."""
    keep = set(types)
    ok = lambda c: (c.type in keep and not (drop_uncertain and c.meta.get("intent_uncertain"))
                    and (include_program_mismatch_unexplained or not c.meta.get("program_mismatch_unexplained")))
    if all(ok(c) for c in graph.constraints):
        return graph
    return ConstraintGraph([c for c in graph.constraints if ok(c)], dict(graph.quantities), dict(graph.meta))


def sample_seed(seed: int, sample_id: str) -> int:
    """Deterministic per-sample seed from the config seed and the sample id."""
    return int(hashlib.sha1(f"{int(seed)}:{sample_id}".encode("utf-8")).hexdigest()[:15], 16)


def perturb_cfg(cfg: Any) -> Dict[str, Any]:
    """Normalise cfg["perturb_geometry"] (bool, None or partial dict) against the defaults."""
    out = dict(DEFAULT_CFG["perturb_geometry"])
    if isinstance(cfg, bool):
        out["enabled"] = cfg
    elif isinstance(cfg, dict):
        out.update(cfg)
    elif cfg is not None:
        raise TypeError(f"perturb_geometry must be a bool or a dict, got {type(cfg).__name__}")
    lo, hi = (float(v) for v in out["seam_err_mm"])
    if not 0 <= lo <= hi:
        raise ValueError(f"seam_err_mm must be [lo, hi] with 0 <= lo <= hi, got {out['seam_err_mm']}")
    if out["noise"] not in ("uniform", "gaussian"):
        raise ValueError(f"noise must be uniform | gaussian, got {out['noise']}")
    out["seam_err_mm"] = [lo, hi]
    out["enabled"] = bool(out["enabled"])
    return out


def perturb_pattern(pattern: Pattern, cfg: Any, sample_id: str) -> Tuple[Pattern, Dict[str, Any]]:
    """Perturbed copy of `pattern` (the input is not modified) and the perturbation record (JSON-able).

    1. Seam-length errors (`core.synth.inject_seam_error`): each stitch with probability `p_stitch` (at least
       `min_stitches`) has the end vertex of one side (a or b, random) moved along its chord by
       delta = +-U[seam_err_mm], so that side gets about |delta| longer or shorter.
    2. Vertex noise: every vertex and every Bezier control point moves by an independent per-coordinate offset
       bounded by `vertex_noise_mm` (uniform, or clipped gaussian with sigma = bound / 2).
    Topology, stitches and vertex / edge indices are unchanged, so targets built from the clean pattern stay valid.
    The same (cfg seed, sample_id) always gives the same perturbation.
    """
    pc = perturb_cfg(cfg)
    seed = sample_seed(pc["seed"], sample_id)
    rng = np.random.default_rng(seed)
    q = pattern.copy()
    n_st = len(q.stitches)
    lo, hi = pc["seam_err_mm"]
    pick = [k for k in range(n_st) if rng.random() < float(pc["p_stitch"])]
    need = min(int(pc["min_stitches"]), n_st) - len(pick)
    if need > 0:
        rest = [k for k in range(n_st) if k not in pick]
        pick = sorted(pick + [int(k) for k in rng.choice(rest, size=need, replace=False)])
    errors = []
    for k in pick:
        delta = float(rng.uniform(lo, hi)) * (1.0 if rng.random() < 0.5 else -1.0)
        side = "a" if rng.random() < 0.5 else "b"
        q = inject_seam_error(q, k, delta, side)
        errors.append({"stitch": k, "delta_mm": round(delta, 3), "side": side})
    bound = float(pc["vertex_noise_mm"])

    def noise(shape) -> np.ndarray:
        if bound <= 0:
            return np.zeros(shape)
        if pc["noise"] == "gaussian":
            return np.clip(rng.normal(0.0, bound / 2.0, size=shape), -bound, bound)
        return rng.uniform(-bound, bound, size=shape)

    for name in sorted(q.panels):
        pan = q.panels[name]
        pan.vertices = pan.vertices + noise(pan.vertices.shape)
        pan.sync_edges()
        for e in pan.edges:
            for i in range(1, len(e.pts) - 1):   # Bezier control points (lines and arcs have none)
                e.pts[i] = e.pts[i] + noise(2)
    q.meta.pop("injected", None)
    rec = {"enabled": True, "seed": int(pc["seed"]), "sample_seed": seed, "seam_err_mm": [lo, hi],
           "p_stitch": float(pc["p_stitch"]), "min_stitches": int(pc["min_stitches"]),
           "vertex_noise_mm": bound, "noise": pc["noise"], "seam_errors": errors}
    return q, rec


# =============================================================================================
# builder
# =============================================================================================
def _merge_cfg(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = json.loads(json.dumps(DEFAULT_CFG))
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "tasks":
            out[k].update(v)
        else:
            out[k] = v
    return out


def _out_paths(out_path: str) -> Tuple[str, Dict[str, str]]:
    base = out_path[:-6] if out_path.endswith(".jsonl") else out_path
    Path(base).parent.mkdir(parents=True, exist_ok=True)
    return base, {s: f"{base}.{s}.jsonl" for s in SPLITS}


def build_sft_jsonl(shards_dir: str, renders_dir: Optional[str], captions_jsonl: Optional[str], out_path: str,
                    cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build chat-format SFT JSONL files per split. Returns the stats dict (also written to <out>.stats.json)."""
    cfg = _merge_cfg(cfg)
    cfg["perturb_geometry"] = pert = perturb_cfg(cfg.get("perturb_geometry"))
    if cfg["target_format"] not in ("full", "geometry_only"):
        raise ValueError(f"target_format must be 'full' or 'geometry_only', got {cfg['target_format']!r}")
    ttypes = target_type_set(cfg)
    completeness = cfg["target_completeness"]
    if completeness not in TARGET_COMPLETENESS:
        raise ValueError(f"target_completeness must be one of {TARGET_COMPLETENESS}, got {completeness!r}")
    carry = completeness == "carry_declared"
    rng = np.random.default_rng(int(cfg["seed"]))
    raw, bad = read_shards(shards_dir)
    recs, hyg = enforce_split_hygiene(raw, cfg["split_ratios"], cfg["body_split_exempt"])
    renders = index_renders(renders_dir)
    gcd_imgs = gcd_images_by_id(cfg.get("gcd_index"))
    caps = read_captions(captions_jsonl)
    stats: Dict[str, Any] = {"n_shard_records": len(raw), "shard_errors": bad, "hygiene": hyg,
                             "dropped": {"load_error": 0, "no_image": 0, "too_long": 0, "no_task": 0,
                                         "edit_cross_split": 0, "edit_missing": 0, "incomplete_target": 0},
                             "counts": {s: {} for s in SPLITS}, "cfg": cfg, "target_types": list(ttypes),
                             "excluded_target_constraints": {}, "perturbed_samples": 0,
                             "intent_uncertain_by_type": {}, "n_target_constraints_before_filter": 0,
                             "vocab": FORMAT_VERSION}
    garments: Dict[str, Dict[str, Any]] = {}
    for r in recs:
        try:
            pat = Pattern.from_json(r["pattern"])
            gr = ConstraintGraph.from_json(r["constraints"])
        except Exception:  # noqa: BLE001 - malformed shard entry
            stats["dropped"]["load_error"] += 1
            continue
        imgs = gcd_imgs.get(str(r["id"])) or renders.get(str(r["id"]), [])
        if cfg["require_image"] and not imgs:
            stats["dropped"]["no_image"] += 1
            continue
        cap = caps.get(str(r["id"])) or caps.get(str(r["design_id"])) or []
        ex = stats["excluded_target_constraints"]
        carried: Dict[str, int] = {}
        for c in gr.constraints:
            if c.type not in ttypes:
                ex[c.type] = ex.get(c.type, 0) + 1
            elif carry and (c.meta.get("intent_uncertain") or c.meta.get("program_mismatch_unexplained")):
                lab = "intent_uncertain" if c.meta.get("intent_uncertain") else "program_mismatch_unexplained"
                carried[lab] = carried.get(lab, 0) + 1
            elif c.meta.get("intent_uncertain"):
                ex["intent_uncertain"] = ex.get("intent_uncertain", 0) + 1
                stats["intent_uncertain_by_type"][c.type] = stats["intent_uncertain_by_type"].get(c.type, 0) + 1
            elif c.meta.get("program_mismatch_unexplained") and not cfg["include_program_mismatch_unexplained"]:
                ex["program_mismatch_unexplained"] = ex.get("program_mismatch_unexplained", 0) + 1
        stats["n_target_constraints_before_filter"] += sum(1 for c in gr.constraints if c.type in ttypes)
        garments[str(r["id"])] = {"rec": r, "pattern": pat, "images": imgs,
                                  "graph": filter_graph(gr, ttypes, drop_uncertain=not carry,
                                                        include_program_mismatch_unexplained=carry or bool(
                                                            cfg["include_program_mismatch_unexplained"])),
                                  "carried": carried, "captions": cap}
        for lab, n in carried.items():
            stats.setdefault("carried_declared", {})[lab] = stats.setdefault("carried_declared", {}).get(lab, 0) + n
    train_ids = [k for k, g in garments.items() if g["rec"].get("split") == "train"]
    if cfg["limit"] and len(train_ids) > int(cfg["limit"]):
        # the shard order is split- and batch-sorted, so a prefix would drop whole splits and batches
        keep = set(rng.choice(len(train_ids), size=int(cfg["limit"]), replace=False).tolist())
        drop = {k for i, k in enumerate(train_ids) if i not in keep}
        garments = {k: g for k, g in garments.items() if k not in drop}
        stats["train_limited"] = {"limit": int(cfg["limit"]), "n_train_available": len(train_ids)}

    weights = {t: float(cfg["tasks"].get(t, 0.0)) for t in TASKS}
    base, paths = _out_paths(out_path)
    fhs = {s: open(paths[s], "w", encoding="utf-8") for s in SPLITS}
    target_tokens: List[int] = []
    n_written = 0

    def write(sample: Dict[str, Any], target: str) -> None:
        nonlocal n_written
        if completeness != "legacy" and (sample["task"] == "geo2con" or sample["target_format"] == "full"):
            _, _, probs = text_to_pattern(target, geometry_text=sample.get("geometry_text")
                                          if sample["target_format"] == "constraints" else None)
            if schema_violations(probs):   # D-029: a target that breaks iron rule 2 is a build error, not a sample
                stats["dropped"]["incomplete_target"] += 1
                it = stats.setdefault("incomplete_target_by_split", {})
                it[sample["split"]] = it.get(sample["split"], 0) + 1
                return
        nt = estimate_tokens(target)
        if nt > int(cfg["max_target_tokens"]):
            stats["dropped"]["too_long"] += 1
            tl = stats.setdefault("too_long_by_split", {})
            tl[sample["split"]] = tl.get(sample["split"], 0) + 1
            return
        target_tokens.append(nt)
        fhs[sample["split"]].write(json.dumps(sample, ensure_ascii=False) + "\n")
        c = stats["counts"][sample["split"]]
        c[sample["task"]] = c.get(sample["task"], 0) + 1
        n_written += 1

    try:
        for gid, g in garments.items():
            r, pat, gr = g["rec"], g["pattern"], g["graph"]
            avail = {"geo2con": weights["geo2con"]}
            if g["images"]:
                avail["img2pat"] = weights["img2pat"]
            if g["captions"]:
                avail["txt2pat"] = weights["txt2pat"]
            if g["images"] and g["captions"]:
                avail["imgtxt2pat"] = weights["imgtxt2pat"]
            avail = {k: v for k, v in avail.items() if v > 0}
            if not avail:
                stats["dropped"]["no_task"] += 1
                continue
            names = sorted(avail)
            p = np.asarray([avail[k] for k in names], float)
            k = min(int(cfg["samples_per_garment"]), len(names))
            chosen = rng.choice(names, size=k, replace=False, p=p / p.sum())
            for task in chosen:
                task = str(task)
                img = str(rng.choice(g["images"])) if g["images"] else None
                cap = str(rng.choice(g["captions"])) if g["captions"] else None
                compact = bool(rng.random() < float(cfg["compact_mirror_prob"])) and bool(gr.by_type("mirror"))
                kw = {"include_roles": cfg["include_roles"], "include_placement": cfg["include_placement"]}
                sample = {"id": f"{gid}:{task}", "garment_id": gid, "design_id": r["design_id"],
                          "body_id": r.get("body_id", ""), "split": r["split"], "task": task,
                          "meta": {"target_types": list(ttypes), "perturb_geometry": None, "vocab": FORMAT_VERSION}}
                if g["carried"]:
                    sample["meta"]["carried_declared"] = dict(g["carried"])   # D-029 provenance, not in the target
                if task == "geo2con":
                    geo_pat = pat
                    if pert["enabled"]:   # input geometry only; the target below uses the clean pattern
                        geo_pat, sample["meta"]["perturb_geometry"] = perturb_pattern(pat, pert, sample["id"])
                        stats["perturbed_samples"] += 1
                    geo = geometry_text(geo_pat, gr, stitch_lengths=bool(cfg["stitch_lengths_in_input"]), **kw)
                    target = constraints_text(pat, gr, **kw)
                    use_img = img if cfg["geo2con_with_image"] else None
                    sample.update({"target_format": "constraints", "geometry_text": geo, "compact_mirror": False,
                                   "images": [use_img] if use_img else []})
                    sample["messages"] = build_messages(task, image=use_img, geometry=geo, target=target,
                                                        system=cfg["system_prompt"])
                else:
                    if cfg["target_format"] == "geometry_only":
                        compact = False   # compact mirror mode needs mirror constraints in the target
                        target = geometry_text(pat, gr, **kw)
                    else:
                        target = pattern_to_text(pat, gr, compact, **kw)
                    use_img = img if task in ("img2pat", "imgtxt2pat") else None
                    sample.update({"target_format": cfg["target_format"], "compact_mirror": compact,
                                   "images": [use_img] if use_img else []})
                    sample["messages"] = build_messages(task, image=use_img, caption=cap, compact=compact,
                                                        target=target, system=cfg["system_prompt"])
                write(sample, target)

        # ---- editing pairs ---------------------------------------------------------------------
        if weights["edit"] > 0:
            edits = read_edits(cfg.get("edits_jsonl"))
            cap_n = int(np.ceil(weights["edit"] / max(sum(weights.values()), 1e-9) * max(len(garments), 1) * 2))
            for e in edits[:cap_n]:
                src, tgt = garments.get(str(e["source_id"])), garments.get(str(e["target_id"]))
                if src is None or tgt is None:
                    stats["dropped"]["edit_missing"] += 1
                    continue
                if src["rec"]["split"] != tgt["rec"]["split"]:
                    stats["dropped"]["edit_cross_split"] += 1
                    continue
                compact = bool(rng.random() < float(cfg["compact_mirror_prob"])) and bool(tgt["graph"].by_type("mirror"))
                kw = {"include_roles": cfg["include_roles"], "include_placement": cfg["include_placement"]}
                src_text = pattern_to_text(src["pattern"], src["graph"], compact, **kw)
                target = pattern_to_text(tgt["pattern"], tgt["graph"], compact, **kw)
                tr = tgt["rec"]
                sample = {"id": f"{e['source_id']}->{e['target_id']}:edit", "garment_id": str(e["target_id"]),
                          "source_id": str(e["source_id"]), "design_id": tr["design_id"],
                          "body_id": tr.get("body_id", ""), "split": tr["split"], "task": "edit",
                          "target_format": "full", "compact_mirror": compact, "images": [],
                          "meta": {"target_types": list(ttypes), "perturb_geometry": None, "vocab": FORMAT_VERSION},
                          "messages": build_messages("edit", source_text=src_text, instruction=e["instruction"],
                                                     compact=compact, target=target, system=cfg["system_prompt"])}
                write(sample, target)
    finally:
        for fh in fhs.values():
            fh.close()

    if target_tokens:
        a = np.asarray(target_tokens, float)
        stats["target_tokens_est"] = {"mean": float(a.mean()), "p95": float(np.percentile(a, 95)), "max": int(a.max())}
    stats["n_garments"] = len(garments)
    stats["n_samples"] = n_written
    stats["paths"] = paths
    # final hygiene audit on what was written
    written = []
    for s in SPLITS:
        with open(paths[s], encoding="utf-8") as fh:
            for line in fh:
                written.append(json.loads(line))
    stats["hygiene_written"] = check_split_hygiene(written, cfg["body_split_exempt"])
    with open(f"{base}.stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=1, default=str)
    return stats


# =============================================================================================
# offline dry run on synthetic garments
# =============================================================================================
def dry_run(out_dir: str, n: int = 40, seed: int = 0, cfg: Optional[Dict[str, Any]] = None,
            render: bool = True) -> Dict[str, Any]:
    """End-to-end offline pipeline on `synth_data` garments: shards + matplotlib renders + captions + edit pairs
    -> build_sft_jsonl. Two split-hygiene violations are injected on purpose and must be repaired."""
    from .synth_data import edit_variant, render_pattern_png, synth_dataset

    out = Path(out_dir)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    (out / "renders").mkdir(parents=True, exist_ok=True)
    ratios = _merge_cfg(cfg)["split_ratios"]
    ratios = {"train": 0.6, "val": 0.2, "test": 0.2} if n < 100 else ratios
    samples = synth_dataset(n, seed=seed)
    rows, caps, edits = [], [], []
    for i, s in enumerate(samples):
        split = split_for(s["design_id"], ratios)
        # body pools are disjoint per split (as a real split by body id would be)
        s["body_id"] = f"body-{split}-{i % 3}"
        s["id"] = f"{s['design_id']}-{s['body_id']}"
        s["split"] = split
    # injected violations: a design that re-appears in another split, a test body reused in train
    if len(samples) >= 4:
        samples[0]["body_id"] = "body-solo-0"
        samples[0]["id"] = f"{samples[0]['design_id']}-body-solo-0"
        dup = dict(samples[0])
        dup["body_id"] = "body-solo-1"
        dup["id"] = f"{dup['design_id']}-body-solo-1-dup"
        dup["split"] = "test" if samples[0]["split"] != "test" else "train"
        samples.append(dup)
        tr = next((s for s in samples if s["split"] == "train"), None)
        te = next((s for s in samples if s["split"] == "test"), None)
        if tr is not None and te is not None:
            leak = dict(tr)
            leak["design_id"] = tr["design_id"] + "-leak"
            leak["body_id"] = te["body_id"]
            leak["id"] = f"{leak['design_id']}-{leak['body_id']}"
            samples.append(leak)
    for k, s in enumerate(list(samples)):
        if k % 3 == 0 and s["family"] in ("bodice_half", "bodice_full", "gathered") and not s["id"].endswith("-dup") \
                and not s["design_id"].endswith("-leak"):
            v = edit_variant(s, seed=k)
            if v is not None:
                v["split"], v["body_id"] = s["split"], s["body_id"]
                v["id"] = s["id"] + "-edit"
                samples.append(v)
                edits.append({"source_id": s["id"], "target_id": v["id"], "instruction": v["instruction"]})
    for s in samples:
        rows.append({"id": s["id"], "design_id": s["design_id"], "body_id": s["body_id"],
                     "pattern": s["pattern"].to_json(), "constraints": s["graph"].to_json(), "split": s["split"]})
        caps.append({"id": s["id"], "caption": s["caption"]})
        if render:
            render_pattern_png(s["pattern"], str(out / "renders" / f"{s['id']}.png"))
    with open(out / "shards" / "shard-00000.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    with open(out / "captions.jsonl", "w", encoding="utf-8") as fh:
        for c in caps:
            fh.write(json.dumps(c) + "\n")
    with open(out / "edits.jsonl", "w", encoding="utf-8") as fh:
        for e in edits:
            fh.write(json.dumps(e) + "\n")
    c = dict(cfg or {})
    c.setdefault("edits_jsonl", str(out / "edits.jsonl"))
    c.setdefault("split_ratios", ratios)
    return build_sft_jsonl(str(out / "shards"), str(out / "renders") if render else None,
                           str(out / "captions.jsonl"), str(out / "sft.jsonl"), c)
