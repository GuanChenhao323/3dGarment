"""JSONL dataset shards with leak-free splits by design id AND body id (CONVENTIONS §6, §9). E0 spike output.

    build_shards(spec_dir, out_dir, split_cfg) -> dict

Writes into out_dir:
    shards/<split>-<k:05d>.jsonl   one garment per line {"id", "design_id", "body_id", "pattern", "constraints", "split"}
    splits.json                    design ids / body ids per split, dropped / removed / duplicate / quarantined
                                   samples, leak check, config
    stats.json                     per-split counts, per-type constraint counts (by provenance), consistency, coverage

Split modes (`split_cfg.mode`):
    hash               a design's split is a stable hash of its design id. Bodies are split by a stable hash of the
                       body id as well, except bodies listed in `shared_bodies` (GarmentCodeData's neutral body is
                       shared by every design and cannot be split). A sample whose design split and body split
                       disagree is dropped (`body_policy: drop`, default), so no design and no non-shared body
                       appears in two splits.
    official_deleaked  D-008, the main split. The GCD v2 official split file (`official_split`; it lists
                       default_body paths only) assigns designs. A design id listed in more than one split is removed
                       from all of them (`splits.json.removed`). A design id listed twice in one split (duplicated
                       batches) keeps its first path in sorted order (`splits.json.duplicates`), and only garments
                       from that batch are sharded. `random_body/<id>` follows its design. Random bodies are
                       per-garment measurement hashes, so body overlap is reported (`overlap`), not enforced.
Both modes exclude D-009 quarantined garments (string `quarantined` in pattern/graph meta or on the index line, or
an id in `<harvested_dir>/harvest_summary.json.quarantined`); they are listed in `splits.json.quarantined`.
Garments with `reinstantiation.match == False` but no quarantine are kept, their meta carried as-is.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import HARVEST_VERSION
from .reinstantiate import (NEUTRAL_BODY_DIRS, NEUTRAL_BODY_ID, _unwrap, body_id_for, find_garment_dirs, garment_files,
                            iter_harvest)

SPLITS = ("train", "val", "test")
OFFICIAL_SPLIT_NAMES = {"training": "train", "validation": "val", "test": "test"}
BODY_DIRS = ("default_body", "random_body")
DEFAULT_SPLIT_CFG: Dict[str, Any] = {
    "mode": "hash",                 # hash | official_deleaked (D-008, the main split)
    "official_split": None,         # GarmentCodeData_v2_official_train_valid_test_data_split.json (official mode)
    "fractions": {"train": 0.9, "val": 0.05, "test": 0.05},
    "seed": 0,
    "shard_size": 2000,
    "shared_bodies": [NEUTRAL_BODY_ID],
    "body_policy": "drop",          # drop | design_only (design_only leaks bodies; for debugging only). hash mode only
    "pygarment": "auto",            # auto | pygarment | fake | none
    "workers": 1,
    "tol_mm": 0.5,
    "harvested_dir": None,          # reuse harvest_directory outputs (harvest_index.jsonl) instead of re-harvesting
    "require_consistent": False,    # drop garments whose consistency check fails
}


def assign_split(key: str, fractions: Dict[str, float], seed: int = 0) -> str:
    """Stable split from sha1(seed:key) -> [0, 1) against cumulative fractions in train/val/test order."""
    h = int(hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()[:13], 16) / float(16 ** 13)
    tot = sum(fractions.get(s, 0.0) for s in SPLITS)
    acc = 0.0
    for s in SPLITS:
        acc += fractions.get(s, 0.0) / tot
        if h < acc:
            return s
    return SPLITS[-1]


def sample_split(design_id: str, body_id: str, cfg: Dict[str, Any]) -> Optional[str]:
    """Split of a (design, body) sample, or None when the body's split conflicts (dropped)."""
    ds = assign_split(f"design:{design_id}", cfg["fractions"], cfg["seed"])
    if body_id in cfg["shared_bodies"] or cfg["body_policy"] == "design_only":
        return ds
    bs = assign_split(f"body:{body_id}", cfg["fractions"], cfg["seed"])
    return ds if bs == ds else None


def check_split_hygiene(samples: Iterable[Dict[str, Any]], shared_bodies: Iterable[str] = (NEUTRAL_BODY_ID,)) -> List[str]:
    """Problems if any design id, or any non-shared body id, appears in more than one split."""
    shared = set(shared_bodies)
    seen_d: Dict[str, str] = {}
    seen_b: Dict[str, str] = {}
    problems: List[str] = []
    for s in samples:
        sp = s["split"]
        d, b = s["design_id"], s["body_id"]
        if seen_d.setdefault(d, sp) != sp:
            problems.append(f"design {d} in {seen_d[d]} and {sp}")
        if b not in shared and seen_b.setdefault(b, sp) != sp:
            problems.append(f"body {b} in {seen_b[b]} and {sp}")
    return sorted(set(problems))


def split_overlap(samples: Iterable[Dict[str, Any]], shared_bodies: Iterable[str] = (NEUTRAL_BODY_ID,)) -> Dict[str, int]:
    """Number of design ids, and of non-shared body ids, found in more than one split (D-008 verification: both 0)."""
    shared = set(shared_bodies)
    d_sp: Dict[str, set] = {}
    b_sp: Dict[str, set] = {}
    for s in samples:
        d_sp.setdefault(s["design_id"], set()).add(s["split"])
        if s["body_id"] not in shared:
            b_sp.setdefault(s["body_id"], set()).add(s["split"])
    return {"design_overlap": sum(len(v) > 1 for v in d_sp.values()),
            "body_overlap": sum(len(v) > 1 for v in b_sp.values())}


# ---------------------------------------------------------------------------------------------
# official split (D-008) and quarantine (D-009)
# ---------------------------------------------------------------------------------------------
def batch_and_design(path: Any) -> Tuple[Optional[str], str]:
    """('garments_5000_12', 'rand_X') from '.../garments_5000_12/default_body/rand_X'. The batch is the folder above
    default_body/ or random_body/ (None when neither is in the path)."""
    parts = [p for p in re.split(r"[\\/]+", str(path)) if p]
    for i in range(len(parts) - 2, 0, -1):
        if parts[i] in BODY_DIRS:
            return parts[i - 1], parts[-1]
    return None, parts[-1]


def load_official_split(path: Any) -> Dict[str, Any]:
    """De-leak the official split file. Returns {assign: design id -> (batch, split), removed, duplicates, n_listed}.

    removed:    design ids listed in more than one split, dropped from all of them (reason cross_split_design_id).
    duplicates: further paths of a design id listed more than once in one split; the first path in sorted order wins.
    """
    raw = json.loads(Path(path).read_text())
    paths: Dict[str, Dict[str, List[str]]] = {}
    n_listed: Dict[str, int] = {}
    for name, entries in raw.items():
        if name not in OFFICIAL_SPLIT_NAMES:
            raise ValueError(f"unknown split {name!r} in {path} (expected {sorted(OFFICIAL_SPLIT_NAMES)})")
        sp = OFFICIAL_SPLIT_NAMES[name]
        n_listed[sp] = len(entries)
        for e in entries:
            paths.setdefault(batch_and_design(e)[1], {}).setdefault(sp, []).append(e)
    assign: Dict[str, Tuple[Optional[str], str]] = {}
    removed: List[Dict[str, Any]] = []
    duplicates: List[Dict[str, Any]] = []
    for did in sorted(paths):
        by_sp = paths[did]
        if len(by_sp) > 1:
            removed.append({"design_id": did, "splits": [s for s in SPLITS if s in by_sp], "reason": "cross_split_design_id"})
            continue
        (sp, ps), = by_sp.items()
        ps = sorted(ps)
        assign[did] = (batch_and_design(ps[0])[0], sp)
        duplicates += [{"design_id": did, "split": sp, "path": p, "kept": ps[0]} for p in ps[1:]]
    return {"assign": assign, "removed": removed, "duplicates": duplicates, "n_listed": n_listed}


def _dirs_by_id(spec_dir: Any) -> Dict[str, List[str]]:
    """Sample id (`<design_id>__<body_id>`) -> garment folders under spec_dir, for harvest index lines without `dir`.
    Several folders share an id when batches duplicate a design id (their harvested files then collide)."""
    out: Dict[str, List[str]] = {}
    for gdir in find_garment_dirs(spec_dir):
        files = garment_files(gdir)
        if files["spec"] is None:
            continue
        did = files["spec"].name[: -len("_specification.json")] or gdir.name
        body = {} if NEUTRAL_BODY_DIRS[0] in gdir.parts else _unwrap(files["body"], "body")
        out.setdefault(f"{did}__{body_id_for(gdir, body)}", []).append(str(gdir))
    return out


def _listed_quarantine(harvested_dir: Optional[Path]) -> Dict[str, str]:
    p = harvested_dir / "harvest_summary.json" if harvested_dir else None
    if p is None or not p.exists():
        return {}
    return {q["id"]: q.get("reason") or "quarantined" for q in json.loads(p.read_text()).get("quarantined") or []}


def _quarantine_reason(line: Dict[str, Any], listed: Dict[str, str]) -> Optional[str]:
    """D-009: a string `quarantined` on the index line or in pattern/graph meta, or the id in harvest_summary.json."""
    for src in (line, (line.get("_pattern") or {}).get("meta") or {}, (line.get("_graph") or {}).get("meta") or {}):
        if isinstance(src.get("quarantined"), str) and src["quarantined"]:
            return src["quarantined"]
    return listed.get(line.get("id"))


def _iter_from_index(harvested_dir: Path) -> Iterable[Dict[str, Any]]:
    with open(harvested_dir / "harvest_index.jsonl") as f:
        for raw in f:
            line = json.loads(raw)
            if "error" in line:
                yield line
                continue
            line["_pattern"] = json.loads(Path(line["pattern_path"]).read_text())
            line["_graph"] = json.loads(Path(line["constraints_path"]).read_text())
            yield line


class _ShardWriter:
    def __init__(self, root: Path, shard_size: int):
        self.root, self.size = root, max(1, int(shard_size))
        self.files: Dict[str, Any] = {}
        self.count: Dict[str, int] = {s: 0 for s in SPLITS}
        self.paths: List[str] = []

    def write(self, split: str, obj: Dict[str, Any]) -> None:
        k = self.count[split]
        if k % self.size == 0:
            if split in self.files:
                self.files[split].close()
            p = self.root / f"{split}-{k // self.size:05d}.jsonl"
            self.files[split] = open(p, "w")
            self.paths.append(str(p))
        self.files[split].write(json.dumps(obj, separators=(",", ":"), default=str) + "\n")
        self.count[split] = k + 1

    def close(self) -> None:
        for f in self.files.values():
            f.close()


def build_shards(spec_dir, out_dir, split_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = {**DEFAULT_SPLIT_CFG, **(split_cfg or {})}
    cfg["fractions"] = {**DEFAULT_SPLIT_CFG["fractions"], **(split_cfg or {}).get("fractions", {})}
    mode = cfg["mode"]
    if mode not in ("hash", "official_deleaked"):
        raise ValueError(f"unknown split mode {mode!r} (hash | official_deleaked)")
    official = None
    if mode == "official_deleaked":
        if not cfg["official_split"]:
            raise ValueError("split mode official_deleaked needs split_cfg.official_split")
        official = load_official_split(cfg["official_split"])
    out = Path(out_dir)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hdir = Path(cfg["harvested_dir"]) if cfg["harvested_dir"] else None
    listed_q = _listed_quarantine(hdir)
    if hdir is not None:
        source: Iterable[Dict[str, Any]] = _iter_from_index(hdir)
    else:
        source = iter_harvest(spec_dir, None, int(cfg["workers"]), pygarment=cfg["pygarment"], tol_mm=float(cfg["tol_mm"]))

    writer = _ShardWriter(out / "shards", cfg["shard_size"])
    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    quarantined: List[Dict[str, Any]] = []
    not_official: List[Dict[str, Any]] = []
    # garments left out by the official-split de-leaking; dir_recovered / dir_ambiguous: index lines without `dir`
    # (ambiguous = several batches share the sample id, so the harvested file is whichever batch was written last)
    skipped = {"removed": 0, "duplicate_batch": 0, "dir_recovered": 0, "dir_ambiguous": 0}
    dir_map: Optional[Dict[str, List[str]]] = None
    sharded_ids: set = set()
    removed_ids = {r["design_id"] for r in official["removed"]} if official else set()
    counts: Dict[str, int] = {}
    counts_prov: Dict[str, Dict[str, int]] = {}
    counts_split: Dict[str, Dict[str, int]] = {s: {} for s in SPLITS}
    modes: Dict[str, int] = {}
    n_pass = 0
    cov_sum = cov_h_sum = 0.0
    max_res = 0.0
    n_stitches = 0
    try:
        for line in source:
            if "error" in line:
                errors.append({"id": line.get("id"), "dir": line.get("dir"), "error": line["error"]})
                continue
            ident = {"id": line["id"], "design_id": line["design_id"], "body_id": line["body_id"]}
            q = _quarantine_reason(line, listed_q)
            if q:
                quarantined.append({**ident, "reason": q})
                continue
            if official is not None:
                did = line["design_id"]
                if did in removed_ids:
                    skipped["removed"] += 1
                    continue
                if did not in official["assign"]:
                    not_official.append({**ident, "dir": line.get("dir")})
                    continue
                kept_batch, split = official["assign"][did]
                if line.get("batch"):          # D-012 index fields
                    batches = [line["batch"]]
                elif line.get("dir"):
                    batches = [batch_and_design(line["dir"])[0]]
                else:   # harvest index without `dir`: recover the folder(s) from the GCD tree
                    if dir_map is None:
                        dir_map = _dirs_by_id(spec_dir)
                    batches = [batch_and_design(d)[0] for d in dir_map.get(line["id"], [])]
                    skipped["dir_recovered"] += 1
                    skipped["dir_ambiguous"] += len(batches) > 1
                if kept_batch not in batches or line["id"] in sharded_ids:
                    skipped["duplicate_batch"] += 1     # same design id in a duplicated batch that lost the tie
                    continue
                sharded_ids.add(line["id"])
            else:
                split = sample_split(line["design_id"], line["body_id"], cfg)
            if split is None:
                dropped.append({**ident, "reason": "body split conflicts with design split"})
                continue
            if cfg["require_consistent"] and not line.get("all_pass"):
                dropped.append({**ident, "reason": "consistency check failed"})
                continue
            g = line["_graph"]
            writer.write(split, {"id": line["id"], "design_id": line["design_id"], "body_id": line["body_id"],
                                 "pattern": line["_pattern"], "constraints": g, "split": split})
            kept.append({**ident, "split": split})
            modes[line.get("mode", "unknown")] = modes.get(line.get("mode", "unknown"), 0) + 1
            for c in g["constraints"]:
                counts[c["type"]] = counts.get(c["type"], 0) + 1
                cp = counts_prov.setdefault(c["provenance"], {})
                cp[c["type"]] = cp.get(c["type"], 0) + 1
                counts_split[split][c["type"]] = counts_split[split].get(c["type"], 0) + 1
            n_pass += bool(line.get("all_pass"))
            cov_sum += float(line.get("coverage") or 0.0)
            n_stitches += len(line["_pattern"].get("stitches", []))
            mr = line.get("max_residual_mm")
            if mr == "inf":
                max_res = float("inf")
            elif isinstance(mr, (int, float)):
                max_res = max(max_res, float(mr))
            cov_h_sum += sum(1 for c in g["constraints"] if c["provenance"] == "harvested"
                             and c["type"] in ("seam_equal", "ease", "gather") and "stitch" in c.get("meta", {}))
    finally:
        writer.close()

    leaks = check_split_hygiene(kept, cfg["shared_bodies"])
    overlap = split_overlap(kept, cfg["shared_bodies"])
    by_split = {s: {"designs": sorted({k["design_id"] for k in kept if k["split"] == s}),
                    "bodies": sorted({k["body_id"] for k in kept if k["split"] == s}),
                    "n_samples": sum(k["split"] == s for k in kept)} for s in SPLITS}
    if official is None:
        rule = "design split = hash(design id); non-shared body split = hash(body id); conflicts dropped"
    else:
        rule = ("official GCD v2 split minus design ids listed in several splits (D-008); an id listed twice in one "
                "split keeps its first path in sorted order; random_body follows its design")
    splits_doc = {"harvest_version": HARVEST_VERSION, "mode": mode,
                  "config": {k: v for k, v in cfg.items() if k != "pygarment"},
                  "rule": rule, "shared_bodies": cfg["shared_bodies"], "splits": by_split, "dropped": dropped,
                  "quarantined": quarantined, "leak_check": leaks, "overlap": overlap}
    if official is not None:
        splits_doc.update({"official_listed": official["n_listed"], "removed": official["removed"],
                           "duplicates": official["duplicates"], "not_in_official_split": not_official})
    (out / "splits.json").write_text(json.dumps(splits_doc, indent=1))

    n = len(kept)
    stats = {"harvest_version": HARVEST_VERSION, "spec_dir": str(spec_dir), "mode": mode, "n_samples": n,
             "n_dropped": len(dropped), "n_errors": len(errors), "errors": errors[:100],
             "n_quarantined": len(quarantined),
             "n_removed_designs": len(official["removed"]) if official else 0,
             "n_removed_garments": skipped["removed"],
             "n_duplicates": len(official["duplicates"]) if official else 0,
             "n_duplicate_batch_garments": skipped["duplicate_batch"],
             "n_not_in_official_split": len(not_official),
             "n_dir_recovered": skipped["dir_recovered"], "n_dir_ambiguous": skipped["dir_ambiguous"],
             "official_listed": official["n_listed"] if official else None,
             "per_split": {s: by_split[s]["n_samples"] for s in SPLITS},
             "per_split_designs": {s: len(by_split[s]["designs"]) for s in SPLITS},
             "n_designs": len({k["design_id"] for k in kept}), "n_bodies": len({k["body_id"] for k in kept}),
             "modes": modes, "constraint_counts": counts, "constraint_counts_by_provenance": counts_prov,
             "constraint_counts_by_split": counts_split,
             "constraints_per_garment": {t: v / n for t, v in counts.items()} if n else {},
             "consistency": {"n_all_pass": n_pass, "pass_rate": (n_pass / n) if n else None,
                             "max_residual_mm": max_res if max_res != float("inf") else "inf",
                             "mean_coverage": (cov_sum / n) if n else None,
                             "harvested_stitch_coverage": (cov_h_sum / n_stitches) if n_stitches else None},
             "shards": writer.paths, "leak_check": leaks, "overlap": overlap, "seconds": round(time.time() - t0, 2)}
    (out / "stats.json").write_text(json.dumps(stats, indent=1, default=str))
    return stats
