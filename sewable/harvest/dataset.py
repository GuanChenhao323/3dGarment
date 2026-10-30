"""JSONL dataset shards with leak-free splits by design id AND body id (CONVENTIONS §6, §9). E0 spike output.

    build_shards(spec_dir, out_dir, split_cfg) -> dict

Writes into out_dir:
    shards/<split>-<k:05d>.jsonl   one garment per line {"id", "design_id", "body_id", "pattern", "constraints", "split"}
    splits.json                    design ids / body ids per split, dropped samples, leak check, config
    stats.json                     per-type constraint counts (by provenance), consistency, coverage, modes

Split rule: a design's split is a stable hash of its design id. Bodies are split by a stable hash of the
body id as well, except bodies listed in `shared_bodies` (GarmentCodeData's neutral body is shared by every
design and cannot be split). A sample whose design split and body split disagree is dropped
(`body_policy: drop`, default), so no design and no non-shared body appears in two splits.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from . import HARVEST_VERSION
from .reinstantiate import NEUTRAL_BODY_ID, iter_harvest

SPLITS = ("train", "val", "test")
DEFAULT_SPLIT_CFG: Dict[str, Any] = {
    "fractions": {"train": 0.9, "val": 0.05, "test": 0.05},
    "seed": 0,
    "shard_size": 2000,
    "shared_bodies": [NEUTRAL_BODY_ID],
    "body_policy": "drop",          # drop | design_only (design_only leaks bodies; for debugging only)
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
    out = Path(out_dir)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if cfg["harvested_dir"]:
        source: Iterable[Dict[str, Any]] = _iter_from_index(Path(cfg["harvested_dir"]))
    else:
        source = iter_harvest(spec_dir, None, int(cfg["workers"]), pygarment=cfg["pygarment"], tol_mm=float(cfg["tol_mm"]))

    writer = _ShardWriter(out / "shards", cfg["shard_size"])
    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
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
            split = sample_split(line["design_id"], line["body_id"], cfg)
            if split is None:
                dropped.append({"id": line["id"], "design_id": line["design_id"], "body_id": line["body_id"],
                                "reason": "body split conflicts with design split"})
                continue
            if cfg["require_consistent"] and not line.get("all_pass"):
                dropped.append({"id": line["id"], "design_id": line["design_id"], "body_id": line["body_id"],
                                "reason": "consistency check failed"})
                continue
            g = line["_graph"]
            writer.write(split, {"id": line["id"], "design_id": line["design_id"], "body_id": line["body_id"],
                                 "pattern": line["_pattern"], "constraints": g, "split": split})
            kept.append({"id": line["id"], "design_id": line["design_id"], "body_id": line["body_id"], "split": split})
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
    by_split = {s: {"designs": sorted({k["design_id"] for k in kept if k["split"] == s}),
                    "bodies": sorted({k["body_id"] for k in kept if k["split"] == s}),
                    "n_samples": sum(k["split"] == s for k in kept)} for s in SPLITS}
    splits_doc = {"harvest_version": HARVEST_VERSION, "config": {k: v for k, v in cfg.items() if k != "pygarment"},
                  "rule": "design split = hash(design id); non-shared body split = hash(body id); conflicts dropped",
                  "shared_bodies": cfg["shared_bodies"], "splits": by_split, "dropped": dropped, "leak_check": leaks}
    (out / "splits.json").write_text(json.dumps(splits_doc, indent=1))

    n = len(kept)
    stats = {"harvest_version": HARVEST_VERSION, "spec_dir": str(spec_dir), "n_samples": n,
             "n_dropped": len(dropped), "n_errors": len(errors), "errors": errors[:100],
             "per_split": {s: by_split[s]["n_samples"] for s in SPLITS},
             "n_designs": len({k["design_id"] for k in kept}), "n_bodies": len({k["body_id"] for k in kept}),
             "modes": modes, "constraint_counts": counts, "constraint_counts_by_provenance": counts_prov,
             "constraint_counts_by_split": counts_split,
             "constraints_per_garment": {t: v / n for t, v in counts.items()} if n else {},
             "consistency": {"n_all_pass": n_pass, "pass_rate": (n_pass / n) if n else None,
                             "max_residual_mm": max_res if max_res != float("inf") else "inf",
                             "mean_coverage": (cov_sum / n) if n else None,
                             "harvested_stitch_coverage": (cov_h_sum / n_stitches) if n_stitches else None},
             "shards": writer.paths, "leak_check": leaks, "seconds": round(time.time() - t0, 2)}
    (out / "stats.json").write_text(json.dumps(stats, indent=1, default=str))
    return stats
