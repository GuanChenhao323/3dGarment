"""JSONL dataset shards with leak-free splits by design id AND body id (CONVENTIONS §6, §9). E0 spike output.

    build_shards(spec_dir, out_dir, split_cfg) -> dict

Writes into out_dir:
    shards/<split>-<k:05d>.jsonl   one garment per line {"id", "design_id", "body_id", "pattern", "constraints", "split",
                                   "split_source"}
    probe/body_heldout_{unseen,seen}_design-<k:05d>.jsonl  D-016 / D-023 body-held-out probes (official mode), same
                                   line format. Kept out of shards/
                                   on purpose: readers that glob shards/*.jsonl (sewable.gen.data) re-split unknown
                                   split names by hash, which would leak the probe's val/test designs into training.
    splits.json                    design ids / body ids per split, dropped / removed / duplicate / quarantined
                                   samples, leak check, config
    stats.json                     per-split counts, per-type constraint counts (by provenance), consistency, coverage

Split modes (`split_cfg.mode`):
    hash               a design's split is a stable hash of its design id. Bodies are split by a stable hash of the
                       body id as well, except bodies listed in `shared_bodies` (GarmentCodeData's neutral body is
                       shared by every design and cannot be split). A sample whose design split and body split
                       disagree is dropped (`body_policy: drop`, default), so no design and no non-shared body
                       appears in two splits.
    official_deleaked  D-008 + D-016, the main split. The GCD v2 official split file (`official_split`; it lists
                       default_body paths only) assigns designs. A design id listed in more than one split is removed
                       from all of them (`splits.json.removed`). A design id listed twice in one split (duplicated
                       batches) keeps its first path in sorted order (`splits.json.duplicates`), and only garments
                       from that batch are sharded. D-016 body rule: random bodies are shared across designs (archive
                       ids `body_<NNNNN>`, or `b<sha1>` hashes in old harvests), so val and test hold default_body
                       garments only. A random_body garment of a training design, or of a design absent from the file,
                       goes to train; one of a val/test design is dropped (`random_body_of_eval_design`). Body-held-out
                       probe: a random body is held out when sha1(seed:body_id) < `body_heldout_frac`; its garments
                       never enter train; those of val/test designs form `body_heldout_unseen_design`, those of
                       train designs `body_heldout_seen_design` (D-023, report only). Default-body garments absent
                       from the file go to train (D-021, `split_source: unlisted_design`) and are listed in
                       `not_in_official_split`. With `harvested_dir`, the D-022 misalignment test is pooled over all
                       listed runs and its quarantine (if triggered) applied here.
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
PROBE_SPLIT = "body_heldout_unseen_design"   # D-016 / D-023 probe: held-out body AND val/test design (official mode)
PROBE_SEEN_SPLIT = "body_heldout_seen_design"  # D-023 probe: held-out body, train design (report only, never a gate)
PROBE_SPLITS = (PROBE_SPLIT, PROBE_SEEN_SPLIT)
OFFICIAL_SPLIT_NAMES = {"training": "train", "validation": "val", "test": "test"}
BODY_DIRS = ("default_body", "random_body")
DEFAULT_SPLIT_CFG: Dict[str, Any] = {
    "mode": "hash",                 # hash | official_deleaked (D-008, the main split)
    "official_split": None,         # GarmentCodeData_v2_official_train_valid_test_data_split.json (official mode)
    "fractions": {"train": 0.9, "val": 0.05, "test": 0.05},
    "seed": 0,                      # hash mode: split hash; official mode: body-held-out hash (D-016)
    "body_heldout_frac": 0.05,      # official mode: fraction of random body ids held out for the D-016 probe
    "shard_size": 2000,
    "shared_bodies": [NEUTRAL_BODY_ID],
    "body_policy": "drop",          # drop | design_only (design_only leaks bodies; for debugging only). hash mode only
    "pygarment": "auto",            # auto | pygarment | fake | none
    "workers": 1,
    "tol_mm": 0.5,
    "harvested_dir": None,          # reuse harvest_directory outputs (one dir or a list) instead of re-harvesting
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


def body_is_heldout(body_id: str, frac: float, seed: int = 0) -> bool:
    """D-016 probe membership, a function of the body id alone: sha1(seed:body_id) -> [0, 1) below `frac`."""
    return int(hashlib.sha1(f"{seed}:{body_id}".encode()).hexdigest()[:13], 16) / float(16 ** 13) < float(frac)


def _leaks(splits: set, allow: Iterable[str] = ()) -> bool:
    """An id leaks when it is in two of train/val/test, or in train and a probe (the unseen-design probe shares its
    designs with val/test by construction, D-016). `allow`: probes this kind of id may share with train (designs of
    the D-023 seen-design probe are train designs; its bodies never are)."""
    splits = set(splits) - set(allow)
    main = splits & set(SPLITS)
    return len(main) > 1 or ("train" in main and bool(splits - set(SPLITS)))


def check_split_hygiene(samples: Iterable[Dict[str, Any]], shared_bodies: Iterable[str] = (NEUTRAL_BODY_ID,),
                        eval_designs: Optional[Iterable[str]] = None, neutral_eval: bool = False) -> List[str]:
    """Problems if any design id, or any non-shared body id, appears in more than one of train/val/test, or in train
    and the body_heldout probe. D-016 extras: `eval_designs` (val/test design ids of the split file) flags every
    non-shared-body (random_body) garment of such a design in train, even when no val/test garment of the design was
    kept; `neutral_eval` flags val/test garments with a non-shared body."""
    shared = set(shared_bodies)
    ev = set(eval_designs or ())
    d_sp: Dict[str, set] = {}
    b_sp: Dict[str, set] = {}
    problems: List[str] = []
    for s in samples:
        sp, d, b = s["split"], s["design_id"], s["body_id"]
        d_sp.setdefault(d, set()).add(sp)
        if b not in shared:
            b_sp.setdefault(b, set()).add(sp)
            if sp == "train" and d in ev:
                problems.append(f"random-body garment {s.get('id', d)} of eval design {d} in train")
            if neutral_eval and sp in ("val", "test"):
                problems.append(f"non-shared body {b} in {sp} ({s.get('id', d)})")
    order = SPLITS + PROBE_SPLITS
    for kind, seen in (("design", d_sp), ("body", b_sp)):
        for k, sps in seen.items():
            if _leaks(sps, (PROBE_SEEN_SPLIT,) if kind == "design" else ()):
                problems.append(f"{kind} {k} in " + " and ".join([x for x in order if x in sps] + sorted(sps - set(order))))
    return sorted(set(problems))


def split_overlap(samples: Iterable[Dict[str, Any]], shared_bodies: Iterable[str] = (NEUTRAL_BODY_ID,)) -> Dict[str, int]:
    """Number of design ids, and of non-shared body ids, found in more than one of train/val/test or in train and the
    body_heldout probe (D-008/D-016 verification: both 0)."""
    shared = set(shared_bodies)
    d_sp: Dict[str, set] = {}
    b_sp: Dict[str, set] = {}
    for s in samples:
        d_sp.setdefault(s["design_id"], set()).add(s["split"])
        if s["body_id"] not in shared:
            b_sp.setdefault(s["body_id"], set()).add(s["split"])
    return {"design_overlap": sum(_leaks(v, (PROBE_SEEN_SPLIT,)) for v in d_sp.values()),
            "body_overlap": sum(_leaks(v) for v in b_sp.values())}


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
    def __init__(self, root: Path, shard_size: int, roots: Optional[Dict[str, Path]] = None):
        self.root, self.size = root, max(1, int(shard_size))
        self.roots = roots or {}            # split -> folder other than root (the D-016 probe)
        self.files: Dict[str, Any] = {}
        self.count: Dict[str, int] = {s: 0 for s in SPLITS}
        self.paths: List[str] = []

    def write(self, split: str, obj: Dict[str, Any]) -> None:
        k = self.count.setdefault(split, 0)
        if k % self.size == 0:
            if split in self.files:
                self.files[split].close()
            root = self.roots.get(split, self.root)
            root.mkdir(parents=True, exist_ok=True)
            p = root / f"{split}-{k // self.size:05d}.jsonl"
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
    # harvested_dir may list several harvest runs (e.g. one per GCD batch); ids are unique across them (D-012)
    hd = cfg["harvested_dir"]
    hdirs = [Path(h) for h in (hd if isinstance(hd, (list, tuple)) else [hd])] if hd else []
    listed_q: Dict[str, str] = {}
    for h in hdirs:
        listed_q.update(_listed_quarantine(h))
    misalignment = None
    if hdirs:   # D-022: misalignment quarantine decided pooled over every harvested batch
        from .reinstantiate import pooled_misalignment_test
        misalignment = pooled_misalignment_test(hdirs)
        for i in misalignment["quarantine_ids"]:
            listed_q.setdefault(i, "label_misaligned (D-022)")
    if hdirs:
        source: Iterable[Dict[str, Any]] = (line for h in hdirs for line in _iter_from_index(h))
    else:
        source = iter_harvest(spec_dir, None, int(cfg["workers"]), pygarment=cfg["pygarment"], tol_mm=float(cfg["tol_mm"]))

    writer = _ShardWriter(out / "shards", cfg["shard_size"], {p: out / "probe" for p in PROBE_SPLITS})
    shared = set(cfg["shared_bodies"])
    ho_frac, ho_seed = float(cfg["body_heldout_frac"] or 0.0), cfg["seed"]
    heldout_bodies: set = set()             # D-016: held-out random body ids met (membership is per body id only)
    random_bodies: set = set()
    n_random_unlisted = 0                   # random_body garments of designs absent from the file, sent to train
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
    out_splits = SPLITS + (PROBE_SPLITS if official is not None else ())
    counts_split: Dict[str, Dict[str, int]] = {s: {} for s in out_splits}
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
                folder = line.get("body_folder") or ("default_body" if line["body_id"] in shared else "random_body")
                is_random = folder == "random_body" and line["body_id"] not in shared
                if did in removed_ids:
                    skipped["removed"] += 1
                    continue
                split_source = "official"
                if did not in official["assign"]:
                    # D-016 / D-021: designs absent from the official split file train only (default and random body)
                    kept_batch, split, split_source = None, "train", "unlisted_design"
                    if is_random:
                        n_random_unlisted += 1
                    else:
                        not_official.append({**ident, "dir": line.get("dir")})
                else:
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
                if (kept_batch is not None and kept_batch not in batches) or line["id"] in sharded_ids:
                    skipped["duplicate_batch"] += 1     # same design id in a duplicated batch that lost the tie
                    continue
                sharded_ids.add(line["id"])
                if is_random:                           # D-016 body rule and body-held-out probe
                    random_bodies.add(line["body_id"])
                    held = body_is_heldout(line["body_id"], ho_frac, ho_seed)
                    if held:
                        heldout_bodies.add(line["body_id"])
                    if split != "train":
                        if not held:
                            dropped.append({**ident, "reason": "random_body_of_eval_design", "design_split": split})
                            continue
                        split = PROBE_SPLIT
                    elif held:
                        split = PROBE_SEEN_SPLIT        # D-023: seen design, unseen body; never trains
            else:
                split = sample_split(line["design_id"], line["body_id"], cfg)
                split_source = "hash"
            if split is None:
                dropped.append({**ident, "reason": "body split conflicts with design split"})
                continue
            if cfg["require_consistent"] and not line.get("all_pass"):
                dropped.append({**ident, "reason": "consistency check failed"})
                continue
            g = line["_graph"]
            writer.write(split, {"id": line["id"], "design_id": line["design_id"], "body_id": line["body_id"],
                                 "pattern": line["_pattern"], "constraints": g, "split": split,
                                 "split_source": split_source})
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

    eval_designs = {d for d, (_, sp) in official["assign"].items() if sp != "train"} if official else None
    leaks = check_split_hygiene(kept, cfg["shared_bodies"], eval_designs, neutral_eval=official is not None)
    overlap = split_overlap(kept, cfg["shared_bodies"])
    by_split = {s: {"designs": sorted({k["design_id"] for k in kept if k["split"] == s}),
                    "bodies": sorted({k["body_id"] for k in kept if k["split"] == s}),
                    "n_samples": sum(k["split"] == s for k in kept)} for s in out_splits}
    n_by_rule = {r: sum(d["reason"] == r for d in dropped) for r in ("random_body_of_eval_design",)}
    body_heldout_doc = None
    if official is None:
        rule = "design split = hash(design id); non-shared body split = hash(body id); conflicts dropped"
    else:
        rule = ("official GCD v2 split minus design ids listed in several splits (D-008); an id listed twice in one "
                "split keeps its first path in sorted order; D-016: val/test default_body only, random_body of a train "
                "or unlisted design -> train, of a val/test design -> dropped; D-021: default_body of an unlisted design "
                "-> train (split_source unlisted_design); random bodies with "
                "sha1(seed:body_id) < body_heldout_frac never train; D-023: their val/test-design garments form "
                "body_heldout_unseen_design, their train-design garments body_heldout_seen_design (report only)")
        body_heldout_doc = {"frac": ho_frac, "seed": ho_seed, "n_random_bodies": len(random_bodies),
                            "n_heldout_bodies": len(heldout_bodies), "heldout_bodies": sorted(heldout_bodies),
                            "n_samples": by_split[PROBE_SPLIT]["n_samples"],
                            "n_probe_bodies": len(by_split[PROBE_SPLIT]["bodies"]),
                            "n_samples_seen_design": by_split[PROBE_SEEN_SPLIT]["n_samples"],
                            "n_probe_bodies_seen_design": len(by_split[PROBE_SEEN_SPLIT]["bodies"])}
    splits_doc = {"harvest_version": HARVEST_VERSION, "mode": mode,
                  "config": {k: v for k, v in cfg.items() if k != "pygarment"},
                  "rule": rule, "shared_bodies": cfg["shared_bodies"], "splits": by_split, "dropped": dropped,
                  "quarantined": quarantined, "leak_check": leaks, "overlap": overlap}
    if official is not None:
        splits_doc.update({"official_listed": official["n_listed"], "removed": official["removed"],
                           "duplicates": official["duplicates"], "not_in_official_split": not_official,
                           "n_random_body_not_in_official_to_train": n_random_unlisted,
                           "n_dropped_by_rule": n_by_rule, "body_heldout": body_heldout_doc})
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
             "n_random_body_not_in_official_to_train": n_random_unlisted,
             "n_dropped_by_rule": n_by_rule if official else {},
             "body_heldout": body_heldout_doc, "misalignment_pooled": misalignment,
             "per_split": {s: by_split[s]["n_samples"] for s in out_splits},
             "per_split_designs": {s: len(by_split[s]["designs"]) for s in out_splits},
             "per_split_bodies": {s: len(by_split[s]["bodies"]) for s in out_splits},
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
