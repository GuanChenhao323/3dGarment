"""Classify invalid local combinations and partition graph losses after relaxation."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from audit_bundle_counts import vocabulary
from audit_realized_graphs import named
from audit_stitch_novelty import records
from boundary_bundles import encode
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import evaluate_atomic as study
from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

SPEC = Path("docs/atomic-pairs.md")
STUDY = "atomic_pairs"
GRADE = "e708f53981a4753b1f42f89888a94af3e093fd5481c2a82a07bd61644543de67"
TRANSITIONS = (("bundles", "free"), ("bundles", "masks"), ("masks", "free"))


def violations(key, v, opts):
    if v in opts:
        return set()
    if len(key) == 1:
        n = max(map(len, opts))
        if len(v) > n:
            return {"state"}

        def states(t):
            return tuple(x + 1 for x in t) + (0,) * (n - len(t))

        table = [states(t) for t in opts]
        x = states(v)
        if any(not any(t[i] == z for t in table) for i, z in enumerate(x)):
            return {"state"}
        if any(
            not any(t[i] == x[i] and t[j] == x[j] for t in table)
            for i, j in combinations(range(n), 2)
        ):
            return {"state_pair"}
        return set()
    live = set(v)
    bank = [set(t) for t in opts]
    support = set.union(*bank)
    if not live <= support:
        return {"absent_link"}
    out = set()
    for a in live:
        rows = [t for t in bank if a in t]
        if not live <= set.union(*rows):
            out.add("conflict")
        if not set.intersection(*rows) <= live:
            out.add("companion")
    return out


def audit(obj, vocab):
    result = Counter()
    for k, v in obj.items():
        opts = vocab.get(k, [()])
        if v not in opts:
            issues = violations(k, v, opts)
            result.update(issues)
            result["novel"] += 1
            if not issues:
                result["pair_ok"] += 1
    return {
        k: result[k]
        for k in (
            "novel",
            "pair_ok",
            "state",
            "state_pair",
            "absent_link",
            "conflict",
            "companion",
        )
    }


def evaluate(i, folder, source, target, vocab):
    g = checked(folder / "grade", source["grade"], i)
    e = checked(folder / "execute", source["execute"], i)
    if g["input"] != source["execute"][f"case_{i:03d}.json"]:
        raise ValueError("Unpaired records")
    metrics = {}
    for m in ("bundles", "masks", "free"):
        p = e["plans"][m]
        sizes, links = named(p)
        raw = encode(
            {
                "panels": [
                    {"name": k, "edges": range(n)} for k, n in sorted(sizes.items())
                ],
                "stitches": links,
            }
        )
        q = audit(raw, vocab)
        d = g["detail"][m]
        if (
            q["novel"] != d["new_masks"] + d["new_groups"]
            or q["absent_link"]
            or d["failed"]
        ):
            raise ValueError("Proposal drift")
        metrics[m] = {
            **q,
            "same": d["same_names"],
            "count_wrong": d["names_wrong_count"],
            "hit": g["scores"][m]["incidence"],
        }
    ref = audit(target, vocab)
    if (not ref["novel"]) != bool(g["coverage"]["bundles"]):
        raise ValueError("Support drift")
    return {
        "rank": i,
        "input": source["grade"][f"case_{i:03d}.json"],
        "old": g["coverage"]["bundles"],
        "free": g["coverage"]["free"],
        "target": ref,
        "methods": metrics,
        "novel": g["novel"],
        "unseen": g["unseen"],
    }


def blocked(q):
    return q["novel"] > q["pair_ok"]


def tables(rows):
    total = []
    effects = []
    support = []
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing reports")
        keep = sum(r["free"] and not r["old"] and not blocked(r["target"]) for r in sub)
        support.append(
            {
                "support": tag,
                "n": n,
                "old": sum(r["old"] for r in sub),
                "added": sum(r["free"] - r["old"] for r in sub),
                "kept": keep,
            }
        )
        for m in ("masks", "free"):
            q = [r["methods"][m] for r in sub]
            total.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{
                        k: sum(bool(y[k]) for y in q)
                        for k in (
                            "novel",
                            "state",
                            "state_pair",
                            "conflict",
                            "companion",
                        )
                    },
                    "both": sum(bool(y["conflict"] and y["companion"]) for y in q),
                    "blocked": sum(blocked(y) for y in q),
                    "blocked_correct": sum(blocked(y) and y["hit"] for y in q),
                }
            )
        for left, right in TRANSITIONS:
            pairs = [(r["methods"][left], r["methods"][right]) for r in sub]
            gain = [b for a, b in pairs if b["hit"] > a["hit"]]
            loss = [b for a, b in pairs if b["hit"] < a["hit"]]
            effects.append(
                {
                    "support": tag,
                    "before": left,
                    "after": right,
                    "gains": len(gain),
                    "losses": len(loss),
                    "gain_blocked": sum(map(blocked, gain)),
                    "loss_blocked": sum(map(blocked, loss)),
                    "lost_roster_mismatch": sum(1 - b["same"] for b in loss),
                    "lost_seam_total": sum(b["count_wrong"] for b in loss),
                    "lost_other": sum(b["same"] - b["count_wrong"] for b in loss),
                    "same_correct_roster": sum(
                        a["same"] and b["same"] and a["hit"] > b["hit"]
                        for a, b in pairs
                    ),
                    "same_correct_seams_wrong": sum(
                        a["same"] and b["count_wrong"] and a["hit"] > b["hit"]
                        for a, b in pairs
                    ),
                }
            )
    r = effects[0]
    return {
        "atom_pair_rules.csv": total,
        "atom_pair_effects.csv": effects,
        "atom_pair_support.csv": support,
        "atom_pair_gate.csv": [
            {
                "decode": int(
                    2 * r["loss_blocked"] >= r["losses"] and support[0]["kept"] > 0
                )
            }
        ],
    }


def run(root, paired, first, published):
    private(root)
    d = root / study.STUDY
    for stage in ("grade", "execute"):
        study.base.check(d / stage, "all")
    cfg = read(d / "grade/protocol.json")
    raw = paired / "geometry.val.jsonl"
    if (
        digest(d / "grade/all/done.json") != GRADE
        or digest(paired / "paired.json") != cfg["paired"]
        or cfg["helpers"] != study.signature(cfg["helpers"])
        or cfg["code"] != digest(Path(study.__file__))
        or digest(raw) != read(paired / "paired.json")["val"]["geometry"]["sha256"]
        or first
        and published
    ):
        raise ValueError("Evidence mismatch")
    source = {s: read(d / s / "all/done.json")["files"] for s in ("grade", "execute")}
    items = list(records(raw))
    if len(items) != 500:
        raise ValueError("Reference mismatch")
    vocab = dict(zip(*vocabulary(study.model.original(root, "all")), strict=True))
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "grade": GRADE,
        "paired": cfg["paired"],
    }
    out = root / STUDY
    out.mkdir(exist_ok=True)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        study.base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Stamp changed")
    if published:
        study.base.check(out, "all")
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        r = evaluate(i, d, source, encode(json.loads(target_of(items[i - 1]))), vocab)
        f = out / f"case_{i:03d}.json"
        val = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or not first and i in PILOT:
            if read(f) != val:
                raise ValueError("Replay differs")
        else:
            record_json(f, val)
        saved[f.name] = digest(f)
        rows.append(r)
    part = "first" if first else "all"
    reports = {} if first else tables(rows)
    if not published:
        finish(out, part, saved, reports)
    for name, t in reports.items():
        if (
            render(t) != (out / part / name).read_bytes()
            or published
            and render(t) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
