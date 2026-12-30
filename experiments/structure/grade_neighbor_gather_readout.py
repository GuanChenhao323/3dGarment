"""Compare the same physical stitch addresses after sealing the auxiliary queries."""

import argparse
import json
from pathlib import Path

from compare_visible_repairs import pair
from paired8_transfer import load_sources
from predict_stitch_program import digest, read
from refine_generated_ease import original
from score_rule_recovery import agreement, expected, score
from score_stitch_program import reference
from seam_fragments import signature

from experiments.structure import audit_occupancy as history
from experiments.structure import neighbor_gather_readout as pred

STUDY = "grade_neighbor_gather_readout"
store = pred.store
check = pred.check
M = pred.METHODS
SOURCES = pred.parent.POLICIES
KEYS = (
    "generation_rejected",
    "failed",
    "gathers",
    "moved",
    "clipped",
    "matched",
    "complete",
    "kind",
    "side",
    "correct",
    "full_rule",
    "changed",
    "different",
    "address_changes",
)


def hits(stitches, links, truth, ops):
    by = {pair(*op[1:3]): op for op in ops}
    out = []
    for i, (s, z) in enumerate(zip(stitches, links, strict=True)):
        if z["source"] == "unmatched":
            continue
        check(z["source"] == "gt_match" and i == z["stitch"])
        a, b = z["gt"]
        kind, donor, value, length = truth[pair(a, b)]
        direction = tuple(s[int(tuple(a) != donor)])
        if agreement(kind, value, length, by[pair(*s[:2])], direction).get("three"):
            out.append(i)
    return out


def compare(rec, base, item, labels, stitches, links, role):
    if rec is None:
        check(base["generation_rejected"] and "invalid" in item)
        return {
            k: {**dict.fromkeys(KEYS, 0), "generation_rejected": 1, "hit": []}
            for k in M
        }
    old = original(item, None, role)["operations"]
    methods = rec["ops"]
    check(rec["peak_um"] <= 10000 and rec["moved"] <= rec["gathers"])
    out = {}
    for k in M:
        ops = methods[k]
        check([x[:3] for x in ops] == [x[:3] for x in old])
        z = score(labels, stitches, ops, links)["all"]
        check(
            z["complete"] == base["complete"]
            and z["match"] == base["matched"]
            and z["kind"] == base["kind"]
            and z["side"] == base["side"]
        )
        good = hits(stitches, links, labels, ops)
        check(len(good) == z["three"])
        modified = [
            op for op, start in zip(ops, methods["contour"], strict=True) if op != start
        ]
        check(
            len(modified) <= rec["moved"] and all(op[0] == "gather" for op in modified)
        )
        out[k] = {
            "generation_rejected": 0,
            "gathers": rec["gathers"],
            "moved": rec["moved"] if k != "contour" else 0,
            "failed": rec["failed"] if k != "contour" else 0,
            "clipped": rec["clipped"] if k == "reverse" else 0,
            **{m: z[m] for m in ("complete", "kind", "side", "full_rule")},
            "matched": z["match"],
            "correct": len(good),
            "hit": good,
            "changed": int(bool(modified)),
            "different": int(ops != methods["context"]),
            "address_changes": len(modified),
        }
    return out


def case(i, items, sig, src):
    plan, top = items
    get, _, cases, text, refs = src
    d, g, h = get(i)
    ref = refs[i - 1]
    check(
        plan["source_row"] == h["draw8"]
        and all(
            cases[i - 1][k] == ref[k] for k in ("design_id", "garment_id", "images")
        )
    )
    truth = expected(*reference(ref))
    results = {}
    for key in SOURCES:
        arm, role = key.split("_")
        item = d["drawings"][arm]
        stitches = links = None
        if "invalid" not in item:
            links = g["proof"][arm]["initial"]
            stitches = json.loads(text[arm][i - 1])["stitches"]
        results[key] = compare(
            plan["policies"][key], g["results"][key], item, truth, stitches, links, role
        )
    return {"unseen": top["unseen"], "results": results}


def tables(rows):
    totals = {}
    pairs = []
    for group, n in (("all", 500), ("unseen", 111)):
        sub = [r for r in rows if group == "all" or r["unseen"]]
        check(len(sub) == n)
        for source in SOURCES:
            cases = [r["results"][source] for r in sub]
            for k in M:
                totals[group, source, k] = {
                    "group": group,
                    "policy": source,
                    "method": k,
                    "n": n,
                    **{m: sum(r[k][m] for r in cases) for m in KEYS},
                }
            for control in ("contour", "reverse"):
                gains = losses = win = lose = 0
                for r in cases:
                    a, b = r["context"], r[control]
                    gains += len(set(a["hit"]) - set(b["hit"]))
                    losses += len(set(b["hit"]) - set(a["hit"]))
                    win += a["full_rule"] > b["full_rule"]
                    lose += a["full_rule"] < b["full_rule"]
                pairs.append(
                    {
                        "group": group,
                        "policy": source,
                        "control": control,
                        "n": n,
                        "gain": gains,
                        "loss": losses,
                        "win": win,
                        "lose": lose,
                        "tie": n - win - lose,
                    }
                )
    gate = {}
    for k, field in zip(
        SOURCES, ("emitted", "program_lookup", "geometry_lookup"), strict=True
    ):
        a, b, c = [totals["all", k, m]["full_rule"] for m in M]
        gate[field] = int(b > max(a, c) if k == SOURCES[0] else b >= a)
    gate["execute"] = int(all(gate.values()))
    return {
        "neighbor_readout.csv": list(totals.values()),
        "neighbor_readout_pairs.csv": pairs,
        "neighbor_readout_gate.csv": [gate],
    }


def run(root, val, adr, refs, archive, full, published):
    store.old.private(root)
    cfg = read(root / pred.STUDY / "protocol.json")
    hashes, *src = load_sources(val, adr, refs)
    check(
        cfg["draw"] == hashes["draw8"]
        and cfg["spec"] == digest(pred.SPEC)
        and cfg["code"] == digest(Path(pred.__file__))
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": {
            pred.STUDY: archive,
            history.level.STUDY: history.ARCS[history.level.STUDY],
        },
        "refs": digest(refs),
        "sources": hashes,
        "modules": [
            digest(Path(m.__file__)) for m in (pred, pred.parent, history, store)
        ],
        "helpers": signature(
            (
                "score_rule_recovery",
                "refine_generated_ease",
                "paired8_transfer",
                "predict_stitch_program",
                "score_stitch_program",
                "compare_visible_repairs",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: case(i, items, sig, src),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
