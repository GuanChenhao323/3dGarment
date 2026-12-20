"""Cross target-assisted structure and local-vector permissions on the same inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_bundle_counts import vocabulary
from audit_ordered_instructions import annotated, rings
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import conditional_role_limit as lim
from experiments.structure import evaluate_recurring as ev
from experiments.structure import evaluate_transitions as cycle
from sewable.gen.stitch_program import compact

SPEC = Path("docs/cross-structure-menus.md")
STUDY = "cross_structure_menus"
SEALED = {
    ev.STUDY + "/execute": cycle.DRAW,
    ev.STUDY + "/grade": cycle.GRADE,
    cycle.STUDY
    + "/execute": "207e947ea931b4ed7b2ec80f0e331a2d9727ab8701a0609b3009751122167867",
    cycle.STUDY
    + "/grade": "3f4dad215fcc728e6260c3fa5cd5cac39a3bd2fcac4e44fc8bf2fb152d637157",
    lim.STUDY: "2db1f0d659c4886705eae6140daf7fdd8eb4288ec71b373798a4b02523621f28",
}
LEVELS = ("signed", "kind", "direction", "full")
CATEGORIES = ("impossible", "already", "labels", "structure", "either", "both")


def classify(own, labels, structure, both):
    if not own <= min(labels, structure) <= max(labels, structure) <= both:
        raise ValueError("Non-nested support")
    if not both:
        return "impossible"
    if own:
        return "already"
    if labels and structure:
        return "either"
    if labels:
        return "labels"
    return "structure" if structure else "both"


def tables(rows):
    out = []
    partitions = []
    for label, n in SUPPORT.items():
        part = [r for r in rows if label == "all" or r[label]]
        if len(part) != n:
            raise ValueError("Incomplete sample")
        for a in cycle.ARMS:
            v = [r["values"][a] for r in part]
            for s in ("own", "four", "free"):
                if s == "free" and label != "novel":
                    continue
                for k in ("two", "all"):
                    out.append(
                        {
                            "support": label,
                            "reader": a,
                            "structure": s,
                            "menu": k,
                            "n": n,
                            **{
                                name: sum(t[s][k] >= i for t in v)
                                for i, name in enumerate(LEVELS, 1)
                            },
                        }
                    )
                if s == "own":
                    continue
                for i, name in enumerate(LEVELS, 1):
                    counts = dict.fromkeys(CATEGORIES, 0)
                    for t in v:
                        counts[
                            classify(
                                t["own"]["two"] >= i,
                                t["own"]["all"] >= i,
                                t[s]["two"] >= i,
                                t[s]["all"] >= i,
                            )
                        ] += 1
                    partitions.append(
                        {
                            "support": label,
                            "reader": a,
                            "structure_scope": s,
                            "metric": name,
                            **counts,
                        }
                    )
    return {"structuremenu_counts.csv": out, "structuremenu_partition.csv": partitions}


def evaluate(p, g, prior, old, free, meta, dec, z, target):
    truth = rings(target, False), rings(target, True)
    bank = meta["bank"]
    keys, vocab = vocabulary(meta)
    start = np.cumsum([0] + [max(1, len(e)) for e in bank])
    witnesses = {}
    for m in ev.ALL:
        v = p["plans"][m]
        if not g["scores"][m]["oriented"]:
            witnesses[m] = {arm: {"level": 0} for arm in (*cycle.ARMS, "all")}
            continue
        cols = (dec.offsets[:-1] + v["picks"]).tolist()
        complete = {h: list(range(len(bank[h]))) for h in cols if bank[h]}
        offers = {
            arm: {
                h: np.argsort(-z[arm][start[h] : start[h + 1]], kind="stable")[
                    :2
                ].tolist()
                for h in complete
            }
            for arm in cycle.ARMS
        }
        if m in cycle.ARMS and offers[m] != dict(prior["plans"][m]["options"]):
            raise ValueError("Different shortlist")
        witnesses[m] = {
            arm: cycle.bound(keys, vocab, bank, v, o, target, truth)
            for arm, o in {**offers, "all": complete}.items()
        }
        if not all(
            1 <= witnesses[m][a]["level"] <= witnesses[m]["all"]["level"]
            for a in cycle.ARMS
        ):
            raise ValueError("Incomplete fixed search")
    values = {}
    for a in cycle.ARMS:
        if json.loads(compact(witnesses[a][a])) != old["result"][a]["ceiling"]:
            raise ValueError("Inconsistent own search")
        t = {
            "own": {
                "two": witnesses[a][a]["level"],
                "all": witnesses[a]["all"]["level"],
            },
            "four": {
                "two": max(r[a]["level"] for r in witnesses.values()),
                "all": max(r["all"]["level"] for r in witnesses.values()),
            },
        }
        if free is not None:
            t["free"] = {
                "two": free["result"][a + "_two"]["level"],
                "all": free["result"]["all"]["level"],
            }
            if any(t["four"][k] > t["free"][k] for k in ("two", "all")):
                raise ValueError("Inconsistent full bound")
        values[a] = t
    return values, witnesses


def run(features, data, serial, plain, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    indices = {}
    for d, h in SEALED.items():
        ev.base.check(root / d, "all")
        if digest(root / d / "all/done.json") != h:
            raise ValueError("Different source")
        indices[d] = read(root / d / "all/done.json")["files"]
    x, files, meta, fits, dec = ev.workspace(
        features, data, serial, plain, root, paired
    )
    cfg = read(root / ev.STUDY / "grade/protocol.json")
    if (
        cfg["references"] != digest(refs)
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["fit"] != digest(root / ev.model.STUDY / "all/done.json")
    ):
        raise ValueError("Different evaluation")
    scores = lim.logits(root, x, meta, fits)
    truth = cohort(paired, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "protocol": digest(SPEC),
        "sources": SEALED,
        "modules": [
            digest(Path(m.__file__)) for m in (cycle, lim, ev, ev.model, ev.base)
        ],
        "helpers": signature(
            (
                "ordered_dictionary",
                "audit_bundle_counts",
                "decode_boundary_bundles",
                "read_bundle_roles",
                "boundary_bundles",
            )
        ),
    }
    out = root / STUDY
    part = "first" if first else "all"
    if first:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    else:
        ev.base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Different pilot")
    if published:
        ev.base.check(out, part)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        p, g, prior, old = (checked(root / k, indices[k], i) for k in list(SEALED)[:4])
        free = checked(root / lim.STUDY, indices[lim.STUDY], i) if g["novel"] else None
        if (
            p["input"] != files[name]
            or g["input"] != prior["input"]
            or prior["input"] != indices[ev.STUDY + "/execute"][name]
            or old["input"] != indices[cycle.STUDY + "/execute"][name]
        ):
            raise ValueError("Identity drift")
        r = truth[i - 1]
        tgt = annotated(
            structure(json.loads(r["geometry_text"])), truth=expected(*reference(r))
        )
        v, w = evaluate(
            p,
            g,
            prior,
            old,
            free,
            meta,
            dec,
            {a: scores[a][i - 1] for a in cycle.ARMS},
            tgt,
        )
        row = json.loads(
            compact(
                {
                    "source": digest(out / "protocol.json"),
                    "rank": i,
                    **{k: g[k] for k in ("novel", "unseen")},
                    "values": v,
                    "witnesses": w,
                }
            )
        )
        if published or not first and i in PILOT:
            if read(out / name) != row:
                raise ValueError("Changed row")
        else:
            record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if len(rows) % 100 == 0:
            print("checked", len(rows), flush=True)
    extra = tables(rows) if not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            f.read_bytes() != render(v)
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Report drift")
        print(k, digest(f))
    print(part, digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    group = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        group.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
