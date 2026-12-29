"""Trace an optimal signed assignment back to the native gathering controls."""

import argparse
import json
import subprocess
from pathlib import Path

import harvest_roundtrip as trace
from compare_visible_repairs import pair
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import branch_reader_cover as prev
from experiments.structure import native_gather_response as native

pred = prev.pred
SPEC = Path("docs/gather-response.md")
STUDY = "native_gather_response"
ARCHIVES = {
    prev.STUDY: "d2acce40fc8840591c0bbfd4ca4b7d50a2f6d827da6de77eb61bf6806fc0e564",
    prev.old.blind.STUDY: prev.ARCHIVES[prev.old.blind.STUDY],
    pred.STUDY: prev.ARCHIVES[pred.STUDY],
}


def selected(items, ref, folders):
    row, draw, plans = items
    p, g, hashes = trace.locate(ref, folders)
    seen = set()
    names = {k: trace._safe_name(k, seen) for k in p.panels}
    native_links = {}
    for s in p.stitches:
        c = g.seam_relation_for_stitch(s.a, s.b)
        a, b = [tuple(c.args[k]) for k in ("a", "b")]
        u, v = (names[a[0]], a[1]), (names[b[0]], b[1])
        native_links[pair(u, v)] = (c, a, b, u)
    proof = row["proofs"]["bundle"]["gather"]
    mapping = {tuple(a): tuple(b) for a, b in proof["map"]}
    chosen = dict(proof["chosen"])
    data = prev.named(plans["plans"]["global"])
    proposals = draw["results"]["own"]
    marks = {
        k: prev.annotated(data, ops=proposals["codes"][k])[1] for k in prev.READERS
    }
    grade = prev.old.grade
    target = grade.old.structure(json.loads(ref["geometry_text"]))
    truth = prev.annotated(target, truth=grade.expected(*grade.reference(ref)))[1]
    failures = {}
    seams = []
    for (a, b, _), (h, _, _) in zip(data[1], proposals["slots"], strict=True):
        reader = chosen[h]
        u, v = mapping[a], mapping[b]
        c, x, y, donor = native_links.pop(pair(u, v))
        q = truth[u][2]
        if (
            truth[u][0] != v
            or c.type != q[0]
            or (q[0] != "seam_equal" and q[1] != (donor == u))
        ):
            raise ValueError("Different reference")
        z = prev.quality(marks[reader][a][2], q)
        if z < 3 or z != prev.quality(marks[reader][b][2], truth[v][2]):
            raise ValueError("Lost role")
        if z == 4:
            continue
        failures.setdefault(h, set()).add(c.type)
        if c.type == "gather":
            seams.append(
                {
                    "bundle": h,
                    "donor": x,
                    "receiver": y,
                    "length": q[3],
                    "ratio": q[2],
                    "prediction": marks[reader][a][2][2],
                    "call": c.meta["rule_seq"],
                    "family": c.meta["lineage"]["class"],
                    "params": c.meta["lineage"]["design_params"],
                }
            )
    if (
        native_links
        or failures != {k: set(v) for k, v in proof["bad"]}
        or len({s["bundle"] for s in seams}) != proof["secondary"]
    ):
        raise ValueError("Changed failure witness")
    return p, g, hashes, seams


def evaluate(i, items, sig, ref, folders, verify):
    row = items[0]
    if any(row["input"][k] != sig[k] for k in sig if k != prev.STUDY):
        raise ValueError("Different source")
    if not row["new"] or not row["proofs"]["bundle"]["gather"]["secondary"]:
        return {"tested": 0, "new": row["new"]}
    p, g, hashes, seams = selected(items, ref, folders)
    name = ref["garment_id"].split("__")[-1]
    status, edits = native.experiment(p, g, name, seams)
    if verify:
        tag, raw = native.experiment(p, g, name, seams, cache=False, limit=2)
        if (
            tag != "ok"
            or tag != status
            or len(raw) != 2
            or any(edits[k] != v for k, v in raw.items())
        ):
            raise ValueError("Uncached replay failed")
    stats, sv = native.stats(seams, edits)
    print("case", i, status, stats["stable"], "of", len(edits), flush=True)
    return {
        "tested": 1,
        "new": 1,
        "status": status,
        "hashes": hashes,
        "seams": seams,
        "edits": edits,
        "stats": stats,
        "sv": sv,
    }


def tables(rows):
    seq = [r for r in rows if r["tested"]]
    if len(seq) != 26 or sum(r["new"] for r in rows) != 32:
        raise ValueError("Changed cohort")
    out = []
    levels = []
    for k, z in (
        ("all", seq),
        ("multiple", [r for r in seq if r["stats"]["bundles"] >= 3]),
    ):
        header = {
            "group": k,
            "n": len(z),
            "replayed": sum(r["status"] == "ok" for r in z),
        }
        out.append(
            {**header, **{j: sum(r["stats"][j] for r in z) for j in seq[0]["stats"]}}
        )
        for step in ("large", "small"):
            for limit in native.LIMITS:
                a = [r["stats"][step + str(limit)] for r in z if r["status"] == "ok"]
                levels.append(
                    {
                        **header,
                        "step": step,
                        "limit": limit,
                        "zero": a.count(0),
                        "one": a.count(1),
                        "two": a.count(2),
                        "more": sum(v >= 3 for v in a),
                        "rank_sum": sum(a),
                    }
                )
    reach = out[-1]
    return {
        "native_response_counts.csv": out,
        "native_response_ranks.csv": levels,
        "native_response_gate.csv": [
            {
                "n": reach["n"],
                "compressed": reach["compressed"],
                "advance": int(
                    reach["n"] > 0 and 2 * reach["compressed"] >= reach["n"]
                ),
            }
        ],
    }


def run(root, paired, refs, full, published):
    cfg = read(root / prev.STUDY / "protocol.json")
    if (
        cfg["refs"] != digest(refs)
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["code"] != digest(Path(prev.__file__))
    ):
        raise ValueError("Changed archive")
    folder = Path.home() / "GarmentCode"

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(folder), *args], text=True
        ).strip()

    if git("status", "--porcelain") or not Path(
        native.operators.__file__
    ).resolve().is_relative_to(folder.resolve()):
        raise ValueError("GarmentCode mismatch")
    stats = refs.parent / "sft.stats.json"
    folders = [Path(v).resolve().parent for v in read(stats)["cfg"]["gcd_index"]]
    if any(
        not d.is_relative_to(Path.home().resolve() / "sim_outputs") for d in folders
    ):
        raise ValueError("Read only home archives")
    tag = {
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "stats": digest(stats),
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "native": digest(Path(native.__file__)),
        "backend": git("rev-parse", "HEAD"),
        "helpers": signature(
            (
                "harvest_roundtrip",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_rule_recovery",
            )
        ),
        "harvest": [
            digest(Path("sewable/harvest") / (name + ".py"))
            for name in ("hooks", "reinstantiate")
        ],
    }
    if full:
        pred.old.base.check(root / STUDY, "first")
    pop = pred.old.cohort(paired, refs)
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(
            i, items, sig, pop[i - 1], folders, published and not full
        ),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
