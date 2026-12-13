"""Score fixed pools and blind combined selections separately from query-time recall."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from anonymous_pattern import supervision
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_fragment_votes import METHODS
from predict_panel_splices import cuts
from predict_stitch_program import digest, read, record_json
from probe_opening_bits import canonical
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_live_address import cohorts
from score_panel_splices import FIELDS
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.train import target_of

ALL = ("limited", *METHODS)


def select(plain, base, rows):
    merged = []
    for j, (a, z) in enumerate(zip(plain, base, strict=True)):
        merged.append((-z, 0, j, bytes(canonical(a["actions"]))))
    for j, r in enumerate(rows):
        merged.append((-r["score"], 1, j, bytes(canonical(r["actions"]))))
    seen = set()
    chosen = []
    for score, arm, j, key in sorted(merged):
        if not np.isfinite(score):
            raise ValueError("Score")
        if key not in seen:
            chosen.append((arm, j))
            seen.add(key)
            if len(chosen) == 8:
                break
    return chosen


def maximum(seq):
    return {k: max((a[k] for a in seq), default=0) for k in FIELDS}


def check_paths(v, plain, old, target, t, bank, keys, known, ends):
    cache = {}

    def grade(seq):
        k = bytes(canonical(seq))
        if k not in cache:
            d = compare(shape(seq), target)
            cache[k] = {i: d[i] for i in FIELDS}
        return cache[k]

    base = [grade(b["actions"]) for b in plain["beam"]]
    j = plain["picks"]["mean"]
    if (
        maximum(base) != old["scores"]["plain"]["any"]
        or maximum([base[j]] if base else []) != old["scores"]["plain"]["mean"]
    ):
        raise ValueError("Original scores changed")
    results = {}
    for m in ALL:
        rows = v["extra"][m]
        choices = select(plain["beam"], v["base"], rows)
        serial = set()
        candidates = []
        for r in rows:
            u, a, w, b = (r[k] for k in ("left", "prefix", "right", "skip"))
            s = r["actions"]
            z = bytes(canonical(s))
            if (
                s != bank[u][:a] + bank[w][b:]
                or ends[u][a] != ends[w][b]
                or keys[u] == keys[w]
                or z in serial
                or z in known
            ):
                raise ValueError("Invalid recombination")
            serial.add(z)
            candidates.append(grade(s))
        if len(serial) != 64 or len(choices) != 8:
            raise ValueError("Lost candidates")
        if m == "limited" and candidates != old["individual"]:
            raise ValueError("Pool mismatch")
        ranked = sorted(range(len(rows)), key=lambda j: -rows[j]["score"])
        joint = [(base, candidates)[a][j] for a, j in choices]
        results[m] = {
            "individual": candidates,
            "order": ranked,
            "choices": choices,
            "serial": int(t in serial),
            "metrics": {
                "first": joint[0],
                "eight": maximum(joint),
                "pool": maximum(candidates),
                "source": maximum(candidates[:8]),
                "ranked": maximum([candidates[j] for j in ranked[:8]]),
                "union": maximum(base + candidates),
            },
        }
    return results


def report(rows):
    groups = [(tag, "all", g, len(g)) for tag, g in cohorts(rows)]
    hard = [r for r in rows if r["unseen"] and r["population"] == "other"]
    groups.append(("unseen_other", "novel", [r for r in hard if r["novel"]], len(hard)))
    if [len(g) for _, _, g, _ in groups] != [500, 389, 111, 62, 303, 93, 54]:
        raise ValueError("Missing levels")
    table = []
    for tag, subset, g, n in groups:
        for m in ALL:
            for k in ("source", "ranked", "pool", "first", "eight", "union"):
                raw = [r["results"][m] for r in g]
                z = [a["metrics"][k] for a in raw]
                old = [r["control"]["mean" if k == "first" else "any"] for r in g]
                ctl = [r["results"]["limited"]["metrics"][k] for r in g]
                v = {
                    "support": tag,
                    "subset": subset,
                    "n": n,
                    "eligible": len(g),
                    "method": m,
                    "policy": k,
                    **{j: sum(r[j] for r in z) for j in FIELDS},
                    "serial_pool": sum(a["serial"] for a in raw),
                    "new_first": sum(a["choices"][0][0] for a in raw),
                }
                for j in ("oriented", "exact"):
                    for label, b in (("plain", old), ("limited", ctl)):
                        v[label + "_gain_" + j] = sum(
                            a[j] and not d[j] for a, d in zip(z, b, strict=True)
                        )
                        v[label + "_loss_" + j] = sum(
                            d[j] and not a[j] for a, d in zip(z, b, strict=True)
                        )
                table.append(v)
    return table


def run(data, paired, refs, pred, guide, prior, out):
    (pm, pf), (_, gf), (sm, sf) = [
        inputs(d, "all", m)
        for d, m in (
            (pred, "predict_fragment_votes"),
            (guide, "guide_openings"),
            (prior, "score_panel_splices"),
        )
    ]
    _, pilot = inputs(pred, "first", "predict_fragment_votes")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["guide"] != digest(guide / "all/done.json")
        or pm["pred"] != sm["pred"]
        or pm["paired"] != digest(paired / "paired.json")
        or pm["data"] != digest(data / "protocol.json")
        or digest(data / "shapes.npz")
        != read(data / "protocol.json")["files"]["shapes.npz"]
        or len(pilot) != 8
        or any(pf[k] != j for k, j in pilot.items())
    ):
        raise ValueError("Different archives")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        offsets = f["offsets"]
        steps = f["steps"][:, 0]
    bank = [steps[i:j].tolist() for i, j in pairwise(offsets)]
    keys = [bytes(canonical(t)) for t in bank]
    ends = [dict(cuts(t)) for t in bank]
    known = set(keys)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **pm["helpers"],
                **sm["helpers"],
                **signature(
                    (
                        "predict_fragment_votes",
                        "score_panel_splices",
                        "score_live_address",
                        "score_anonymous_beam",
                        "score_prefix_beam",
                    )
                ),
            },
            "pred": digest(pred / "all/done.json"),
            "old": digest(prior / "all/done.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, (ref, x) in enumerate(
        zip(cohort(paired, refs), records(paired / "geometry.val.jsonl"), strict=True),
        1,
    ):
        f = f"case_{i:03d}.json"
        v = checked(pred, pf, i)
        g = checked(guide, gf, i)
        b = checked(prior, sf, i)
        obj = json.loads(target_of(x))
        target = structure(obj)
        if (
            v["guide"] != gf[f]
            or v["input"] != b["input"]
            or ref["garment_id"] != x["garment_id"]
            or target != structure(json.loads(ref["geometry_text"]))
        ):
            raise ValueError("Mispaired inputs")
        t = bytes(
            canonical(supervision({**obj, "relations": [0] * len(obj["stitches"])})[1])
        )
        z = check_paths(v, g["plain"], b, target, t, bank, keys, known, ends)
        r = {
            "source": stamp,
            "input": pf[f],
            "prior": sf[f],
            "rank": i,
            "control": b["scores"]["plain"],
            "results": z,
            **{k: b[k] for k in ("unseen", "novel", "population")},
        }
        record_json(out / f, json.loads(json.dumps(r)))
        files[f] = digest(out / f)
        rows.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "all", files, {"scores.csv": report(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paired", "refs", "pred", "guide", "prior", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
