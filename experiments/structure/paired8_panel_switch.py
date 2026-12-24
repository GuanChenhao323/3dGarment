"""Cross the two geometric panel maps with the two positions of each frozen drawing."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import interval

from experiments.structure import stitch_f1_loss as prev

base = prev.base
SPEC = Path("docs/paired8-panel-switch.md")
STUDY = "paired8_panel_switch"
PARENT = "0ddff9556eef64243d93bbc988bf20e9ee790a963e952241d2204507240c59d4"
METRICS = (
    "map_first",
    "map_last",
    "shape_first",
    "shape_last",
    "panel",
    "edge",
    "total",
)
ARMS = {"program": "emitted", "geometry": "procedure"}


def contributions(hits, denom):
    a, b, c, d = hits
    if not denom > 0 or min(hits) < 0 or max(hits) * 2 > denom:
        raise ValueError("Invalid hits")
    terms = np.array(
        [
            2 * (b - a),
            2 * (d - c),
            2 * (c - a),
            2 * (d - b),
            b - a + d - c,
            c - a + d - b,
            2 * (d - a),
        ]
    )
    if terms[4] + terms[5] != terms[6]:
        raise ValueError("Nonadditive decomposition")
    return terms / denom


def observed(p, gt, links):
    _, wrong, n = prev.prev.address(p, gt, links)
    return [n, n - len(wrong)]


def crossed(p, gt, panels, expected=None):
    lookup = {frozenset((tuple(s.a), tuple(s.b))): s.flip for s in gt.stitches}
    table = {}
    for k, v in panels.items():
        pairs = prev.prev.metrics.match_edges(p.panels[k], gt.panels[v])
        table.update({(k, i): (v, j) for i, j in pairs.items()})
    if expected is not None:
        for s, item in zip(p.stitches, expected, strict=True):
            pair = [table.get(tuple(s.a)), table.get(tuple(s.b))]
            assigned = pair if frozenset(pair) in lookup else None
            if assigned != (
                list(map(tuple, item["gt"])) if item["gt"] is not None else None
            ):
                raise ValueError("Changed endpoint address")
    n = m = 0
    for s in p.stitches:
        k = frozenset((table.get(tuple(s.a)), table.get(tuple(s.b))))
        if k in lookup:
            n += 1
            m += int(s.flip == lookup[k])
    return [n, m]


def audit(i, draw, grade, prior, raw, texts, ref):
    gt = base.reference(ref)[0]
    arms = {}
    for arm, p in ARMS.items():
        key = arm + "_" + p
        before = prior["arms"][arm + "_raw"]
        after = prior["arms"][key]
        verdict = grade["results"][key]
        if before is None:
            if after is not None or not verdict["generation_rejected"]:
                raise ValueError("Rejection mismatch")
            arms[arm] = None
            continue
        a, b = before["panels"], after["panels"]
        start = base.parse_output(texts[arm][i - 1], arm)[0]
        end = base.reconstruct(start, draw["drawings"][arm]["variants"], p)[0]
        if [(s.a, s.b, s.flip) for s in start.stitches] != [
            (s.a, s.b, s.flip) for s in end.stitches
        ]:
            raise ValueError("Different output topology")
        proof = grade["proof"][arm]
        z = proof["post"]
        post = z[z[p].get("owner", p)]["correspondence"]
        x, y = observed(start, gt, proof["initial"]), observed(end, gt, post)
        for old, obs in ((before, x), (after, y)):
            if obs != [old[k]["levels"][-1] for k in prev.MODES] or old["total"] != len(
                start.stitches
            ) + len(gt.stitches):
                raise ValueError("Diagonal mismatch")
        if a == b:
            cells = [x, x, y, y]
        else:
            if (
                crossed(start, gt, a, proof["initial"]) != x
                or crossed(end, gt, b, post) != y
            ):
                raise ValueError("Changed edge matcher")
            cells = [x, crossed(start, gt, b), crossed(end, gt, a), y]
        arms[arm] = {
            "cells": cells,
            "total": before["total"],
            "changed": int(a != b),
            "t2": int(verdict["t2"]) - int(raw[i, arm]["t2"]),
            "verified": int(verdict["verified"]),
        }
    return arms


def tables(rows):
    if [z["rank"] for z in rows] != list(range(1, 501)):
        raise ValueError("Missing input")
    totals = []
    terms = []
    for k in ARMS:
        for j, mode in enumerate(prev.MODES):
            values = []
            for row in rows:
                r = row["arms"][k]
                values.append(
                    contributions([c[j] for c in r["cells"]], r["total"])
                    if r
                    else np.zeros(7)
                )
            v = np.stack(values)
            for metric, (m, lo, hi) in zip(METRICS, interval(v), strict=True):
                terms.append(
                    {
                        "arm": k,
                        "mode": mode,
                        "n": 500,
                        "term": metric,
                        "diff_ppm": int(m),
                        "lo": int(lo),
                        "hi": int(hi),
                    }
                )
            for name, select in (
                ("all", lambda r: True),
                ("gain", lambda r: r and r["t2"] == 1),
                ("loss", lambda r: r and r["t2"] == -1),
                ("verified", lambda r: r and r["verified"]),
            ):
                ids = [i for i, z in enumerate(rows) if select(z["arms"][k])]
                changes = [
                    i
                    for i in ids
                    if rows[i]["arms"][k] and rows[i]["arms"][k]["changed"]
                ]
                totals.append(
                    {
                        "arm": k,
                        "mode": mode,
                        "subset": name,
                        "n": len(ids),
                        "changed": len(changes),
                        "different": int(np.count_nonzero(v[changes, 6])),
                        "up": int((v[changes, 6] > 0).sum()),
                        "down": int((v[changes, 6] < 0).sum()),
                        "effect": int(np.count_nonzero(v[changes, 4])),
                        "unchanged_map_loss": int(
                            sum(v[i, 6] < 0 for i in set(ids) - set(changes))
                        ),
                    }
                )
    return {"panel_switch_counts.csv": totals, "panel_switch_terms.csv": terms}


def run(val, adr, refs, root, published):
    base.private(root)
    folder = root / prev.STUDY
    idx = prev.bind(folder, PARENT)
    archive = root / prev.prev.STUDY
    proof = prev.bind(archive, prev.PARENT)
    hashes, get, raw, cases, texts, truth = base.load_sources(val, adr, refs)
    if (
        read(folder / "protocol.json")["code"] != digest(Path(prev.__file__))
        or hashes != read(archive / "protocol.json")["sources"]
    ):
        raise ValueError("Previous study changed")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": PARENT,
        "direction": digest(Path(prev.prev.__file__)),
        "refs": digest(refs),
        "helpers": base.signature(
            ("summarize_visual_mates", "paired8_transfer", "score_stitch_program")
        ),
        "matcher": digest(Path(prev.prev.metrics.__file__)),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed specification")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            d, g, sig = get(i)
            prior = base.archive(folder, idx, i)
            key = f"case_{i:03d}.json"
            if (
                prior["input"] != proof[key]
                or base.archive(archive, proof, i)["input"] != sig
                or cases[i - 1]["design_id"] != truth[i - 1]["design_id"]
            ):
                raise ValueError("Broken input chain")
            rows.append(
                {
                    "rank": i,
                    "input": idx[key],
                    "arms": audit(i, d, g, prior, raw, texts, truth[i - 1]),
                }
            )
            if i % 100 == 0:
                print(i, flush=True)
        prev.prev.model.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
