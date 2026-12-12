"""Diagnose ordered sewing structure at fixed panel and stitch counts."""

import argparse
import json
from pathlib import Path

import networkx as nx
from predict_remaining_counts import BLIND, ORACLE, verify
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_remaining_counts import ARMS
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import write

LEVELS = ("valid", "both", "incidence", "sewn_order", "oriented", "collapsed", "exact")


def sewn(data, flips):
    sizes, seams = data
    used = {v for a, b, _ in seams for v in (a, b)}
    renumber = {}
    reduced = {}
    for name, n in sizes.items():
        ports = [(name, i) for i in range(n) if (name, i) in used]
        reduced[name] = max(1, len(ports))
        renumber.update({v: (name, j) for j, v in enumerate(ports)})
    return contour_key(
        reduced, [(renumber[a], renumber[b], f if flips else 0) for a, b, f in seams]
    )


def incidence(data):
    sizes, seams = data
    g = nx.MultiGraph()
    g.add_nodes_from(sizes)
    g.add_edges_from((a[0], b[0]) for a, b, _ in seams)
    return g


def levels(data, target):
    if data is None:
        return dict.fromkeys(LEVELS, 0)
    both = all(len(a) == len(b) for a, b in zip(data, target, strict=True))
    values = [True, both]
    if both:
        values.extend(
            [
                nx.is_isomorphic(incidence(data), incidence(target)),
                sewn(data, False) == sewn(target, False),
                sewn(data, True) == sewn(target, True),
                contour_key(*data, True) == contour_key(*target, True),
                contour_key(*data) == contour_key(*target),
            ]
        )
    else:
        values.extend([False] * 5)
    if values != sorted(values, reverse=True):
        raise ValueError("Non-nested tests")
    return dict(zip(LEVELS, map(int, values), strict=True))


def summarize(rows):
    table = []
    for tag, g in groups(rows):
        for m in ARMS:
            prev = len(g)
            prior = sum(r[m]["complete"] for r in g)
            for k in LEVELS:
                matches = [r for r in g if r[m][k]]
                complete = sum(r[m]["complete"] for r in matches)
                table.append(
                    {
                        "support": tag,
                        "method": m,
                        "level": k,
                        "n": len(g),
                        "pass_count": len(matches),
                        "complete": complete,
                        "incomplete": len(matches) - complete,
                        "lost": prev - len(matches),
                        "lost_complete": prior - complete,
                        "lost_incomplete": prev - len(matches) - prior + complete,
                    }
                )
                prev, prior = len(matches), complete
    return table


def run(paired, refs, pred, decode, score, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    seal = read(score / "done.json")
    ctrl = read(score / "protocol.json")
    blind = decode / "blind"
    diag = decode / "diagnostic"
    original = read(pred / "sealed.json")
    meta = read(blind / "protocol.json")
    if (
        seal["source"] != digest(score / "protocol.json")
        or ctrl["n"] != 500
        or ctrl["code"] != digest(Path(__file__).with_name("score_remaining_counts.py"))
        or ctrl["helpers"] != signature(ctrl["helpers"])
        or ctrl["diagnostic"] != digest(diag / "done.json")
        or read(diag / "protocol.json")
        != {**meta, "blind": digest(blind / "done.json"), "reference": digest(refs)}
        or meta["base"] != digest(pred / "sealed.json")
        or meta["helpers"] != signature(meta["helpers"])
        or original["paired"] != digest(paired / "paired.json")
        or original["files"]["draw.json"] != digest(pred / "draw.json")
    ):
        raise ValueError("Changed run")
    draws = {
        "plain": read(pred / "draw.json"),
        **verify(blind, BLIND),
        **verify(diag, (ORACLE,)),
    }
    if any(len(v) != 500 for v in draws.values()):
        raise ValueError("Incomplete draws")
    cases = cohort(paired, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "input": digest(score / "done.json"),
            "helpers": signature(
                (
                    "score_coupled_images",
                    "predict_remaining_counts",
                    "solve_shared_lengths",
                    "stitch_topology",
                )
            ),
        },
    )
    rows = []
    files = {}
    stamp = digest(out / "protocol.json")
    for i, c in enumerate(cases[: 8 if first else 500], 1):
        name = f"case_{i:03d}.json"
        if seal["files"][name] != digest(score / name):
            raise ValueError("Stale row")
        old = read(score / name)
        if old["rank"] != i or old["source"] != seal["source"]:
            raise ValueError("Wrong row")
        target = structure(json.loads(c["geometry_text"]))
        row = {"rank": i, "unseen": old["unseen"], "source": stamp}
        for m in ARMS:
            d = draws[m][i - 1]
            z = levels(
                structure(d["geometry"]) if d["status"] == "ok" else None, target
            )
            if d["rank"] != i or any(
                z[k] != old[m][k] for k in ("valid", "both", "collapsed", "exact")
            ):
                raise ValueError("Changed alignment")
            row[m] = {**z, "complete": old[m]["complete"]}
        record_json(out / name, row)
        rows.append(row)
        files[name] = digest(out / name)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    table = summarize(rows)
    write(folder / "summary.csv", table)
    record_json(
        folder / "done.json",
        {"source": stamp, "files": files, "table": digest(folder / "summary.csv")},
    )
    print("complete", len(rows), len(table), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "pred", "decode", "score", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
