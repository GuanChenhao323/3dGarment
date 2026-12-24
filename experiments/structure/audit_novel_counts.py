"""Join archived graph witnesses and regrade count-conditioned actions."""

import argparse
import json
import math
from pathlib import Path

from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from stitch_topology import structure

from experiments.structure import evaluate_walk as base
from experiments.structure.predict_pinned_resize import bind

SPEC = Path("docs/novel-counts.md")
STUDY = "audit_novel_counts"
ARCHIVES = {
    "audit_vector_correspondence": "e0884cc2fc2bb643e8a85cef713a86a2833e5f6c0354e0213672295b93611936",
    "degree_coverage/grade": "6d069212f86da3f3f2667db546587f070475c60b494c74f377879a33d61f37cd",
    "port_panels/graph_reserve_grade": "05da19c0a90d5705284d79a50fa0de7babdf0fc32d069a48844bb5a1efa69001",
    "port_panels/slot_ceiling": "9862f4e5dfd677592d860a5434bcda812c305a4f69a97331d2ce634457b8f2b2",
    "count_conditioning_v2": "b026ed3bff026ed3c09fcdb08a33e6778d192cc97d3cc19b9b6096befe591724",
    "profile_conditioning": "901f13873a15e5016761cc0484b66515895942484ff2694379f1597639bb3ea7",
    "local_recombination": "e600e123eca3adce28541710cab6eef5c22a96854f29e13d9f027ecdd8bf4c93",
}


def gap(a, b):
    delta = b - a
    if not math.isfinite(delta) or delta < -1e-5:
        raise ValueError("Contradictory fine costs")
    return int(delta > 1e-5)


def audit(v, d, r, s, extra, ref):
    if any(x[k] != v[k] for k in ("novel", "unseen") for x in (d, r, s)) or bool(
        extra
    ) != bool(v["novel"]):
        raise ValueError("Different population")
    a = v["levels"]
    first = d["outputs"]["first"]["scores"]
    if any(
        a[k] != first[j]
        for k, j in (("incidence", "graph"), ("oriented", "sewn"), ("exact", "exact"))
    ):
        raise ValueError("Different first result")
    if not extra:
        return {"novel": 0}
    c, p, l = extra
    if not l["novel"]:
        raise ValueError("Local inventory mismatch")
    plans = [c["plans"]["joint"], c["plans"]["exact_counts"], p["plan"]]
    target = structure(json.loads(ref["geometry_text"]))
    levels = [compare(shape(t["actions"]), target) for t in plans]
    for x, y in zip(
        levels,
        (c["scores"]["joint"], c["scores"]["exact_counts"], p["scores"]["profile"]),
        strict=True,
    ):
        if not x["valid"] or any(x[k] != y[k] for k in x):
            raise ValueError("Changed grade")
    if levels[0] != a or not levels[1]["both"] or not p["scores"]["profile"]["degrees"]:
        raise ValueError("Wrong conditioning")
    f, t, h = [x["fine"] for x in plans]
    four = d["outputs"]["original"]["scores"]
    port = r["pool"]["pool_hit"]
    local = l["summary"]
    group = "graph" if a["incidence"] else ("totals_only" if a["both"] else "miss")
    stats = {
        "four": four["graph"],
        "port": port,
        "shared": four["graph"] * port,
        "either": max(four["graph"], port),
        "four_signed": four["sewn"],
        "local_two": local["top_two"]["incidence"],
        "local_full": local["vocabulary"]["incidence"],
        "outside": int(
            not (four["graph"] or port) and local["vocabulary"]["incidence"]
        ),
        "slot_four": s["scores"]["four"]["supported"],
        "slot_full": s["scores"]["full"]["supported"],
        "cost_totals": gap(f, t),
        "cost_profile": gap(t, h),
    }
    for arm, z in zip(("first", "totals", "profile"), levels, strict=True):
        for k in ("incidence", "oriented", "exact"):
            stats[arm + "_" + k] = z[k]
    return {"novel": 1, "group": group, "stats": stats}


def tables(rows):
    new = [r for r in rows if r["novel"]]
    if len(rows) != 500 or len(new) != 42:
        raise ValueError("Incomplete cohort")
    sums = []
    pairs = []
    for group in ("all", "miss", "totals_only", "graph"):
        xs = [r["stats"] for r in new if group == "all" or group == r["group"]]
        sums.append(
            {"group": group, "n": len(xs), **{k: sum(x[k] for x in xs) for k in xs[0]}}
        )
        for left, right in (
            ("four", "port"),
            ("either", "profile_incidence"),
            ("four_signed", "profile_oriented"),
            ("totals_incidence", "profile_incidence"),
            ("cost_profile", "profile_incidence"),
            ("slot_full", "local_full"),
        ):
            cells = {
                f"n{i}{j}": sum(x[left] == i and x[right] == j for x in xs)
                for i in range(2)
                for j in range(2)
            }
            if sum(cells.values()) != len(xs):
                raise ValueError("Non-binary evidence")
            pairs.append(dict(group=group, left=left, right=right, **cells))
    return {"novel_counts.csv": sums, "novel_counts_pairs.csv": pairs}


def run(root, paired, refs, published):
    private(root)
    truth = cohort(paired, refs)
    archives = [(root / d, bind(root / d, h)) for d, h in ARCHIVES.items()]
    for j in (0, 1, 6):
        if read(archives[j][0] / "protocol.json")["refs"] != digest(refs):
            raise ValueError("Different reference file")
    ranks = range(1, 501)
    novel = [i for i in ranks if f"case_{i:03d}.json" in archives[4][1]]
    if len(novel) != 42 or any(
        {k for k in idx if k.startswith("case_")}
        != {f"case_{i:03d}.json" for i in (ranks if j < 4 else novel)}
        for j, (_, idx) in enumerate(archives)
    ):
        raise ValueError("Wrong rank set")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    for part, ids in (("first", novel[:8]), ("all", ranks)):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        rows = []
        for i in ids:
            f = out / f"case_{i:03d}.json"
            common = [checked(d, idx, i) for d, idx in archives[:4]]
            extra = (
                [checked(d, idx, i) for d, idx in archives[4:]] if i in novel else []
            )
            if extra and extra[1]["input"] != archives[4][1][f.name]:
                raise ValueError("Wrong parent")
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                **audit(*common, extra, truth[i - 1]),
            }
            if not published and (part == "first" or i not in novel[:8]):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Changed audit")
            files[f.name] = digest(f)
            rows.append(obj)
        reports = tables(rows) if part == "all" else {}
        if not published:
            finish(out, part, files, reports)
        base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale aggregate")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
