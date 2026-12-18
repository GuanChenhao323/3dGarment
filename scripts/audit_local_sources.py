"""Count recovered topology unavailable in either original draft, retrospectively."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_redraw import CROSS
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature

LOCAL = "9b532c95c6d2848eedae38059bab5b91c13f6b0e29235ad5e07377cbaf0f2457"
FIELDS = ("incidence", "oriented", "exact")
ARMS = ("local", "program")


def evidence(c, g):
    old = c["scores"]
    new = g["scores"]
    if any(old["menu"][k] != new["joint"][k] for k in FIELDS):
        raise ValueError("Changed baseline")
    return {
        k: {m: int(v[m]) for m in FIELDS}
        for k, v in {
            "geometry8": old["geometry"],
            "program8": old["program"],
            "joint": new["joint"],
            "local": new["local"],
            "program": new["program"],
        }.items()
    }


def counts(group, arm, metric):
    data = [r["hits"] for r in group]
    gains = [x for x in data if x[arm][metric] and not x["joint"][metric]]
    lost = [x for x in data if x["joint"][metric] and not x[arm][metric]]
    a = {"gain": len(gains), "loss": len(lost)}
    for label, u, v in (
        ("both", 1, 1),
        ("geometry", 1, 0),
        ("program", 0, 1),
        ("neither", 0, 0),
    ):
        a[label] = sum(
            x["geometry8"][metric] == u and x["program8"][metric] == v for x in gains
        )
    if sum(a.values()) != 2 * len(gains) + len(lost):
        raise ValueError("Not a partition")
    return a


def tables(rows):
    out = []
    for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        group = [r for r in rows if tag in r["tags"]]
        if len(group) != n:
            raise ValueError("Wrong stratum")
        for a in ARMS:
            for k in FIELDS:
                out.append(
                    {
                        "support": tag,
                        "method": a,
                        "metric": k,
                        "n": n,
                        **counts(group, a, k),
                    }
                )
    return {"local_draft_sources.csv": out}


def run(root, first, published):
    private(root)
    src = root / "local_draft_grade"
    old = root / "cross_generator"
    m, f = inputs(src, "all", "grade_local_draft_guidance")
    _, ff = inputs(old, "all", "cross_generator_coverage")
    if not (
        digest(src / "all/done.json") == LOCAL
        and m["sources"]["cross_generator"] == CROSS == digest(old / "all/done.json")
    ):
        raise ValueError("Stale inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "cross": CROSS,
        "grade": LOCAL,
        "helpers": signature(
            ("grade_local_draft_guidance", "cross_generator_coverage", "marginal_draw")
        ),
    }
    out = root / "local_draft_sources"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different aggregate")
        print("Verified guidance sources")
        return
    rows = []
    for i in PILOT if first else range(1, 501):
        g = checked(src, f, i)
        c = checked(old, ff, i)
        name = f"case_{i:03d}.json"
        if g["input"]["cross_generator"] != ff[name]:
            raise ValueError("Different rank")
        rows.append(
            {
                "rank": i,
                "input": [f[name], ff[name]],
                "hits": evidence(c, g),
                "tags": g["tags"],
            }
        )
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
