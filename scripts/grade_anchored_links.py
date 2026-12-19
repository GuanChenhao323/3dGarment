"""Grade original and anchor-conditional plans using a common reference and archived controls."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_switch_margin import evaluate, tables
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from seam_fragments import signature
from train_typed_links import ARMS


def diagnose(target, local, selected, correct):
    t = set(target)
    p = set(local["present"])
    control = set(local["rotated"])
    if len(t) != len(target) or len(p) != len(local["present"]):
        raise ValueError("Repeated names")
    failed = selected is None
    q = set() if failed else set(selected)
    if not failed and (not q or len(q) != len(selected)):
        raise ValueError("Empty or repeated selection")
    first = p ^ t
    last = q ^ t
    return {
        "target": len(t),
        "failed": int(failed),
        "rotation": int(t == control),
        "rotated_error": len(t ^ control),
        "local": int(not first),
        "final": int(not last),
        "fixed_set": int(bool(first) and not last),
        "lost_set": int(not first and bool(last)),
        "missing": len(t - p),
        "extra": len(p - t),
        "after_missing": len(t - q),
        "after_extra": len(q - t),
        "restored": len((t - p) & q),
        "removed": len((p - t) - q),
        "dropped": len((p & t) - q),
        "inserted": len((q - t) - p),
        "right_graph_wrong_names": int(correct and bool(last)),
        "wrong_graph_wrong_names": int(not correct and bool(last)),
        "wrong_graph_right_names": int(not correct and not last),
    }


def roster_table(rows):
    out = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not g:
            continue
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Wrong exposure")
        for k in g[0]["roster"]:
            z = [r["roster"][k] for r in g]
            out.append(
                dict(
                    support=tag,
                    method=k,
                    n=len(z),
                    **{f: sum(x[f] for x in z) for f in z[0]},
                )
            )
    return out


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        "anchored_link_draw": "plan_anchored_links",
        "typed_grade": "grade_typed_links",
        "interval_grade": "grade_interval_neighbors",
        "typed_draw": "plan_typed_links",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in sources}
    a, b, c, _ = [z[0] for z in src.values()]
    if not (
        a["original"] == b["draw"] == hashes["typed_draw"]
        and a["fit"] == digest(root / "anchored_link_fit/all/done.json")
        and a["plan"] == digest(Path("docs/anchored-links.md"))
        and a["paired"] == c["paired"] == digest(paired / "paired.json")
        and b["refs"] == c["refs"] == digest(refs)
    ):
        raise ValueError("Unpaired data")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": a["plan"],
        "inputs": hashes,
        "refs": c["refs"],
        "paired": c["paired"],
        "helpers": signature(
            (
                *sources.values(),
                "grade_switch_margin",
                "grade_conditional_links",
                "score_prefix_beam",
                "stitch_topology",
                "audit_ordered_instructions",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "audit_realized_graphs",
                "cluster_plan_rules",
                "summarize_visual_mates",
                "marginal_draw",
            )
        ),
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        row, old, prev, original = [
            checked(root / k, f, i) for k, (_, f) in src.items()
        ]
        if not (
            row["input"] == ids["typed_draw"] == old["input"][0]
            and all(row["plans"]["base_" + k] == original["plans"][k] for k in ARMS)
        ):
            raise ValueError("Different plans")
        ref = truth[i - 1]
        v = evaluate(row, old, prev, ref)
        names = [p["name"] for p in json.loads(ref["geometry_text"])["panels"]]
        roster = {
            k: diagnose(
                names, row["local"][k], row["plans"][k].get("slots"), s["incidence"]
            )
            for k, s in v["scores"].items()
        }
        rows.append(dict(rank=i, input=ids, **v, roster=roster))
    out = root / "anchored_link_grade"
    data = {k.replace("switchmargin_", "seamgate_"): v for k, v in tables(rows).items()}
    data["seamgate_rosters.csv"] = roster_table(rows)
    if not published:
        seal(out, stamp, rows, first, data)
    part = "first" if first else "all"
    m, files = inputs(out, part, Path(__file__).stem)
    if stamp != m or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different evaluation")
    for k, t in data.items():
        path = out / part / k
        if (
            path.read_bytes() != render(t)
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
