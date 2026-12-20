"""Evaluate the frozen selected index without reranking from the answer."""

import argparse
from pathlib import Path

import numpy as np
from audit_seam_menus import SEALED
from check_plan_evidence import render
from choice_evidence import MODES
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_shadow_planner import SPEC
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from rank_seam_probability import PLANS
from seam_fragments import signature

BASE = ("joint", "procedure")
ALL = (*BASE, *MODES)
CHECKS = ("both", "incidence", "oriented", "exact", "kind", "donor", "full")


def evaluate(pred, old):
    orig = old["options"]
    if len(orig) != 4 or old["pick"]["joint"] != 0 or set(pred) != set(MODES):
        raise ValueError("Unexpected policies")
    indices = {m: old["pick"][m] for m in BASE}
    for m, k in indices.items():
        if k not in range(4) or orig[k] != old["scores"][m]:
            raise ValueError("Different original scores")
    for name, v in pred.items():
        z = v["scores"]
        if (
            np.shape(z) != (4,)
            or not np.isfinite(z).all()
            or v["pick"] != int(np.argmax(z))
        ):
            raise ValueError("Changed decision")
        indices[name] = v["pick"]
    out = {m: orig[j] for m, j in indices.items()}
    for r in orig:
        if (
            not 0
            <= r["full"]
            <= r["donor"]
            <= r["kind"]
            <= r["oriented"]
            <= r["incidence"]
            <= r["both"]
            <= 1
        ):
            raise ValueError("Inconsistent labels")
    return {
        "scores": out,
        "index": indices,
        "possible": {k: max(v[k] for v in orig) for k in CHECKS},
    }


def decision(values):
    def change(tag, m, k="oriented"):
        return values[tag, "full"][k] - values[tag, m][k]

    return int(
        change("all", "joint") >= 5
        and all(change("all", m) > 0 for m in ("size", "cost", "shuffle"))
        and min(change(t, "joint") for t in ("novel", "unseen")) >= 0
        and min(change("all", m, "full") for m in BASE) >= 0
    )


def summarize(rows, training):
    counts = []
    effects = []
    moves = []
    for tag, n in SUPPORT.items():
        g = [v for v in rows if tag == "all" or v[tag]]
        if len(g) != n:
            raise ValueError("Cohort drift")
        for m in ALL:
            rec = {
                "support": tag,
                "n": n,
                "method": m,
                "changed": sum(v["index"][m] != 0 for v in g),
                **{
                    f"rank_{j + 1}": sum(v["index"][m] == j for v in g)
                    for j in range(4)
                },
                **{k: sum(v["scores"][m][k] for v in g) for k in CHECKS},
            }
            counts.append(rec)
        spec = [(m, k) for m in ALL if m != "full" for k in CHECKS]
        d = np.array(
            [[v["scores"]["full"][k] - v["scores"][m][k] for m, k in spec] for v in g]
        )
        for (m, k), col, ci in zip(
            spec, d.T, cluster([v["group"] for v in g], d), strict=True
        ):
            effects.append(
                {
                    "support": tag,
                    "control": m,
                    "metric": k,
                    "gain": int((col > 0).sum()),
                    "loss": int((col < 0).sum()),
                    **{k: ci[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
        for k in ("oriented", "full"):
            available = [
                v for v in g if v["possible"][k] and not v["scores"]["joint"][k]
            ]
            won = [v for v in available if v["scores"]["full"][k]]
            lost = [
                v for v in g if v["scores"]["joint"][k] and not v["scores"]["full"][k]
            ]
            item = {
                "support": tag,
                "endpoint": k,
                "available": len(available),
                "gain": len(won),
                "missed": len(available) - len(won),
                "lost": len(lost),
                "missed_first": sum(not v["index"]["full"] for v in available),
                "missed_swapped": sum(
                    v["index"]["full"] > 0 and not v["scores"]["full"][k]
                    for v in available
                ),
                "gained_full": sum(v["scores"]["full"]["full"] for v in won),
                "lost_full": sum(v["scores"]["joint"]["full"] for v in lost),
            }
            if item["missed_first"] + item["missed_swapped"] != item["missed"]:
                raise ValueError("Transition counts")
            moves.append(item)
    summary = {(v["support"], v["method"]): v for v in counts}
    if (
        summary["all", "joint"]["oriented"],
        summary["all", "joint"]["full"],
        summary["all", "procedure"]["full"],
    ) != (301, 100, 102):
        raise ValueError("Unexpected historical scores")
    return {
        "choicefit_counts.csv": counts,
        "choicefit_pairs.csv": effects,
        "choicefit_moves.csv": moves,
        "choicefit_train.csv": [training],
        "choicefit_gate.csv": [{"advance": decision(summary)}],
    }


def run(root, paired, refs, first, published):
    private(root)
    parent = root / "shadow_choice"
    fit = parent / "choice"
    picks = parent / "picks"
    h = root / "seam_mass_grade"
    src, ids = inputs(fit, "all", "learn_list_choice")
    a, af = inputs(picks, "all", "apply_list_choice")
    b, bf = inputs(h, "all", "grade_seam_probability")
    _, pilot = inputs(picks, "first", "apply_list_choice")
    if (
        len(af) != 500
        or set(af) != {f"case_{i:03d}.json" for i in range(1, 501)}
        or set(af) != {name for name in bf if name.endswith(".json")}
        or len(pilot) != 16
        or any(af[k] != v for k, v in pilot.items())
        or not src["spec"] == a["spec"] == digest(SPEC)
        or digest(fit / "all/done.json") != a["fit"]
        or digest(fit / "fit.json") != ids["fit.json"]
        or not b["inputs"][0] == a["plans"] == PLANS
        or digest(h / "all/done.json") != SEALED
        or not digest(paired / "paired.json")
        == src["paired"]
        == a["paired"]
        == b["paired"]
        or b["refs"] != digest(refs)
    ):
        raise ValueError("Unpaired records")
    training = read(fit / "fit.json")["support"]
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "input": digest(picks / "all/done.json"),
        "fit": a["fit"],
        "scores": SEALED,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(
                ("apply_list_choice", "grade_seam_probability", "cluster_plan_rules")
            ),
        },
    }
    out = parent / "grade"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Run changed")
    rows = []
    for i in PILOT if first else range(1, 501):
        row = checked(picks, af, i)
        old = checked(h, bf, i)
        if old["input"][0] != row["input"]:
            raise ValueError("Different image plan")
        key = f"case_{i:03d}.json"
        result = {
            "rank": i,
            "input": [af[key], bf[key]],
            **{k: old[k] for k in ("group", "unseen", "novel")},
            **evaluate(row["choices"], old),
        }
        if published and checked(out, idx, i) != {
            **result,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Different selected outcome")
        rows.append(result)
    tables = {} if first else summarize(rows, training)
    if published:
        for k, v in tables.items():
            if (
                not render(v)
                == (out / "all" / k).read_bytes()
                == (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed grades")
        print("All 500 choices and paired outcomes reproduced")
        return
    seal(out, meta, rows, first, tables)
    for name in tables:
        print(name, digest(out / "all" / name))
    print(
        "grade", digest(out / ("first" if first else "all") / "done.json"), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
