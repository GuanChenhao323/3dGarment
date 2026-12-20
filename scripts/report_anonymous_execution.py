"""Audit the two Panel amount interventions against their common frozen draft."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from exchange_free_role_amounts import MEASURES
from execute_anonymous_amounts import BLIND, PLAN, SCORES, SLOTS
from execute_free_panel_roles import SLOTS as PRIOR_SLOTS
from grade_joint_commands import ALL
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from report_free_panel_roles import FIELDS, summaries
from seam_fragments import signature
from trace_command_transfer import LABELS, SOURCES

COMPARE = ("panel", "structure", "original", "mode", "equal")
ARMS = ("raw", *COMPARE, "context")


def roles(ops):
    return [x[:2] if x else 0 for x in ops]


def validate(d, p, prior, g, c, sol, last, initial):
    scores = {}
    combined = d["entries"] + sol["fresh"]
    prior_entries = d["entries"] + prior["fresh"]
    if (
        any(last[k] != initial[k] or c[k] != last[k] for k in LABELS)
        or sol["new"] != last["new"]
    ):
        raise ValueError("Changed population or solve count")
    for s in ALL:
        before = initial["runs"][s]
        cases = last["runs"][s]
        v = p["runs"][s]
        u = d["entries"][d["runs"][s]["original"]]["draft"]
        if v is not None and v["draft"] != u:
            raise ValueError("Changed base")
        for m in ("raw", "equal", "mode", "original"):
            if before[m] != g["scores"][s][m] or m in cases and before[m] != cases[m]:
                raise ValueError("Changed control")
        z = before["panel"]
        base = c["scores"][s]["panel"]["base"]
        if z["valid"] and (
            z["full_rule"] != base[MEASURES.index("mapped")]
            or z["hits"] != base[MEASURES.index("correct")]
        ):
            raise ValueError("Different Panel baseline")
        for slot, k in SLOTS.items():
            if k not in ("structure", "context"):
                continue
            entry = combined[sol["runs"][s][slot]]
            z = cases[k]
            ops = v["panel"][k] if v is not None else []
            if entry["draft"] != u or entry["rules"] != ops:
                raise ValueError("Changed intervention")
            if v is not None:
                original = v["panel"]["original"]
                if roles(ops) != roles(original):
                    raise ValueError("Changed operation or donor")
                idx = next(
                    slot for slot, name in PRIOR_SLOTS.items() if name == "panel"
                )
                e = prior_entries[prior["runs"][s][idx]]
                if e["draft"] != u or e["rules"] != original:
                    raise ValueError("Missing common program")
            if sum(z[q] for q in FIELDS[:4]) != 1 or z["peak_um"] > 10000:
                raise ValueError("Invalid projection")
            if z["valid"]:
                grade = c["scores"][s]["panel"][k]
                if (
                    z["full_rule"] != grade[MEASURES.index("mapped")]
                    or z["hits"] != grade[MEASURES.index("correct")]
                ):
                    raise ValueError("Changed amount test")
                raw = before["raw"]
                if (
                    z["matched"] != raw["matched"]
                    or z["over"] != raw["over"] - z["fixed"] + z["harmed"]
                ):
                    raise ValueError("Inconsistent counts")
                if (
                    z["verified"] != z["t2"] * z["stable_cut"]
                    or z["joint"] != z["verified"] * z["full_rule"] * z["self_pass"]
                ):
                    raise ValueError("Invalid endpoint")
        scores[s] = {
            k: {q: arm[q] for q in FIELDS}
            for k, arm in {**before, **cases}.items()
            if k in ARMS
        }
    return scores


def run(root, first, published):
    private(root)
    out = root / "role_num_report"
    base = (
        *BLIND,
        SOURCES[3],
        SCORES,
        *(
            (k, "execute_anonymous_amounts", digest(root / k / "all/done.json"))
            for k in ("role_num_solutions", "role_num_execution")
        ),
        (
            "free_panel_execution",
            "execute_free_panel_roles",
            digest(root / "free_panel_execution/all/done.json"),
        ),
    )
    idx = []
    for k, script, h in base:
        folder = root / k
        meta, files = inputs(folder, "all", script)
        if digest(folder / "all/done.json") != h:
            raise ValueError("Changed source")
        if k == "role_num_execution" and (
            meta["origins"] != [h for _, _, h in base[:6]] or meta["slots"] != SLOTS
        ):
            raise ValueError("Changed arm ordering")
        idx.append(files)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "grade_joint_commands",
                "marginal_draw",
                "repeat_typed_grade",
                "grade_typed_links",
                "execute_free_panel_roles",
                "execute_anonymous_amounts",
                "exchange_free_role_amounts",
                "report_free_panel_roles",
                "compare_vertex_transfer",
                "draw_port_stream",
                "trace_command_transfer",
            )
        ),
        "sources": [h for _, _, h in base],
        "plan": digest(PLAN),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        keys = [f[f"case_{i:03d}.json"] for f in idx]
        rec = [checked(root / k, f, i) for (k, _, _), f in zip(base, idx, strict=True)]
        last = rec[-2]
        if (
            last["input"] != keys[:6]
            or rec[5]["input"] != keys[:3]
            or rec[-1]["input"][:3] != [keys[0], rec[1]["input"][1], keys[3]]
            or rec[-1]["input"][-1] != keys[2]
        ):
            raise ValueError("Broken link")
        rows.append(
            {
                "rank": i,
                "input": keys,
                **{k: last[k] for k in LABELS},
                "new": last["new"],
                "scores": validate(*rec),
            }
        )
    print("fresh solves", sum(r["new"] for r in rows))
    part = "first" if first else "all"
    t = summaries(rows, first, ARMS, "context", COMPARE, "valexec")
    if not published:
        seal(out, stamp, rows, first, t)
    info, files = inputs(out, part, Path(__file__).stem)
    if info != stamp:
        raise ValueError("Changed protocol")
    for r in rows:
        if checked(out, files, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed case")
    for name, data in t.items():
        f = out / part / name
        if (
            render(data) != f.read_bytes()
            or published
            and render(data) != (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Table drift")
        print(name, digest(f))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
