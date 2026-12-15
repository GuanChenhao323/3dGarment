"""Pair the message ablations with the sealed procedural replay."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from evaluate_planned_stitches import FIELDS
from grade_boundary_bundles import STRATA
from grade_edge_messages import METRICS
from predict_stitch_program import digest, record_json
from score_joint_runs import effect
from seam_fragments import signature
from summarize_visual_mates import interval

PAIRS = (
    ("program_program", "muted_program"),
    ("program_program", "auxiliary_auxiliary"),
    ("program_program", "auxiliary_program"),
    ("auxiliary_auxiliary", "plain_equal"),
    ("auxiliary_auxiliary", "auxiliary_program"),
    ("program_raw", "muted_raw"),
    ("program_raw", "auxiliary_raw"),
    ("program_equal", "auxiliary_equal"),
    ("program_declared", "auxiliary_declared"),
)
ROLES = ("all", "seam_equal", "ease", "gather")


def response(d, old):
    a = d["response"]["program"]
    b = d["response"]["muted"]
    codes = d["codes"]["program"]
    if codes != old["codes"]["program"] or not codes:
        raise ValueError("Changed requests")
    for x, src in ((a, old["drawings"]["program"]), (b, d["drawings"]["muted"])):
        if (
            (x is None) != (src["status"] != "ok")
            or x is not None
            and len(x) != len(codes)
        ):
            raise ValueError("Invalid pairing")
    if d["identical"] != int(old["drawings"]["program"] == d["drawings"]["muted"]) or (
        d["identical"] and a != b
    ):
        raise ValueError("Conflicting identical replay")
    rows = {}
    for role in ROLES:
        rows[role] = {
            "requests": 0,
            "paired": 0,
            "active_pass": 0,
            "muted_pass": 0,
            "gain": 0,
            "loss": 0,
            "active_um": 0,
            "muted_um": 0,
        }
    for i, c in enumerate(codes):
        kind = c[0] if c else "seam_equal"
        for tag in ("all", kind):
            row = rows[tag]
            row["requests"] += 1
            p = a[i] if a else (kind, 0, 0)
            q = b[i] if b else (kind, 0, 0)
            for v, valid in ((p, a is not None), (q, b is not None)):
                if (
                    v[0] != kind
                    or v[1] < 0
                    or v[2] not in (0, 1)
                    or (v[1] != 3000 and int(v[1] < 3000) != v[2] and valid)
                ):
                    raise ValueError("Residual metadata changed")
            row["active_pass"] += p[2]
            row["muted_pass"] += q[2]
            row["gain"] += int(p[2] > q[2])
            row["loss"] += int(p[2] < q[2])
            if a and b:
                row["paired"] += 1
                row["active_um"] += p[1]
                row["muted_um"] += q[1]
    return rows


def response_tables(rows):
    scores = []
    pairs = []
    for role in ROLES:
        g = [r["response"][role] for r in rows]
        v = {k: sum(z[k] for z in g) for k in g[0]}
        scores.append(
            dict(
                method=role,
                n=len(g),
                present=sum(z["requests"] > 0 for z in g),
                identical=sum(r["identical"] for r in rows),
                **v,
            )
        )
        delta = np.array([[z["active_pass"] - z["muted_pass"]] for z in g])
        t = effect(
            role, "program", "muted", "pass_count", delta[:, 0], interval(delta)[0]
        )
        t["p_ppm"] = ""
        pairs.append(t)
    return {"scores.csv": scores, "pairs.csv": pairs}


def paired_tables(rows):
    scores = []
    pairs = []
    for tag in STRATA:
        g = [r["results"] for r in rows if tag in r["tags"]]
        if not g:
            continue
        for name in sorted(g[0]):
            v = {k: sum(r[name][k] for r in g) for k in FIELDS}
            for k in ("iou_ppm", "f1_ppm", "motion_um", "cd_um"):
                v[k] = round(v[k] / len(g))
            scores.append(dict(support=tag, method=name, n=len(g), **v))
        for a, b in PAIRS:
            delta = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in g
                ]
            )
            for k, col, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                z = effect(tag, a, b, k, col, ci)
                if k.endswith("_ppm"):
                    z["p_ppm"] = ""
                pairs.append(z)
    return {"scores.csv": scores, "pairs.csv": pairs}


def combine(d, p, a, df, af):
    if (
        p["tags"] != a["tags"]
        or a["grade"] != p["grade"]
        or p["input"] != df
        or a["input"] != af
    ):
        raise ValueError("Crossed ranks")
    old = p["results"]
    new = a["results"]
    if d["identical"] and any(
        old["program_" + k] != new["muted_" + k]
        for k in ("raw", "equal", "program", "declared")
    ):
        raise ValueError("Identical rendering has inconsistent scores")
    if set(old) & set(new):
        raise ValueError("Duplicate arm")
    return {
        "tags": p["tags"],
        "results": {
            **{
                k: old[k] for k in old if k.startswith("program_") or k == "plain_equal"
            },
            **new,
        },
    }


def run(root, out, first, blind):
    part = "first" if first else "all"

    def source(k, script):
        return inputs(root / k, part, script)

    dm, df = source("messages_draw", "draw_edge_messages")
    am, af = source("auxiliary_draw", "draw_auxiliary_messages")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and not dm["smoke"]
        and am["draw"] == digest(root / "messages_draw/protocol.json")
    ):
        raise ValueError("Wrong inputs")
    dirs = ["messages_draw", "auxiliary_draw"]
    if not blind:
        pm, pf = source("messages_scores", "grade_edge_messages")
        cm, cf = source("auxiliary_scores", "grade_auxiliary_messages")
        if not (
            pm["refs"] == cm["refs"]
            and pm["grade"] == cm["grade"]
            and pm["draw"] == digest(root / "messages_draw/protocol.json")
            and cm["draw"] == digest(root / "auxiliary_draw/protocol.json")
        ):
            raise ValueError("Changed references")
        dirs += ["messages_scores", "auxiliary_scores"]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "draw_port_stream",
                    "grade_boundary_bundles",
                    "grade_edge_messages",
                    "evaluate_planned_stitches",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
            "sources": {k: digest(root / k / "protocol.json") for k in dirs},
            "blind": blind,
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "summarize_message_controls")[1]
    files = {}
    rows = []
    for i in range(113, 121 if first else 501):
        k = f"case_{i:03d}.json"
        old = checked(root / "messages_draw", df, i)
        d = checked(root / "auxiliary_draw", af, i)
        if d["input"] != df[k]:
            raise ValueError("Wrong source")
        row = {
            "rank": i,
            "source": stamp,
            "draw": df[k],
            "control": af[k],
            "identical": d["identical"],
        }
        if blind:
            row["response"] = response(d, old)
        else:
            p = checked(root / "messages_scores", pf, i)
            a = checked(root / "auxiliary_scores", cf, i)
            row.update(primary=pf[k], auxiliary=cf[k], **combine(d, p, a, df[k], af[k]))
        if pilot and i <= 120 and checked(out, pilot, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / k, row)
        files[k] = digest(out / k)
        rows.append(row)
    finish(out, part, files, response_tables(rows) if blind else paired_tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        ap.add_argument(k, type=Path)
    for k in ("first", "blind"):
        ap.add_argument("--" + k, action="store_true")
    run(**vars(ap.parse_args()))
