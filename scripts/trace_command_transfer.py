"""Trace paired command changes through native Free drawings and independent checks."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_joint_commands import ALL, interval
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import expand

SOURCES = [
    (
        "command_choice",
        "decode_joint_commands",
        "77135024ce572384486551c5e1b670f5f41a30869e63cf48463583f3ad84fefe",
    ),
    (
        "command_verdicts",
        "grade_joint_commands",
        "42192d8da77c69f1e4158e74a2ac6f5fdb0e484b1b95bec8a2d3fe52132ab7bc",
    ),
    (
        "forest_patterns",
        "draw_forest_programs",
        "40ea73183cc9dd066ef40eb1ee0a55611012be15e24a63a62006921160d53c71",
    ),
    (
        "forest_verification",
        "grade_forest_programs",
        "321baf1e993dbb4c3e8f2a910cbbe7356bda19fee1a82fd6866d422334d19f2a",
    ),
]
ARMS = ("m_mode", "mode", "original")
ENDPOINTS = (
    "cycle",
    "boundary",
    "complete",
    "side",
    "full_rule",
    "joint",
    "verified",
    "t2",
    "iou_ppm",
    "f1_ppm",
    "peak_um",
)
LABELS = ("group", "unseen", "novel")


def stage(z):
    for k in (
        "valid",
        "complete",
        "side",
        "full_rule",
        "self_pass",
        "directed",
        "cut_directed",
        "stable_cut",
        "t2",
    ):
        if not z[k]:
            return k
    return "pass"


def trace(s, pred, ver, drawing, grade, target):
    result = {}
    drafts = []
    for arm in ARMS:
        model = "marginal" if arm == "m_mode" else "typed"
        plan = pred["runs"][s][model]["base"]
        command = ver["runs"][s][model + "_base"]
        key = "" if arm == "original" else "mode_"
        e = drawing["entries"][drawing["runs"][s][arm]]
        i = e["draft"]
        drafts.append(i)
        d = drawing["drawings"][i]
        z = grade["scores"][s][arm]
        if e["rules"] != plan["operations" if not key else "mode"] or (
            d["status"] != "ok"
        ) != bool(z["generation_rejected"]):
            raise ValueError("Plan or status mismatch")
        side = 0
        if d["status"] == "ok":
            obj = d["geometry"]
            if obj["stitches"] != plan["stitches"]:
                raise ValueError("Different pairing")
            proof = grade["proofs"][i]["initial"]["correspondence"]
            a = score(target, obj["stitches"], expand(obj, e["rules"]), proof)["all"]
            if (
                a["full_rule"] != z["full_rule"]
                or z["valid"]
                and a["complete"] != z["complete"]
            ):
                raise ValueError("Changed geometric grade")
            side = a["full_side"]
        rec = dict(
            z,
            side=side,
            cycle=command[key + "full"],
            boundary=command[key + "exact_full"],
        )
        fail = stage(rec)
        if z["joint"] != int(fail == "pass") or z["peak_um"] > 10000:
            raise ValueError("Wrong verification")
        result[arm] = {k: rec[k] for k in ENDPOINTS} | {"stage": fail}
    if drafts[1] != drafts[2]:
        raise ValueError("Different Typed drawings")
    return result


def transition(a, b, k):
    delta = b[k] - a[k]
    return (
        "gain"
        if delta == 1
        else "loss"
        if delta == -1
        else "both"
        if a[k]
        else "neither"
    )


def tables(rows, first):
    if first:
        return {}
    changes = []
    moves = []
    failures = []
    totals = []
    for sub, n in SUPPORT.items():
        group = [r for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Wrong population")
        events = [r["runs"][s] for r in group for s in ALL]
        counts = Counter()
        reasons = Counter()
        for e in events:
            a, b = e["mode"], e["original"]
            c = transition(a, b, "cycle")
            for k in ("full_rule", "joint", "verified", "t2"):
                counts[c, k, transition(a, b, k)] += 1
            for arm, z in e.items():
                reasons[arm, "all", z["stage"]] += 1
                if z["cycle"]:
                    reasons[arm, "cycle", z["stage"]] += 1
                if (arm, c) in (("original", "gain"), ("mode", "loss")):
                    reasons[arm, c, z["stage"]] += 1
        for c in ("gain", "loss", "both", "neither"):
            for k in ("full_rule", "joint", "verified", "t2"):
                moves.append(
                    {
                        "subset": sub,
                        "cycle": c,
                        "target": k,
                        **{
                            j: counts[c, k, j]
                            for j in ("gain", "loss", "both", "neither")
                        },
                    }
                )
        for (arm, cond, stage_), count in sorted(reasons.items()):
            failures.append(
                {
                    "subset": sub,
                    "arm": arm,
                    "condition": cond,
                    "stage": stage_,
                    "count": count,
                }
            )
        x = np.array(
            [
                [[[r["runs"][s][a][k] for k in ENDPOINTS] for a in ARMS] for s in ALL]
                for r in group
            ]
        )
        for j, k in enumerate(ENDPOINTS):
            for t, s in enumerate(ALL):
                totals.append(
                    dict(
                        subset=sub,
                        metric=k,
                        seed=s,
                        n=n,
                        **dict(zip(ARMS, x[:, t, :, j].sum(0).tolist(), strict=True)),
                    )
                )
        for a, b in [(0, 1), (1, 2), (0, 2)]:
            d = x[:, :, b] - x[:, :, a]
            y = d.mean(1)
            scale = np.array(
                [1.0 if k.endswith(("_ppm", "_um")) else 100.0 for k in ENDPOINTS]
            )
            ng, (l, h) = interval(y, [r["group"] for r in group])
            _, (u, v) = interval(y, list(range(n)))
            for j, k in enumerate(ENDPOINTS):

                def val(q, j=j, scale=scale):
                    return round(float(q[j] * scale[j] / 100), 6)

                changes.append(
                    {
                        "subset": sub,
                        "n": n,
                        "groups": ng,
                        "start": ARMS[a],
                        "end": ARMS[b],
                        "metric": k,
                        "up": int((d[:, :, j] > 0).sum()),
                        "down": int((d[:, :, j] < 0).sum()),
                        "positive_designs": int((y[:, j] > 0).sum()),
                        "negative_designs": int((y[:, j] < 0).sum()),
                        "delta": val(100 * y.mean(0)),
                        "group_lo": val(l),
                        "group_hi": val(h),
                        "design_lo": val(u),
                        "design_hi": val(v),
                    }
                )
    return {
        "transfertrack_effects.csv": changes,
        "transfertrack_totals.csv": totals,
        "transfertrack_changes.csv": moves,
        "transfertrack_stages.csv": failures,
    }


def run(root, paired, refs, first, published):
    private(root)
    out = root / "command_transfer"
    idx = []
    for k, script, h in SOURCES:
        src = root / k
        meta, files = inputs(src, "all", script)
        if (
            digest(src / "all/done.json") != h
            or meta["paired"] != digest(paired / "paired.json")
            or "refs" in meta
            and meta["refs"] != digest(refs)
        ):
            raise ValueError("Changed archives")
        idx.append(files)
    truth = cohort(paired, refs)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "grade_joint_commands",
                "marginal_draw",
                "repeat_typed_grade",
                "grade_typed_links",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "compare_vertex_transfer",
                "draw_port_stream",
            )
        ),
        "sources": [h for _, _, h in SOURCES],
        "plan": digest(Path("docs/command-transfer.md")),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        keys = [f[f"case_{i:03d}.json"] for f in idx]
        pred, ver, drawing, grade = [
            checked(root / k, f, i) for (k, _, _), f in zip(SOURCES, idx, strict=True)
        ]
        if (
            ver["input"][0] != keys[0]
            or grade["input"][0] != keys[2]
            or any(ver[k] != grade[k] for k in LABELS)
            or pred["input"]
            != [drawing["input"][k] for k in ("typed_draw", "typed_repeat_draw")]
        ):
            raise ValueError("Unpaired cases")
        target = expected(*reference(truth[i - 1]))
        rows.append(
            {
                "rank": i,
                "input": keys,
                **{k: ver[k] for k in LABELS},
                "runs": {s: trace(s, pred, ver, drawing, grade, target) for s in ALL},
            }
        )
    part = "first" if first else "all"
    t = tables(rows, first)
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
    p.add_argument("paired", type=Path)
    p.add_argument("refs", type=Path)
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
