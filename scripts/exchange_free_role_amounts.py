"""Exchange amounts on identical directed classes without changing generated roles."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from execute_free_panel_roles import CHECK, PLAN
from grade_free_panel_roles import PRED
from grade_joint_commands import ALL, interval
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from trace_command_transfer import LABELS, SOURCES

from sewable.gen.stitch_program import compact, expand

TOOLS = (SOURCES[2], PRED, SOURCES[3], CHECK)
ARMS = ("original", "panel")
MEASURES = ("cycle", "mapped", "correct", "directed", "ease", "gather")


def exchange(a, b):
    return [v if u and v and u[:2] == v[:2] else u for u, v in zip(a, b, strict=True)]


def predictions(d, p):
    out = {}
    for s in ALL:
        e = d["entries"][d["runs"][s]["original"]]
        j = e["draft"]
        if j != p["runs"][s]:
            raise ValueError("Wrong base")
        raw = p["results"][str(j)]
        if "failed" in raw:
            out[s] = None
            continue
        a = e["rules"]
        b = raw["commands"]["panel"]
        x, y = exchange(a, b), exchange(b, a)
        if exchange(x, y) != a or exchange(y, x) != b:
            raise ValueError("Not involutive")
        out[s] = [j, [a, x, b, y]]
    return out


def evaluate(d, pred, g, c, ref):
    target = expected(*reference(ref))
    data = structure(json.loads(ref["geometry_text"]))
    goal = rings(annotated(data, truth=target), True)
    out = {}
    known = {}
    for s in ALL:
        if pred[s] is None:
            out[s] = {"metrics": [[0] * len(MEASURES) for _ in range(4)], "changed": 0}
            continue
        j, items = pred[s]
        obj = d["drawings"][j]["geometry"]
        trace = g["proofs"][j]["initial"]["correspondence"]
        vals = []
        for i, ops in enumerate(items):
            key = j, compact(ops)
            if key not in known:
                level = match(rings(annotated(structure(obj), ops=ops), True), goal)
                z = score(target, obj["stitches"], expand(obj, ops), trace)
                a = z["all"]
                ease, gather = z["ease"]["three"], z["gather"]["three"]
                known[key] = (
                    [
                        int(level == 4),
                        a["full_rule"],
                        a["three"],
                        ease + gather,
                        ease,
                        gather,
                    ],
                    a["full_side"],
                    int(level >= 3),
                )
            row, side, cyclic = known[key]
            base = c["scores"][s][ARMS[i // 2]]
            if side != base["mapped_role"] or cyclic != base["cycle_role"]:
                raise ValueError("Role drift")
            if i % 2 == 0 and row[:4] != [
                base[k] for k in ("cycle_full", "mapped_full", "three", "directed_hits")
            ]:
                raise ValueError("Changed baseline")
            vals.append(row)
        out[s] = {
            "metrics": vals,
            "changed": sum(a != b for a, b in zip(*items[:2], strict=True)),
        }
    return out


def tables(rows, first):
    if first:
        return {}
    changes = []
    totals = []
    for sub, n in SUPPORT.items():
        group = [r for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Different cohort")
        x = np.array([[r["runs"][s]["metrics"] for s in ALL] for r in group])
        num = sum(r["runs"][s]["changed"] for s in ALL for r in group)
        for h, k in enumerate(MEASURES):
            a = x[:, :, :, h].sum((0, 1)).tolist()
            totals.append(
                {
                    "subset": sub,
                    "n": n,
                    "metric": k,
                    "exchanged": num,
                    **dict(
                        zip(
                            (
                                "original",
                                "original_panel_value",
                                "panel",
                                "panel_original_value",
                            ),
                            a,
                            strict=True,
                        )
                    ),
                }
            )
        for a, b in [(0, 1), (2, 3), (0, 3), (1, 2)]:
            d = x[:, :, b] - x[:, :, a]
            y = d.mean(1)
            ng, (l, u) = interval(y, [v["group"] for v in group])
            for h, k in enumerate(MEASURES):
                scale = 1 if h < 2 else 100
                changes.append(
                    {
                        "subset": sub,
                        "n": n,
                        "groups": ng,
                        "from": a,
                        "to": b,
                        "metric": k,
                        "better": int((d[:, :, h] > 0).sum()),
                        "worse": int((d[:, :, h] < 0).sum()),
                        "net": int(d[:, :, h].sum()),
                        "delta": round(float(100 * y[:, h].mean() / scale), 6),
                        "lo": round(float(l[h] / scale), 6),
                        "hi": round(float(u[h] / scale), 6),
                    }
                )
    return {"roleswap_effects.csv": changes, "roleswap_totals.csv": totals}


def run(root, paired, refs, first, published):
    private(root)
    out = root / "free_role_amount_swap"
    idx = []
    for k, script, h in TOOLS:
        src = root / k
        meta, files = inputs(src, "all", script)
        if (
            digest(src / "all/done.json") != h
            or "paired" in meta
            and meta["paired"] != digest(paired / "paired.json")
            or "refs" in meta
            and meta["refs"] != digest(refs)
        ):
            raise ValueError("Changed archives")
        idx.append(files)

    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "execute_free_panel_roles",
                "grade_free_panel_roles",
                "grade_joint_commands",
                "marginal_draw",
                "repeat_typed_grade",
                "grade_typed_links",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "compare_vertex_transfer",
                "draw_port_stream",
                "audit_ordered_instructions",
                "stitch_topology",
                "predict_free_panel_roles",
                "trace_command_transfer",
            )
        ),
        "sources": [h for _, _, h in TOOLS],
        "plan": digest(PLAN),
    }

    def get(i, j):
        return checked(root / TOOLS[j][0], idx[j], i)

    ranks = list(PILOT if first else range(1, 501))
    saved = {i: predictions(get(i, 0), get(i, 1)) for i in ranks}
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        keys = [f[f"case_{i:03d}.json"] for f in idx]
        d, p, g, c = [get(i, j) for j in range(4)]
        if (
            c["input"][1:] != [keys[0], keys[2], keys[1]]
            or p["input"][0] != keys[0]
            or g["input"][0] != keys[0]
        ):
            raise ValueError("Unpaired")
        rows.append(
            {
                "rank": i,
                "input": keys,
                **{k: c[k] for k in LABELS},
                "runs": evaluate(d, saved[i], g, c, truth[i - 1]),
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
