"""Check lexicographic local decisions on identical generated stitch addresses."""

import argparse
from pathlib import Path

import numpy as np
from audit_amount_selector import PROJECTION
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from context_errors import label, state
from context_priority import BASE, NEW, PROTOCOL
from draw_port_stream import checked
from grade_context_kernel import CONTROL, PRED, contrast
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature
from verify_context_kernel import BLIND

from sewable.gen.stitch_program import expand

ARMS = (*BASE, *NEW, "position")
FILES = {
    "context_priority": "context_priority",
    "context_kernel": "context_kernel",
    "context_grade": "grade_context_kernel",
    "draw": "draw_conditional_links",
    "neutral_grade": "grade_neutral_joint",
    "number_projection": "apply_amount_selector",
}
LOCK = "e5b82d6db384c07900cd2e66421b233c5a27d7f529a430aa85661853faf6128c"


def evaluate(rules, d, n, g, ref):
    obj = d["drawings"][d["owners"]["joint"]]["free"]["drawing"]["geometry"]
    truth = expected(*reference(ref))
    trace = n["proof"]["initial"]["correspondence"]
    links = []
    for (a, z, _), m in zip(obj["stitches"], trace, strict=True):
        if m["source"] == "unmatched":
            continue
        l, r = m["gt"]
        kind, donor, value, length = truth[pair(l, r)]
        if label(kind, value) == "nonmodal":
            links.append(
                (pair(a, z), kind, value, length, tuple(a if tuple(l) == donor else z))
            )
    results = {}
    states = {}
    for arm in ARMS:
        ops = expand(obj, rules[arm])
        table = score(truth, obj["stitches"], ops, trace)
        all_ = table["all"]
        other = table["other_gather"]
        by_key = {pair(*op[1:3]): op for op in ops}
        y = np.array(
            [
                state(k, v, l, by_key[key], direction)
                for key, k, v, l, direction in links
            ],
            dtype=str,
        )
        states[arm] = y
        fields = {
            "matched": all_["match"],
            "hits": all_["three"],
            "side_hits": all_["side"],
            "family_hits": all_["kind"],
            "complete": all_["complete"],
            "program": all_["full_rule"],
            "other_match": other["match"],
            "other_hits": other["three"],
        }
        if arm in BASE and any(g["scores"][arm][k] != v for k, v in fields.items()):
            raise ValueError("Changed old choice")
        if (
            len(links) != other["match"]
            or sum(y == "ok") != other["three"]
            or sum(y != "family") != other["kind"]
        ):
            raise ValueError("Local and whole checks disagree")
        results[arm] = {
            **fields,
            "other_family": other["kind"],
            "other_side": other["side"],
            "ease_hits": table["ease"]["three"],
            "equal_hits": table["seam_equal"]["three"],
        }
    typed = states["typed"]
    joint = states["joint"]
    regressed = (typed == "amount") & (joint == "family")
    for arm, y in states.items():
        results[arm].update(
            {
                "regressed": int(regressed.sum()),
                "family_restored": int(sum(regressed & (y != "family"))),
                "direction_restored": int(
                    sum(regressed & np.isin(y, ["amount", "ok"]))
                ),
                "request_restored": int(sum(regressed & (y == "ok"))),
                "old_amount_repaired": int(sum((typed == "amount") & (y == "ok"))),
                "old_ok_lost": int(sum((typed == "ok") & (y != "ok"))),
                "other_gain": int(sum((joint != "ok") & (y == "ok"))),
                "other_loss": int(sum((joint == "ok") & (y != "ok"))),
            }
        )
    return results


def gate(x):
    p = x["priority"]
    j = x["joint"]
    restored = p["other_family"] - j["other_family"]
    required = x["typed"]["other_family"] - j["other_family"]
    cond = 2 * restored >= required
    hit = p["other_hits"] > j["other_hits"]
    go = p["program"] >= 97 and all(
        p[k] > x[a][k]
        for a in ("typed", "joint", "prior", "rotated")
        for k in ("program", "other_hits")
    )
    locked = x["locked"]["program"] > 97 and x["locked"]["other_hits"] > max(
        x[a]["other_hits"] for a in ("typed", "position")
    )
    return {
        "restored": restored,
        "net_lost": required,
        "family_gate": int(cond),
        "hit_gate": int(hit),
        "execute_priority": int(go),
        "execute_locked": int(locked),
    }


def tables(rows):
    scores = []
    for tag, n in (("all", 500), ("unseen", 111), ("complete", 181)):
        g = [r["scores"] for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Changed denominator")
        for a in ARMS:
            scores.append(
                {
                    "support": tag,
                    "arm": a,
                    "n": n,
                    **{k: sum(r[a][k] for r in g) for k in g[0][a]},
                }
            )
    x = {r["arm"]: r for r in scores if r["support"] == "all"}
    if (
        x["position"]["program"] != 97
        or x["typed"]["regressed"] != 275
        or x["typed"]["other_match"] != 1149
        or any(
            x["locked"][k] != x["typed"][k]
            for k in ("family_hits", "side_hits", "other_family", "other_side")
        )
    ):
        raise ValueError("Check controls")
    pairs = []
    for a, b in [
        ("priority", "joint"),
        ("priority", "typed"),
        ("priority", "rotated"),
        ("priority", "prior"),
        ("locked", "position"),
        ("locked", "typed"),
    ]:
        for k in ("other_family", "other_hits", "program"):
            pairs.append(
                {
                    "arm": a,
                    "control": b,
                    "metric": k,
                    **contrast(*[[r["scores"][j][k] for r in rows] for j in (a, b)]),
                }
            )
    return {
        "priority_scores.csv": scores,
        "priority_gate.csv": [gate(x)],
        "priority_pairs.csv": pairs,
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    n = src["neutral_grade"][0]
    if not (
        h["context_priority"] == LOCK
        and h["context_kernel"] == PRED
        and h["context_grade"] == BLIND
        and h["number_projection"] == PROJECTION
        and h["neutral_grade"] == CONTROL
        and src["context_priority"][0]["plan"] == digest(PROTOCOL)
        and n["paired"] == digest(paired / "paired.json")
        and n["refs"] == digest(refs)
    ):
        raise ValueError("Different studies")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(PROTOCOL),
        "helpers": {
            **src["context_grade"][0]["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "context_errors",
                    "verify_context_kernel",
                    "audit_amount_selector",
                )
            ),
        },
    }
    out = root / "priority_grade"
    if published:
        meta, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if meta != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Different table")
        print("Verified priority")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        r, b, g, d, n, p = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            r["input"]["context_kernel"]
            == g["input"]["context_kernel"]
            == sig["context_kernel"]
            and b["input"]["draw"]
            == p["input"]["draw"]
            == n["input"]["draw"]
            == sig["draw"]
            and g["input"]["neutral_grade"] == sig["neutral_grade"]
            and all(b["rules"][a] == r["rules"][a] for a in BASE)
        ):
            raise ValueError("Wrong examples")
        rules = {**r["rules"], "position": p["rules"]["frequency"]}
        z = evaluate(rules, d, n, g, truth[i - 1])
        tags = n["tags"] + (["complete"] if z["typed"]["complete"] else [])
        rows.append({"rank": i, "input": sig, "scores": z, "tags": tags})
    t = {} if first else tables(rows)
    seal(out, stamp, rows, first, t)
    if not first:
        print(render(t["priority_gate.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
