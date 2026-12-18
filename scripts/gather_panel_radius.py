"""Bound local signed repairs and check necessary correspondence on nonmodal gathers."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import networkx as nx
from audit_sewn_order import incidence, levels, sewn
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_paired_redraft import CROSS
from grade_visual_gather_votes import PRIOR
from paired_program_peers import archive
from predict_stitch_program import digest
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from select_by_draft import draft, predictions
from stitch_topology import structure

PLAN = Path("docs/gather-panel-radius.md")
PLANS = "ba255856330d6335df1b80054a2685f8ede2519a518cbff4db827e2049031ec1"
BREAK = (
    "rejected",
    "incident_count",
    "seam_count",
    "degrees",
    "partners",
    "compatible",
)
ARMS = ("geometry", "program", "menu")
SCORES = (
    "valid",
    "both",
    "incidence",
    "oriented",
    "exact",
    "complete",
    "verified",
    "joint",
    "single",
    "one",
    "two",
    "loose",
)


def incident(g):
    z = incidence(g)
    z.remove_nodes_from(list(nx.isolates(z)))
    return z


def stage(g, t):
    if g is None:
        return 0
    a, b = incident(g), incident(t)
    if len(a) != len(b):
        return 1
    if len(g[1]) != len(t[1]):
        return 2
    if sorted(dict(a.degree()).values()) != sorted(dict(b.degree()).values()):
        return 3
    return 4 + int(nx.is_isomorphic(a, b))


def remove(g, drop):
    sizes, links = g
    return (
        {k: n for k, n in sizes.items() if k not in drop},
        [s for s in links if s[0][0] not in drop and s[1][0] not in drop],
    )


def variants(g, count, mode):
    if mode == "panel":
        for drop in combinations(sorted(g[0]), count):
            r = remove(g, drop)
            if r[1]:
                yield drop, r
    elif mode == "seam":
        for drop in combinations(range(len(g[1])), count):
            yield drop, (g[0], [s for i, s in enumerate(g[1]) if i not in drop])
    else:
        raise ValueError(mode)


def witness(g, t, k, mode):
    at = 0 if mode == "panel" else 1
    if at and len(g[0]) != len(t[0]):
        return None
    if (
        g[1]
        and len(g[0]) == len(t[0])
        and len(g[1]) == len(t[1])
        and sewn(g, True) == sewn(t, True)
    ):
        return {"pred": (), "target": (), "kept": len(g[1])}
    delta = len(g[at]) - len(t[at])
    best = None
    for left in range(max(0, delta), min(k, k + delta) + 1):
        right = left - delta
        bank = {}
        for drop, r in variants(g, left, mode):
            bank.setdefault((len(r[1]), sewn(r, True)), drop)
        sizes = {n for n, _ in bank}
        for add, r in variants(t, right, mode):
            n = len(r[1])
            if n not in sizes or (best and n <= best["kept"]):
                continue
            key = (n, sewn(r, True))
            if key in bank:
                best = {"pred": bank[key], "target": add, "kept": n}
    return best


def analyze(g, t, saved, edit):
    z = levels(g, t)
    if any(z[k] != saved[k] for k in ("both", "incidence", "oriented", "exact")):
        raise ValueError("Structural drift")
    s = stage(g, t)
    if saved["complete"] and s != 5:
        raise ValueError("Bijection without compatible incident graph")
    out = {"stage": s, **{k: z.get(k, saved.get(k, 0)) for k in SCORES}}
    proof = {}
    if edit and g is not None:
        limit = max(len(g[1]), len(t[1]))
        for key, k in (("single", 1), ("one", 1), ("two", 2)):
            win = witness(g, t, k, "seam" if key == "single" else "panel")
            proof[key] = win
            out[key] = int(
                win is not None and (key == "single" or 2 * win["kept"] >= limit)
            )
            if key == "two":
                out["loose"] = int(win is not None)
        if not (
            out["oriented"] <= out["single"]
            and out["oriented"] <= out["one"] <= out["two"] <= out["loose"]
        ):
            raise ValueError("Radius nesting")
    return out, proof


def decisions(miss):
    wrong = [r["scores"]["either"] for r in miss if r["scores"]["either"]["stage"] < 5]
    n = len(wrong)
    st = sum(r["single"] for r in wrong)
    pa = sum(r["two"] for r in wrong)
    action = (
        "geometry"
        if 2 * n <= len(miss)
        else "panels"
        if 4 * pa >= n and pa >= 2 * st
        else "stitch"
        if 4 * st >= n
        else "global"
    )
    return {
        "miss": len(miss),
        "incompatible": n,
        "stitch": st,
        "panels": pa,
        "decision": action,
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Changed cohort")
    miss = [r for r in rows if r["miss"]]
    gap = [r for r in miss if r["scores"]["either"]["stage"] < 5]
    groups = {
        "all": rows,
        "other": [r for r in rows if r["other"]],
        "miss": miss,
        "initial": [r for r in rows if r["other"] and not r["miss"]],
        "novel_miss": [r for r in miss if r["novel"]],
        "incompatible": gap,
        "all_incompatible": [r for r in gap if r["scores"]["all"]["stage"] < 5],
    }
    if len(miss) != 251 or len(groups["initial"]) != 52:
        raise ValueError("Changed support")
    summary = []
    edits = []
    for tag, subset in groups.items():
        for arm in (*ARMS, "either", "all"):
            results = [r["scores"][arm] for r in subset]
            hist = {
                k: sum(z["stage"] == j for z in results) for j, k in enumerate(BREAK)
            }
            if sum(hist.values()) != len(subset):
                raise ValueError("Partition")
            summary.append(
                {
                    "support": tag,
                    "arm": arm,
                    "n": len(subset),
                    **hist,
                    **{k: sum(z[k] for z in results) for k in SCORES[:8]},
                }
            )
            if tag != "all":
                edits.append(
                    {
                        "support": tag,
                        "arm": arm,
                        "n": len(subset),
                        **{
                            k: sum(z[k] for z in results)
                            for k in ("oriented", "single", "one", "two", "loose")
                        },
                        "two_only": sum(z["two"] and not z["single"] for z in results),
                        "stitch_only": sum(
                            z["single"] and not z["two"] for z in results
                        ),
                    }
                )
    return {
        "gather_radius_scores.csv": summary,
        "gather_radius_edits.csv": edits,
        "gather_radius_gate.csv": [decisions(miss)],
    }


def run(data, val, refs, root, first, published):
    info, texts = predictions(val)
    sources = [
        ("cross_generator", "cross_generator_coverage", CROSS),
        ("plans", "plan_conditional_links", PLANS),
        ("chord_assessment", "grade_chord_reach", PRIOR),
    ]
    files = []
    for name, code, h in sources:
        path = root / name
        if digest(path / "all/done.json") != h:
            raise ValueError("Wrong archive")
        meta, f = inputs(path, "all", code)
        if ("refs" in meta and meta["refs"] != digest(refs)) or (
            name == "plans" and meta["paired"] != digest(data / "paired.json")
        ):
            raise ValueError("Different cohort")
        files.append(f)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "paired": digest(data / "paired.json"),
        "refs": digest(refs),
        "sources": [h for _, _, h in sources],
        "helpers": signature(
            (
                "cross_generator_coverage",
                "plan_conditional_links",
                "grade_chord_reach",
                "score_anonymous_beam",
                "score_coupled_images",
                "select_by_draft",
                "audit_sewn_order",
                "stitch_topology",
                "paired_program_peers",
                "compare_vertex_transfer",
                "draw_port_stream",
                "check_plan_evidence",
                "score_stitch_program",
            )
        ),
    }
    out = root / "gather_radius"

    def sig(name):
        return [f[name] for f in files]

    if published:
        old, ff = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, ff, i) for i in range(1, 501)]
        if old != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Stale evidence")
        for k, v in tables(rows).items():
            if any(
                render(v) != p.read_bytes()
                for p in (out / "all" / k, Path("reports") / k)
            ):
                raise ValueError("Different summaries")
        print("Verified structural counts and intervention radii")
        return
    truth = cohort(data, refs)

    def evaluate(i, name):
        old, small, a = [
            checked(root / k, f, i) for (k, _, _), f in zip(sources, files, strict=True)
        ]
        case = info["cases"][i - 1]
        ref = truth[i - 1]
        if (
            any(case[k] != ref[k] for k in ("design_id", "garment_id", "images"))
            or a["novel"] != old["novel"]
            or old["input"]["grade8"] != a["input"][2]
        ):
            raise ValueError("Unpaired")
        target = structure(json.loads(ref["geometry_text"]))
        scores = {}
        proof = {}
        for arm in ARMS:
            g = (
                shape(small["plans"]["joint"]["actions"])
                if arm == "menu"
                else draft(texts[arm][i - 1], arm)
            )
            scores[arm], proof[arm] = analyze(
                g, target, old["scores"][arm], a["nonmodal"]
            )
        for group, arms in (("either", ARMS[:2]), ("all", ARMS)):
            scores[group] = {
                k: max(scores[m][k] for m in arms) for k in scores[arms[0]]
            }
        return {
            "input": sig(name),
            "other": a["nonmodal"],
            "novel": a["novel"],
            "miss": int(a["nonmodal"] and not scores["either"]["complete"]),
            "scores": scores,
            "proof": proof,
        }

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "val", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
