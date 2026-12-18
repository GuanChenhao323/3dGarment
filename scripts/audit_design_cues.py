"""Audit named region evidence after sealing all design-only predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from boundary_bundles import encode
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_silent_caption import STRATA
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from probe_design_cues import (
    ARMS,
    FIVE,
    KINDS,
    REGIONS,
    SPEC,
    WIDTH,
    candidates,
    counts,
    parents,
    region,
)
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

CUES = "c0bcffdad6304a4ca47e0c5aaa025695671d84e793ad70e5c0209ae7e4707e7c"
SILENT = "a573520604106a3c6361e5b9b5591b5f320e5ff3809e4ba1056d1a90f1117469"
SUPPORT = {
    **STRATA,
    "all_text": 337,
    "familiar_text": 271,
    "boundary_text": 43,
    "novel_text": 23,
    "miss": 18,
}


def target_counts(data):
    sizes, pairs = data
    answer = []
    for r in REGIONS:
        slots = {p for p in sizes if region(p) == r}
        same = internal = external = 0
        for (p, _), (q, _), _ in pairs:
            if p in slots and q in slots:
                if p == q:
                    same += 1
                else:
                    internal += 1
            elif p in slots or q in slots:
                external += 1
        answer.extend([len(slots), same, internal, external])
    if sum(answer[::4]) != len(sizes) or 2 * (
        sum(answer[1::4]) + sum(answer[2::4])
    ) + sum(answer[3::4]) != 2 * len(pairs):
        raise ValueError("Incomplete region partition")
    return answer


def audit(values, truth, classes, estimates):
    excluded = [j for j, t in enumerate(truth) if all(z[j] != t for z in values)]
    novel = [j for j in excluded if truth[j] not in classes[j]]
    scores = {}
    for k in ARMS:
        pred = estimates[k]
        opt = pred["flag"]
        if opt is not None:
            j = opt["question"]
            if not (
                opt["margin"] > 0
                and opt["value"] == pred["modes"][j]
                and all(z[j] != opt["value"] for z in values)
            ):
                raise ValueError("Suggested value already offered")
        hit = int(opt is not None and opt["value"] == truth[opt["question"]])
        scores[k] = {
            "correct": hit,
            "wrong": int(opt is not None) - hit,
            "abstain": int(opt is None),
            "hits": sum(pred["modes"][j] == truth[j] for j in excluded),
            "all_hits": sum(a == b for a, b in zip(pred["modes"], truth, strict=True)),
            "exact": int(pred["modes"] == truth),
        }
    match = any(z == truth for z in values)
    counts_ok = [i for i in range(0, len(truth), 4) if i not in excluded]
    return {
        "excluded": excluded,
        "novel_values": novel,
        "vector": int(match),
        "scores": scores,
        "missing_panel": int(any(j % 4 == 0 for j in excluded)),
        "missing_seam": int(any(j % 4 and 4 * (j // 4) in counts_ok for j in excluded)),
    }


def evaluate(row, old, first, other, ref, classes, vocab):
    obj = json.loads(ref["geometry_text"])
    t = structure(obj)
    answer = target_counts(t)
    if answer != counts(encode({"panels": obj["panels"], "stitches": t[1]})):
        raise ValueError("Independent count mismatch")
    if not (
        candidates(first, other, vocab) == row["offered"]
        and old["available"] == row["available"]
    ):
        raise ValueError("Different parents")
    hit = {}
    for k in FIVE:
        branch = other if k == "cache" else first
        v = branch["plans"][k]
        z = tally(v, t, first["plans"]["joint"]["actions"])
        if z["incidence"] != (
            old["cache"] if k == "cache" else old["scores"][k]["incidence"]
        ):
            raise ValueError("Graph score changed")
        hit[k] = z["incidence"]
    return dict(
        truth=answer,
        tag=old["tag"],
        available=row["available"],
        any_graph=int(any(hit.values())),
        **audit(list(row["offered"].values()), answer, classes, row["estimates"]),
    )


def select(rows):
    for tag, n in SUPPORT.items():
        if tag == "miss":
            g = [
                r
                for r in rows
                if r["tag"] == "novel" and r["available"] and not r["any_graph"]
            ]
        else:
            group = tag.removesuffix("_text")
            g = [
                r
                for r in rows
                if (group == "all" or group == r["tag"])
                and (not tag.endswith("_text") or r["available"])
            ]
        if len(g) != n:
            raise ValueError("Different stratum")
        yield tag, g


def tables(rows):
    summary = []
    predictions = []
    details = []
    for tag, g in select(rows):
        basic = {"support": tag, "n": len(g)}
        total = sum(len(r["excluded"]) for r in g)
        summary.append(
            dict(
                **basic,
                graph=sum(r["any_graph"] for r in g),
                vector=sum(r["vector"] for r in g),
                absent=sum(bool(r["excluded"]) for r in g),
                values=total,
                unseen=sum(len(r["novel_values"]) for r in g),
                missing_panel=sum(r["missing_panel"] for r in g),
                missing_seam=sum(r["missing_seam"] for r in g),
            )
        )
        for k in ARMS:
            stats = {m: sum(r["scores"][k][m] for r in g) for m in g[0]["scores"][k]}
            if (
                stats["correct"] + stats["wrong"] + stats["abstain"] != len(g)
                or stats["hits"] > total
            ):
                raise ValueError("Bad nominations")
            predictions.append(dict(**basic, method=k, **stats))
        if tag in ("all", "boundary", "novel", "novel_text", "miss"):
            for j in range(WIDTH):
                part = [r for r in g if j in r["excluded"]]
                details.append(
                    dict(
                        **basic,
                        region=REGIONS[j // 4],
                        kind=KINDS[j % 4],
                        missing=len(part),
                        low=sum(r["under"][j] for r in part),
                        high=sum(r["over"][j] for r in part),
                        unseen=sum(j in r["novel_values"] for r in part),
                        **{k: sum(j in r["correct_at"][k] for r in part) for k in ARMS},
                    )
                )
        if tag == "miss":
            delta = np.array(
                [
                    [r["scores"]["both"]["correct"] - r["scores"]["rotate"]["correct"]]
                    for r in g
                ]
            )
            d, l, h = map(int, interval(delta)[0])
            hits = sum(r["scores"]["both"]["correct"] for r in g)
            gate = dict(
                **basic,
                hits=hits,
                gain=int(sum(delta[:, 0] > 0)),
                loss=int(sum(delta[:, 0] < 0)),
                delta_ppm=d,
                lo_ppm=l,
                hi_ppm=h,
                blind=int(hits >= 3 and d > 0),
            )
    return {
        "cues_summary.csv": summary,
        "cues_probes.csv": predictions,
        "cues_questions.csv": details,
        "cues_decision.csv": [gate],
    }


def run(root, paired, refs, first, published):
    private(root)
    p, q, f, g, vocab, _, _ = parents(root)
    u = root / "design_cues"
    w = root / "silent_grade"
    out = root / "design_cue_grade"
    m, h = inputs(u, "all", "probe_design_cues")
    b, ff = inputs(w, "all", "grade_silent_caption")
    if not (
        digest(u / "all/done.json") == CUES
        and digest(w / "all/done.json") == SILENT
        and b["plans"] == m["sources"][0]
        and m["spec"] == digest(SPEC)
        and m["paired"] == digest(paired / "paired.json")
        and b["refs"] == digest(refs)
    ):
        raise ValueError("Changed provenance")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **b["helpers"],
            **signature(
                (
                    "probe_design_cues",
                    "grade_silent_caption",
                    "boundary_bundles",
                    "score_coupled_images",
                    "check_plan_evidence",
                )
            ),
        },
        "plans": CUES,
        "control": SILENT,
        "refs": digest(refs),
    }
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Protocol changed")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        r = checked(u, h, i)
        old = checked(w, ff, i)
        if r["input"] != [f[name], g[name]] or old["input"][0] != f[name]:
            raise ValueError("Misaligned rank")
        z = evaluate(
            r,
            old,
            checked(p, f, i),
            checked(q, g, i),
            truth[i - 1],
            m["classes"],
            vocab,
        )
        candidates_by_question = list(zip(*r["offered"].values(), strict=True))
        details = {
            "under": [
                int(max(a) < v)
                for a, v in zip(candidates_by_question, z["truth"], strict=True)
            ],
            "over": [
                int(min(a) > v)
                for a, v in zip(candidates_by_question, z["truth"], strict=True)
            ],
            "correct_at": {
                k: [
                    j
                    for j in z["excluded"]
                    if r["estimates"][k]["modes"][j] == z["truth"][j]
                ]
                for k in ARMS
            },
        }
        row = dict(rank=i, input=[h[name], ff[name]], **z, **details)
        if published and checked(out, idx, i) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed scores")
        rows.append(row)
    reports = {} if first else tables(rows)
    if published:
        for k, v in reports.items():
            if (
                not render(v)
                == (out / "all" / k).read_bytes()
                == (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed publication")
    else:
        seal(out, meta, rows, first, reports)
    for k in reports:
        print(k, digest(out / "all" / k))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
