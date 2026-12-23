"""Locate rematching losses after freezing a prediction-only panel motion guard."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference

from experiments.structure import grade_port_acceptance as grade
from experiments.structure import port_drift as selector
from sewable.eval import metrics
from sewable.gen.stitch_program import compact

base = grade.base
g = grade.g
STUDY = selector.STUDY + "_grade"
PRED = "d10c515596434713fc4a9eaeebea527aafb450408a4588a7f79dbe48505b0b9c"
SOURCE = "8b4c38fc2b3696b0e971a1abcee8a01b14ae39351fbca92e9683c31b58435389"


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "prediction": selector.protocol(features, paired),
        "prior": grade.protocol(features, paired, refs),
        "receipts": [PRED, SOURCE],
    }


def allocation(raw, fixed, final):
    return {
        "net": final - raw,
        "edge": fixed - raw,
        "panel": final - fixed,
        "edge_changed": int(fixed != raw),
        "panel_effect": int(fixed != final),
    }


def inspect(p, q, gt, start, finish):
    a, b = [metrics.match_panels(x, gt) for x in (p, q)]
    raw, fixed, final = [
        round(1e6 * metrics.stitch_f1(x, gt, matching=link)["f1"])
        for x, link in ((p, a), (q, a), (q, b))
    ]
    if raw != start or final != finish:
        raise ValueError("F1 replay mismatch")
    swapped = int(
        {(x, y) for x, y, _ in a["pairs"]} != {(x, y) for x, y, _ in b["pairs"]}
    )
    if not swapped and fixed != final:
        raise ValueError("Unexpected F1 change")
    return {**allocation(raw, fixed, final), "panel_swap": swapped}


def guarded(v, z):
    scores = {
        k: v[k] for k in ("raw", "always_program", "complete_program", "complete_equal")
    }
    proofs = {}
    for arm in ("equal", "program"):
        candidate = v["complete_" + arm]
        if bool(candidate["take"]) != (arm in z):
            raise ValueError("Different acceptance")
        keep = arm in z and z[arm]["take"]
        if keep:
            scores["guard_" + arm] = candidate
        else:
            raw = {**v["raw"]}
            if arm == "program":
                raw["joint"] = raw["attached"]
            scores["guard_" + arm] = raw
        proofs[arm] = int(bool(candidate["take"]) and not keep)
    return scores, proofs


def rows(features, root, paired, refs, ids):
    src = selector.archives(features, root, paired)
    prior = g.sp.verify(root / grade.STUDY, SOURCE)
    choices = g.sp.verify(root / selector.STUDY, PRED)
    if read(prior[0] / "protocol.json") != grade.protocol(
        features, paired, refs
    ) or read(choices[0] / "protocol.json") != selector.protocol(features, paired):
        raise ValueError("Protocol drift")
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        a = checked(*prior, i)
        b = checked(*choices, i)
        if a["input"][0] != b["input"] or b["input"] != src[-1][1][f]:
            raise ValueError("Wrong source")
        scores, veto = guarded(a["scores"]["late"], b["choices"])
        probe = {}
        first = scores["raw"]["f1_ppm"]
        for arm in ("equal", "program"):
            last = scores["complete_" + arm]["f1_ppm"]
            if last != first:
                p, q = selector.inputs(src, i)
                gt, _ = reference(truth[i - 1])
                probe[arm] = inspect(p, q[arm], gt, first, last)
        yield {
            "rank": i,
            "input": [prior[1][f], choices[1][f]],
            "scores": {"late": scores},
            "veto": veto,
            "probe": probe,
            **{k: a[k] for k in ("novel", "unseen", "group")},
        }


def tables(result):
    summary = []
    pairs = []
    diag = []
    for tag, n in g.TAGS.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Wrong denominator")
        for k in rows[0]["scores"]["late"]:
            v = [r["scores"]["late"][k] for r in rows]
            summary.append(
                {
                    "support": tag,
                    "n": n,
                    "policy": k,
                    **{j: sum(r[j] for r in v) for j in v[0]},
                }
            )
        for b in ("raw", "guard_equal", "complete_program"):
            pairs.extend(
                {"support": tag, **q}
                for q in grade.paired(rows, "late", "guard_program", b)
            )
        for arm in ("equal", "program"):
            for sign in (1, -1):
                v = [
                    (r["probe"][arm], r["veto"][arm])
                    for r in rows
                    if arm in r["probe"] and r["probe"][arm]["net"] * sign > 0
                ]
                diag.append(
                    {
                        "support": tag,
                        "arm": arm,
                        "sign": sign,
                        "changed": len(v),
                        "caught": sum(flag for _, flag in v),
                        **{
                            k: sum(t[k] for t, _ in v)
                            for k in (
                                "net",
                                "edge",
                                "panel",
                                "edge_changed",
                                "panel_effect",
                                "panel_swap",
                            )
                        },
                    }
                )
    x = {r["policy"]: r for r in summary if r["support"] == "all"}
    gate = grade.decision(x["raw"], x["always_program"], x["guard_program"])
    return {
        "port_drift.csv": summary,
        "port_drift_pairs.csv": pairs,
        "port_drift_components.csv": diag,
        "port_drift_gate.csv": [gate],
    }


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
