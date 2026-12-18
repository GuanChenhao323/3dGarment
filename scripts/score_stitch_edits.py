"""Score frozen blind link proposals with the unchanged geometric correspondence."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from exchange_generated_instructions import join
from paired_endpoint import locked
from paired_stitch_reach import AUDIT, DOM
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from project_stitch_addresses import ARMS, answers
from propose_stitch_edits import DRAW, SPEC, VALID, policies
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from sewable.eval.metrics import match_edges, match_panels

REACH = "ff67cd20e080aebb4202f2335ca05b2c83d42d64184a8d19abd88d4930c824ed"
PRED = "9fa557f1a0d11ef2b1471203fd87b3c1720896cf6cf3a38a5cf72ce8f3c6119e"
FIELDS = (
    "changed",
    "empty",
    "original",
    "complete",
    "gain",
    "loss",
    "removed_right",
    "removed_wrong",
    "added_right",
    "added_wrong",
    "closer",
    "farther",
    "subset",
    "one",
    "recovered",
    "possible",
)


def evaluate(old, proposed, available, total, rescue):
    full = len(available) == total and total > 0
    orig = full and old == available
    complete = full and proposed == available
    added = proposed - old
    removed = old - proposed
    wrong = len(removed & available) + len(added - available)
    right = len(removed - available) + len(added & available)
    subset = full and not orig and (old & proposed) <= available <= (old | proposed)
    return {
        "changed": int(old != proposed),
        "empty": int(not proposed),
        "original": int(orig),
        "complete": int(complete),
        "gain": int(complete and not orig),
        "loss": int(orig and not complete),
        "removed_right": len(removed & available),
        "removed_wrong": len(removed - available),
        "added_right": len(added & available),
        "added_wrong": len(added - available),
        "closer": int(right > wrong),
        "farther": int(right < wrong),
        "subset": int(subset),
        "one": int(subset and len(old ^ available) == 1),
        "recovered": int(rescue and complete),
        "possible": int(rescue and subset),
    }


def grade(arm, item, old, counts, text, ref):
    methods = policies(arm)
    if item is None:
        if old["stage"] != "rejected" or counts["valid"]:
            raise ValueError("Lost an input")
        return {
            "rejected": 1,
            "transfer": 0,
            "rescue": 0,
            "scores": {m: dict.fromkeys(FIELDS, 0) for m in methods},
        }
    original = {pair(*s) for s in item["original"]}
    if set(methods) != set(item["proposals"]) or len(original) != counts["links"]:
        raise ValueError("Different proposals")
    rescue = int(bool(old["fixed"] and old["fixed"]["verified"]))
    sets = {m: {pair(*s) for s in item["proposals"][m]} for m in methods}
    if any(
        len(sets[m]) != len(item["proposals"][m])
        or len({u for k in sets[m] for u in k}) != 2 * len(sets[m])
        for m in methods
    ):
        raise ValueError("Conflicting proposals")
    gt, _ = reference(ref)
    p = parse_output(text, arm)[0]
    if {pair(s.a, s.b) for s in p.stitches} != original:
        raise ValueError("Changed host")
    inv = {
        (b, j): (a, i)
        for a, b, _ in match_panels(p, gt)["pairs"]
        for i, j in match_edges(p.panels[a], gt.panels[b]).items()
    }
    available = {
        pair(inv[s.a], inv[s.b]) for s in gt.stitches if s.a in inv and s.b in inv
    }
    if (
        len(available) != counts["available"]
        or len(available & original) != counts["matched"]
        or len(gt.stitches) != counts["target"]
    ):
        raise ValueError("Changed reference assignment")
    values = {
        m: evaluate(original, s, available, counts["target"], rescue)
        for m, s in sets.items()
    }
    if any(
        r["original"] != counts["complete"] or r["gain"] > r["subset"]
        for r in values.values()
    ):
        raise ValueError("Different reference")
    return {
        "rejected": 0,
        "transfer": item["transfer"],
        "rescue": rescue,
        "scores": values,
    }


def summarize(rows):
    totals = []
    gate = []
    for tag, n in (("all", 500), ("unseen", 111)):
        for arm in ARMS:
            sub = [r["arms"][arm] for r in rows if tag == "all" or r["unseen"]]
            if len(sub) != n:
                raise ValueError("Wrong split")
            for k in policies(arm):
                t = {f: sum(x["scores"][k][f] for x in sub) for f in FIELDS}
                if t["original"] + t["gain"] - t["loss"] != t["complete"]:
                    raise ValueError("Bad pairing")
                totals.append(
                    dict(
                        support=tag,
                        arm=arm,
                        method=k,
                        n=n,
                        **{
                            u: sum(x[u] for x in sub)
                            for u in ("rejected", "transfer", "rescue")
                        },
                        **t,
                    )
                )
                if tag == "all":
                    gate.append(
                        {
                            "arm": arm,
                            "method": k,
                            "net": t["gain"] - t["loss"],
                            "hits": t["recovered"],
                            "passed": int(
                                t["gain"] > t["loss"] and t["recovered"] >= 2
                            ),
                        }
                    )
    return {"stitch_source_scores.csv": totals, "stitch_source_decision.csv": gate}


def run(root, data, validation, draw, refs, domains, continuation, first, published):
    private(root)
    candidates = root / "stitch_candidates"
    reach = root / "reach8"
    out = root / "stitch_source"
    a, af = inputs(candidates, "all", "propose_stitch_edits")
    b, bf = inputs(reach, "all", "paired_stitch_reach")
    d, df = inputs(domains, "all", "audit_contour_domains")
    c, cf = join(continuation)
    cases, texts, h = answers(data, validation, False)
    _, drawfiles = inputs(draw, "all", "project_stitch_addresses")
    if not (
        [digest(x / "all/done.json") for x in (candidates, reach, domains, draw)]
        == [PRED, REACH, DOM, DRAW]
        and a["spec"] == digest(SPEC)
        and a["draw"] == DRAW
        and a["valid"] == h == VALID
        and digest(continuation / "all.json") == AUDIT
        and d["paired"] == digest(data / "paired.json")
        and d["metrics"] == digest(Path("sewable/eval/metrics.py"))
    ):
        raise ValueError("Study drift")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **c["helpers"],
            **d["helpers"],
            **signature(("propose_stitch_edits", "paired_stitch_reach")),
        },
        "inputs": [PRED, REACH, DOM, DRAW, AUDIT, VALID, digest(refs)],
    }
    if not first:
        prev, idx = inputs(out, "all" if published else "first", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Different source")
    records = cohort(data, refs)
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        v = checked(candidates, af, i)
        old = checked(reach, bf, i)
        limits = checked(domains, df, i)
        baseline = locked(continuation / name, cf[name])
        if not (
            old["input"][0] == df[name]
            and old["input"][2] == cf[name]
            and old["unseen"] == baseline["unseen"]
            and v["input"] == drawfiles[name]
            and cases[i - 1]["garment_id"] == records[i - 1]["garment_id"]
        ):
            raise ValueError("Unpaired case")
        arms = {
            arm: grade(
                arm,
                v["arms"][arm],
                old["arms"][arm],
                limits["arms"][arm]["counts"],
                texts[arm][i - 1],
                records[i - 1],
            )
            for arm in ARMS
        }
        r = {
            "rank": i,
            "input": [af[name], bf[name]],
            "unseen": old["unseen"],
            "arms": arms,
        }
        if (
            not first
            and (published or i <= 8)
            and checked(out, idx, i) != {**r, "source": digest(out / "protocol.json")}
        ):
            raise ValueError("Grade drift")
        rows.append(r)
        if i % 100 == 0:
            print("scored", i, flush=True)
    tables = {} if first else summarize(rows)
    if published:
        for name, t in tables.items():
            if (
                not render(t)
                == (out / "all" / name).read_bytes()
                == (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Different aggregate")
        print("Verified stitch proposals")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    files = {}
    stamp = digest(out / "protocol.json")
    for r in rows:
        name = f"case_{r['rank']:03d}.json"
        record_json(out / name, {"source": stamp, **r})
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, tables)
    for name in tables:
        print(name, digest(out / "all" / name))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "validation", "draw", "refs", "domains", "continuation"):
        ap.add_argument(k, type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--first", action="store_true")
    group.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
