"""Screen identical edits on verified S29 drawings irrespective of program recovery."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from program_ease_edits import attempts, replace
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from score_stitch_vertex import grade
from screen_panel_edits import accepts, counts, failures, keys, lengths
from seam_fragments import signature

from experiments.structure import evaluate_walk as base
from experiments.structure import placement_execution as prev
from sewable.gen.stitch_program import compact, expand

STUDY = "placement_edits"
SPEC = Path("docs/placement-edits.md")
N = {"mode": 90, "equal": 79, "program": 89}
METHODS = (
    "program",
    "mode",
    "equal",
    "plain",
    "flipped",
    "proportional",
    "reject",
    "cuttable",
)
METRICS = ("false", "miss", "error")
RECEIPT = "0b9a1a5a8f6f544f7241724d3e2803249247b66901d70b070a05e9bf99fce7b1"


def protocol(paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "receipt": RECEIPT,
        "previous": prev.protocol(paired, refs),
        "helpers": signature(
            (
                "program_ease_edits",
                "program_ease_edit_tables",
                "screen_panel_edits",
                "guard_cut_geometry",
                "score_stitch_vertex",
                "cluster_plan_rules",
            )
        ),
    }


def propose(entry, selector):
    obj = entry["drawing"]["geometry"]
    parent = restore(
        parse_output(compact(obj), "geometry")[0],
        **entry["solutions"][selector]["step"],
    )
    policies = {k: expand(obj, entry["rules"][k]) for k in N}
    policies.update(
        plain=replace(policies["program"]), flipped=replace(policies["program"], True)
    )
    proposals = list(attempts(parent, policies))
    if not proposals or failures(parent):
        raise ValueError("Bad parent")
    return parent, policies, proposals


def evaluate(prepared, truth):
    parent, policies, proposals = prepared
    if keys(truth) != keys(policies["program"]) or not accepts(
        truth, lengths(parent, {v for k in keys(truth) for v in k})
    ):
        raise ValueError("Unverified starting geometry")
    edits = []
    for attempt, lens in proposals:
        a = attempt["approvals"]
        a = {k: 0 if attempt["zero"] else a[k] for k in METHODS}
        allowed = int(
            not attempt["zero"] and not attempt["cut"] and accepts(truth, lens)
        )
        if (
            a["plain"] > a["program"]
            or any(a.values())
            and (attempt["zero"] or attempt["cut"])
        ):
            raise ValueError("Inconsistent decision")
        edits.append({**attempt, "approvals": a, "allowed": allowed})
    return edits


def rows(root, paired, refs, ids):
    old = prev.old
    src = old.grade.model.archive.archives(root, paired)
    direct = old.grade.old.verify(root / old.grade.model.STUDY, old.grade.DRAW)
    parent = old.grade.old.verify(root / prev.STUDY, RECEIPT)
    if read(parent[0] / "protocol.json") != prev.protocol(paired, refs):
        raise ValueError("Prior drift")
    truth = cohort(paired, refs)
    for row in old.validated(root, paired, refs):
        i = row["rank"]
        if i not in ids:
            continue
        r = checked(*parent, i)
        d = checked(*direct, i)
        f, proof = old.grade.model.archive.source(src, i)
        if (
            r["choice"] != row["blind"]
            or r["input"] != row["input"]
            or d["input"] != proof
        ):
            raise ValueError("Mismatched source")
        edits = {}
        prepared = {}
        entries = {"free": f, "direct": d["entry"]}
        for k in N:
            head = prev.HEADS[r["choice"][k]]
            z = r["results"][head][k]
            if z[k]["verified"] != row["scores"][head][k]["verified"]:
                raise ValueError("Eligibility drift")
            if z[k]["verified"]:
                prepared[k] = (head, propose(entries[head], k))
        cache = {}
        for k, (head, record) in prepared.items():
            if head not in cache:
                b, tr, _ = grade(
                    entries[head]["drawing"], *reference(truth[i - 1]), None
                )
                if not b["complete"]:
                    raise ValueError("Incomplete assignment")
                cache[head] = tr["ops"]
            edits[k] = evaluate(record, cache[head])
        z = r["results"][prev.HEADS[r["choice"]["mode"]]]["mode"]
        yield {
            "rank": i,
            "input": parent[1][f"case_{i:03d}.json"],
            "group": r["group"],
            "edits": edits,
            "attached": int(z["program"]["joint"] and not z["mode"]["full_rule"]),
        }


def transitions(edits):
    ans = dict.fromkeys(("allow_gain", "allow_loss", "false_gain", "false_loss"), 0)
    for e in edits:
        a = e["approvals"]
        v = a["program"] - a["mode"]
        if v:
            ans[
                ("allow" if e["allowed"] else "false") + ("_gain" if v > 0 else "_loss")
            ] += 1
    return ans


def decision(pairs):
    p = {
        r["metric"]: r
        for r in pairs
        if r["parent"] == "mode" and r["control"] == "mode"
    }
    return {
        "advance": int(
            p["error"]["hi_ppm"] < 0
            and p["error"]["better"] >= 5
            and p["false"]["net"] <= 0
            and p["false"]["delta_ppm"] <= 0
        )
    }


def tables(result):
    scores = []
    pairs = []
    changes = []
    for k, n in N.items():
        selected = [r for r in result if k in r["edits"]]
        if len(selected) != n:
            raise ValueError("Wrong cohort")
        data = [r["edits"][k] for r in selected]
        flat = [item for group in data for item in group]
        totals = {
            "parent": k,
            "scheduled": len(result),
            "parents": n,
            "attempts": len(flat),
            **{w: sum(e[w] for e in flat) for w in ("zero", "cut", "allowed")},
        }
        size = np.array([len(v) for v in data])[:, None]
        raw = {m: np.array([counts(v, m) for v in data]) for m in METHODS}
        for m, x in raw.items():
            scores.append(
                {
                    **totals,
                    "method": m,
                    **{t: int(col.sum()) for t, col in zip(METRICS, x.T, strict=True)},
                    **{
                        t + "_ppm": round(1e6 * col.mean())
                        for t, col in zip(METRICS, (x / size).T, strict=True)
                    },
                }
            )
        delta = np.hstack([raw["program"] - raw[m] for m in METHODS[1:]])
        stats = cluster([r["group"] for r in selected], delta / size)
        for j, (col, z) in enumerate(zip(delta.T, stats, strict=True)):
            a, b = divmod(j, 3)
            pairs.append(
                {
                    "parent": k,
                    "control": METHODS[a + 1],
                    "metric": METRICS[b],
                    "net": int(col.sum()),
                    "better": int((col < 0).sum()),
                    "worse": int((col > 0).sum()),
                    **{w: z[w] for w in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
        for t in ("all", "attached") if k == "mode" else ("all",):
            v = [r for r in selected if t == "all" or r["attached"]]
            items = [item for r in v for item in r["edits"][k]]
            changes.append(
                {
                    "parent": k,
                    "support": t,
                    "parents": len(v),
                    "attempts": len(items),
                    **transitions(items),
                }
            )
    return {
        "placement_edits.csv": scores,
        "placement_edit_pairs.csv": pairs,
        "placement_edit_changes.csv": changes,
        "placement_edit_gate.csv": [decision(pairs)],
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired, refs)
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
    for i, r in zip(ids, rows(root, paired, refs, ids), strict=True):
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
    if not any(r["edits"] for r in result):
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
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
