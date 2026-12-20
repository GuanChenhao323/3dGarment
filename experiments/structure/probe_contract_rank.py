"""Isolate errors in role ranking, preserving each endpoint's confidence spectrum."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import edge_contracts as model
from experiments.structure import evaluate_edge_contracts as blind
from sewable.gen.stitch_program import compact

STUDY = "contract_rank_probe"
SPEC = Path("docs/contract-rank.md")
ARMS = ("coupled", "correct", "wrong")
METRICS = (
    "valid",
    "both",
    "incidence",
    "oriented",
    "exact",
    "kind",
    "direction",
    "full",
)


def labels(truth):
    for pair, (kind, donor, value, _) in truth.items():
        if donor not in pair or kind not in ("seam_equal", "ease", "gather"):
            raise ValueError("Unrecognized declaration")
        c = (
            0
            if kind == "seam_equal"
            else 1
            if kind == "ease"
            else 3
            if value <= 1.1 + 1e-6
            else 5
        )
        yield [(a, c if a == donor else model.base.swap(c)) for a in pair]


def mapping(meta, c):
    lookup = {}
    for key, opts in zip(meta["keys"], meta["vocab"], strict=True):
        if len(key) == 2:
            for option in opts:
                for a, _ in model.endpoints(key, option, [0] * len(option)):
                    lookup.setdefault(a, len(lookup))
    if len(lookup) * 7 != c.width:
        raise ValueError("Vocabulary mismatch")
    ptr = 0
    encoded = []
    for key, opts in zip(meta["keys"], meta["vocab"], strict=True):
        for option in opts:
            for entry in meta["bank"][ptr]:
                for address, role in model.endpoints(key, option, entry[0]):
                    encoded.append(lookup[address] * 7 + role)
            ptr += 1
    if encoded != c.addr.tolist():
        raise ValueError("Reindexing error")
    return lookup


def exchange(x, index, truth):
    p = x.reshape(-1, 7)
    hit = p.argmax(1)
    y, z = p.clone(), p.clone()
    n = h = m = ties = both = 0
    seen = set()
    for pair in labels(truth):
        good = 0
        for a, t in pair:
            if a in seen:
                raise ValueError("Duplicate endpoint")
            seen.add(a)
            n += 1
            if a not in index:
                m += 1
                continue
            i = index[a]
            v = int(hit[i])
            if v == t:
                good += 1
                h += 1
            else:
                w = max(
                    (k for k in range(7) if k not in (v, t)),
                    key=lambda k: float(p[i, k]),
                )
                y[i, [v, t]] = p[i, [t, v]]
                z[i, [v, w]] = p[i, [w, v]]
                ties += int(p[i, t] == p[i, v])
        both += int(good == 2)
    if not all(torch.equal(a.sort(1).values, p.sort(1).values) for a in (y, z)):
        raise ValueError("Changed confidence")
    return torch.stack([x, y.flatten(), z.flatten()]), {
        "endpoints": n,
        "correct": h,
        "missing": m,
        "ties": ties,
        "pairs": n // 2,
        "both_correct": both,
        "all_correct": int(n == h),
    }


def rows(args, ids):
    _features, _data, _serial, _plain, root, paired, refs = args
    x, files, meta, fits, dec = blind.workspace(*args[:-1])
    archive = root / blind.STUDY
    source = read(archive / "execute/all/done.json")["files"]
    grades = read(archive / "grade/all/done.json")["files"]
    c = model.Contracts(meta)
    lookup = mapping(meta, c)
    f = root / model.STUDY / "all/coupled.pt"
    if digest(f) != fits["fits"]["coupled"]["weights"]:
        raise ValueError("Fit drift")
    net = model.Planner(x.size(1), c)
    net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    net.eval()
    g, p = net(x)
    cohort_rows = cohort(paired, refs)
    for i in ids:
        prev = checked(archive / "execute", source, i)
        old = checked(archive / "grade", grades, i)
        if (
            prev["input"] != files[f"case_{i:03d}.json"]
            or old["input"] != source[f"case_{i:03d}.json"]
        ):
            raise ValueError("Mismatched source")
        ref = cohort_rows[i - 1]
        target = structure(json.loads(ref["geometry_text"]))
        truth = expected(*reference(ref))
        expected_ops = rings(annotated(target, truth=truth), True)
        prob, stats = exchange(p[i - 1], lookup, truth)
        l, a = c.terms(prob)
        z = (g[i - 1] + 0.5 * a).numpy()
        plans = {}
        scores = {}
        for j, m in enumerate(ARMS):
            v = attach(dec, dec.decode(z[j])["joint"], meta["bank"], l[j].numpy())
            plans[m] = v
            hit = tally(v, target, prev["plans"]["typed"]["actions"])
            ordered = (
                match(
                    rings(annotated(named(v), ops=v["operations"]), True), expected_ops
                )
                if hit["valid"]
                else 0
            )
            if bool(ordered) != bool(hit["oriented"]):
                raise ValueError("Correspondence mismatch")
            hit.update(
                kind=int(ordered >= 2),
                direction=int(ordered >= 3),
                full=int(ordered >= 4),
            )
            scores[m] = {k: hit[k] for k in METRICS}
            if j == 0 and (
                json.loads(compact(v)) != prev["plans"]["coupled"]
                or any(hit[k] != old["scores"]["coupled"][k] for k in METRICS)
            ):
                raise ValueError("Autonomous replay failed")
        yield {
            "rank": i,
            "input": source[f"case_{i:03d}.json"],
            "plans": plans,
            "scores": scores,
            "stats": stats,
            "novel": old["novel"],
            "unseen": old["unseen"],
        }


def tables(rows):
    total = []
    changes = []
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Population drift")
        base = {
            "support": tag,
            "n": n,
            **{k: sum(r["stats"][k] for r in sub) for k in sub[0]["stats"]},
        }
        for m in ARMS:
            d = {k: sum(r["scores"][m][k] for r in sub) for k in METRICS}
            total.append(
                {
                    **base,
                    "arm": m,
                    **d,
                    "counts_wrong": d["valid"] - d["both"],
                    "connections_wrong": d["both"] - d["incidence"],
                }
            )
        for m in ("coupled", "wrong"):
            for k in METRICS:
                diff = np.array(
                    [
                        int(r["scores"]["correct"][k]) - int(r["scores"][m][k])
                        for r in sub
                    ]
                )
                gains = [r for r, d in zip(sub, diff, strict=True) if d > 0]
                changes.append(
                    {
                        "support": tag,
                        "baseline": m,
                        "metric": k,
                        "gains": len(gains),
                        "losses": int((diff < 0).sum()),
                        "gains_on_correct_graph": sum(
                            int(r["scores"][m]["incidence"]) for r in gains
                        ),
                    }
                )
    if total[0]["pairs"] != 14266:
        raise ValueError("Reference disagreement")
    return {"rank_probe_counts.csv": total, "rank_probe_changes.csv": changes}


@torch.no_grad()
def run(features, data, serial, plain, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if first and published:
        raise ValueError("Full replay only")
    archive = root / blind.STUDY
    for s in ("execute", "grade"):
        blind.base.check(archive / s, "all")
    cfg = read(archive / "grade/protocol.json")
    if (
        cfg["code"] != digest(Path(blind.__file__))
        or cfg["references"] != digest(refs)
        or cfg["model"] != digest(Path(model.__file__))
        or cfg["pred"] != digest(archive / "execute/all/done.json")
        or cfg["helpers"] != blind.signature(cfg["helpers"])
    ):
        raise ValueError("Protocol mismatch")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    part = "first" if first else "all"
    receipt = {
        "grade": digest(archive / "grade/all/done.json"),
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "protocol": digest(archive / "grade/protocol.json"),
    }
    if first:
        record_json(out / "protocol.json", receipt)
    else:
        blind.base.check(out, "first")
        if read(out / "protocol.json") != receipt:
            raise ValueError("Receipt mismatch")
    if published:
        blind.base.check(out, "all")
    results = []
    saved = {}
    ids = PILOT if first else range(1, 501)
    for i, r in zip(
        ids, rows((features, data, serial, plain, root, paired, refs), ids), strict=True
    ):
        f = out / f"case_{i:03d}.json"
        v = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if (not first and i in PILOT) or published:
            if read(f) != v:
                raise ValueError("Output drift")
        else:
            record_json(f, v)
        saved[f.name] = digest(f)
        results.append(r)
    reports = {} if first else tables(results)
    if not published:
        finish(out, part, saved, reports)
    for name, t in reports.items():
        if (out / part / name).read_bytes() != render(t) or (
            published and Path("reports", name).read_bytes() != render(t)
        ):
            raise ValueError("Report changed")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
