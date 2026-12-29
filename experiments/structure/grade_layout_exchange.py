"""Grade every crossed solution on the recipient image, with a fresh correspondence."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import exchange_stats as stats
from experiments.structure import grade_cross_reader as past
from experiments.structure import layout_exchange as draw
from sewable.gen.stitch_program import compact, expand

STUDY = "layout_exchange_grade"
HISTORY = "a90831e739cac367929d1e66ee0fdac8072d20b8047192871213e27302b88562"
audit = past.audit
store = draw.store


def compare(d, run, donors, ref):
    obj = d["geometry"]
    exact = past.past.prior.levels(
        audit.structure(obj), audit.structure(json.loads(ref["geometry_text"]))
    )["exact"]
    gt = audit.reference(ref)
    truth = audit.expected(*gt)
    raw, tr, p = audit.initial(d, *gt, None)
    trace = audit.as_trace(tr)
    ctx = audit.mapping_of(p, ref, trace)
    issues = audit.failures(p)
    known = {}
    results = {}
    proof = {"initial": tr, "final": {}}
    for j in dict.fromkeys(run["owners"][str(k)] for k in donors):
        sol = run["solutions"][j]
        key = compact(sol)
        if key not in known:
            z, q, detail = audit.geometry(p, ctx, trace, raw, issues, sol, exact)
            known[key] = (z, q, j)
            proof["final"][j] = detail
        else:
            z, q, owner = known[key]
            proof["final"][j] = {"reuse": owner}
        val = audit.program(
            q, z, expand(obj, run["rules"][j]), truth, obj["stitches"], trace, exact
        )
        if val["peak_um"] > 10000:
            raise ValueError("Exceeded displacement")
        results[j] = val
    return {k: results[run["owners"][str(k)]] for k in donors}, proof


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    old = read(root / past.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(draw.__file__))
        or cfg["spec"] != digest(draw.SPEC)
        or old["refs"] != digest(refs)
        or old["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Different sources")
    archives = {past.STUDY: HISTORY, draw.STUDY: receipt, **draw.ARCHIVES}
    tag = {
        "archives": archives,
        "refs": old["refs"],
        "paired": old["paired"],
        "code": digest(Path(__file__)),
        "stats": digest(Path(stats.__file__)),
        "spec": cfg["spec"],
        "helpers": signature(
            (
                "grade_neutral_joint",
                "run_free_boundary",
                "grade_port_stream",
                "score_rule_recovery",
                "score_stitch_vertex",
                "score_coupled_images",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    plans, peers = draw.inventory(root)
    targets = store.old.cohort(paired, refs)
    src = {
        k: store.old.bind(root / k, h) for k, h in archives.items() if k != past.STUDY
    }

    @lru_cache(maxsize=24)
    def fetch(i):
        data = store.old.checked(root / draw.DRAW, src[draw.DRAW], i)
        row = store.old.checked(root / draw.STUDY, src[draw.STUDY], i)
        name = f"case_{i:03d}.json"
        if (
            row["input"] != {k: src[k][name] for k in draw.ARCHIVES}
            or sorted(map(int, row["owners"])) != peers[i]
        ):
            raise ValueError("Misaligned drawings")
        for j in peers[i]:
            if row["rules"][row["owners"][str(j)]] != plans[j]["operations"]:
                raise ValueError("Wrong donor")
        return draw.entry(data)["drawing"], row

    def evaluate(i, items, sig):
        hist, run, _, _ = items
        if hist["input"][draw.DRAW] != sig[draw.DRAW]:
            raise ValueError("Wrong recipient")
        orig = hist["scores"]["height"]["image"]
        group = peers[i]
        paths = []
        proof = {}
        changed = len(run["rules"]) > 1

        def keep(v):
            return {k: v[k] for k in stats.METRICS}

        if len(group) == 1:
            paths.append([keep(orig)] * 4)
        else:
            t = targets[i - 1]
            own, proof[str(i)] = compare(*fetch(i), group, t)
            if any(own[i][k] != v for k, v in orig.items()):
                raise ValueError("Failed diagonal replay")
            for j in group:
                if j == i:
                    continue
                other, proof[str(j)] = compare(*fetch(j), [i, j], t)
                path = [own[i], other[i], own[j], other[j]]
                if (
                    plans[i]["operations"] == plans[j]["operations"]
                    and path[:2] != path[2:]
                ):
                    raise ValueError("Equivalent rule changed")
                paths.append(list(map(keep, path)))
        return {
            "peers": group,
            "repeated": len(group) > 1,
            "varying": changed,
            "unseen": hist["unseen"],
            "novel": hist["novel"],
            "paths": paths,
            "proof": proof,
            "computed": run["computed"],
        }

    store.stage(root, STUDY, tag, full, published, evaluate, stats.tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
