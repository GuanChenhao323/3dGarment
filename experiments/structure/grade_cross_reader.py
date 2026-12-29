"""Check re-executed command sets and same-coordinate attachment independently."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import attach_cross_reader as attach
from experiments.structure import cross_reader_stats as stats
from experiments.structure import execute_cross_reader as execute
from sewable.gen.stitch_program import compact, expand

STUDY = "cross_reader_grade"
past = attach.past
audit = past.audit
store = attach.store
blind = attach.blind


def evaluate(items, sig, ref):
    attachment, solved, *old = items
    if attachment["input"] != {k: sig[k] for k in attach.ARCHIVES} or solved[
        "input"
    ] != {k: sig[k] for k in (blind.STUDY, *blind.ARCHIVES)}:
        raise ValueError("Unpaired projections")
    details, group = attach.unpack(old, sig)
    if any(attachment[k] != v for k, v in group.items()):
        raise ValueError("Wrong stratum")
    gt = audit.reference(ref)
    truth = audit.expected(*gt)
    target = audit.structure(json.loads(ref["geometry_text"]))
    known = {}
    for arm, (entry, trace, base, rules) in details.items():
        if rules is None:
            continue
        d = entry["drawing"]
        tag = compact(d)
        cache = known.setdefault(tag, {"trace": trace, "scores": {}})
        if compact(trace) != compact(cache["trace"]):
            raise ValueError("Inconsistent initial matches")
        for k in ("equal", "mode", "predicted"):
            if k not in base:
                continue
            code = "equal" if k == "equal" else arm + "_" + k
            key = compact(entry["solutions"][code])
            value = attach.geometry_stats(base[k])
            orig = cache["scores"].setdefault(key, (value, code))
            if orig[0] != value:
                raise ValueError("Cached grades disagree")
    scores = {}
    proof = {}
    for arm, (entry, trace, base, rules) in details.items():
        projection = solved["outputs"][arm]
        if rules is None:
            if "rejection" not in projection:
                raise ValueError("Changed rejection")
            scores[arm] = dict.fromkeys(stats.POLICIES, base["mode"])
            continue
        if (
            rules != projection["rules"]
            or projection["solutions"]["mode"] != entry["solutions"][arm + "_mode"]
        ):
            raise ValueError("Changed commands or lookup projection")
        d = entry["drawing"]
        obj = d["geometry"]
        cache = known[compact(d)]
        exact = past.prior.levels(audit.structure(obj), target)["exact"]
        p = attach.parse_output(compact(obj), "geometry")[0]
        result = {k: base[k] for k in ("raw", "equal", "mode")}
        for reader in ("image", "shift"):
            fixed = attachment["scores"][arm][reader]
            if attach.geometry_stats(fixed) != attach.geometry_stats(base["mode"]):
                raise ValueError("Attachment moved coordinates")
            result["attach_" + reader] = fixed
            label = arm + "_" + reader
            sol = projection["solutions"][reader]
            key = compact(sol)
            if key in cache["scores"]:
                z, owner = cache["scores"][key]
                proof[label] = {"reuse": owner}
                q = attach.restore(p, sol)
            else:
                if "ctx" not in cache:
                    cache["ctx"] = audit.mapping_of(p, ref, trace)
                    cache["issues"] = audit.failures(p)
                z, q, proof[label] = audit.geometry(
                    p, cache["ctx"], trace, base["raw"], cache["issues"], sol, exact
                )
                cache["scores"][key] = (z, label)
            r = audit.program(
                q, z, expand(obj, rules[reader]), truth, obj["stitches"], trace, exact
            )
            if (
                any(
                    r[k] != fixed[k]
                    for k in (
                        "full_rule",
                        "hits",
                        "ease_hits",
                        "gather_hits",
                        "plain_hits",
                    )
                )
                or r["peak_um"] > 10000
            ):
                raise ValueError("Unstable intent or movement violation")
            if (arm == "height" and reader == "image" and r != base["predicted"]) or (
                rules[reader] == rules["mode"] and r != base["mode"]
            ):
                raise ValueError("Historical grade changed")
            result[reader] = r
        scores[arm] = result
    return {**group, "scores": scores, "proof": proof, "computed": solved["computed"]}


def run(root, paired, refs, attached, executed, full, published):
    cfg = attach.protocol(root, paired, refs)
    src = read(root / execute.STUDY / "protocol.json")
    if (
        read(root / attach.STUDY / "protocol.json") != cfg
        or src["code"] != digest(Path(execute.__file__))
        or src["spec"] != cfg["spec"]
        or src["archives"][blind.STUDY] != cfg["archives"][blind.STUDY]
    ):
        raise ValueError("Interventions changed")
    tag = {
        "archives": {
            attach.STUDY: attached,
            execute.STUDY: executed,
            **attach.ARCHIVES,
        },
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "code": digest(Path(__file__)),
        "stats": digest(Path(stats.__file__)),
        "spec": cfg["spec"],
        "helpers": blind.dec.signature(
            (
                "grade_neutral_joint",
                "run_free_boundary",
                "score_stitch_vertex",
                "score_rule_recovery",
                "cluster_plan_rules",
                "grade_port_stream",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        stats.tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("attached")
    p.add_argument("executed")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
