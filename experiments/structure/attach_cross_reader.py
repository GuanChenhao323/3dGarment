"""Change only declarations on frozen lookup-projected coordinates."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from score_stitch_program import parse_output

from experiments.structure import height_interventions as past
from experiments.structure import predict_cross_reader as blind
from sewable.gen.stitch_program import compact, expand

STUDY = "cross_reader_attach"
audit = past.audit
store = blind.store
ARCHIVES = {
    blind.STUDY: "c2d0591a2a1477fee3b82e5f7819cb44c9c655c4bd3fc9a24f76dd19d07fcd93",
    **blind.ARCHIVES,
    past.prior.STUDY: "e0c8d4dbcc17e9202f98049318f3b197a9edeedefa334137fd42cc6af8472073",
    past.sup.STUDY: "1fd5c947e5c3e8bbffecf441b0cb71dd66c6773dc33368924212e1650bceaa50",
}


def unpack(items, sig):
    proposal, *source, h, m = items
    if (
        proposal["input"] != {k: sig[k] for k in blind.ARCHIVES}
        or any(m["input"][k] != sig[k] for k in (*blind.ARCHIVES, past.prior.STUDY))
        or any(
            h["input"][k] != sig[k] for k in (blind.spatial.STUDY, store.prior.STUDY)
        )
    ):
        raise ValueError("Misaligned trial")
    if (
        any(h[k] != m[k] for k in ("group", "unseen", "novel"))
        or m["scores"]["height"] != h["scores"]["height"]
    ):
        raise ValueError("History mismatch")
    records = blind.entries(source, sig)
    info = {}
    for arm in blind.LAYOUTS:
        g, d = (h, source[2]) if arm == "height" else (m, source[3])
        owner = d["owners"][arm]
        _, entry = records[arm]
        draw = proposal["outputs"][arm]
        baseline = {k: past.subset(v) for k, v in m["scores"][arm].items()}
        if "rejection" in draw:
            if not baseline["raw"]["generation_rejected"]:
                raise ValueError("Changed rejection")
            info[arm] = (entry, None, baseline, None)
            continue
        proof = g["proof"][owner]
        if "same_drawing" in proof:
            prior = proof["same_drawing"]
            if compact(entry["drawing"]) != compact(
                source[2]["entries"][prior]["drawing"]
            ):
                raise ValueError("Unrelated trace")
            proof = h["proof"][prior]
        info[arm] = (entry, audit.as_trace(proof["initial"]), baseline, draw["rules"])
    return info, {k: m[k] for k in ("group", "unseen", "novel")}


def geometry_stats(row):
    return {k: row[k] for k in (*audit.FIELDS, "peak_um")}


def restore(p, solution):
    return past.restore(p, **solution["step"]) if solution["status"] == "ok" else None


def evaluate(items, sig, ref):
    details, group = unpack(items, sig)
    truth = audit.expected(*audit.reference(ref))
    target = audit.structure(json.loads(ref["geometry_text"]))
    scores = {}
    edit = {}
    for arm, (entry, trace, base, rules) in details.items():
        if rules is None:
            scores[arm] = dict.fromkeys(blind.READERS, base["mode"])
            edit[arm] = dict.fromkeys(blind.READERS, 0)
            continue
        obj = entry["drawing"]["geometry"]
        exact = past.prior.levels(audit.structure(obj), target)["exact"]
        p = parse_output(compact(obj), "geometry")[0]
        q = restore(p, entry["solutions"][arm + "_mode"])
        z = geometry_stats(base["mode"])
        scores[arm] = {}
        edit[arm] = {}
        for k, codes in rules.items():
            ops = expand(obj, codes)
            r = audit.program(q, z, ops, truth, obj["stitches"], trace, exact)
            scores[arm][k] = r
            edit[arm][k] = sum(
                x != y for x, y in zip(codes, rules["mode"], strict=True)
            )
        if scores[arm]["mode"] != base["mode"]:
            raise ValueError("Lookup replay drift")
        if arm == "height" and any(
            scores[arm]["image"][k] != base["predicted"][k]
            for k in ("full_rule", "hits", "gather_hits", "ease_hits", "plain_hits")
        ):
            raise ValueError("Assignment drift")
    return {**group, "scores": scores, "edits": edit}


def tables(rows):
    totals = []
    pairs = []
    for group, n in past.SUPPORT.items():
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Wrong population")
        for arm in blind.LAYOUTS:
            for k in blind.READERS:
                rr = [r["scores"][arm][k] for r in seq]
                changes = [r["edits"][arm][k] for r in seq]
                header = {"group": group, "layout": arm, "reader": k, "n": n}
                totals.append(
                    {
                        **header,
                        "changed": sum(t > 0 for t in changes),
                        "edits": sum(changes),
                        **{
                            f: sum(r[f] for r in rr)
                            for f in (
                                "complete",
                                "full_rule",
                                "hits",
                                "plain_hits",
                                "gather_hits",
                                "ease_hits",
                                "self_pass",
                                "joint",
                                "verified",
                                "generation_rejected",
                                "solver_failed",
                                "relation_rejected",
                            )
                        },
                    }
                )
                if k == "image":
                    continue
                cols = ("full_rule", "joint", "hits")
                diff = [
                    [
                        r["scores"][arm]["image"][f] - r["scores"][arm][k][f]
                        for f in cols
                    ]
                    for r in seq
                ]
                for col, d, z in zip(
                    cols,
                    zip(*diff, strict=True),
                    past.prior.cluster([r["group"] for r in seq], diff),
                    strict=True,
                ):
                    pairs.append(
                        {
                            **header,
                            "metric": col,
                            "gain": sum(max(0, x) for x in d),
                            "loss": sum(max(0, -x) for x in d),
                            "clusters": z["groups"],
                            "delta": z["delta_ppm"],
                            "lo": z["lo_ppm"],
                            "hi": z["hi_ppm"],
                        }
                    )
    return {"cross_attach_scores.csv": totals, "cross_attach_pairs.csv": pairs}


def protocol(root, paired, refs):
    prior = read(root / past.sup.STUDY / "protocol.json")
    src = read(root / blind.STUDY / "protocol.json")
    if (
        prior["refs"] != digest(refs)
        or prior["paired"] != digest(paired / "paired.json")
        or prior["paired"] != src["paired"]
        or src["code"] != digest(Path(blind.__file__))
        or src["spec"] != digest(blind.SPEC)
    ):
        raise ValueError("Changed inputs")
    return {
        "archives": ARCHIVES,
        "refs": prior["refs"],
        "paired": prior["paired"],
        "code": digest(Path(__file__)),
        "spec": src["spec"],
        "modules": [digest(Path(m.__file__)) for m in (past, past.prior, blind, store)],
        "helpers": blind.dec.signature(
            (
                "score_stitch_program",
                "score_rule_recovery",
                "grade_neutral_joint",
                "grade_stitch_vertex",
                "free_boundary_lengths",
                "cluster_plan_rules",
            )
        ),
    }


def run(root, paired, refs, full, published):
    tag = protocol(root, paired, refs)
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
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
