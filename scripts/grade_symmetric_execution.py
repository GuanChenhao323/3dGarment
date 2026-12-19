"""Pair blinded Geometry treatments with sealed Program controls by validation design."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from check_reserve_overlap import GRADE
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from exchange_generated_instructions import join
from grade_stitch_addresses import assess
from paired_controls import references
from paired_endpoint import DEVELOPMENT, locked
from paired_fallback_capacity import AUDIT
from paired_program_peers import archive
from predict_stitch_program import digest
from program_peer_tables import FIELDS
from project_geometry_amounts import NAMES, SPEC, source
from score_stitch_program import reference
from seam_fragments import signature
from symmetric_tables import MAIN, gate, tables
from trace_paired_policy_disagreement import LOOK, study

PRED = "f7fa67b048295fb571fcf630a73a654d46257fc12c1993101387dba303bff4bf"


def small(z):
    return {m: z[m] for m in FIELDS}


def geometry(i, text, item, old, proj, target):
    base = old["results"]["geometry_procedure"]
    equal = old["results"]["geometry_equal"]
    if i <= 8:
        replay, _ = assess(text, "geometry", item, target)
        if replay["procedure"] != base or replay["equal"] != equal:
            raise ValueError("Different pilot controls")
    scores = {"G_equal": small(equal)}
    proofs = {}
    rejected = "invalid" in item
    if rejected != proj["rejected"] or rejected != bool(base["generation_rejected"]):
        raise ValueError("Changed rejection")
    if rejected:
        if proj["solutions"] or proj["owners"]:
            raise ValueError("Solved rejection")
        return {**scores, **{"G_" + k: small(base) for k in NAMES}}, proofs
    solutions = proj["solutions"]
    names = list(solutions)
    if set(proj["owners"]) != set(NAMES) or set(proj["owners"].values()) != {
        "direct",
        *names,
    }:
        raise ValueError("Unknown projection")
    seen = {"direct": small(base)}
    for j in range(0, len(names), 2):
        slots = dict(zip(("length", "procedure"), names[j : j + 2]))
        variants = dict.fromkeys(
            ("equal", "length", "procedure"), item["variants"]["equal"]
        )
        variants.update({k: solutions[v] for k, v in slots.items()})
        grades, proof = assess(
            text,
            "geometry",
            {"coverage": item["coverage"], "variants": variants},
            target,
        )
        if (
            grades["equal"] != equal
            or proof["initial"] != old["proof"]["geometry"]["initial"]
        ):
            raise ValueError("Changed initial correspondence")
        for slot, k in slots.items():
            z = seen[k] = small(grades[slot])
            if not z["solver_failed"] and any(
                z[f] != base[f] for f in ("kind", "side", "matched", "complete")
            ):
                raise ValueError("Changed role or match")
            rec = proof["post"].get(slot)
            proofs[k] = proof["post"][rec["owner"]] if rec and "owner" in rec else rec
    for k, owner in proj["owners"].items():
        scores["G_" + k] = seen[owner]
    for k in ("direct", "contour"):
        a, b = scores["G_" + k], scores["G_" + k + "_tight"]
        if any(a[f] != b[f] for f in ("correct", "full_rule", "own", "solver_failed")):
            raise ValueError("Tight changed instructions or compliance")
    return scores, proofs


def program(old, prior):
    result = {"P_equal": small(old["results"]["program_equal"])}
    for arm, method in (("P", "procedure"), ("E", "emitted")):
        for reader, suffix in (("direct", ""), ("contour", "_contour")):
            s = prior["scores"][method + suffix]
            if not suffix and s["original"] != small(
                old["results"]["program_" + method]
            ):
                raise ValueError("Changed Program control")
            result[arm + "_" + reader] = s["original"]
            result[arm + "_" + reader + "_tight"] = s["tight"]
    return result


def run(val, refs, draw, look, audit, root, first, published):
    cases, texts, df = source(val, draw, root)
    cohort, _, check, lf = study(val, refs, draw, look)
    cm, cf = join(audit)
    pred = root / "geometry_control"
    prev = root / "reserve_grade"
    out = root / "symmetric"
    plan, pf = inputs(pred, "all", "project_geometry_amounts")
    meta, mf = inputs(prev, "all", "grade_receiver_reserve")
    _, af = inputs(root / "grade", "all", "grade_contour_amounts")
    if not (
        cases == cohort
        and df == check
        and digest(pred / "all/done.json") == PRED
        and digest(prev / "all/done.json") == GRADE
        and digest(audit / "all.json") == AUDIT
        and cm["scores"] == locked(val / "graded.json", DEVELOPMENT)["scores"]
        and plan["plan"] == digest(SPEC)
        and meta["refs"] == digest(refs)
    ):
        raise ValueError("Changed inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(SPEC),
        "sources": [PRED, GRADE, LOOK, AUDIT, DEVELOPMENT],
        "refs": digest(refs),
        "helpers": {
            **plan["helpers"],
            **meta["helpers"],
            **signature(
                (
                    "project_geometry_amounts",
                    "grade_stitch_addresses",
                    "symmetric_tables",
                    "score_rule_recovery",
                    "check_reserve_overlap",
                    "exchange_generated_instructions",
                    "paired_fallback_capacity",
                    "grade_receiver_reserve",
                    "rematch_coupled_images",
                    "summarize_visual_mates",
                    "paired_controls",
                )
            ),
        },
    }
    if published:
        m, index = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, index, i) for i in range(1, 501)]
        if m != stamp or any(
            render(v) != p.read_bytes()
            for k, v in tables(rows).items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different published results")
        print("Verified symmetric comparison")
        return
    targets = references(cases[:8] if first else cases, "val", refs)
    protocol = digest(audit / "protocol.json")

    def evaluate(i, name):
        case = cases[i - 1]
        old = checked(look, lf, i)
        d = checked(draw, df, i)
        answer = checked(pred, pf, i)
        prior = checked(prev, mf, i)
        previous = checked(root / "grade", af, i)
        label = locked(audit / name, cf[name])
        if not (
            label["rank"] == i
            and label["protocol"] == protocol
            and case["design_id"] == d["design"]
            and old["input"] == answer["input"] == df[name]
            and prior["input"][1] == af[name]
            and previous["input"] == [df[name], lf[name], prior["input"][0]]
        ):
            raise ValueError("Incorrect pairing")
        target = reference(targets[case["garment_id"]])
        scores, proof = geometry(
            i, texts[i - 1], d["drawings"]["geometry"], old, answer, target
        )
        return {
            "input": [f[name] for f in (df, lf, pf, mf, af, cf)],
            "unseen": label["unseen"],
            "scores": {**scores, **program(old, prior)},
            "proof": proof,
        }

    rows = archive(out, stamp, first, evaluate, tables)
    part = "first" if first else "all"
    if not first:
        scores = {
            r["method"]: r
            for r in tables(rows)["symmetric_scores.csv"]
            if r["group"] == "all"
        }
        print("Gate", gate(scores["E_" + MAIN], scores["G_" + MAIN]))
        for p in sorted((out / part).glob("*.csv")):
            print(p.name, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("val", "refs", "draw", "look", "audit", "root"):
        parser.add_argument(key, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
