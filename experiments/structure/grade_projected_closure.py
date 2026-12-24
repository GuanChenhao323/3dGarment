"""Grade the executed commands with independent geometric matching."""

import argparse
import json
from pathlib import Path

from experiments.structure import grade_blind_radius as legacy
from experiments.structure import screen_projected_closure as screen
from sewable.gen.stitch_program import compact

old = screen.old
src = screen.src
model = screen.model
prior = legacy.prior
STUDY = "grade_projected_closure"
CONTROLS = {"predicted": "early", "late": "late", "late_equal": "equal10"}
ARCHIVES = {
    "grade_blind_radius": "7c56e10f23244259e43d039e6ed9447cdc937ba3557c29544c2abe20c57f82c9",
    **{
        k: legacy.PARENTS[k]
        for k in ("neutral_grade", "grade_soft_veto", "audit_vector_correspondence")
    },
    "typed_construction_grade": model.BASE,
}
FIELDS = (
    "valid",
    "solver_failed",
    "relation_rejected",
    "complete",
    "verified",
    "signed_verified",
    "full_rule",
    "self_pass",
    "joint",
    "signed_joint",
    "t1_fail",
    "t2",
    "fixed",
    "harmed",
    "iou_ppm",
    "f1_ppm",
)
METRICS = (*prior.METRICS, "full_rule", "self_pass")


def subset(scores):
    return {k: scores[k] for k in FIELDS}


def executed(e, original, trace, gt, exact):
    # Reuse the geometry but strip the Interval attachments. These can change
    # instruction recovery and self-consistency at unchanged coordinates.
    s = subset(original)
    if not s["valid"]:
        raise ValueError("Invalid stored control")
    p = src.radius.geometry(e["drawing"])
    q = src.radius.solver.restore(p, **e["solution"]["step"])
    z = prior.joint(
        prior.expected(*gt),
        e["drawing"]["geometry"],
        trace,
        {**original, "exact_verified": exact * original["verified"]},
        q,
        e["rules"],
    )
    s.update({k: z[k] for k in ("full_rule", "self_pass", "joint")})
    s["signed_joint"] = s["signed_verified"] * s["joint"]
    return s


def grade(items, sig, ref, pilot):
    entries = screen.reconstruct(items[:4], sig)
    loc, screened, previous, neutral, early, v, typed = items[4:]
    if (
        screened["input"] != sig[:5]
        or previous["input"][1:3] != sig[2:4]
        or previous["input"][4:] != sig[7:10]
        or neutral["input"]["draw"] != sig[2]
        or neutral["input"]["neutral_joint"] != sig[3]
        or early["input"][2] != sig[2]
        or early["input"][3] != sig[10]
    ):
        raise ValueError("Unpaired evaluations")
    top = v["levels"]
    if top["oriented"] != screened["eligible"] or any(
        v[k] != loc[k] for k in ("unseen", "novel")
    ):
        raise ValueError("Wrong cohort")
    gt = prior.reference(ref)
    target = old.structure(json.loads(ref["geometry_text"]))
    scores = {}
    proofs = {}
    cache = {}
    for k in (*CONTROLS, "equal", "shift"):
        e = entries[k]
        key = compact(e)
        if k in CONTROLS:
            # The veto archive only stores its own control trace in the pilot.
            source = (
                typed["proof"]["separate"] if k == "predicted" else neutral["proof"]
            )
            if (
                k == "predicted"
                and pilot
                and source["initial"]["correspondence"]
                != early["proof"]["keep"]["initial"]["correspondence"]
            ):
                raise ValueError("Pilot and full initial assignments differ")
            z = executed(
                e,
                previous["scores"][CONTROLS[k]],
                source["initial"]["correspondence"],
                gt,
                top["exact"],
            )
            if pilot:
                full, _ = prior.assess(e, e["rules"], top, ref, target, gt)
                if z != subset(full):
                    raise ValueError("Control replay drift")
            proofs[k] = {"archive": CONTROLS[k]}
        elif key in cache:
            owner = cache[key]
            z = subset(scores[owner])
            proofs[k] = {"owner": owner}
        else:
            full, proofs[k] = prior.assess(e, e["rules"], top, ref, target, gt)
            z = subset(full)
        if key in cache and z != subset(scores[cache[key]]):
            raise ValueError("Duplicate mismatch")
        cache.setdefault(key, k)
        check = screened["scores"][k]
        if z["valid"] != check["valid"] or (
            check.get("after") and z["t1_fail"] != check["after"]["cut"]
        ):
            raise ValueError("Changed cut or solve status")
        if z["signed_joint"] != z["signed_verified"] * z["full_rule"] * z["self_pass"]:
            raise ValueError("Wrong joint grade")
        scores[k] = {**z, "screen": screen.hit(check, 20)}
    return {
        **{k: screened[k] for k in ("key", "eligible", "unseen", "novel")},
        "scores": scores,
        "proof": proofs,
    }


def reason(z):
    if not z["screen"]:
        return "outside"
    if not z["complete"]:
        return "unmatched"
    if not z["verified"]:
        return "unverified"
    if not z["signed_verified"]:
        return "unsigned"
    if not z["full_rule"]:
        return "command"
    if not z["self_pass"]:
        return "self_fail"
    return "both"


def decision(a, b, n):
    return int(
        all(a[k] > b[k] for k in ("signed_verified", "signed_joint"))
        and a["t1_fail"] <= b["t1_fail"]
        and all(a[k] >= b[k] - 1000 * n for k in ("iou_ppm", "f1_ppm"))
    )


def tables(rows):
    totals = []
    pairs = []
    transitions = []
    for group, seq in screen.groups(rows):
        n = len(seq)
        sums = {}
        for k in src.ARMS:
            values = [r["scores"][k] for r in seq]
            sums[k] = {f: sum(z[f] for z in values) for f in (*FIELDS, "screen")}
            totals.append(
                {
                    "group": group,
                    "arm": k,
                    "n": n,
                    **{
                        f: round(t / n) if f.endswith("_ppm") else t
                        for f, t in sums[k].items()
                    },
                }
            )
            flags = [reason(z) for z in values]
            transitions.append(
                {
                    "group": group,
                    "arm": k,
                    "n": n,
                    **{
                        f: flags.count(f)
                        for f in (
                            "outside",
                            "unmatched",
                            "unverified",
                            "unsigned",
                            "command",
                            "self_fail",
                            "both",
                        )
                    },
                    "joint_only": sums[k]["signed_joint"] - flags.count("both"),
                }
            )
        if group == "all":
            gate = decision(sums["predicted"], sums["equal"], n)
        for k in METRICS:
            denom = 1000000 if k.endswith("_ppm") else 1
            pairs.extend(
                screen.effects(seq, group, k, lambda z, k=k, d=denom: z[k] / d)
            )
    return {
        "projected_closure_scores.csv": totals,
        "projected_closure_pairs.csv": pairs,
        "projected_closure_transfer.csv": transitions,
        "projected_closure_gate.csv": [{"benefit": gate}],
    }


def run(root, paired, refs, published):
    old.private(root)
    parents = screen.archives(root, paired, refs)
    path = root / screen.STUDY
    tag = old.read(path / "protocol.json")
    if tag["code"] != old.digest(Path(screen.__file__)) or tag["archives"] != parents:
        raise ValueError("Different screen")
    archives = {**parents, screen.STUDY: old.digest(path / "all/done.json"), **ARCHIVES}
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    cohort = old.cohort(paired, refs)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(src.SPEC),
        "archives": archives,
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "modules": [
            old.digest(Path(m.__file__))
            for m in (src, screen, legacy, prior, model, model.match)
        ],
        "helpers": model.signature(
            (
                "grade_redraw",
                "audit_joint_ease",
                "score_rule_recovery",
                "summarize_visual_mates",
                "cluster_plan_rules",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    rows = []
    for i in range(1, 501):
        sig = [f[f"case_{i:03d}.json"] for _, f in arc]
        items = [old.checked(p, f, i) for p, f in arc]
        row = {"rank": i, "input": sig, **grade(items, sig, cohort[i - 1], i <= 8)}
        rows.append(row)
        if i == 8:
            model.save(out, "first", rows, published)
        if i % 25 == 0:
            print(i, flush=True)
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
