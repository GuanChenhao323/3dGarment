"""Resolve verification on every unseen case by executing all initially complete outputs."""

import argparse
import json
from pathlib import Path

from draw_assignment_prior import ARMS, LEVELS, PLAN
from grade_assignment_prior import DRAW, checked, cohort, digest, inputs, signature
from predict_receiver import solve
from predict_stitch_program import read, record_json
from report_assignment_prior import load_rows, save
from verify_occupancy import OPTIONS, POLICIES, verify

from sewable.gen.stitch_program import compact


def eligible(r):
    return [
        (j, k)
        for j, p in enumerate(r["results"])
        for k in LEVELS
        if p["scores"][k]["complete"]
    ]


def execute(d, j, k):
    item = d["programs"][j]
    x = item["drawings"][k]
    if x["status"] != "ok":
        raise ValueError("Expected valid output")
    s = solve(x, item["rules"])
    if set(s) != set(POLICIES):
        raise ValueError("Lost control")
    return {"drawing": x, "rules": item["rules"], "solutions": s}


def summarize(group, verified):
    counts = []
    for subset, g in (("unseen", group), ("novel", [r for r in group if r["novel"]])):
        if len(g) != {"unseen": 111, "novel": 42}[subset]:
            raise ValueError("Denominator")
        for a in ARMS:
            for k in LEVELS:
                before = {"adaptive": "free", "combined": "role"}.get(k, k)
                for policy in OPTIONS:
                    fields = (
                        "full_rule",
                        "self_pass",
                        "verified",
                        "joint",
                        "t2",
                        "cut_directed",
                        "stable_cut",
                    )
                    totals = dict.fromkeys(fields, 0)
                    complete = new = nv = nj = lost = 0
                    for r in g:
                        i = r["rank"]
                        j = r["runs"][a]
                        original = r["results"][j]["scores"]
                        if original[k]["complete"]:
                            z = verified[i, j, k][policy]
                            complete += 1
                            for field in fields:
                                totals[field] += z[field]
                            if not original[before]["complete"]:
                                new += 1
                                nv += z["verified"]
                                nj += z["joint"]
                        else:
                            lost += original[before]["complete"]
                    counts.append(
                        {
                            "subset": subset,
                            "n": len(g),
                            "plan": a,
                            "decoder": k,
                            "policy": policy,
                            "complete": complete,
                            "gained": new,
                            "lost": lost,
                            "verified_gains_from_new": nv,
                            "joint_gains_from_new": nj,
                            "verified_all": totals.pop("verified"),
                            "joint_all": totals.pop("joint"),
                            **{"complete_" + f: n for f, n in totals.items()},
                        }
                    )
    return {"assignprior_transfer.csv": counts}


def run(root, paired, refs, first, published):
    group = [r for r in load_rows(root) if r["unseen"]]
    folder = root / "assignment_prior"
    _, idx = inputs(folder, "all", "draw_assignment_prior")
    m, _ = inputs(root / "assignment_grade", "all", "grade_assignment_prior")
    if not (
        digest(folder / "all/done.json") == DRAW
        and m["refs"] == digest(refs)
        and m["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Different inputs")
    todo = [r for r in group if eligible(r)]
    if not todo:
        raise ValueError("Missing matches")
    trial = [r["rank"] for r in todo[:2]]
    out = root / "assignment_transfer"
    out.mkdir(exist_ok=True)
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "draw": DRAW,
        "grade": digest(root / "assignment_grade/all/done.json"),
        "helpers": signature(
            (
                "draw_assignment_prior",
                "grade_assignment_prior",
                "report_assignment_prior",
                "verify_occupancy",
                "predict_receiver",
                "grade_forest_programs",
                "grade_neutral_joint",
                "grade_port_stream",
                "score_stitch_vertex",
                "guard_cut_geometry",
                "free_boundary_lengths",
                "solve_local_seam_graph",
            )
        ),
        "pilot": trial,
    }
    if published:
        if read(out / "protocol.json") != meta:
            raise ValueError("Changed transfer")
    else:
        record_json(out / "protocol.json", meta)
    source = digest(out / "protocol.json")
    old = {} if first else read(out / "first.json")["files"]
    sealed = {}
    # Store all requested solutions before reference scoring. Eligibility is a diagnostic filter.
    for r in todo[:2] if first else todo:
        i = r["rank"]
        name = f"case_{i:03d}.json"
        d = checked(folder, idx, i)
        if d["runs"] != r["runs"] or idx[name] != r["input"][0]:
            raise ValueError("Changed program")
        for j, k in eligible(r):
            f = out / f"solve_{i:03d}_{j}_{k}.json"
            if not published:
                record_json(
                    f,
                    {
                        "source": source,
                        "input": idx[name],
                        "id": [i, j, k],
                        "item": execute(d, j, k),
                    },
                )
            sealed[f.name] = digest(f)
    truth = cohort(paired, refs)
    scores = {}
    for r in todo[:2] if first else todo:
        i = r["rank"]
        for j, k in eligible(r):
            f = out / f"solve_{i:03d}_{j}_{k}.json"
            data = read(f)
            if (
                data["source"] != source
                or data["id"] != [i, j, k]
                or data["input"] != r["input"][0]
            ):
                raise ValueError("Changed solve")
            z, proof = verify(data["item"], truth[i - 1])
            prior = r["results"][j]
            anchor = prior["proofs"][k]["trace"]
            # The initial screen also reports errors on Free addresses. This replay uses its own.
            if (
                json.loads(compact(proof["initial"]))
                != {**anchor, "fixed_bad": anchor["bad"]}
                or z["original"]["full_rule"] != prior["scores"][k]["full_rule"]
            ):
                raise ValueError("Initial match")
            scores[i, j, k] = z
            g = out / f"score_{i:03d}_{j}_{k}.json"
            row = json.loads(
                compact(
                    {
                        "source": source,
                        "input": sealed[f.name],
                        "scores": z,
                        "proof": proof,
                    }
                )
            )
            if published:
                if read(g) != row:
                    raise ValueError("Changed verification")
            else:
                record_json(g, row)
            sealed[g.name] = digest(g)
    receipt = {"source": source, "files": sealed}
    path = out / ("first.json" if first else "all.json")
    if any(sealed[k] != h for k, h in old.items()):
        raise ValueError("Pilot changed")
    if published:
        if read(path) != receipt:
            raise ValueError("Changed receipt")
    else:
        record_json(path, receipt)
    print(
        "Designs and distinct complete drawings",
        len(todo[:2] if first else todo),
        len(scores),
        digest(path),
    )
    if not first:
        save(root / "assignment_grade/all", summarize(group, scores), published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
