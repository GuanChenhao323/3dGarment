"""Independently grade the sealed same-donor value exchange."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_stitch_addresses import assess
from paired8_transfer import load_sources, parse_output, private, reference
from paired_program_peers import archive
from predict_stitch_program import digest
from project_agreed_values import PLAN, get, transfer
from score_rule_recovery import expected
from seam_fragments import signature
from shared_targets import GROUPS, evaluate, scope, strict, summary

DRAWS = "76a6ac1a997b7d167285e5d62f4a6473b1837df940a84fb929fac31be2da959f"
TARGETS = "de42192349aea58811f34918a1eb26478c53bfb70c043bcf3c6f7017c3d8aba3"
FIELDS = (
    "generation_rejected",
    "no_match",
    "solver_failed",
    "repair",
    "harm",
    "t2",
    "verified",
    "joint",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)


def reason(v):
    if not v["amount"]:
        return "instruction"
    if not v["length"]:
        return "fixed_length"
    if not v["remap"]:
        return "mapping"
    if not v["own"]:
        return "own"
    raise ValueError("Not a loss")


def transitions(targets):
    result = []
    for group in GROUPS:
        for area in ("any", "agreed", "other"):
            g = [
                t
                for t in targets
                if scope(t, group)
                and t["P"]
                and (area == "any" or (area == "agreed") == t["agreed"])
            ]
            for win, lose in (("E", "P"), ("P", "E")):
                diffs = [t for t in g if strict(t[win]) and not strict(t[lose])]
                counts = Counter(reason(t[lose]) for t in diffs)
                result.append(
                    {
                        "group": group,
                        "subset": area,
                        "winner": win,
                        "n": len(g),
                        "wins": len(diffs),
                        **{
                            k: counts[k]
                            for k in ("instruction", "fixed_length", "mapping", "own")
                        },
                    }
                )
    return result


def tables(rows):
    targets = [t for r in rows for t in r["targets"]]
    if len(rows) != 500 or len(targets) != 14266:
        raise ValueError("Wrong denominator")
    totals = []
    for m in ("P", "E", "X"):
        count = {k: sum(r["scores"][m][k] for r in rows) for k in FIELDS}
        for k in ("iou_ppm", "f1_ppm"):
            count[k] = round(count[k] / len(rows))
        totals.append({"method": m, "n": len(rows), **count})
    changes = []
    for control in ("P", "E"):
        for group in GROUPS:
            g = [t for t in targets if scope(t, group)]
            gain = sum(strict(t["X"]) and not strict(t[control]) for t in g)
            loss = sum(strict(t[control]) and not strict(t["X"]) for t in g)
            changes.append(
                {
                    "control": control,
                    "group": group,
                    "n": len(g),
                    "agreed": sum(t["agreed"] for t in g),
                    "changed": sum(t["changed"] for t in g),
                    "gain": gain,
                    "loss": loss,
                    "delta": gain - loss,
                }
            )
    return {
        "agreed_outcomes.csv": totals,
        "agreed_pairs.csv": changes,
        "agreed_reasons.csv": transitions(targets),
        "agreed_local.csv": [
            summary(targets, m, g) for m in ("P", "E", "X") for g in GROUPS
        ],
    }


def replay(rec, base, item, grade, text, ref):
    proof = grade["proof"]["program"]
    scores = {
        "P": grade["results"]["program_procedure"],
        "E": grade["results"]["program_emitted"],
    }
    key = rec["use"]
    agreed = set()
    changed = set()
    if key == "rejected":
        if "invalid" not in item:
            raise ValueError("Rejection drift")
        scores["X"] = scores["P"]
        hits = {}
    else:
        p = parse_output(text, "program")[0]
        proposals, a, c = transfer(
            get(item, "procedure")["operations"], get(item, "emitted")["operations"]
        )
        if a != rec["agreed"] or c != rec["changed"]:
            raise ValueError("Decision drift")
        links = {
            pair(s.a, s.b): u for s, u in zip(p.stitches, proof["initial"], strict=True)
        }

        def addresses(js):
            return {
                pair(*z["gt"])
                for j in js
                if (z := links[pair(*proposals[j][1:3])])["gt"]
            }

        agreed = addresses(a)
        changed = addresses(c)
        target = reference(ref)
        labels = expected(*target)
        if key == "new":
            plan = rec["solution"]
            if plan["operations"] != proposals:
                raise ValueError("Changed proposal")
            # The grading interface treats the procedure slot as a candidate on the same drawing.
            key = "procedure"
            item = {
                "coverage": item["coverage"],
                "variants": {
                    "equal": get(item, "equal"),
                    "length": get(item, "equal"),
                    "procedure": plan,
                    "emitted": get(item, "emitted"),
                },
            }
            new, audit = assess(text, "program", item, target)
            if new["emitted"] != scores["E"] or audit["initial"] != proof["initial"]:
                raise ValueError("Control replay changed")
            scores["X"] = new[key]
            proof = audit
        else:
            if get(item, key)["operations"] != proposals:
                raise ValueError("Changed reuse")
            scores["X"] = grade["results"]["program_" + key]
        hits = (
            {}
            if scores["X"]["solver_failed"]
            else evaluate(p, item, proof, key, scores["X"], labels)
        )
    targets = []
    for t in base["targets"]:
        k = pair(*t["ref"])
        x = hits.get(k)
        if not scores["X"]["solver_failed"] and bool(x) != bool(t["P"]):
            raise ValueError("Changed matching")
        if not rec["changed"] and x != t["P"]:
            raise ValueError("Changed unmodified drawing")
        targets.append(
            {
                **{m: t[m] for m in ("E", "P", "kind", "nonmodal")},
                "X": x,
                "agreed": k in agreed,
                "changed": k in changed,
            }
        )
    return {
        "scores": {m: {k: v[k] for k in FIELDS} for m, v in scores.items()},
        "targets": targets,
    }


def run(val, adr, refs, root, first, published):
    private(root)
    out = root / "grade_agreed_values"
    pred = root / "agreed_values"
    base = root / "shared_targets"
    hashes, source, _, _, texts, truth = load_sources(val, adr, refs)
    if (
        digest(pred / "all/done.json") != DRAWS
        or digest(base / "all/done.json") != TARGETS
    ):
        raise ValueError("Archive drift")
    _, pi = inputs(pred, "all", "project_agreed_values")
    _, bi = inputs(base, "all", "shared_targets")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "inputs": hashes,
        "refs": digest(refs),
        "draws": DRAWS,
        "base": TARGETS,
        "helpers": signature(
            (
                "project_agreed_values",
                "shared_targets",
                "grade_stitch_addresses",
                "paired8_transfer",
                "paired_program_peers",
                "score_rule_recovery",
                "score_stitch_program",
                "repair_rectangular_panels",
                "rematch_coupled_images",
            )
        ),
    }

    def one(i, name):
        d, g, sig = source(i)
        rec = checked(pred, pi, i)
        row = checked(base, bi, i)
        if sig != row["input"] or sig["draw8"] != rec["input"]:
            raise ValueError("Unpaired input")
        return {
            "input": [pi[name], bi[name]],
            **replay(
                rec,
                row,
                d["drawings"]["program"],
                g,
                texts["program"][i - 1],
                truth[i - 1],
            ),
        }

    if published:
        old, index = inputs(out, "all", Path(__file__).stem)
        if stamp != old:
            raise ValueError("Protocol drift")
        rows = [checked(out, index, i) for i in range(1, 501)]
        for k, table in tables(rows).items():
            if any(
                p.read_bytes() != render(table)
                for p in (out / "all" / k, Path("reports", k))
            ):
                raise ValueError("Public table drift")
    else:
        archive(out, stamp, first, one, tables)
    path = out / ("first" if first else "all")
    for p in sorted(path.glob("*.csv")):
        print(p.name, digest(p))
    print(digest(path / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
