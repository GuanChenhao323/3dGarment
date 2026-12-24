"""Recompute projected T2 and separate unmatched fallback from matched failures."""

import argparse
from pathlib import Path

import t2_reversal as audit

from experiments.structure import projected_match_effects as src

grade = src.grade
old = grade.old
model = grade.model
STUDY = "projected_fallback"
SPEC = Path("docs/projected-fallback.md")
ARMS = ("predicted", "equal")


def replay(entry, trace, score):
    p = audit.parse_output(audit.compact(entry["drawing"]["geometry"]), "geometry")[0]
    g, matched = audit.recover(p, trace)
    q = audit.restore(p, **entry["solution"]["step"])
    report, valid, seen = audit.recheck(q, g)
    keys = {audit.pair(s.a, s.b) for s in p.stitches}
    if len(keys) != len(p.stitches) or not matched <= keys or not score["valid"]:
        raise ValueError("Unexpected geometry")
    missing = not matched or keys != seen
    structural = any(
        r["status"] == "fail"
        and (
            r["level"] == "T0"
            or (
                r["level"] == "T2"
                and r["check"] not in ("seam_length", "gather_ratio", "ease_ratio")
            )
        )
        for r in report["items"]
    )
    failed = seen - valid
    causes = audit.summarize(failed & matched, failed - matched, structural, missing)
    if int(not missing and audit.t2_from_report(report)) != score["t2"] or score[
        "t2"
    ] != int(not (structural or missing or failed)):
        raise ValueError("T2 replay changed")
    ordered = entry["drawing"]["geometry"]["stitches"]
    requests = {
        audit.pair(tuple(a), tuple(b))
        for (a, b, _), r in zip(ordered, entry["rules"], strict=True)
        if r and r[0] == "gather"
    }
    if keys != {audit.pair(tuple(a), tuple(b)) for a, b, _ in ordered}:
        raise ValueError("Address mismatch")
    return {
        **causes,
        "t2": score["t2"],
        "sensitivity": score["t2"] + causes["fallback_only"],
        "strict": score["t2"] * score["complete"],
        "matched_bad": len(failed & matched),
        "fallback_bad": len(failed - matched),
        "gather_overlap": len((failed - matched) & requests),
        "any_overlap": int(bool((failed - matched) & requests)),
    }


def evaluate(items, sig):
    graded, *rest = items
    if graded["input"][:4] != sig[1:5] or graded["input"][-1] != sig[-1]:
        raise ValueError("Grade lineage")
    entries = grade.screen.reconstruct(rest[:4], sig[1:5])
    p = rest[-1]["proof"]["separate"]["initial"]
    eq = graded["proof"]["equal"]
    if "owner" in eq:
        if eq["owner"] != "predicted" or entries["equal"] != entries["predicted"]:
            raise ValueError("Alias drift")
        e = p
    else:
        e = eq["initial"]
    same = int(
        [v.get("gt") for v in p["correspondence"]]
        == [v.get("gt") for v in e["correspondence"]]
    )
    return {
        "same": same,
        **{
            k: replay(entries[k], t, graded["scores"][k])
            for k, t in zip(ARMS, (p, e), strict=True)
        },
    }


def tables(rows):
    pairs = []
    causes = []
    for group, seq in (("all", rows), ("same", [v for v in rows if v["same"]])):
        for k in ("t2", "strict", "sensitivity"):
            d = [r["predicted"][k] - r["equal"][k] for r in seq]
            pairs.append(
                {
                    "group": group,
                    "metric": k,
                    "n": len(seq),
                    **{a: sum(r[a][k] for r in seq) for a in ARMS},
                    "gain": d.count(1),
                    "loss": d.count(-1),
                    "net": sum(d),
                }
            )
        for a, b in (ARMS, ARMS[::-1]):
            z = [r[a] for r in seq if r[b]["t2"] > r[a]["t2"]]
            causes.append(
                {
                    "group": group,
                    "failed": a,
                    "n": len(z),
                    **{
                        k: sum(v[k] for v in z)
                        for k in (
                            *audit.CAUSES,
                            "matched_bad",
                            "fallback_bad",
                            "gather_overlap",
                            "any_overlap",
                        )
                    },
                }
            )
    if (
        pairs[0]["predicted"],
        pairs[0]["equal"],
        pairs[0]["gain"],
        pairs[0]["loss"],
    ) != (181, 229, 33, 81):
        raise ValueError("S207 changed")
    return {
        "projected_fallback_pairs.csv": pairs,
        "projected_fallback_causes.csv": causes,
    }


def run(root, published):
    old.private(root)
    folder = root / grade.STUDY
    tag = old.read(folder / "protocol.json")
    sources = {
        grade.STUDY: src.RECEIPT,
        **{
            k: tag["archives"][k]
            for k in (
                "project_localized_closure",
                "image_closure/drawings",
                "draw",
                "neutral_joint",
                "typed_construction_grade",
            )
        },
    }
    arc = [(root / k, old.bind(root / k, v)) for k, v in sources.items()]
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": sources,
        "modules": [
            old.digest(Path(m.__file__))
            for m in (src, grade, grade.screen, grade.src, old, model, audit)
        ],
        "helpers": model.signature(("score_stitch_program", "free_boundary_lengths")),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed replay")
    rows = []
    for i in range(1, 501):
        sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
        items = [old.checked(p, idx, i) for p, idx in arc]
        rows.append({"rank": i, "input": sig, **evaluate(items, sig)})
        if i == 8:
            model.save(out, "first", rows, published)
        if i % 50 == 0:
            print(i, flush=True)
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
