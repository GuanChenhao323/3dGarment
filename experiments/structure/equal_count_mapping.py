"""Cross signed assignment obstructions with the frozen protected outcomes."""

import argparse
from pathlib import Path
from unittest.mock import patch

from predict_stitch_program import digest, read, record_json

from experiments.structure import grade_interval_matching as sensitivity
from experiments.structure import reader_failures as prev

STUDY = "equal_count_mapping"
SPEC = Path("docs/equal-count-mapping.md")
base = prev.base
p = prev.parent.transfer.src.old
grade = sensitivity.grade
ARCHIVES = {
    prev.STUDY: "d2378cac310997e54ce4400136bf94cdb185ccc2c8d42bc8781eadae8c94d4c8",
    grade.src.STUDY: grade.SOURCE,
    sensitivity.STUDY: "7951dd650a4cdb4ae66074c59ea41c84aa7984aaa39579d48b71c5518242efbc",
    p.STUDY: "04515125bb01a13b770fa83fb0240a65326d8df55cb4a025d915c520dfa52dcf",
    p.parent.STUDY: p.ARCHIVES[p.parent.STUDY],
}
REASONS = ("order", "panel", "positive", "tied", "signed")


def update(text, item, ref, old, choice, guard, prior):
    if not old["matches"]["runs"]["complete"]:
        return prior, 0
    u = guard["methods"]["emitted"]
    selected = u["least"] if u["trigger"] else choice["methods"]["emitted"]
    raw = base.parse_output(text, "program")[0]
    q, _ = base.reconstruct(raw, item["variants"], "emitted")
    y = p.proj.restore(raw, q, {tuple(v) for v in selected["keep"]})
    if not p.proj.travel(q, y):
        return prior, 0
    target = base.reference(ref)
    left, right = [
        {k: {i for _, i in v} for k, v in sensitivity.alg.geom.system(x)[0].items()}
        for x in (raw, target[0])
    ]
    u = item["variants"]["emitted"]
    v = item["variants"][u.get("owner", "emitted")]
    new = {
        **v,
        "motion": base.displacement(raw, y),
        "vertices": {n: h.vertices.tolist() for n, h in y.panels.items()},
    }
    variants = {**item["variants"], "emitted": new}
    with patch.object(
        grade.metrics, "match_edges", sensitivity.alg.matcher(left, right)
    ):
        result, _ = grade.grade.assess(
            text, "program", {**item, "variants": variants}, target
        )
    score = grade.project(result["emitted"])
    if not score["complete"] or prior["full_rule"] != score["full_rule"]:
        raise ValueError("Initial correspondence drift")
    return score, 1


def one(arm, fail, raw, old, history, new, changed):
    method = arm + ("_emitted" if arm == "program" else "_procedure")
    before = old["scores"][method]["original"]
    g = history["results"][method]
    reason = raw["reason"]
    if (
        grade.project(g) != before
        or raw["results"]["original"]["matched"] != g["matched"]
        or (fail["stage"] == "joint") != bool(before["joint"])
        or old["matches"]["runs"]["signed"] != new["complete"]
    ):
        raise ValueError("Different endpoints")
    focus = bool(
        not g["generation_rejected"] and g["n_pred"] == g["n_gt"] and not g["complete"]
    )
    if (fail["stage"] == "incomplete") != focus or (focus and reason not in REASONS):
        raise ValueError("Different failure set")
    if focus and (
        raw["oriented"] != (reason != "order")
        or (new["complete"] and reason in ("panel", "order"))
    ):
        raise ValueError("Changed alignment")
    return {
        "focus": focus,
        "reason": reason,
        "lost": fail["lost"] and not before["joint"],
        "original": before["joint"],
        "rechecked": changed,
        "runs": new,
    }


def decisions(parts):
    tests = []
    for arm in prev.ARMS:
        data = parts[arm]
        signed = sum(z["reason"] != "order" for z in data)
        blocked = sum(z["reason"] == "panel" for z in data)
        tests.append(
            {
                "arm": arm,
                "compatible": signed,
                "blocked": blocked,
                "majority": int(2 * blocked > signed),
            }
        )
    return tests


def tables(rows):
    if [x["rank"] for x in rows] != list(range(1, 501)):
        raise ValueError("Population changed")
    counts = []
    comparisons = []
    groups = {}
    for arm, n, other in (("program", 84, "geometry"), ("geometry", 79, "program")):
        data = [z[arm] for z in rows]
        groups[arm] = [z for z in data if z["focus"]]
        sub = [z for z in groups[arm] if z["lost"]]
        if len(groups[arm]) != n or len(sub) != 4:
            raise ValueError("Subset drift")
        for name, items in (("all", groups[arm]), ("lost", sub)):
            for k in REASONS:
                r = [z for z in items if z["reason"] == k]
                counts.append(
                    {
                        "arm": arm,
                        "subset": name,
                        "obstacle": k,
                        "n": len(r),
                        **{
                            field: sum(z["runs"][field] for z in r)
                            for field in ("complete", "verified", "joint")
                        },
                    }
                )
        comparisons.append(
            {
                "arm": arm,
                "n": 500,
                "rechecked": sum(z["rechecked"] for z in data),
                **{
                    k: sum(z["runs"][k] for z in data)
                    for k in ("complete", "verified", "joint")
                },
                "gained": sum(z["runs"]["joint"] and not z["original"] for z in data),
                "dropped": sum(z["original"] and not z["runs"]["joint"] for z in data),
                "unique": sum(
                    z[arm]["runs"]["joint"] and not z[other]["runs"]["joint"]
                    for z in rows
                ),
                "reversed": sum(
                    z[arm]["lost"]
                    and z[arm]["runs"]["joint"]
                    and not z[other]["runs"]["joint"]
                    for z in rows
                ),
            }
        )
    return {
        "equal_mapping.csv": counts,
        "equal_mapping_gate.csv": decisions(groups),
        "equal_mapping_pairs.csv": comparisons,
    }


def run(val, adr, refs, root, published):
    base.private(root)
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    paths = [(root / k, p.src.bind(root / k, h)) for k, h in ARCHIVES.items()]
    stamp = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "archives": ARCHIVES,
        "sources": hashes,
        "reference": digest(refs),
        "dependencies": [
            digest(Path(x.__file__))
            for x in (
                prev,
                sensitivity,
                grade,
                grade.grade,
                grade.metrics,
                sensitivity.alg,
                p.proj,
                base,
            )
        ],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            draw, history, sig = get(i)
            ref = truth[i - 1]
            digests = [f[key] for _, f in paths]
            fail, raw, old, guard, choice = [
                base.archive(path, f, i) for path, f in paths
            ]
            if (
                fail["input"][2] != sig["grade8"]
                or old["input"][0] != digests[1]
                or guard["input"][0] != digests[4]
                or old["input"][2:] != [sig["grade8"], sig["draw8"]]
                or cases[i - 1]["design_id"] != ref["design_id"]
            ):
                raise ValueError("Pairing drift")
            row = {"rank": i, "input": digests}
            for arm in prev.ARMS:
                prior = old[arm]["scores"][
                    arm + ("_emitted" if arm == "program" else "_procedure")
                ]["runs"]
                new, changed = (
                    update(
                        texts[arm][i - 1],
                        draw["drawings"][arm],
                        ref,
                        old[arm],
                        choice,
                        guard,
                        prior,
                    )
                    if arm == "program"
                    else (prior, 0)
                )
                row[arm] = one(
                    arm,
                    fail["outcomes"][arm],
                    raw[arm],
                    old[arm],
                    history,
                    new,
                    changed,
                )
            rows.append(row)
            if i % 100 == 0:
                print(i, flush=True)
        p.writer.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
