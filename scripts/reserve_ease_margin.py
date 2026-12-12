"""Use a 3 mm interior offset only at projection, keeping the drawn contour and proposed rules frozen."""

import argparse
import json
from pathlib import Path

from evaluate_joint_drawings import KEYS
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import audit, restore
from score_coupled_images import cohort, measure
from score_stitch_program import parse_output, reference
from summarize_coupled_images import check, merge
from summarize_visual_mates import write
from tighten_predicted_ease import E, P, R, errors, summarize

from sewable.gen.stitch_program import compact

M = "margin"


def interior(bound, receiving):
    if not 0 <= bound <= 0.5 or not receiving >= 0:
        raise ValueError("Invalid ease")
    return max(0.0, (1.0 + bound) * receiving / (receiving + 3.0) - 1.0)


def proposal(g, codes):
    p, _, _ = parse_output(compact(g), "geometry")
    result = []
    for (a, b, _), c in zip(g["stitches"], codes, strict=True):
        if c and c[0] == "ease":
            side = c[1]
            length = p.edge(tuple(a if side else b)).length()
            result.append(["ease", side, interior(c[2], length)])
        else:
            result.append(c)
    return result


def assess(i, raw, prop, base, panels, ref):
    codes = proposal(panels["variants"][P]["geometry"], prop[P])
    end, trace = measure(i, raw, {**prop, P: codes}, panels, base, ref)
    (row,) = [r.copy() for r in end if r["method"] == P]
    check(row)
    details = {"codes": codes, "row": row.copy(), "trace": trace[P]}
    if not row["valid"]:
        return {k: row.get(k, 0) for k in KEYS}, [], details
    gt, truth = reference(ref)
    q = restore(panels["variants"][P]["geometry"], trace[P], base["trace"]["oracle"])
    shape, match = audit(q, gt, truth, base["trace"]["correspondence"])
    details["rematch"] = match
    stable = int(
        row["directed"]
        and shape["post_directed"]
        and shape["same_match"] == row["matched"]
    )
    shape.update(
        valid=1, stable_directed=stable, stable_cut=stable * (1 - row["t1_fail"])
    )
    merge(row, shape)
    err = errors(gt, base, panels, {"trace": trace}, P)
    return {k: row[k] for k in KEYS}, err, details


def source(prev, old, name):
    a = prev["audit"]
    if a["outcome"] == "shared":
        paths = [old / k / name for k in ("old", "panels", "score", "shape")]
        if prev["hashes"] != [digest(x) for x in paths[2:]] or read(paths[2])[
            "hashes"
        ] != [digest(x) for x in paths[:2]]:
            raise ValueError("Invalid source cache")
        return read(paths[0]), read(paths[1])
    return a["base"], a["panels"]


def compare(records):
    # Reuse the original paired estimator with two explicit relabelings.
    summaries = []
    effects = []
    for left, right in ((E, P), (E, R)):
        remapped = []
        for x in records:
            keys = {E: left, P: right, R: M}
            remapped.append(
                {
                    "unseen": x["unseen"],
                    **{a: x[b] for a, b in keys.items()},
                    "errors": {a: x["errors"][b] for a, b in keys.items()},
                }
            )
        table, contrasts = summarize(remapped)
        for row in table:
            if right == P or row["method"] == P:
                summaries.append({**row, "method": keys[row["method"]]})
        for row in contrasts:
            if right == P or row["control"] == P:
                effects.append({**row, "control": keys[row["control"]]})
    return summaries, effects


def run(paired, refs, old, new, replay, tight, out, pilot):
    cfg = read(replay / "protocol.json")
    previous = read(tight / "protocol.json")
    if (
        cfg["ref"] != digest(refs)
        or cfg["inputs"] != [digest(d / "rules/protocol.json") for d in (old, new)]
        or previous["input"] != digest(replay / "protocol.json")
        or previous["code"]
        != digest(Path(__file__).with_name("tighten_predicted_ease.py"))
        or previous["results"] != digest(replay / "full/summary.csv")
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in cfg["sources"].items()
        )
        or read(new / "rules/protocol.json")["drawing"]
        != digest(new / "draw/protocol.json")
        or read(new / "draw/protocol.json")["predictions"]
        != digest(new / "draw/predictions.json")
        or read(new / "rules/protocol.json")["rules"]
        != digest(new / "rules/rules.json")
    ):
        raise ValueError("Different frozen trial")
    cases = cohort(paired, refs)
    data = read(new / "draw/predictions.json")
    codes = read(new / "rules/rules.json")
    if len(data) != 500 or len(codes) != 500:
        raise ValueError("Wrong size")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "parent": digest(tight / "protocol.json"),
            "summary": digest(tight / "full/summary.csv"),
            "source": [digest(tight / f"case_{i:03d}.json") for i in range(1, 501)],
        },
    )
    group = []
    for i in range(1, 9 if pilot else 501):
        name = f"case_{i:03d}.json"
        dst = out / name
        if not dst.exists():
            raw, r = data[i - 1], codes[i - 1]
            t = read(tight / name)
            if (
                not t["rank"] == raw["rank"] == r["rank"] == i
                or raw["status"] != r["status"]
            ):
                raise ValueError("Unpaired case")
            item = {k: t[k] for k in ("rank", "unseen", E, P, R, "errors")}
            if any(k and k[0] == "ease" for k in r.get(P, [])):
                if previous["source"][i - 1] != digest(replay / name):
                    raise ValueError("Changed source")
                prev = read(replay / name)
                if prev["conditional"][P] != t[P] or prev["unseen"] != t["unseen"]:
                    raise ValueError("Wrong paired score")
                base, panels = source(prev, old, name)
                item[M], err, item["audit"] = assess(
                    i, raw, r, base, panels, cases[i - 1]
                )
                item["errors"][M] = err
            else:
                item.update({M: t[P], "audit": None})
                item["errors"][M] = t["errors"][P]
            if not all(item[k]["valid"] for k in (E, P, R, M)):
                item["errors"] = {k: [] for k in (E, P, R, M)}
            if len(set(map(len, item["errors"].values()))) != 1:
                raise ValueError("Mismatched ease subset")
            record_json(dst, json.loads(compact(item)))
        saved = read(dst)
        if saved["rank"] != i:
            raise ValueError("Invalid checkpoint")
        saved.pop("audit")
        group.append(saved)
        if i % 25 == 0:
            print(i, flush=True)
    table, effects = compare(group)
    folder = out / ("pilot" if pilot else "full")
    folder.mkdir(exist_ok=False)
    write(folder / "summary.csv", table)
    write(folder / "contrasts.csv", effects)
    print("complete", len(group))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "old", "new", "replay", "tight", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
