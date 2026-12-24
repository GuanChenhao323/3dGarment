"""Evaluate the soft non-gather and matched-confidence removals with frozen S130 tests."""

import argparse
import json
from pathlib import Path

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import draw_soft_veto as src
from experiments.structure import grade_ease_veto as prior

SPEC = src.SPEC
STUDY = "grade_soft_veto"
ARCHIVES = {
    src.STUDY: "dce303c9e7068fa16c470edd60308e49336bb63a0e774088cfb0e5e4641063a1",
    **{k: v for k, v in prior.ARCHIVES.items() if k != prior.src.STUDY},
}
ORIGINAL = "60ca4ca597281c00663011e5abdb182c9d109dbe507a7ee3be0747d2f2b2f7d1"
REV = {v: k for k, v in src.NAMES.items()}


def translate(m, labels):
    return {labels[k]: v for k, v in m.items()}


def evaluate(items, sig, ref, baseline, pilot):
    raw, dec, *rest = items
    if raw["owners"] != src.unique(raw["remove"]):
        raise ValueError("Wrong owners")
    aliased = {
        **raw,
        "owners": {REV[k]: REV[v] for k, v in raw["owners"].items()},
        "entries": translate(raw["entries"], REV),
    }
    plan = src.adapter(dec, raw["remove"])
    row = prior.grade([aliased, plan, *rest], sig, ref, pilot)
    if (
        row["scores"]["keep"] != baseline["scores"]["keep"]
        or row["inventory"] != baseline["inventory"]
    ):
        raise ValueError("Baseline drift")
    row["scores"] = translate(row["scores"], src.NAMES)
    row["proof"] = translate(row["proof"], src.NAMES)
    row["changed"] = int(any(raw["remove"].values()))
    for k, v in row["scores"].items():
        if sum(v["removed_" + m] for m in prior.ROLES) != len(raw["remove"][k]):
            raise ValueError("Lost removed address")
    return row


def failure(z):
    if not z["valid"]:
        return "invalid"
    if not z["complete"]:
        return "incomplete"
    if not z["signed_verified"]:
        return "verification"
    if not z["full_rule"]:
        return "rule"
    if not z["self_pass"]:
        return "execution"
    if not z["signed_joint"]:
        raise ValueError("Missing joint credit")
    return "pass"


def tables(rows):
    items = [{**r, "scores": translate(r["scores"], REV)} for r in rows]
    result = {}
    for filename, records in prior.tables(items).items():
        if filename == "ease_veto_roles.csv":
            continue
        for r in records:
            for f in ("arm", "vs"):
                if f in r:
                    r[f] = src.NAMES[r[f]]
        result[filename.replace("ease_veto", "soft_veto")] = records
    records = []
    for arm in src.ARMS[1:]:
        for k in ("invalid", "incomplete", "verification", "rule", "execution"):
            lost = gained = 0
            for r in rows:
                a, b = [failure(r["scores"][v]) for v in ("keep", arm)]
                gained += int(a == k and b == "pass")
                lost += int(a == "pass" and b == k)
            records.append({"arm": arm, "stage": k, "gained": gained, "lost": lost})
    result["soft_veto_transitions.csv"] = records
    return result


def run(root, paired, refs, published):
    old.private(root)
    truth = old.cohort(paired, refs)
    archives = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    baseline = root / prior.STUDY
    idx = old.bind(baseline, ORIGINAL)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "original": ORIGINAL,
        "refs": old.digest(refs),
        "paired": old.digest(paired / "paired.json"),
        "helper": old.digest(Path(prior.__file__)),
        "draw": old.digest(Path(src.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            name = f"case_{i:03d}.json"
            sig = [f[name] for _, f in archives]
            items = [old.checked(p, f, i) for p, f in archives]
            base = old.checked(baseline, idx, i)
            z = evaluate(items, sig, truth[i - 1], base, i <= 8)
            obj = {"rank": i, "input": sig, "baseline": idx[name], **z}
            if not published:
                old.record_json(
                    out / name,
                    json.loads(
                        model.compact(
                            {"source": old.digest(out / "protocol.json"), **obj}
                        )
                    ),
                )
            rows.append(obj)
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
