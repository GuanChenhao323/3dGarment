"""Evaluate the registered cell variant using the identical fixed scoring maps."""

import argparse
from pathlib import Path

from experiments.structure import conditional_cells as cells
from experiments.structure import grade_conditional_image_amount as grade

src = grade.src
old = grade.old
model = grade.model
STUDY = "grade_conditional_cells"


def run(root, paired, refs, archive, published):
    old.private(root)
    folder = cells.STUDY + "/full"
    sources = {**src.ARCHIVES, folder: archive}
    arc = [(root / k, old.bind(root / k, h)) for k, h in sources.items()]
    pred = old.read(root / folder / "protocol.json")
    tag = old.read(root / grade.prior.STUDY / "protocol.json")
    if (
        pred["code"] != old.digest(Path(cells.__file__))
        or pred["spec"] != old.digest(cells.SPEC)
        or pred["protocol"] != old.digest(grade.fit.SPEC)
        or pred["paired"] != tag["paired"]
        or tag["paired"] != old.digest(paired / "paired.json")
        or tag["refs"] != old.digest(refs)
    ):
        raise ValueError("Changed sources")
    cohort = old.cohort(paired, refs)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": pred["spec"],
        "archives": sources,
        "paired": tag["paired"],
        "refs": tag["refs"],
        "modules": [
            old.digest(Path(m.__file__))
            for m in (model, old, src, grade.prior, src.base, grade.sep, grade)
        ],
        "helpers": model.signature(
            ("cluster_plan_rules", "summarize_visual_mates", "score_rule_recovery")
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            z = grade.evaluate(items, sig, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
            if i % 100 == 0:
                print(i, flush=True)
        extra = None
        if n == 500:
            extra = {
                k.replace("conditional_amount_", "conditional_cells_"): v
                for k, v in grade.tables(rows).items()
            }
        model.save(out, part, rows, published, extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
