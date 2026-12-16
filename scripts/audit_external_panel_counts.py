"""Distinguish panel allocation failures from downstream pairing on frozen 8B streams."""

import argparse
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_external_fronts import FAMILIES
from draw_port_stream import checked
from grade_external_8b import SIZE
from measure_external_fronts import key
from predict_stitch_program import collect, digest, read, record_json
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from select_by_draft import ARMS, DEVELOPMENT, predictions
from stitch_topology import decoded


def count(text, arm, old=None):
    result = {
        "rejected": 0,
        "valid": 0,
        "panels": 0,
        "links": 0,
        "two": 0,
        "two_two": 0,
    }
    try:
        p = parse_output(text, arm)[0]
    except ERRORS:
        if old is not None and not old["generation_rejected"]:
            raise ValueError("Different rejection")
        result["rejected"] = 1
        return result, None
    n, m = len(p.panels), len(p.stitches)
    result.update(
        valid=1, panels=n, links=m, two=int(n == 2), two_two=int(n == 2 and m == 2)
    )
    if old is not None:
        if not old["scored"] or (n, m) != (old["panels"], old["links"]):
            raise ValueError("Different drawing")
        right = n == old["gt_panels"]
        enough = right and m == old["gt_links"]
        result.update(
            too_few=int(n < old["gt_panels"]),
            too_many=int(n > old["gt_panels"]),
            same_count=int(right),
            same_counts=int(enough),
            exact=old["exact"],
            complete=old["complete"],
        )
        if old["exact"] > enough or old["complete"] > int(m == old["gt_links"]):
            raise ValueError("Inconsistent correspondence")
    return result, key(decoded(p))


def summarize(group, arm, records):
    counts = Counter()
    graphs = Counter()
    for result, k in records:
        counts.update(result)
        if k is not None:
            graphs[k] += 1
    fields = (
        "rejected",
        "valid",
        "panels",
        "links",
        "two",
        "two_two",
        "too_few",
        "too_many",
        "same_count",
        "same_counts",
        "exact",
        "complete",
    )
    return dict(
        support=group,
        method=arm,
        n=len(records),
        **{
            f: counts[f] if group != "development" or f in fields[:6] else ""
            for f in fields
        },
        distinct=len(graphs),
        modal=max(graphs.values(), default=0),
    )


def run(root, validation, first):
    out = root / "counts"
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private archive only")
    meta, files = inputs(root / "fidelity", "all", "grade_external_8b")
    receipt = read(root / "decoded.json")
    stamp = read(root / "projected.json")
    plan = read(root / "plan.json")
    if (
        meta["projected"] != digest(root / "projected.json")
        or stamp["decoded"] != digest(root / "decoded.json")
        or stamp["plan"] != digest(root / "plan.json")
        or plan["development"] != DEVELOPMENT
        or plan["inputs"] != digest(root / "inputs.json")
    ):
        raise ValueError("Changed streams")
    _, dev = predictions(validation)
    data = read(root / "inputs.json")
    ext = {}
    for arm in ARMS:
        _, ext[arm] = collect(root, arm, data)
        hashes = [digest(f) for f in sorted((root / arm).glob("batch_*.json"))]
        if hashes != receipt["batches"][arm] or len(ext[arm]) != SIZE:
            raise ValueError("Changed batches")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(root / "fidelity/all/done.json"),
            "development": DEVELOPMENT,
            "helpers": signature(
                (
                    "grade_external_8b",
                    "select_by_draft",
                    "stitch_topology",
                    "measure_external_fronts",
                    "score_stitch_program",
                    "predict_stitch_program",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "audit_external_panel_counts")[1]
    rows = []
    archive = {}
    saved = {}
    for arm in ARMS:
        items = [count(t, arm) for t in dev[arm][: 8 if first else 500]]
        rows.append(summarize("development", arm, items))
        groups = {"all": [], **{f: [] for f in FAMILIES}}
        for i, t in enumerate(ext[arm][: 8 if first else SIZE], 1):
            name = f"case_{i:03d}.json"
            path = root / "fidelity" / name
            old = read(path)
            if (
                digest(path) != files[name]
                or old["rank"] != i
                or old["family"] != FAMILIES[(i - 1) % len(FAMILIES)]
            ):
                raise ValueError("Different external row")
            item = count(t, arm, old["results"][arm + "_raw"])
            groups["all"].append(item)
            groups[old["family"]].append(item)
            archive.setdefault(
                i, {"source": h, "rank": i, "input": files[f"case_{i:03d}.json"]}
            )[arm] = item[0]
        rows.extend(summarize(f, arm, group) for f, group in groups.items())
    for i, row in archive.items():
        name = f"case_{i:03d}.json"
        if pilot and i <= 8 and checked(out, pilot, i) != row:
            raise ValueError("Different pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved, {"scores.csv": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "validation"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
