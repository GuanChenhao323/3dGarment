"""Audit ranking ties and renamed equivalents without accessing any targets."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import distinct_port_graphs as classes

cert = classes.cert
menus = cert.menus
model = cert.model
base = cert.base
RECEIPT = "7f9c65e9eb8065c6803383b85da0fae42c881469933baaf719d0af6388333b57"


def measure(plans, reference, earlier):
    scores = [v["integer"] for v in plans]
    if (
        len(plans) != 4
        or sorted(scores, reverse=True) != scores
        or len({cert.graph(v["plan"]) for v in plans}) != 4
    ):
        raise ValueError("Incomplete ranking")
    catalog = classes.topology.Catalog()
    keys = [classes.identify(v, catalog) for v in plans]
    first = classes.identify({"plan": reference}, catalog)
    z = {
        "first_plan": int(plans[0]["plan"] == reference),
        "first_graph": int(keys[0][0] == first[0]),
        "first_contour": int(keys[0] == first),
        "ties": int(len(set(scores)) < 4),
        "lead_tie": int(scores[0] == scores[1]),
        "distinct_graphs": len({k for k, _ in keys}),
        "distinct_contours": len(set(keys)),
    }
    if earlier is not None:
        others = [classes.identify(v, catalog) for v in earlier]
        z.update(
            {
                "changed": sum(
                    x["plan"] != y["plan"] for x, y in zip(plans, earlier, strict=True)
                ),
                "different_graph": sum(
                    x[0] != y[0] for x, y in zip(keys, others, strict=True)
                ),
                "different_contour": sum(
                    x != y for x, y in zip(keys, others, strict=True)
                ),
                "new_named": len(
                    {cert.graph(v["plan"]) for v in plans}
                    - {cert.graph(v["plan"]) for v in earlier}
                ),
            }
        )
    return z


def run(features, root, paired, published):
    private(root)
    full = classes.archives(root, features, paired)
    if digest(full[0] / "all/done.json") != RECEIPT:
        raise ValueError("Wrong archive")
    pilot = root / menus.STUDY
    cert.audit(features, root, paired, "first")
    original = menus.drawing.sources(features, root, paired)
    small = read(pilot / "first/done.json")["files"]
    rows = []
    for part, ids in [("first", PILOT), ("all", range(1, 501))]:
        results = []
        for i in ids:
            f = f"case_{i:03d}.json"
            p = checked(*full, i)
            source = checked(*original, i)["plans"]
            if p["input"] != original[1][f]:
                raise ValueError("Crossed input")
            initial = checked(pilot, small, i)["menus"] if part == "first" else None
            results.append(
                {
                    m: measure(
                        p["menus"][m]["plans"],
                        source[m],
                        initial[m]["plans"] if initial else None,
                    )
                    for m in model.ARMS
                }
            )
        for m in model.ARMS:
            rows.append(
                {
                    "part": part,
                    "method": m,
                    "n": len(ids),
                    **{k: sum(r[m][k] for r in results) for k in results[0][m]},
                }
            )
    out = full[0] / "checks"
    out.mkdir(exist_ok=True)
    hashes = {}
    for phase, table in (("first", rows[:2]), ("all", rows[2:])):
        name = f"port_graph_ties_{phase}.csv"
        data = render(table)
        dst = out / name
        if not published and not dst.exists():
            with dst.open("xb") as report:
                report.write(data)
        if dst.read_bytes() != data or (
            published and Path("reports", name).read_bytes() != data
        ):
            raise ValueError("Table drift")
        hashes[name] = digest(dst)
    log = {
        "code": digest(Path(__file__)),
        "adapter": classes.protocol(features, paired),
        "full": RECEIPT,
        "earlier": cert.FIRST,
        "files": hashes,
    }
    if not published:
        record_json(out / "done.json", log)
    if read(out / "done.json") != log:
        raise ValueError("Audit changed")
    print(rows, digest(out / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
