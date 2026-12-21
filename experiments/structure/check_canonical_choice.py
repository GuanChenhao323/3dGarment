"""Re-evaluate canonical S37 choices against the same archived per-graph evidence."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from stitch_topology import structure

from experiments.structure import audit_selected_geometry as audit
from experiments.structure import replay_contact_selection as stable
from sewable.gen.stitch_program import compact

g = audit.study
s = stable.s
RECEIPT = "a28d7fc18841ca08d223c1a30cec1a60bda8c48c5b38bf0bba300ff812ebd348"


def run(features, root, paired, refs, published):
    private(root)
    sources = [
        g.verify(root / stable.STUDY, RECEIPT),
        g.verify(root / g.STUDY, audit.RECEIPT),
        g.verify(root / s.STUDY, g.SELECT),
        g.verify(root / s.model.STUDY, s.stage.DRAW),
        g.verify(root / s.graphs.STUDY, s.model.prior.DRAW),
    ]
    for src, stamp in zip(
        sources,
        [
            stable.protocol(paired, features),
            g.protocol(features, paired, refs),
            s.protocol(paired, features),
            s.model.protocol(paired),
            s.graphs.protocol(paired),
        ],
        strict=True,
    ):
        if read(src[0] / "protocol.json") != stamp:
            raise ValueError("Protocol mismatch")
    truth = cohort(paired, refs)
    original = []
    result = []
    changes = {
        m: {
            "method": m,
            "candidates": 0,
            "ranking": 0,
            "first": 0,
            "four": 0,
            "sixteen": 0,
            "hits_changed": 0,
        }
        for m in s.METHODS
    }
    for i, ref in enumerate(truth, 1):
        canonical, row, previous, new, old = [checked(*v, i) for v in sources]
        key = f"case_{i:03d}.json"
        if (
            row["input"][:3] != [v[1][key] for v in sources[2:]]
            or canonical["input"] != row["input"][1:3]
            or canonical["rank"] != i
            or canonical["source"] != digest(sources[0][0] / "protocol.json")
        ):
            raise ValueError("Input mismatch")
        original.append(row)
        pool = s.stage.choices(new, old)["star"]
        texts = [compact(v) for v in pool]
        ranks = canonical["ranks"]
        for m, v in changes.items():
            a, b = previous["ranks"][m], ranks[m]
            values = canonical["scores"][m]
            if (
                sorted(a) != sorted(b)
                or len(values) != len(b)
                or b != sorted(b, key=lambda j: (-values[j], texts[j]))
            ):
                raise ValueError("Bad rank")
            if any(
                abs(x - y) > 1e-12
                for x, y in zip(previous["scores"][m], values, strict=True)
            ):
                raise ValueError("Score drift")
            v["candidates"] += len(a)
            v["ranking"] += int(a != b)
            v["first"] += int(a[0] != b[0])
            for k, t in ((4, "four"), (16, "sixteen")):
                v[t] += int(set(a[:k]) != set(b[:k]))
        if previous["ranks"] == ranks:
            result.append(row)
            continue
        target = s.x.sizes(structure(json.loads(ref["geometry_text"])))
        matches = [
            s.graphs.src.prev.assess(s.x.unpack(t), target, target) for t in pool
        ]
        if any(
            row["scores"][m] != v
            for m, v in g.measures(previous["ranks"], matches).items()
        ):
            raise ValueError("Original scores drift")
        scored = g.measures(ranks, matches)
        for m, v in changes.items():
            v["hits_changed"] += int(scored[m]["graph"] != row["scores"][m]["graph"])
        updated = {**row, "scores": {**row["scores"], **scored}}
        if row["novel"]:
            updated["positions"] = {
                **row["positions"],
                **{m: [texts[j] for j in order] for m, order in ranks.items()},
            }
        result.append(updated)
    before = g.tables(original)
    after = g.tables(result)
    for name, rows in before.items():
        if (
            render(rows) != (sources[1][0] / "all" / name).read_bytes()
            or render(rows) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Old table mismatch")
        if after[name] != rows:
            print(name)
            for j, (a, b) in enumerate(zip(rows, after[name], strict=True)):
                if a != b:
                    print(j, {k: v for k, v in b.items() if v != a[k]})
        if published:
            file = Path("reports", name.replace("selected_", "canonical_"))
            if not file.exists():
                file = Path("reports", name)
            if render(after[name]) != file.read_bytes():
                raise ValueError("New table mismatch")
    blob = render(list(changes.values()))
    if published and blob != Path("reports/canonical_changes.csv").read_bytes():
        raise ValueError("Change count drift")
    print(blob.decode("ascii"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
