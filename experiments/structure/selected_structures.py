"""Measure how often the generator actually selects unfamiliar panel structures."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import grade_port_layouts as layout
from sewable.gen.stitch_program import compact

g = layout.g
model = layout.model
base = model.base
old = layout.old
graphs = layout.graphs
STUDY = model.STUDY + "/selected"
LABELS = "19a3440386833f5658850e51c58bfecfae1f6e937e23ce5f0d3a038223f1dc0f"
SPEC = Path("docs/selected-structures.md")
LEVELS = (("novel", "graph"), ("unseen", "positions"))


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": LABELS,
        "upstream": layout.protocol(features, paired, refs),
    }


class Catalog:
    def __init__(self):
        self.contours = {}
        self.group = defaultdict(list)
        self.count = 0

    def index(self, raw):
        sizes, stitches = raw
        contour = old.contour_key(*raw)
        if contour in self.contours:
            return self.contours[contour]
        counts = Counter(tuple(sorted((a, b))) for (a, _), (b, _), _ in stitches)
        net = graphs.network((sizes, {k: (0,) * v for k, v in counts.items()}))
        signature = tuple(
            sorted(
                tuple(sorted(e["graph"] for _, _, e in net.out_edges(p, data=True)))
                for p in net
            )
        )
        for i, v in self.group[signature]:
            if graphs.matches(net, v, "graph"):
                break
        else:
            i = self.count
            self.count += 1
            self.group[signature].append((i, net))
        self.contours[contour] = (i, len(self.contours))
        return self.contours[contour]

    def limits(self):
        return self.count, len(self.contours)


def catalog(paired, n):
    c = Catalog()
    count = 0
    for _, _, obj in base.rows(paired, "program", 0, n):
        c.index(old.structure(obj))
        count += 1
    if count != n:
        raise ValueError("Missing training cases")
    return c


def rows(features, root, paired, refs, ids):
    src = layout.drawing.sources(features, root, paired)
    prior = g.sp.verify(root / layout.STUDY, LABELS)
    if read(prior[0] / "protocol.json") != layout.protocol(features, paired, refs):
        raise ValueError("Protocol drift")
    plans = g.sp.model.inputs(root, paired)
    truth = cohort(paired, refs)
    c = catalog(paired, 10000)
    limits = c.limits()
    selected = set(ids)
    # Number unseen equivalence classes in the same order for pilot and replay.
    for i in range(1, max(ids) + 1):
        key = f"case_{i:03d}.json"
        label = checked(*prior, i)
        pred = checked(*src, i)["plans"]
        coupled = checked(*plans, i)["plans"]["coupled"]["partners"]
        if label["input"][0] != src[1][key] or label["input"][2] != plans[1][key]:
            raise ValueError("Input drift")
        target = c.index(old.structure(json.loads(truth[i - 1]["geometry_text"])))
        raw = {k: layout.layout(v) for k, v in pred.items()}
        raw["coupled"] = g.named(coupled)
        scores = {k: c.index(v) for k, v in raw.items()}
        for j, (tag, metric) in enumerate(LEVELS):
            if bool(label[tag]) != (target[j] >= limits[j]):
                raise ValueError(f"Reference membership drift {i} {tag}")
            for m, v in scores.items():
                if bool(label["scores"][m][metric]) != (target[j] == v[j]):
                    raise ValueError("Match drift")
        if i in selected:
            yield {
                "rank": i,
                "limits": limits,
                "target": target,
                "scores": scores,
                "input": prior[1][key],
                **{k: label[k] for k, _ in LEVELS},
            }


def summarize(rows, j, m):
    a = [r["scores"][m][j] for r in rows]
    b = [r["target"][j] for r in rows]
    lim = rows[0]["limits"][j]
    if any(r["limits"][j] != lim for r in rows):
        raise ValueError("Training drift")
    return {
        "training": lim,
        "distinct": len(set(a)),
        "new": sum(x >= lim for x in a),
        "unique_new": len({x for x in a if x >= lim}),
        "new_hit": sum(x == y and x >= lim for x, y in zip(a, b, strict=True)),
        "old_for_new": sum(x < lim <= y for x, y in zip(a, b, strict=True)),
        "wrong_new_for_new": sum(
            x >= lim and y >= lim and x != y for x, y in zip(a, b, strict=True)
        ),
        "old_hit": sum(x == y and x < lim for x, y in zip(a, b, strict=True)),
    }


def tables(result):
    out = []
    for tag, n in g.TAGS.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Wrong denominator")
        for m in layout.METHODS:
            for j, (_, metric) in enumerate(LEVELS):
                out.append(
                    {
                        "support": tag,
                        "n": n,
                        "method": m,
                        "level": metric,
                        **summarize(rows, j, m),
                    }
                )
    return {"selected_structures.csv": out}


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        catalog(paired, 128)
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
