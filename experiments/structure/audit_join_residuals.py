"""Read two sealed assisted arms to localize remaining order and operation errors."""

import argparse
import json
from pathlib import Path

from audit_ordered_instructions import annotated, match, quality, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from ordered_dictionary import mark
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import assist_join_counts as prior
from sewable.gen.stitch_program import compact

SPEC = Path("docs/join-residuals.md")
STUDY = "join_residuals"
SOURCE = "2c99fd285b1abeecce25b9a70ccb5f8d236c71348b33bcf479af2b4035b9e173"
ARMS = ("predicted", "mode", "chosen", "either")
KINDS = ("seam_equal", "ease", "gather")


def neutral(graph, ignore):
    sizes, links = graph
    return rings(
        annotated(
            (sizes, [(a, b, 0 if ignore else f) for a, b, f in links]),
            ops=[0] * len(links),
        ),
        True,
    )


def order(pred, gold):
    return [
        int(match(neutral(pred, ignore), neutral(gold, ignore)) > 0)
        for ignore in (False, True)
    ]


def best(options, reverse, label):
    return max((quality(mark(r, v, reverse), label) for r, v, _ in options), default=0)


def inspect(p, target, bank):
    if "actions" not in p:
        return []
    graph = named(p)
    labels = [annotated(graph, ops=p[k])[1] for k in ("operations", "mode")]
    rows = []
    for a, (b, f, t) in target[1].items():
        if a >= b:
            continue
        if any(m[a][:2] != (b, f) for m in labels):
            raise ValueError("Changed address")
        x, y = [quality(m[a][2], t) for m in labels]
        opts = [
            best(bank.get((a[0], b[0], a[1], b[1], f + 2 * r), ()), r, t)
            for r in (0, 1)
        ]
        rows.append((a, b, f, t[0], x, y, opts))
    chosen = {}
    for (pname, i), (qname, j), f in graph[1]:
        a, b = (pname, i), (qname, j)
        chosen[min(a, b), max(a, b), f] = int(a > b)
    answer = []
    for a, b, f, k, x, y, opts in rows:
        z = opts[chosen[a, b, f]]
        if z < max(x, y):
            raise ValueError("Unsupported emitted label")
        answer.append([k, x, y, z, max(opts)])
    return answer


def rows(root, paired, refs, ids):
    src = root / prior.STUDY
    files = read(src / "all/done.json")["files"]
    path = root / prior.draw.atom.STUDY / "all"
    if (
        digest(path / "done.json") != prior.draw.FREE
        or digest(path / "book.json") != read(path / "done.json")["book"]
    ):
        raise ValueError("Bank mismatch")
    bank = {tuple(k): v for k, v in read(path / "book.json")["bank"]}
    truth = cohort(paired, refs)
    for i in ids:
        r = checked(src, files, i)
        t = truth[i - 1]
        target = structure(json.loads(t["geometry_text"]))
        truth_ops = annotated(target, truth=expected(*reference(t)))
        mask = r["plans"]["mask"]
        signed, unsigned = order(named(mask), target) if "actions" in mask else (0, 0)
        if signed != r["scores"]["mask"]["oriented"] or signed > unsigned:
            raise ValueError("Order check")
        details = inspect(r["plans"]["address"], truth_ops, bank)
        if bool(details) != bool(r["scores"]["address"]["valid"]):
            raise ValueError("Address support")
        yield {
            "rank": i,
            "input": files[f"case_{i:03d}.json"],
            "novel": r["novel"],
            "unseen": r["unseen"],
            "details": details,
            "signed": signed,
            "unsigned": unsigned,
        }


def tables(result):
    designs = []
    stitches = []
    for tag, n in SUPPORT.items():
        sub = [r for r in result if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing cases")
        for j, m in enumerate(ARMS, 1):
            vals = [min((v[j] for v in r["details"]), default=0) for r in sub]
            designs.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    "signed": sum(r["signed"] for r in sub),
                    "unsigned": sum(r["unsigned"] for r in sub),
                    **{
                        k: sum(v >= h for v in vals)
                        for h, k in enumerate(("valid", "kind", "direction", "full"), 1)
                    },
                }
            )
            for kind in KINDS:
                vals = [v[j] for r in sub for v in r["details"] if v[0] == kind]
                stitches.append(
                    {
                        "support": tag,
                        "method": m,
                        "operation": kind,
                        "n": len(vals),
                        **{
                            k: vals.count(i)
                            for i, k in enumerate(
                                ("wrong_kind", "wrong_side", "wrong_value", "full"), 1
                            )
                        },
                    }
                )
    return {"join_residuals.csv": designs, "join_operations.csv": stitches}


def run(root, paired, refs, first, published):
    private(root)
    src = root / prior.STUDY
    folder = root / prior.draw.STUDY
    prior.study.base.check(src, "all")
    if (
        digest(src / "all/done.json") != SOURCE
        or read(src / "protocol.json")["code"] != digest(Path(prior.__file__))
        or read(src / "protocol.json")["grade"]
        != digest(folder / "grade/all/done.json")
        or read(folder / "grade/protocol.json")["references"] != digest(refs)
        or read(folder / "grade/protocol.json")["paired"]
        != digest(paired / "paired.json")
        or read(folder / "execute/protocol.json") != prior.draw.protocol(paired)
        or first
        and published
    ):
        raise ValueError("Archived input mismatch")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": digest(Path(prior.__file__)),
        "source": SOURCE,
        "grade": digest(folder / "grade/all/done.json"),
        "protocol": digest(folder / "grade/protocol.json"),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        prior.study.base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        prior.study.base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(root, paired, refs, ids), strict=True):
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
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
