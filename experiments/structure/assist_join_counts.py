"""Post hoc oracle ladder for the sealed conditional-count run."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_bundle_counts import vocabulary
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.sparse import eye, vstack
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import evaluate_atomic as study
from experiments.structure import evaluate_join_counts as grade
from experiments.structure import execute_join_counts as draw
from sewable.gen.stitch_program import compact

SPEC = Path("docs/join-assistance.md")
STUDY = "join_assistance"
STEPS = ("names", "contact", "counts", "length", "mask", "address")
LEVELS = ("incidence", "oriented", "exact", "kind", "direction", "full")
RECEIPT = "80ae762b44adf7a82847597d5b4c3a45e3d8e2f0344afa410312f41cc78f2c78"


def marked(t):
    return {x for a, b, _ in t[1] for x in (a, b)}


def joints(t):
    return {(min(a, b), max(a, b), f) for a, b, f in t[1]}


def compare(t):
    sizes = t[0]
    return (
        set(sizes),
        set(grade.counts(t)),
        grade.counts(t),
        sizes,
        marked(t),
        joints(t),
    )


class Assisted(draw.decoder.Program):
    def __init__(self, a, c, domain):
        super().__init__(a, c, domain)
        self.original = (self.lo, self.hi)
        n = self.A.shape[1]
        incidence = draw.old.sparse(
            [(i, a.width + j, 1) for j, row in enumerate(a.ends) for i in row],
            (a.width, n),
        )
        self.A = vstack([self.A, eye(n), incidence], format="csc")
        self.positions = [(p, i - lo) for p, lo, hi in a.slots for i in range(lo, hi)]
        self.sign = [
            (min((p, i), (q, j)), max((p, i), (q, j)), f % 2)
            for p, q, i, j, f in a.atoms
        ]

    def restrict(self, target, step):
        a = self.a
        names, contact, cnt, sizes, mask, addresses = compare(target)
        if not names.issubset({p for p, _, _ in a.slots}) or any(
            sizes.get(p, 0) > end - start for p, start, end in a.slots
        ):
            raise ValueError("Unsupported test roster")
        lo = np.zeros(self.A.shape[1] + a.width)
        hi = np.ones_like(lo)
        for p, start, end in a.slots:
            if p not in names:
                hi[start:end] = 0
            elif step >= 3:
                hi[start + sizes[p] : end] = 0
                lo[start : start + sizes[p]] = 1
            else:
                lo[start] = 1
        if step >= 1:
            start = a.width + len(a.atoms)
            for g, key in enumerate(self.c.keys):
                pos = start + self.by_group[g]
                if key not in contact:
                    hi[pos] = 0
                elif step >= 2:
                    hi[pos] = lo[pos] = self.k[self.by_group[g]] == cnt[key]
        if step >= 4:
            hi[-a.width :] = lo[-a.width :] = [k in mask for k in self.positions]
        if step >= 5:
            hi[a.width : a.width + len(a.atoms)] = [t in addresses for t in self.sign]
        self.lo = np.r_[self.original[0], lo]
        self.hi = np.r_[self.original[1], hi]
        if step == 1:
            # Base rows, then one equality per pair, then the count selector sums.
            start = len(self.original[0]) - len(a.atoms) - self.c.n
            self.lo[start : start + self.c.n] = [k in contact for k in self.c.keys]
        self.keep = hi[: -a.width] > 0

    def subset(self, g, w, bonus, incumbent):
        return self.keep


def score(p, target, ordered, control):
    hit = study.historic.tally(p, target, control)
    v = (
        match(rings(annotated(named(p), ops=p["operations"]), True), ordered)
        if hit["valid"]
        else 0
    )
    if bool(v) != bool(hit["oriented"]):
        raise ValueError("Order mismatch")
    return {
        **{k: hit[k] for k in ("valid", "incidence", "oriented", "exact")},
        "kind": int(v >= 2),
        "direction": int(v >= 3),
        "full": int(v >= 4),
    }


@torch.no_grad()
def rows(features, data, serial, plain, root, paired, refs, ids):
    x, files, meta, fits, _ = study.workspace(
        features, data, serial, plain, root, paired
    )
    d = root / draw.atom.STUDY / "all"
    if digest(d / "done.json") != draw.FREE or digest(d / "book.json") != fits["book"]:
        raise ValueError("Changed edge model")
    a = draw.atom.Vocabulary(read(d / "book.json"))
    c, fit = draw.menu(root)
    program = Assisted(a, c, dict(zip(*vocabulary(meta), strict=True)))
    states, z = draw.load_model(
        draw.atom.Edges(x.size(1), a), d / "free.pt", fits["fits"]["free"]["weights"], x
    )
    links = a.scores(z)[0].numpy().astype(float)
    u, v = (
        q.numpy().astype(float)
        for q in c.split(
            draw.load_model(
                c.net(x.size(1)),
                root / draw.model.STUDY / "all/model.pt",
                fit["weights"],
                x,
            )
        )
    )
    bonus = u[:, program.groups] + v - program.normalizers(links)
    folder = root / draw.STUDY
    archived = {
        s: read(folder / s / "all/done.json")["files"] for s in ("execute", "grade")
    }
    truth = cohort(paired, refs)
    for i in ids:
        j = i - 1
        e = checked(folder / "execute", archived["execute"], i)
        r = checked(folder / "grade", archived["grade"], i)
        if (
            e["input"] != files[f"case_{i:03d}.json"]
            or r["input"] != archived["execute"][f"case_{i:03d}.json"]
        ):
            raise ValueError("Input drift")
        t = truth[j]
        target = structure(json.loads(t["geometry_text"]))
        ordered = rings(annotated(target, truth=expected(*reference(t))), True)
        control = e["plans"]["typed"]["actions"]
        scores = {"predicted": score(e["plans"]["predicted"], target, ordered, control)}
        if any(
            v != r["scores"]["predicted"][k] for k, v in scores["predicted"].items()
        ):
            raise ValueError("Baseline drift")
        plans = {}
        for level, m in enumerate(STEPS):
            program.restrict(target, level)
            p = program.solve(states[j].numpy(), links[j], bonus[j], {})
            if "actions" in p:
                p.update(
                    draw.old.attach(
                        a, p.pop("choice"), p["actions"], p["ids"], z[j].numpy(), False
                    )
                )
                if compare(named(p))[: level + 1] != compare(target)[: level + 1]:
                    raise ValueError("Clamping mismatch")
            plans[m] = p
            scores[m] = score(p, target, ordered, control)
            if level >= 2 and scores[m]["valid"] != scores[m]["incidence"]:
                raise ValueError("Graph mismatch")
        yield {
            "rank": i,
            "input": archived["grade"][f"case_{i:03d}.json"],
            "scores": scores,
            "plans": plans,
            "novel": r["novel"],
            "unseen": r["unseen"],
        }


def tables(result):
    summary = []
    pairs = []
    for tag, n in SUPPORT.items():
        sub = [r for r in result if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Lost examples")
        prev = None
        for m in ("predicted", *STEPS):
            vals = [r["scores"][m] for r in sub]
            summary.append({"support": tag, "method": m, "n": n, **grade.totals(vals)})
            if prev is not None:
                for k in LEVELS:
                    delta = [r["scores"][m][k] - r["scores"][prev][k] for r in sub]
                    pairs.append(
                        {
                            "support": tag,
                            "method": m,
                            "baseline": prev,
                            "metric": k,
                            "gain": delta.count(1),
                            "loss": delta.count(-1),
                        }
                    )
            prev = m
    return {"join_assistance.csv": summary, "join_steps.csv": pairs}


def run(features, data, serial, plain, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = root / draw.STUDY
    for s in ("execute", "grade"):
        study.base.check(folder / s, "all")
    cfg = read(folder / "grade/protocol.json")
    if (
        digest(folder / "grade/all/done.json") != RECEIPT
        or cfg["references"] != digest(refs)
        or cfg["code"] != digest(Path(grade.__file__))
        or cfg["pred"] != digest(folder / "execute/all/done.json")
        or read(folder / "execute/protocol.json") != draw.protocol(paired)
        or first
        and published
    ):
        raise ValueError("Source mismatch")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": digest(Path(draw.__file__)),
        "grade": digest(folder / "grade/all/done.json"),
        "protocol": digest(folder / "grade/protocol.json"),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        study.base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        study.base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(
        ids, rows(features, data, serial, plain, root, paired, refs, ids), strict=True
    ):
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
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
