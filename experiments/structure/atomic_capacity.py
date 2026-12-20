"""Capacity at fixed named addresses under either serialization of each seam."""

import argparse
import json
from pathlib import Path

import numpy as np
from anonymous_pattern import LIMIT, MAX_LIVE
from audit_bundle_counts import vocabulary
from audit_ordered_instructions import annotated, match, quality, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from ordered_dictionary import Library, mark, solve
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import evaluate_atomic as study
from sewable.gen.stitch_program import compact

SPEC = Path("docs/atomic-capacity.md")
STUDY = "atomic_capacity"
STAGES = ("structure", "kind", "side", "full")


class Single:
    def __init__(self, book):
        self.c = study.model.Vocabulary(book)
        self.index = {k: i for i, k in enumerate(self.c.atoms)}
        self.offsets = np.cumsum([0] + [len(v) for _, v in self.c.bank])
        self.slots = {p: (lo, hi) for p, lo, hi in self.c.slots}

    def solve(self, target):
        sizes, marks = target
        if sum(v + 1 for v in sizes.values()) > LIMIT or len(marks) > 2 * MAX_LIVE:
            raise ValueError("Check original stream limits")
        states = np.zeros(self.c.width, int)
        for p, n in sizes.items():
            if p not in self.slots:
                return {"level": 0, "reason": "slot"}
            lo, hi = self.slots[p]
            if n < 3 or lo + n > hi:
                return {"level": 0, "reason": "size"}
            states[lo : lo + n] = 1
        logits = np.zeros(self.offsets[-1])
        level = 4
        ids = []
        for a, (b, f, t) in sorted(marks.items()):
            if a >= b:
                continue
            choices = []
            for reverse in (0, 1):
                pos = self.index.get((a[0], b[0], a[1], b[1], f + 2 * reverse))
                if pos is None:
                    continue
                for j, (r, x, _) in enumerate(self.c.bank[pos][1]):
                    choices.append((quality(mark(r, x, reverse), t), pos, j))
            if not choices:
                return {"level": 0, "reason": "atom"}
            val, i, h = max(choices)
            ids.append(i)
            logits[self.offsets[i] + h] = 1
            level = min(level, val)
            states[self.c.ends[i]] = 2
        choice, actions = study.model.compile_row(
            self.c.slots, states, [self.c.atoms[i] for i in ids]
        )
        v = study.decoder.attach(self.c, choice, actions, ids, logits, False)
        if identity(v, target) != level:
            raise ValueError("Unverified atomic witness")
        return {"level": level, "plan": v, "ids": ids}


def identity(v, target):
    if "actions" not in v:
        return 0
    return match(
        rings(annotated(named(v), ops=v["operations"]), False),
        rings(target, False),
        True,
        True,
    )


def rows(root, paired, refs, ids):
    parent = root / study.STUDY
    meta = study.model.original(root, "all")
    old = Library(Search(*vocabulary(meta)), meta["bank"])
    single = Single(read(root / study.model.STUDY / "all/book.json"))
    archived = {
        s: read(parent / s / "all/done.json")["files"] for s in ("execute", "grade")
    }
    ref = cohort(paired, refs)
    for i in ids:
        e = checked(parent / "execute", archived["execute"], i)
        r = checked(parent / "grade", archived["grade"], i)
        if r["input"] != archived["execute"][f"case_{i:03d}.json"]:
            raise ValueError("Mismatched predictions")
        row = ref[i - 1]
        target = annotated(
            structure(json.loads(row["geometry_text"])), truth=expected(*reference(row))
        )
        truth = rings(target, False), rings(target, True)
        prior = solve(old, target, truth, "identity")
        atomic = single.solve(target)
        pred = identity(e["plans"]["free"], target)
        a, b = prior["level"], atomic["level"]
        if (
            a < 0
            or pred > b
            or a < r["coverage"]["bundles"]
            or b < max(a and 1, r["coverage"]["free"])
        ):
            raise ValueError("Inconsistent fixed-address results")
        extended = {}
        if not a:
            for mode in ("exact", "sewn"):
                extended[mode] = solve(old, target, truth, mode)["level"]
            if not 0 <= extended["exact"] <= extended["sewn"]:
                raise ValueError("Unresolved support")
        yield {
            "rank": i,
            "input": archived["grade"][f"case_{i:03d}.json"],
            "old": prior,
            "single": atomic,
            "identity": pred,
            "extension": extended,
            "unseen": r["unseen"],
            "novel": r["novel"],
            "official": r["scores"]["free"],
            "new": r["detail"]["free"]["new"],
        }


def tables(rows):
    stats = []
    other = []
    for tag, num in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != num:
            raise ValueError("Wrong count")
        missed = [r for r in sub if r["old"]["level"] == 0]
        other.append(
            {
                "support": tag,
                "n": len(missed),
                "old_exact": sum(r["extension"]["exact"] > 0 for r in missed),
                "old_sewn": sum(r["extension"]["sewn"] > 0 for r in missed),
                "single": sum(r["single"]["level"] > 0 for r in missed),
                "selected": sum(r["identity"] > 0 for r in missed),
                "selected_order": sum(r["official"]["oriented"] for r in missed),
                "selected_exact": sum(r["official"]["exact"] for r in missed),
                "selected_new_order": sum(
                    r["official"]["oriented"] * r["new"] for r in missed
                ),
            }
        )
        for j, k in enumerate(STAGES, 1):
            a = np.array([r["old"]["level"] for r in sub]) >= j
            b = np.array([r["single"]["level"] for r in sub]) >= j
            p = np.array([r["identity"] for r in sub]) >= j
            stats.append(
                {
                    "support": tag,
                    "level": k,
                    "n": num,
                    "old": int(a.sum()),
                    "single": int(b.sum()),
                    "added": int((b & ~a).sum()),
                    "lost": int((a & ~b).sum()),
                    "selected": int(p.sum()),
                    "selected_added": int((p & ~a).sum()),
                    "missed_available": int((b & ~p).sum()),
                }
            )
    if [s["old"] for s in stats if s["support"] in ("all", "novel")] != [
        495,
        488,
        486,
        171,
        40,
        36,
        36,
        3,
    ]:
        raise ValueError("Prior dictionary replay")
    return {"atomic_limits.csv": stats, "atomic_exclusions.csv": other}


def run(root, paired, refs, first, published):
    private(root)
    folder = root / study.STUDY
    for s in ("execute", "grade"):
        study.base.check(folder / s, "all")
    cfg = read(folder / "grade/protocol.json")
    if (
        cfg["pred"] != digest(folder / "execute/all/done.json")
        or cfg["references"] != digest(refs)
        or cfg["code"] != digest(Path(study.__file__))
        or cfg["model"] != digest(Path(study.model.__file__))
        or cfg["decoder"] != digest(Path(study.decoder.__file__))
        or cfg["helpers"] != study.signature(cfg["helpers"])
        or cfg["fit"] != digest(root / study.model.STUDY / "all/done.json")
        or read(root / study.model.STUDY / "all/done.json")["book"]
        != digest(root / study.model.STUDY / "all/book.json")
        or cfg["paired"] != digest(paired / "paired.json")
        or (first and published)
    ):
        raise ValueError("Source mismatch")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "helpers": study.signature(("ordered_dictionary",)),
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
