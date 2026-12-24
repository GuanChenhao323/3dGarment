"""Verify every mapping witness and the degree relaxation independently."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from scipy.optimize import linear_sum_assignment

from experiments.structure import stitch_f1_loss as f


def edges(stitches):
    return [(tuple(s.a), tuple(s.b), int(s.flip)) for s in stitches]


def degrees(seams):
    return Counter(p for a, b, _ in seams for p, _ in (a, b))


def degree_max(a, b):
    mat = np.minimum.outer(list(a.values()), list(b.values()))
    return int(mat[linear_sum_assignment(-mat)].sum()) // 2


def witness(left, right, panels, record, signed):
    def cell(a, b, flip):
        return (frozenset((a[0], b[0])), flip if signed else None)

    actual = Counter(cell(a, b, t) for a, b, t in right)
    available = Counter(
        cell((panels[a[0]],), (panels[b[0]],), t)
        for a, b, t in left
        if a[0] in panels and b[0] in panels
    )
    maximum = sum((actual & available).values())
    mapping = {tuple(x): tuple(y) for x, y in record["witness"]}
    if not (
        len(record["witness"])
        == len(mapping)
        == len(set(mapping.values()))
        == 2 * maximum
    ):
        raise ValueError("Witness size")
    dest = {frozenset([a, b]): t for a, b, t in right}
    counts = 0
    for a, b, t in left:
        if a not in mapping and b not in mapping:
            continue
        if a not in mapping or b not in mapping:
            raise ValueError("Partial pair")
        x, y = mapping[a], mapping[b]
        if (x[0], y[0]) != (panels[a[0]], panels[b[0]]):
            raise ValueError("Endpoint off panel")
        k = frozenset([x, y])
        if k not in dest or (signed and dest[k] != t):
            raise ValueError("Partner mismatch")
        counts += 1
    if counts != maximum:
        raise ValueError("Unmatched witness")
    return counts


def verify_record(left, right, record, old):
    panels = record["panels"]
    a, b = degrees(left), degrees(right)
    n = len(left) + len(right)
    if n != record["total"] or len(panels) != len(set(panels.values())):
        raise ValueError("Invalid denominator or panel map")
    m = degree_max(a, b)
    assigned = sum(min(deg, b[panels[k]]) for k, deg in a.items() if k in panels) // 2
    for key in f.MODES:
        signed = key == "flip"
        cap = witness(left, right, panels, record[key], signed)
        hits = old["matched"] - (old["wrong_flip"] if signed else 0)
        seq = [min(len(left), len(right)), m, assigned, cap, hits]
        if seq != sorted(seq, reverse=True) or seq != record[key]["levels"]:
            raise ValueError("Changed decomposition")
        if abs(1 - sum(f.losses(record, key)) - 2 * hits / n) > 1e-12:
            raise ValueError("Score does not reconcile")


def run(val, adr, refs, root, receipt, public):
    out = root / f.STUDY
    parent = root / f.prev.STUDY
    sealed = f.bind(out, receipt)
    pilot = f.read(out / "first/done.json")
    ids = f.bind(parent, f.PARENT)
    tag = f.read(out / "protocol.json")
    if (
        tag["code"] != f.digest(Path(f.__file__))
        or tag["prior"] != f.PARENT
        or tag["spec"] != f.digest(f.SPEC)
    ):
        raise ValueError("Different analysis")
    if pilot["source"] != f.digest(out / "protocol.json") or any(
        pilot["files"][f"case_{i:03d}.json"] != sealed[f"case_{i:03d}.json"]
        for i in range(1, 9)
    ):
        raise ValueError("Different pilot")
    _, get, _, _, texts, truth = f.base.load_sources(val, adr, refs)
    rows = []
    checked = 0
    for i in range(1, 501):
        r = f.base.archive(out, sealed, i)
        old = f.base.archive(parent, ids, i)
        _, _, sig = get(i)
        if r["input"] != ids[f"case_{i:03d}.json"] or sig != old["input"]:
            raise ValueError("Changed parents")
        right = edges(f.base.reference(truth[i - 1])[0].stitches)
        cache = {}
        for k in f.ARMS:
            arm = k.split("_")[0]
            rec = r["arms"][k]
            if old["scores"][k]["rejected"] != int(rec is None):
                raise ValueError("Missing prediction")
            if rec is not None:
                if arm not in cache:
                    cache[arm] = edges(
                        f.base.parse_output(texts[arm][i - 1], arm)[0].stitches
                    )
                verify_record(cache[arm], right, rec, old["scores"][k])
                checked += 2
        rows.append(r)
    for k, v in f.tables(rows).items():
        if (out / "all" / k).read_bytes() != render(v) or (
            public and Path("reports", k).read_bytes() != render(v)
        ):
            raise ValueError("Different table")
        print(k, len(v))
    print("verified witnesses", checked)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("receipt")
    p.add_argument("--public", action="store_true")
    run(**vars(p.parse_args()))
