"""Find and verify minimum interval covers of complete training command vectors."""

import argparse
import heapq
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import receiver_vector_budget as old

SPEC = Path("docs/receiver-cover.md")
STUDY = "receiver_cover"
METHODS = ("minimum", "minimax", "matched")
TOTAL = 13933


def stab(lo, hi, center):
    if np.any(lo > hi):
        raise ValueError("Empty interval")
    ids = [center]
    cert = []
    end = -1
    for i in np.argsort(hi, kind="stable"):
        a, b = int(lo[i]), int(hi[i])
        if a <= center <= b or a <= end:
            continue
        cert.append([int(i), a, b])
        ids.append(b)
        end = b
    return ids, cert


def grid(errors, center, tol):
    if errors.shape[1] == 1:
        return [0], []
    keep = errors <= tol
    lo = keep.argmax(axis=1)
    hi = keep.shape[1] - 1 - keep[:, ::-1].argmax(axis=1)
    if not np.array_equal(hi - lo + 1, keep.sum(axis=1)):
        raise ValueError("Noninterval or empty acceptance")
    return stab(lo, hi, center)


def verify(errors, center, tol, ids, cert):
    if ids[0] != center or len(ids) != len(cert) + 1 or len(set(ids)) != len(ids):
        raise ValueError("Wrong cardinality")
    if np.any(errors[:, ids].min(axis=1) > tol):
        raise ValueError("Uncovered training vector")
    end = -1
    for i, a, b in cert:
        if (
            a <= end
            or a <= center <= b
            or np.flatnonzero(errors[i] <= tol).tolist() != list(range(a, b + 1))
        ):
            raise ValueError("Not disjoint")
        end = b


def problem(c, median, pairs):
    rows, L = zip(*pairs, strict=True)
    points = sorted(set(rows) | {tuple(median)})
    vectors = np.asarray(points)
    center = points.index(tuple(median))
    x = old.values(c, vectors)
    y = old.values(c, rows)
    if np.any(np.diff(x, axis=0) < 0):
        raise ValueError("Unordered command coordinates")
    spans = np.where(np.array(c) == 0, 0.0, L)
    cost = np.zeros((len(rows), len(points)), dtype=np.int32)
    for j, t in enumerate(c):
        if not t or np.ptp(x[:, j]) == 0:
            continue
        d = np.ceil(
            np.abs(x[None, :, j] / y[:, j, None] - 1.0) * spans[:, j, None] * 1000.0
        )
        if not np.isfinite(d).all() or d.max() >= 2**31:
            raise ValueError("Cost outside range")
        np.maximum(cost, d.astype(np.int32), out=cost)
    if np.any(cost.min(axis=1)) or not np.array_equal(
        cost <= 3000, old.covered(c, vectors, rows, L).T
    ):
        raise ValueError("Millimetre mismatch")
    return vectors, cost, center


def solve(problems, budget):
    def total(t):
        return sum(len(grid(cost, c, t)[0]) for _, cost, c in problems)

    low, high = -1, 3000
    if budget < len(problems):
        raise ValueError("Missing median")
    while total(high) > budget:
        high *= 2
    while high - low > 1:
        mid = (low + high) // 2
        if total(mid) > budget:
            low = mid
        else:
            high = mid
    tight = total(low) if low >= 0 else -1
    if high and tight <= budget:
        raise ValueError("Grid not minimal")
    return high, tight


def update(radius, x, j):
    np.minimum(radius, np.abs(x - x[j]).max(axis=1), out=radius)


def fill(problems, selected, budget):
    result = [list(s) for s in selected]
    count = sum(map(len, result))
    if count > budget:
        raise ValueError("Insufficient budget")
    radii = []
    heap = []

    def put(k, r):
        j = int(np.argmax(r))
        if r[j] > 0:
            heapq.heappush(heap, (-r[j], k, j))

    for k, ((x, _, _), s) in enumerate(zip(problems, result, strict=True)):
        radius = np.full(len(x), np.inf)
        for j in s:
            update(radius, x, j)
        radii.append(radius)
        put(k, radius)
    while count < budget:
        _, k, j = heapq.heappop(heap)
        result[k].append(j)
        count += 1
        update(radii[k], problems[k][0], j)
        put(k, radii[k])
    return result


def build(problems, budget):
    tol, tighter = solve(problems, budget)
    certs = []
    sizes = []
    for t in (3000, tol):
        cert = []
        selections = []
        for _, cost, c in problems:
            ids, proof = grid(cost, c, t)
            verify(cost, c, t, ids, proof)
            selections.append(ids)
            cert.append(proof)
        sizes.append(selections)
        certs.append(cert)
    broad = fill(problems, sizes[1], budget)
    matched = [
        fill([p], [[p[2]]], len(s))[0] for p, s in zip(problems, broad, strict=True)
    ]
    return (
        (sizes[0], broad, matched),
        certs,
        {
            "tolerance_um": tol,
            "minimum_entries": sum(map(len, sizes[1])),
            "tighter_entries": tighter,
            "budget": budget,
        },
    )


def describe(problems, chosen):
    totals = {
        "entries": 0,
        "scalars": 0,
        "max_options": 0,
        "above15": 0,
        "occurrences": 0,
        "index_bits": 0,
        "worst_um": 0,
        "failures": 0,
    }
    for (x, cost, c), ids in zip(problems, chosen, strict=True):
        n = len(ids)
        if c != ids[0] or len(set(ids)) != n:
            raise ValueError("Lost mandatory median")
        err = cost[:, ids].min(axis=1)
        totals["entries"] += n
        totals["scalars"] += n * x.shape[1]
        totals["max_options"] = max(totals["max_options"], n)
        totals["above15"] += int(n > 15)
        totals["occurrences"] += len(err)
        totals["index_bits"] += len(err) * (n - 1).bit_length()
        totals["worst_um"] = max(totals["worst_um"], int(err.max()))
        totals["failures"] += int(np.sum(err > 3000))
    return totals


def train(m, s, data, paired, original):
    grouped = old.groups(data, paired, s, 10000)
    problems = []
    locations = []
    fixed = []
    for idx, entries in enumerate(m["bank"]):
        for j, (label, center, n) in enumerate(entries):
            pairs = grouped.pop((idx, tuple(label)))
            if (
                len(pairs) != n
                or np.median([p[0] for p in pairs], axis=0).tolist() != center
            ):
                raise ValueError("Training label drift")
            p = problem(label, center, pairs)
            problems.append(p)
            locations.append((idx, j))
            lookup = {tuple(z): h for h, z in enumerate(p[0])}
            fixed.append([lookup[tuple(z)] for z in original[idx][j]["vectors"]])
    if grouped or len(problems) != 3207 or sum(len(x) for x, _, _ in problems) != 42616:
        raise ValueError("Missing options")
    solutions, certs, summary = build(problems, TOTAL)
    stats = {"receiver": describe(problems, fixed)}
    books = {}
    for k, chosen in zip(METHODS, solutions, strict=True):
        stats[k] = describe(problems, chosen)
        book = [[] for _ in m["bank"]]
        for (idx, j), (x, _, _), ids in zip(locations, problems, chosen, strict=True):
            if len(book[idx]) != j:
                raise ValueError("Wrong order")
            book[idx].append(x[ids].tolist())
        books[k] = book
    if (
        stats["minimum"]["failures"]
        or stats["minimax"]["worst_um"] != summary["tolerance_um"]
        or stats["receiver"]["entries"] != TOTAL
    ):
        raise ValueError("Failed calibration")
    return {"books": books, "certificates": certs, "stats": stats, "summary": summary}


def run(root, paired, data, probe, published):
    old.store.old.private(root)
    prior = root / old.STUDY
    info = read(prior / "protocol.json")
    path = root / "regional_fit/all/done.json"
    if not (
        old.config(paired) == info["training"]
        and digest(prior / "menus.json") == info["menus"]
        and digest(path) == old.BANK
        and digest(Path(old.__file__)) == info["code"]
        and digest(data / "protocol.json") == info["data"]
    ):
        raise ValueError("Different training source")
    m = read(path)
    s = old.pred.decoder(m)
    if probe:
        problems = []
        for (idx, c), pairs in old.groups(data, paired, s, 32).items():
            center = next(v for z, v, _ in m["bank"][idx] if tuple(z) == c)
            problems.append(problem(c, center, pairs))
        print(
            "probe",
            build(problems, sum(min(len(p[0]), 2) for p in problems))[-1],
            flush=True,
        )
        return
    result = train(m, s, data, paired, read(prior / "menus.json")["books"]["receiver"])
    print(result["summary"], result["stats"], flush=True)
    out = root / STUDY
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "training": digest(prior / "protocol.json"),
        "menus": info["menus"],
        "paired": info["paired"],
        "helpers": signature(
            (
                "train_typed_links",
                "boundary_bundles",
                "probe_mate_length",
                "prepare_anonymous",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", tag)
        record_json(out / "dictionary.json", result)
    if read(out / "protocol.json") != tag or read(out / "dictionary.json") != result:
        raise ValueError("Training replay mismatch")
    print("dictionary", digest(out / "dictionary.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "data"):
        cli.add_argument(k, type=Path)
    for k in ("probe", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
