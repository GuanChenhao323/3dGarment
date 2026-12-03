"""Calibrate a constrained source list on separate garments and test exact reconstruction."""

import argparse
from functools import lru_cache
from pathlib import Path

from adaptive_sleeve_handoff import arcs, width
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from execute_published_sleeve_photo_decisions import encoded
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from register_paired_sleeve_bodies import load_yaml
from sleeve_amount_list_code import OPERATIONS, amount_code, candidates, huffman, send
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode


def measure(doc):
    p = load_garmentcode(doc)
    return ratio(canonical(p)), width(arcs(p))


def calibrate(a):
    reg = read(a.training / "registration.json")
    errors = {k: 0.0 for k in OPERATIONS}
    training = []
    training_ids = set()
    rows = []
    for h in ("plain", "gather"):
        for n, c in enumerate(reg["training"][h], 1):
            gid = c["gid"]
            f = a.dataset.joinpath(*gid.split("__"))
            sid = f.name
            orig = f / (sid + "_specification.json")
            params = f / (sid + "_design_params.yaml")
            if (
                digest(orig) != c["source"]
                or digest(params) != c["params"]
                or sid in training_ids
            ):
                raise ValueError("Changed training source")
            training_ids.add(sid)
            r, _ = measure(read(orig))
            training.append((r, h == "gather"))
            q = load_yaml(params)["design"]["sleeve"]["connect_ruffle"]["v"]
            if h == "gather":
                for method, (scale, offset) in OPERATIONS.items():
                    val = 1 + scale * (q - 1) + offset
                    native, _ = measure(native_spec(gid, f, val))
                    discrepancy = abs(native - (1 + scale * (r - 1) + offset))
                    errors[method] = max(errors[method], discrepancy)
                    rows.append(
                        {"rank": n, "operation": method, "residual": discrepancy}
                    )
    if len(training) != 64 or len(rows) != 128:
        raise ValueError("Incomplete independent calibration")
    save(a.out / "training_residuals.csv", rows)
    record_json(
        a.out / "calibration.json",
        {
            "training": training,
            "train_ids": sorted(training_ids),
            "error": errors,
            "registry": digest(a.training / "registration.json"),
            "code": digest(Path(__file__)),
            "codec": digest(Path(__file__).with_name("sleeve_amount_list_code.py")),
        },
    )


def run(a):
    cal = read(a.out / "calibration.json")
    if cal["registry"] != digest(a.training / "registration.json") or cal[
        "codec"
    ] != digest(Path(__file__).with_name("sleeve_amount_list_code.py")):
        raise ValueError("Changed calibrated channel")
    proto = read(a.frozen / "protocol.json")
    if proto["source"] != digest(a.study / "registration.json"):
        raise ValueError("Changed test window")
    receipts = {
        (r["rank"], r["history"]): r
        for r in proto["cases"].values()
        if r["condition"] == "substituted"
    }

    @lru_cache(None)
    def books(bits):
        book = huffman(cal["training"], bits)
        return book, {s: i for i, s in book.items()}

    rows = []
    for n, h, c, _ in roster(a):
        if n > a.ranks:
            continue
        gid = c["gid"]
        f = a.dataset.joinpath(*gid.split("__"))
        sid = f.name
        src = f / (sid + "_specification.json")
        if sid in cal["train_ids"] or digest(src) != c["spec"]:
            raise ValueError("Training/test overlap or changed source")
        source = encoded(src, h == "gather")
        original = read(src)
        rr = receipts[n, h]
        path = Path(rr["receipt"])
        if digest(path) != rr["paper_digest"]:
            raise ValueError("Changed registered swap")
        docs = [("published", original), ("substituted", read(path))]
        q = c["truth"]
        if h == "gather":
            for key, val in (
                ("same_revision", q),
                ("half_excess", 1 + (q - 1) / 2),
                ("half_headroom", (q + 1.2) / 2),
                ("three_quarters", 1 + 0.75 * (q - 1)),
            ):
                docs.append((key, native_spec(gid, f, val)))
        source_ratio, _ = measure(original)
        for name, doc in docs:
            y, bits = measure(doc)
            possible = candidates(y, bits, cal["error"])
            value = int(source, 2) if source else None
            ok = source is not None and len(source) == bits
            if ok and value != amount_code(source_ratio, h == "gather", bits):
                raise ValueError("Archive decoder disagrees with registered quantizer")

            outcomes = []
            for k in (1, 2):
                for mode in ("semantic", "high", "low"):
                    z, ask, used = (
                        send(value, bits, k, mode, possible)
                        if ok
                        else (None, None, None)
                    )
                    if ok and value in possible and z != value:
                        raise AssertionError("Conditional reconstruction failed")
                    outcomes.append((mode + str(k), z, ask, used))
            book, inv = books(bits)
            word = book[value] if ok else None
            outcomes.append(
                (
                    "static_huffman",
                    inv[word] if ok else None,
                    0,
                    len(word) if ok else None,
                )
            )
            outcomes.append(("full", value, 0, bits if ok else None))
            for method, z, ask, used in outcomes:
                rows.append(
                    {
                        "rank": n,
                        "history": h,
                        "condition": name,
                        "method": method,
                        "width": bits,
                        "supported": int(ok),
                        "source_code": value,
                        "received_ratio": y,
                        "count": len(possible),
                        "truth_in_list": int(value in possible) if ok else None,
                        "decoded": z,
                        "ask": ask,
                        "bits": used,
                        "exact": int(ok and value == z),
                        "class_correct": int(ok and (z != 0) == (h == "gather")),
                    }
                )
    if len(rows) != 64 * a.ranks:
        raise ValueError("Incomplete source list trial")
    save(a.out / f"scores{a.ranks}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate", "test"))
    for k in ("dataset", "study", "frozen", "training", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--ranks", choices=(2, 41), type=int, default=41)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (calibrate if a.stage == "calibrate" else run)(a)
