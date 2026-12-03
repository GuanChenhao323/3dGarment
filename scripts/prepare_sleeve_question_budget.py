"""Register unused native/MM holdouts and present only receipt features to a question allocator."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from adaptive_sleeve_handoff import arcs, width
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from sleeve_source_seam_measurements import calibrated_class
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def register(a):
    nativefile = (
        a.dataset.parent
        / "GarmentCodeData_v2_official_train_valid_test_data_split.json"
    )
    spfile = a.snapshot / "garmentcodedata_datasplit.json"
    native = read(nativefile)
    mm = read(spfile)
    hold = set(native["test"] + native["validation"])
    train_ids = {Path(x).name for x in native["training"]}
    count = Counter(Path(x).name for per in mm.values() for x in per)
    banned = set()
    for folder in (a.window, a.first, a.second):
        r = read(folder / "registration.json")
        banned.update(
            v["gid"].split("__")[-1] for v in r["cases"] + r["published_plain"]
        )
    photo = read(a.photo / "registration.json")
    banned.update(
        v["gid"].split("__")[-1]
        for s in ("training", "test")
        for g in photo[s].values()
        for v in g
    )
    candidates = [
        s
        for s in mm["test"]
        if s in hold
        and Path(s).name not in train_ids | banned
        and count[Path(s).name] == 1
        and s.split("/")[1] == "default_body"
    ]
    cases = {"plain": [], "gather": []}
    tallies = Counter()
    for relative in sorted(
        candidates,
        key=lambda s: hashlib.sha256(("query-type-v1/" + s).encode()).digest(),
    ):
        tallies["screened"] += 1
        batch, _, sid = relative.split("/")
        gid = relative.replace("/", "__")
        file = (
            a.harvest / ("harvest_b" + batch.split("_")[-1]) / (gid + ".pattern.json")
        )
        if not file.is_file():
            continue
        cached = read(file)
        d = cached["meta"]["design"]
        q = float(d["sleeve"]["connect_ruffle"]["v"])
        if d["left"]["enable_asym"]["v"] or not 1 <= q <= 1.2:
            continue
        h = "gather" if q > 1 else "plain"
        if len(cases[h]) == 12:
            continue
        panels = cached["panels"]
        names = {p["name"] for p in panels} if isinstance(panels, list) else set(panels)
        if (
            not {s + "_sleeve_" + t for s in ("left", "right") for t in ("f", "b")}
            <= names
        ):
            continue
        folder = a.dataset / relative
        src = folder / (sid + "_specification.json")
        params = folder / (sid + "_design_params.yaml")
        try:
            if len(arcs(load_garmentcode(read(src)))) != 4:
                continue
        except (KeyError, IndexError, ValueError, FileNotFoundError):
            tallies["unavailable"] += 1
            continue
        orig = load_yaml(params)["design"]
        if (
            orig["left"]["enable_asym"]["v"]
            or float(orig["sleeve"]["connect_ruffle"]["v"]) != q
        ):
            raise ValueError("Inconsistent program registration")
        cases[h].append(
            {"gid": gid, "truth": q, "spec": digest(src), "design": digest(params)}
        )
        if min(map(len, cases.values())) == 12:
            break
    pairs = min(map(len, cases.values()))
    if not pairs:
        raise ValueError("No eligible pairs")
    record_json(
        a.out / "registration.json",
        {
            "candidates": len(candidates),
            "screen": dict(tallies),
            "available": {k: len(v) for k, v in cases.items()},
            "cases": cases["gather"][:pairs],
            "published_plain": cases["plain"][:pairs],
            "native_split": digest(nativefile),
            "mm_split": digest(spfile),
            "excluded": [
                digest(p / "registration.json")
                for p in (a.window, a.first, a.second, a.photo)
            ],
            "code": digest(Path(__file__)),
        },
    )


def roster(reg):
    for n, (g, p) in enumerate(
        zip(reg["cases"], reg["published_plain"], strict=True), 1
    ):
        yield n, "gather", g, 1.0
        yield n, "plain", p, g["truth"]


def prepare(a):
    registry = read(a.out / "registration.json")
    rows = []
    hidden = []
    reusable = {}
    if a.base_receipts:
        if digest(a.base_receipts / "registration.json") != digest(
            a.out / "registration.json"
        ):
            raise ValueError("Different base cohort")
        for row in read(a.base_receipts / "pairing_private.json"):
            if row["history"] == "plain" and row["condition"] == "substituted":
                path = Path(row["file"])
                if digest(path) != row["receipt"]:
                    raise ValueError("Changed base receipt")
                reusable[row["rank"]] = path
    record_json(
        a.out / "preparation.json",
        {
            "registry": digest(a.out / "registration.json"),
            "gather_damage": a.gather_damage,
            "code": digest(Path(__file__)),
        },
    )
    for n, h, c, sub in roster(registry):
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        sid = folder.name
        source = folder / (sid + "_specification.json")
        if digest(source) != c["spec"]:
            raise ValueError("Changed source")
        swap = a.out / f"receipt_{n}_{h}.json"
        if h == "gather" and a.gather_damage == "half_excess":
            sub = 1 + (c["truth"] - 1) / 2
        if h == "gather" and a.gather_damage == "half_headroom":
            sub = (c["truth"] + 1.2) / 2
        if h == "plain" and n in reusable:
            swap = reusable[n]
        else:
            record_json(swap, native_spec(c["gid"], folder, sub))
        for cond, path in (("intact", source), ("substituted", swap)):
            p = load_garmentcode(read(path))
            key = digest(path)
            rows.append(
                {
                    "receipt": key,
                    "ruler": int(calibrated_class(p, 0.1)),
                    "width": width(arcs(p)),
                }
            )
            hidden.append(
                {
                    "receipt": key,
                    "file": str(path),
                    "rank": n,
                    "history": h,
                    "condition": cond,
                }
            )
    if len({r["receipt"] for r in rows}) != len(rows):
        raise ValueError("Non-unique receipt hash")
    save(a.out / "observed.csv", sorted(rows, key=lambda r: r["receipt"]))
    record_json(a.out / "pairing_private.json", hidden)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", "prepare"))
    for name in (
        "dataset",
        "snapshot",
        "harvest",
        "window",
        "first",
        "second",
        "photo",
        "out",
    ):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--gather-damage",
        choices=("flatten", "half_excess", "half_headroom"),
        default="flatten",
    )
    p.add_argument("--base-receipts", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (register if a.stage == "register" else prepare)(a)
