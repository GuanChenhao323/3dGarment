"""Exercise the archived-message interface and grade each of its two CAD stages on both histories."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from adaptive_sleeve_handoff import arcs, continue_edit, pack, restore, width
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import passes_cut

from sewable.core.pattern import load_garmentcode


def case_rows(c, n, dat, work):
    gid = c["gid"]
    folder = dat.joinpath(*gid.split("__"))
    stem = folder.name
    if any(
        digest(folder / (stem + ext)) != c[k]
        for ext, k in (
            ("_design_params.yaml", "design"),
            ("_specification.json", "spec"),
        )
    ):
        raise ValueError("Registered design changed")
    arm = (
        10
        * yaml.safe_load((folder / (stem + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    paths = {}
    targets = {}
    future = {}
    symbols = {}
    rows = []
    for hist, q in (("plain", 1.0), ("gather", c["truth"])):
        path = work / (hist + ".json")
        doc = native_spec(gid, folder, q)
        path.write_text(json.dumps(doc))
        paths[hist] = path
        targets[hist] = load_garmentcode(doc)
        future[hist] = load_garmentcode(native_spec(gid, folder, 1.1 * q))
        try:
            symbols[hist] = pack(path)
        except ValueError as ex:
            if "cannot be represented" not in str(ex):
                raise
            symbols[hist] = None
    for receipt, inc in paths.items():
        rx = width(arcs(targets[receipt]))
        cache = {}
        for source, message in symbols.items():
            alt = "plain" if source == "gather" else "gather"
            supported = message is not None and rx == len(message)
            for consistent in (False, True):
                key = (consistent, message)
                if supported and key not in cache:
                    cut = work / f"{receipt}_{len(cache)}cut.json"
                    action = restore(inc, message, arm, cut, consistent=consistent)
                    if action is None and cut.read_bytes() != inc.read_bytes():
                        raise ValueError("Keep changed the incoming file")
                    current = read(cut)
                    stages = {}
                    for protection in (False, True):
                        nxt = work / f"{receipt}_{len(cache)}_{int(protection)}.json"
                        changed = continue_edit(cut, arm, nxt, protect=protection)
                        nxtdoc = read(nxt)
                        stages[protection] = (
                            changed,
                            {
                                h: (
                                    passes_cut(current, targets[h]),
                                    passes_cut(nxtdoc, future[h]),
                                )
                                for h in paths
                            },
                        )
                    cache[key] = (int(action is None), stages)
                for protection in (False, True):
                    kept = changed = rep = edit = wrong = 0
                    if supported:
                        kept, stages = cache[key]
                        changed, grades = stages[protection]
                        rep, edit = grades[source]
                        wrong = grades[alt][0] * grades[alt][1]
                    rows.append(
                        {
                            "rank": n,
                            "history": source,
                            "receipt": receipt,
                            "source_bits": len(message) if message else "",
                            "receiver_bits": rx,
                            "supported": int(supported),
                            "consistent": int(consistent),
                            "protected": int(protection),
                            "kept": kept,
                            "changed_segments": changed,
                            "repair": rep,
                            "edit": edit,
                            "joint": rep * edit,
                            "opposite_joint": wrong,
                        }
                    )
    return rows


def run(a):
    reg = a.study / "registration.json"
    cases = read(reg)["cases"]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "study": digest(reg),
            "scorer": digest(Path(__file__)),
            "implementation": digest(
                Path(__file__).with_name("adaptive_sleeve_handoff.py")
            ),
            "n": len(cases),
        },
    )
    sig = digest(a.out / "protocol.json")
    rows = []
    for n, c in enumerate(cases, 1):
        dest = a.out / f"rank{n}.json"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as td:
                results = case_rows(c, n, a.dataset, Path(td))
            record_json(dest, {"protocol": sig, "rows": results})
        saved = read(dest)
        if saved["protocol"] != sig or len(saved["rows"]) != 16:
            raise ValueError("Wrong handoff cache")
        rows.extend(saved["rows"])
    if a.replay:
        with a.replay.open(newline="") as f:
            base = {
                (int(r["rank"]), r["history"], r["receipt"]): int(r["joint"])
                for r in csv.DictReader(f)
            }
        plain = {
            (r["rank"], r["history"], r["receipt"]): r["joint"]
            for r in rows
            if not r["consistent"] and not r["protected"]
        }
        if base != plain:
            raise ValueError("End-to-end baseline differs from frozen outputs")
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "study", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--replay", type=Path)
    run(p.parse_args())
