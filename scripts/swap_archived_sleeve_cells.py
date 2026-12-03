"""Evaluate all eight stored messages on the same received papers for a matched-symbol control."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from archived_sleeve_ratio import bounds, decode, encode, joins, repair
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import passes_cut

from sewable.core.pattern import load_garmentcode


def run(a):
    with a.replay.open(newline="") as f:
        replay = {(r["block"], int(r["rank"]), r["view"]): r for r in csv.DictReader(f)}
    if a.official:
        meta = a.study / "registration.json"
        roster = [
            ("official", n, c["gid"]) for n, c in enumerate(read(meta)["cases"], 1)
        ]
        views = ("released", "native_intact", "excess", "equalized")
    else:
        meta = a.study / "protocol.json"
        roster = [
            (c["block"], c["rank"], c["gid"]) for c in read(meta)["cases"].values()
        ]
        views = ("archived", "redraft", "received", "equalized")
    if len(replay) != 4 * len(roster) or len(roster) != (24 if a.official else 43):
        raise ValueError("Incomplete verified evaluations")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "roster": digest(meta),
            "replay": digest(a.replay),
            "code": digest(Path(__file__)),
            "tool": digest(Path(__file__).with_name("archived_sleeve_ratio.py")),
            "messages": 8,
        },
    )
    sig = digest(a.out / "protocol.json")
    rows = []
    for block, n, gid in roster:
        dest = a.out / f"{block}_{n}.json"
        if not dest.exists():
            folder = a.dataset.joinpath(*gid.split("__"))
            sid = folder.name
            src = folder / (sid + "_specification.json")
            symbol = encode(src)
            arm = (
                10
                * yaml.safe_load(
                    (folder / (sid + "_body_measurements.yaml")).read_text()
                )["body"]["arm_length"]
            )
            truth = yaml.safe_load(
                (folder / (sid + "_design_params.yaml")).read_text()
            )["design"]["sleeve"]["connect_ruffle"]["v"]
            actual = load_garmentcode(read(src))
            future = load_garmentcode(native_spec(gid, folder, truth * 1.1))
            case = []
            for view, factor in zip(views, ("published", None, 1.2, 1.0), strict=True):
                ref = replay[block, n, view]
                if int(ref["symbol"]) != symbol:
                    raise ValueError("Archived code changed")
                with TemporaryDirectory(dir=a.out) as tmp:
                    w = Path(tmp)
                    incoming = src
                    if factor != "published":
                        incoming = w / "received.json"
                        incoming.write_text(
                            json.dumps(native_spec(gid, folder, factor))
                        )
                    cut = load_garmentcode(read(incoming))
                    _, roles = joins(cut)
                    lengths = [
                        (cut.edge(s).length(), cut.edge(t).length())
                        for s, t in roles.values()
                    ]
                    cache = {}
                    for borrowed in range(8):
                        q = decode(bounds(3), borrowed, lengths)
                        if q not in cache:
                            with TemporaryDirectory(dir=w) as td:
                                output = Path(td) / "cut.json"
                                if repair(incoming, borrowed, arm, output) != q:
                                    raise ValueError("Decoder action changed")
                                edited = Path(td) / "edit.json"
                                edit_file(output, edited, arm, 1.1)
                                cache[q] = (
                                    passes_cut(read(output), actual),
                                    passes_cut(read(edited), future),
                                )
                        first, second = cache[q]
                        if borrowed == symbol and (first, second) != (
                            int(ref["repair"]),
                            int(ref["edit"]),
                        ):
                            raise ValueError("Matched-message grade failed replay")
                        case.append(
                            {
                                "block": block,
                                "rank": n,
                                "view": view,
                                "symbol": symbol,
                                "borrowed": borrowed,
                                "kept": int(q is None),
                                "repair": first,
                                "edit": second,
                                "joint": first * second,
                            }
                        )
            record_json(dest, {"protocol": sig, "rows": case})
        saved = read(dest)
        if saved["protocol"] != sig or len(saved["rows"]) != 32:
            raise ValueError("Unexpected cached result")
        rows.extend(saved["rows"])
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "replay", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--official", action="store_true")
    run(p.parse_args())
