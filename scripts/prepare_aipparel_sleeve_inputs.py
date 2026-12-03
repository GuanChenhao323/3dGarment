"""Prepare registered sleeve editing inputs for local AIpparel inference, keeping targets hidden."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
from adaptive_sleeve_handoff import arcs, width
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_external_sleeve_length_handoffs import replace_sleeve_geometry, source_code

from sewable.core.pattern import load_garmentcode


def run(a):
    registration = a.roster / "registration.json"
    reg = read(registration)
    if reg["protocol"] != digest(a.roster / "protocol.json") or not all(
        len(reg[k]) == 12 for k in ("cases", "published_plain")
    ):
        raise ValueError("Expected the complete registered official testing roster")
    split = read(a.snapshot / "garmentcodedata_datasplit.json")
    tests = set(split["test"])
    roster = {}
    for history, cases in (("plain", reg["published_plain"]), ("gather", reg["cases"])):
        for rank, c in enumerate(cases[: a.per_class], 1):
            parts = c["gid"].split("__")
            if "/".join(parts) not in tests or parts[-1] in roster:
                raise ValueError("Invalid official test member")
            q = 1.0 if history == "gather" else reg["cases"][rank - 1]["truth"]
            roster[parts[-1]] = (history, rank, c, q)
    db = duckdb.connect(config={"threads": 1})
    items = db.execute(
        "SELECT idx, edit_instruction, pattern FROM read_parquet(?) WHERE idx IN (SELECT unnest(?))",
        [str(a.snapshot / "gcd-mm.parquet"), list(roster)],
    ).fetchall()
    if len(items) != len(roster) or {x[0] for x in items} != set(roster):
        raise ValueError("Missing or duplicate external original")
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sid, instruction, raw in sorted(items, key=lambda x: roster[x[0]][:2]):
        if instruction != "Make the sleeves longer.":
            raise ValueError("Unexpected instruction")
        history, rank, c, q = roster[sid]
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        published = folder / (sid + "_specification.json")
        if (
            digest(published) != c["spec"]
            or digest(folder / (sid + "_design_params.yaml")) != c["design"]
        ):
            raise ValueError("Original changed")
        source = {
            "pattern": json.loads(raw),
            "properties": read(published)["properties"],
        }
        case = a.out / f"{history}{rank}"
        case.mkdir(exist_ok=True)
        src = case / "intact.json"
        record_json(src, source)
        receipt = replace_sleeve_geometry(source, native_spec(c["gid"], folder, q))
        modes = {"intact": src, "received": None, "archived": None}
        if receipt is not None:
            inc = case / "received.json"
            record_json(inc, receipt)
            modes["received"] = inc
            bits = source_code(src, history == "gather")
            if bits and len(bits) == width(arcs(load_garmentcode(receipt))):
                arm = (
                    10
                    * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"][
                        "arm_length"
                    ]
                )
                with TemporaryDirectory(dir=case) as temp:
                    result = Path(temp) / "repair.json"
                    repair(inc, bits, arm, result, consistent=False)
                    modes["archived"] = case / "archived.json"
                    record_json(modes["archived"], read(result))
        for mode, infile in modes.items():
            rows.append(
                {
                    "history": history,
                    "rank": rank,
                    "mode": mode,
                    "instruction": instruction,
                    "source_sha256": digest(infile) if infile else None,
                    "relative": str(infile.relative_to(a.out)) if infile else None,
                }
            )
    record_json(
        a.out / "input_manifest.json",
        {
            "registry": digest(registration),
            "script": digest(Path(__file__)),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("dataset", "snapshot", "roster", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--per-class", type=int, choices=(1, 12), default=1)
    run(p.parse_args())
