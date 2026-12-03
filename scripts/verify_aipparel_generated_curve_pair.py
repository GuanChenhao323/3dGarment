"""Compare seeded, actually generated patterns for a verified missing source-curve signal."""

import argparse
import hashlib
import json
from pathlib import Path

from edit_matched_cap_intents import read
from prepare_recovered_drapes import record_json
from test_shared_sleeve_reach_families import save


def prepare(a):
    full = read(a.audit / "preflight.json")["rows"]
    queries = read(a.audit / "inference.json")
    assert len(full) == len(queries) == 48
    selected = []
    inputs = []
    for h in ("gather", "plain"):
        per = {
            r["mode"]: (r, q)
            for r, q in zip(full, queries, strict=True)
            if r["rank"] == 1 and r["history"] == h
        }
        orig, _ = per["intact"]
        alt, _ = per["changed_handle"]
        if (
            orig["evaluate_arguments"] != alt["evaluate_arguments"]
            or orig["curve_parameters"] == alt["curve_parameters"]
        ):
            raise ValueError("Unverified input contrast")
        for mode in ("intact", "repeat", "changed_handle"):
            row, query = per["intact" if mode == "repeat" else mode]
            inputs.append(query)
            selected.append(row | {"mode": mode})
    record_json(a.out / "inference.json", inputs)
    record_json(
        a.out / "preflight.json", {"eligible": 6, "prepared": 6, "rows": selected}
    )


def canonical_cut(path):
    doc = read(path)
    p = doc["pattern"]
    # Values and list orders are preserved; JSON key ordering and whitespace are ignored.
    return hashlib.sha256(
        json.dumps(
            {
                "panels": p["panels"],
                "stitches": p["stitches"],
                "properties": doc["properties"],
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def compare(a):
    generated = read(a.generated / "pilot_outputs.json")
    assert generated["revision"] == "c08e08923c638fd0cf9721d1e937cf5d2ac86933"
    records = generated["rows"]
    assert len(records) == 6
    rows = []
    for h in ("gather", "plain"):
        per = {r["mode"]: r for r in records if r["history"] == h}
        cuts = {}
        for mode in ("intact", "repeat", "changed_handle"):
            paths = per[mode]["predicted_specifications"]
            cuts[mode] = (
                canonical_cut(a.generated / paths[0]) if len(paths) == 1 else None
            )
        rows.append(
            {
                "history": h,
                "rank": 1,
                "complete": int(all(cuts.values())),
                "repeat_equal": int(
                    cuts["intact"] is not None and cuts["intact"] == cuts["repeat"]
                ),
                "changed_equal": int(
                    cuts["intact"] is not None
                    and cuts["intact"] == cuts["changed_handle"]
                ),
            }
        )
    save(a.out / "generated_contrasts.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "compare"))
    p.add_argument("audit", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--generated", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (prepare if a.stage == "prepare" else compare)(a)
