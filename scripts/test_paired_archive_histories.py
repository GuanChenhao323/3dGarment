"""Hold both receipts fixed while changing the source history on a prospective sleeve cohort."""

import argparse
import json
from bisect import bisect_right
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from archived_sleeve_ratio import bounds, decode, joins
from bound_pattern_contour_distance import contour_bounds
from compare_sleeve_endpoint_codebooks import decision, tolerance_grid
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import passes_cut
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode


def lengths(p):
    _, roles = joins(p)
    return [(p.edge(s).length(), p.edge(t).length()) for s, t in roles.values()]


def gate(q, observed):
    return None if all(abs(s - q * t) <= 3 for s, t in observed) else q


def score_case(case, rank, dataset, work, rate_controls=False):
    gid = case["gid"]
    folder = dataset.joinpath(*gid.split("__"))
    stem = folder.name
    if any(
        digest(folder / (stem + end)) != case[k]
        for k, end in (
            ("design", "_design_params.yaml"),
            ("spec", "_specification.json"),
        )
    ):
        raise ValueError("Different registered design")
    arm = (
        10
        * yaml.safe_load((folder / (stem + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    truths = {"plain": 1.0, "gather": case["truth"]}
    docs = {h: native_spec(gid, folder, q) for h, q in truths.items()}
    targets = {h: load_garmentcode(doc) for h, doc in docs.items()}
    futures = {
        h: load_garmentcode(native_spec(gid, folder, 1.1 * q))
        for h, q in truths.items()
    }
    separations = {}
    if rate_controls:
        separations = {
            "source_separation_lower_mm": contour_bounds(
                targets["plain"], targets["gather"]
            )["low"],
            "future_separation_lower_mm": contour_bounds(
                futures["plain"], futures["gather"]
            )["low"],
        }
    rows = []
    for received, inc in docs.items():
        path = work / (received + ".json")
        path.write_text(json.dumps(inc))
        observed = lengths(targets[received])
        rx_edges, rx_levels = tolerance_grid(max(t for _, t in observed))
        cache = {}
        for source, truth in truths.items():
            alt = "gather" if source == "plain" else "plain"
            archive = ratio(canonical(targets[source]))
            tx_edges, _ = tolerance_grid(max(t for _, t in lengths(targets[source])))
            code = min(7, bisect_right(tx_edges, archive) - 1)
            q = None if decode(rx_edges, code, observed) is None else rx_levels[code]
            policies = {
                "keep": (-1, None),
                "equalize": (-1, gate(1, observed)),
                "supplied": (-1, gate(truth, observed)),
                "midpoint": decision(archive, observed, False),
                "endpoints": decision(archive, observed, True),
                "length_conditioned": (code, q),
            }
            if rate_controls:
                plain = gate(1.0, observed)
                flag_action = (
                    plain
                    if source == "plain"
                    else (gate(1.1, observed) if plain is None else None)
                )
                policies = {
                    "keep": (-1, None),
                    "source_type": (int(source == "gather"), flag_action),
                }
                for bits in (1, 2):
                    cells = bounds(bits)
                    symbol = min(2**bits - 1, bisect_right(cells, archive) - 1)
                    policies[f"uniform{bits}"] = symbol, decode(cells, symbol, observed)
            for m, (symbol, action) in policies.items():
                if action not in cache:
                    cut = path
                    if action is not None:
                        cut = work / f"{received}_cut{len(cache)}.json"
                        edit_file(
                            path, cut, arm, action, absolute=True, program_bounds=True
                        )
                    nxt = work / f"{received}_next{len(cache)}.json"
                    edit_file(cut, nxt, arm, 1.1)
                    first, second = read(cut), read(nxt)
                    cache[action] = {
                        h: (
                            passes_cut(first, targets[h]),
                            passes_cut(second, futures[h]),
                        )
                        for h in truths
                    }
                a, b = cache[action][source]
                c, d = cache[action][alt]
                rows.append(
                    {
                        "rank": rank,
                        **separations,
                        "receipt": received,
                        "history": source,
                        "method": m,
                        "symbol": symbol,
                        "action_q": action,
                        "kept": int(action is None),
                        "repair": a,
                        "edit": b,
                        "joint": a * b,
                        "alternate_repair": c,
                        "alternate_edit": d,
                    }
                )
    return rows


def run(a):
    reg = a.study / "registration.json"
    meta = read(reg)
    cases = meta["cases"]
    if not 0 < len(cases) <= 24 or meta["start_after"] < 946:
        raise ValueError("Wrong prospective roster")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "registration": digest(reg),
            "scorer": digest(Path(__file__)),
            "codebook": digest(
                Path(__file__).with_name("compare_sleeve_endpoint_codebooks.py")
            ),
            "n": len(cases),
            "rate_controls": a.rate_controls,
            "future": 1.1,
            "primary": "both repairs and continuations on both common receipts under both histories",
        },
    )
    sig = digest(a.out / "protocol.json")
    rows = []
    for n, c in enumerate(cases, 1):
        dest = a.out / f"rank{n}.json"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as td:
                result = score_case(c, n, a.dataset, Path(td), a.rate_controls)
            record_json(dest, {"protocol": sig, "rows": result})
        data = read(dest)
        if data["protocol"] != sig or len(data["rows"]) != (
            16 if a.rate_controls else 24
        ):
            raise ValueError("Unexpected case result")
        rows.extend(data["rows"])
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("dataset", "study", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--rate-controls", action="store_true")
    run(p.parse_args())
