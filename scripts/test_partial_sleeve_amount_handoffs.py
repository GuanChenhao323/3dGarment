"""Test source-amount queries on within-class damage, with a same-version redraft control."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_sleeve_handoff import arcs, width
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from execute_published_sleeve_photo_decisions import encoded
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from semantic_sleeve_edit import emphasize
from sleeve_source_seam_measurements import calibrated_class
from test_published_sleeves_frozen_v2 import interpreted_messages
from test_selective_sleeve_edit import score_cut
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def policies(src, inc, raw):
    bits = width(arcs(raw))
    cls = calibrated_class(raw, 0.1)
    full = encoded(src, True)
    base = {k: v for k, _, v in interpreted_messages([], None, raw, True, bits)}[
        "bit_received_ratio"
    ]
    valid = full is not None and len(full) == bits

    def row(name, positive, msg, ask, k, cost, conflict=None):
        return {
            "method": name,
            "selected": int(positive),
            "message": msg,
            "ask": ask,
            "tag_bits": k,
            "numeric_bits": cost,
            "tag_mismatch": conflict,
            "source_code_available": int(valid),
            "amount_code_changed": int(base != full) if valid else None,
            "receipt_class": int(cls),
            "width": bits,
        }

    yield row("received_ruler", cls, encoded(inc, cls), 0, 0, 0)
    yield row("one_bit", True, base, 0, 0, 0)
    yield row("full_amount", True, full, 1, 0, bits if valid else None)
    yield row(
        "class_gate",
        True,
        base if cls else full,
        int(not cls),
        0,
        0 if cls else bits if valid else None,
    )
    for k in (1, 2):
        for end in ("high", "low"):
            # The complete nonzero source symbol is reconstructed on request.
            # A fixed-length tag is available at receipt without contacting the author.
            if not valid:
                yield row(f"{end}{k}", True, None, None, k, None)
                continue
            sl = slice(0, k) if end == "high" else slice(-k, None)
            mismatch = full[sl] != base[sl]
            ask = not cls or mismatch
            yield row(
                f"{end}{k}",
                True,
                full if ask else base,
                int(ask),
                k,
                k + int(ask) * (bits - k),
                int(mismatch),
            )


def grade(inc, pol, arm, ref, native, target, tmp):
    old, oldstate = score_cut(inc, ref, True)
    before_native = score_cut(inc, native, True)[0]
    cache = {}
    for item in pol:
        key = (item["selected"], item["message"])
        if key not in cache:
            flag, msg = key
            if msg is None or len(msg) != item["width"]:
                outcome = (0, 0, 0, 0, None)
            else:
                with TemporaryDirectory(dir=tmp) as d:
                    cut = Path(d) / "repaired.json"
                    edit = Path(d) / "edited.json"
                    repair(inc, msg, arm, cut, consistent=False)
                    emphasize(cut, arm, edit, bool(flag))
                    outcome = (
                        1,
                        score_cut(cut, ref, True)[0],
                        score_cut(cut, native, True)[0],
                        score_cut(edit, target, True)[0],
                        int(cut.read_bytes() == inc.read_bytes()),
                    )
            cache[key] = outcome
        supported, rp, nr, ed, kept = cache[key]
        yield {k: v for k, v in item.items() if k != "message"} | {
            "input_pass": old,
            "input_native_pass": before_native,
            "input_status": oldstate,
            "supported": supported,
            "repair": rp,
            "native_repair": nr,
            "edit": ed,
            "joint": rp * ed,
            "native_joint": nr * ed,
            "kept": kept,
        }


def case(n, c, a):
    f = a.dataset.joinpath(*c["gid"].split("__"))
    sid = f.name
    src = f / (sid + "_specification.json")
    design = f / (sid + "_design_params.yaml")
    if digest(src) != c["spec"] or digest(design) != c["design"]:
        raise ValueError("Registered inputs changed")
    q = c["truth"]
    if not 1 < q <= 1.20:
        raise ValueError("Registered factor outside experiment")
    arm = 10 * load_yaml(f / (sid + "_body_measurements.yaml"))["body"]["arm_length"]
    ref = load_garmentcode(read(src))
    exact = native_spec(c["gid"], f, q)
    native = load_garmentcode(exact)
    target = load_garmentcode(native_spec(c["gid"], f, min(1.20, q + 0.05)))
    rows = []
    with TemporaryDirectory(dir=a.out) as td:
        tmp = Path(td)
        for title, val in (
            ("published", q),
            ("same_revision", q),
            ("half_excess", 1 + (q - 1) / 2),
            ("half_headroom", (q + 1.2) / 2),
        ):
            inc = src
            if title != "published":
                inc = tmp / (title + ".json")
                doc = (
                    exact if title == "same_revision" else native_spec(c["gid"], f, val)
                )
                inc.write_text(json.dumps(doc))
            raw = load_garmentcode(read(inc))
            rows.extend(
                dict(
                    rank=n,
                    condition=title,
                    declared_factor=q,
                    received_program_factor=val,
                    **r,
                )
                for r in grade(
                    inc, policies(src, inc, raw), arm, ref, native, target, tmp
                )
            )
    return rows


def run(a):
    reg = a.window / "registration.json"
    items = read(reg)
    if len(items["cases"]) != 41 or items["start_after"] != 2699:
        raise ValueError("Different declared window")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(reg),
            "script": digest(Path(__file__)),
            "range": [1, 1.20],
            "anchor": "published original and exact-factor native redraft",
            "check_width": "both sides derive the same width or fail",
            "receipts": ["published", "same_revision", "half_excess", "half_headroom"],
        },
    )
    rows = []
    for n, c in enumerate(items["cases"][: a.ranks], 1):
        dest = a.out / f"case_{n:02d}.json"
        if not dest.exists():
            r = case(n, c, a)
            with TemporaryDirectory(dir=a.out) as td:
                p = Path(td) / "rows.json"
                p.write_text(json.dumps(r))
                os.replace(p, dest)
        r = read(dest)
        if len(r) != 4 * 8 or any(v["rank"] != n for v in r):
            raise ValueError("Incomplete case")
        rows.extend(r)
    save(a.out / f"scores{a.ranks}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "window", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--ranks", choices=(2, 41), type=int, default=41)
    run(p.parse_args())
