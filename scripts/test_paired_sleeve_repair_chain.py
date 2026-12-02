"""Keep the source query, first repair and material partition paired on the same garment."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from redistribute_sleeve_cap_segments import redistribute
from resolve_plain_sleeve_reach import bounds_score, right_front, table
from sewable.core.pattern import load_garmentcode
from test_shared_sleeve_reach_families import save
from test_sleeve_cap_partition import secondary_mismatches


def score(a):
    reg = a.study / "registration.json"
    evidence = a.study / "test_scores.csv"
    preds = {int(r["rank"]): r for r in table(evidence) if r["rule"] == "diagonal"}
    cset = read(reg)["cases"]
    a.output.mkdir(parents=True, exist_ok=True)
    stamp = dict(
        reg=digest(reg),
        scores=digest(evidence),
        code=digest(Path(__file__)),
        mode=a.mode,
        funcs={
            f: digest(Path(__file__).with_name(f + ".py"))
            for f in (
                "edit_received_sleeve_fullness",
                "redistribute_sleeve_cap_segments",
                "fit_whole_sleeve_opening",
            )
        },
    )
    record_json(a.output / "protocol.json", stamp)
    results = []
    for rank, c in enumerate(cset, 1):
        if a.mode == "diagnostic" and rank not in (12, 13, 14):
            continue
        dest = a.output / f"case_{rank}.json"
        if not dest.exists():
            if len(preds) != len(cset):
                raise ValueError("Missing frozen width estimates")
            folder = a.dataset.joinpath(*c["gid"].split("__"))
            sid = folder.name
            params = folder / (sid + "_design_params.yaml")
            released = folder / (sid + "_specification.json")
            if digest(params) != c["design"] or digest(released) != c["spec"]:
                raise ValueError("Changed registered garment")
            length = yaml.safe_load(params.read_text())["design"]["sleeve"]["length"][
                "v"
            ]
            arm = (
                10
                * yaml.safe_load(
                    (folder / (sid + "_body_measurements.yaml")).read_text()
                )["body"]["arm_length"]
            )
            truth = c["truth"]
            if a.mode == "diagnostic":
                state = read(a.study / "families_f5014ab" / f"case_{rank}.json")[
                    "summary"
                ]
                lo, hi = state["low"], state["high"]
                lengths = (lo, (lo + hi) / 2, hi)
            else:
                lengths = (length,)
            rows = []
            for setting, k in enumerate(lengths):

                def draft(f):
                    return native_spec(
                        c["gid"], folder, f, length_multiplier=k / length
                    )

                incoming = draft(1.2)
                target = load_garmentcode(
                    read(released) if a.mode == "natural" else draft(truth)
                )
                future = load_garmentcode(draft(truth * 1.1))
                obs = None
                for rule, q in (
                    (
                        "estimated",
                        float(preds[rank]["choice"]) if preds[rank]["choice"] else None,
                    ),
                    ("supplied", truth),
                ):
                    if q is None:
                        for query in (
                            "none",
                            "old_6mm",
                            "project_6mm",
                            "project_3mm",
                            "project_positive",
                        ):
                            for part in ("inherited", "protect_short"):
                                rows.append(
                                    dict(
                                        setting=setting,
                                        rule=rule,
                                        query=query,
                                        partition=part,
                                        available=0,
                                        span_mm=None,
                                        asked=0,
                                        repair=0,
                                        edit=0,
                                        joint=0,
                                        target_unequal=None,
                                        flattened=None,
                                    )
                                )
                        continue
                    with TemporaryDirectory(dir=a.output) as td:
                        w = Path(td)
                        src = w / "received.json"
                        src.write_text(json.dumps(incoming))
                        base = w / "baseline.json"
                        details = edit_file(
                            src, base, arm, q, absolute=True, program_bounds=True
                        )
                        width = max(
                            (
                                r["interval_mm"][1] - r["interval_mm"][0]
                                for r in details.values()
                                if r["clamped"]
                            ),
                            default=0,
                        )
                        actions = {}
                        for query, limit, proj in (
                            ("none", float("inf"), False),
                            ("old_6mm", 6.0, False),
                            ("project_6mm", 6.0, True),
                            ("project_3mm", 3.0, True),
                            ("project_positive", 1e-6, True),
                        ):
                            ask = width > limit
                            key = (ask, ask and proj)
                            if key not in actions:
                                first = src if q == 1.2 else base
                                if ask:
                                    if obs is None:
                                        obs = round(
                                            right_front(
                                                load_garmentcode(draft(1.0)), arm
                                            )[0]
                                        )
                                    first = w / (query + ".json")
                                    edit_file(
                                        src,
                                        first,
                                        arm,
                                        q,
                                        absolute=True,
                                        program_bounds=True,
                                        plain_reach_mm=obs,
                                        project_evidence=proj,
                                    )
                                nxt = w / (query + "_next.json")
                                edit_file(first, nxt, arm, 1.1)
                                raw = read(nxt)
                                prior = read(first)
                                fix = bounds_score(prior, target)[-1]
                                partitions = []
                                for part in ("inherited", "protect_short"):
                                    new = (
                                        raw
                                        if part == "inherited"
                                        else redistribute(
                                            raw, part, piecewise=True, prior=prior
                                        )[0]
                                    )
                                    edit = bounds_score(new, future)[-1]
                                    unequal, flat = secondary_mismatches(
                                        load_garmentcode(new), future
                                    )
                                    partitions.append(
                                        dict(
                                            partition=part,
                                            repair=fix,
                                            edit=edit,
                                            joint=fix * edit,
                                            target_unequal=unequal,
                                            flattened=flat,
                                        )
                                    )
                                actions[key] = partitions
                            rows.extend(
                                dict(
                                    setting=setting,
                                    rule=rule,
                                    query=query,
                                    span_mm=width,
                                    available=1,
                                    asked=int(ask),
                                    **v,
                                )
                                for v in actions[key]
                            )
                        if a.mode == "natural" and rule == "estimated":
                            row = actions[(False, False)][0]
                            if any(
                                row[n] != int(preds[rank][n])
                                for n in ("repair", "edit", "joint")
                            ):
                                raise ValueError(
                                    "Previously frozen full-chain baseline failed replay"
                                )
            record_json(dest, dict(**stamp, rows=rows))
        obj = read(dest)
        if any(obj[k] != v for k, v in stamp.items()):
            raise ValueError("Different chain protocol")
        results.extend(dict(rank=rank, ordinal=c["ordinal"], **r) for r in obj["rows"])
    save(a.output / "scores.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--mode", choices=("natural", "diagnostic"), required=True)
    score(p.parse_args())
