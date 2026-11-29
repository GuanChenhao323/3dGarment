"""Test which material point should anchor a sleeve when changing its fullness."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from anchor_cap_repairs import anchored, select_span_candidate
from attribute_repair_support import valid_seams
from compare_visible_repairs import pair
from edit_matched_cap_intents import decode, read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import native_draft, program_twins
from probe_program_cap_ambiguity import canonical
from score_repair_geometry import samples
from sewable.gen.schema import constraints_text
from transfer_sleeve_witnesses import cap_edges


def trial(row, old, decisions, dataset, extra_policies=None, *, chain=False, project=False, inverse=False):
    if inverse and not project:
        raise ValueError("Native inverse comparison requires the deployed projected editor")
    if project and not chain:
        raise ValueError("Neighbor projection requires the guarded chained editor")
    gid = row["id"]
    batch, name, sid = gid.split("__")
    bp = dataset / batch / name / sid / (sid + "_body_measurements.yaml")
    if digest(bp) != row["inputs"][1]:
        raise ValueError("Different body")
    arm = 10 * yaml.safe_load(bp.read_text())["body"]["arm_length"]
    plain, pg, gathered, gg, damaged = program_twins(row, dataset)
    caps = list(cap_edges(canonical(gathered)).values())
    keys = {pair(*k) for k in caps}
    raw, _ = decode(damaged)
    initial = samples(raw)
    policies = {
        "logistic": decisions["logistic"],
        "distance": decisions["distance"],
        "oracle": [1, 0],
    }
    if extra_policies:
        if policies.keys() & extra_policies.keys():
            raise ValueError("An additional decision policy shadows a frozen control")
        policies.update(extra_policies)
    cap_lengths = {
        keep: {s: 1.1 * raw.edge(s if keep else t).length() for s, t in caps}
        for keep in (True, False)
    }
    repair_targets = [(gathered, gg), (plain, pg)]
    edit_targets = [native_draft(row, dataset, f) for f in (1.2 * 1.1, 1.1)]
    refs = {}
    for task, pairs in (("repair", repair_targets), ("edit", edit_targets)):
        refs[task] = []
        for pat, graph in pairs:
            ref, g = decode(pat, constraints_text(pat, graph))
            pts = samples(ref)
            valid = valid_seams(ref, g)[0]
            if not keys.issubset(valid):
                raise ValueError("Unexpected failing reference seam")
            refs[task].append(
                (
                    ref,
                    g,
                    pts,
                    np.linalg.norm(initial - pts, axis=1) <= 1e-6,
                    valid,
                    valid_seams(raw, g)[0],
                )
            )
    result = {}
    candidates = {}
    for anchor, span in (
        ("baseline", None),
        ("upper", (None, False)),
        ("fraction", (arm, False)),
        ("cuff_fraction", (arm, True)),
        ("guarded", None),
        *(
            (("chain_cuff", (arm, True, True)), ("guarded_chain", None))
            if chain
            else ()
        ),
        *([("projected_chain", None)] if project else []),
        *([("inverse_anchor", None), ("guarded_inverse", None)] if inverse else []),
    ):
        if anchor == "inverse_anchor":
            from select_native_cap_anchor import recover_native_anchor

            variants = {
                task: {k: recover_native_anchor(raw, caps, pat) for k, pat in choices.items()}
                for task, choices in candidates["projected_chain"].items()
            }
            candidates[anchor] = variants
        elif anchor == "guarded_inverse":
            variants = {
                task: {k: select_span_candidate(raw, caps, [pat, candidates["projected_chain"][task][k]])
                       for k, pat in choices.items()}
                for task, choices in candidates["inverse_anchor"].items()
            }
        elif anchor == "projected_chain":
            from project_cap_neighbors import project_neighbors

            variants = {
                task: {k: project_neighbors(raw, pat, caps) for k, pat in choices.items()}
                for task, choices in candidates["guarded_chain"].items()
            }
            candidates[anchor] = variants
        elif anchor in ("guarded", "guarded_chain"):
            preferred = "chain_cuff" if anchor == "guarded_chain" else "cuff_fraction"
            variants = {
                task: {
                    k: select_span_candidate(
                        raw,
                        caps,
                        [
                            candidates[n][task][k]
                            for n in (preferred, "upper", "baseline")
                        ],
                    )
                    for k in (True, False)
                }
                for task in ("repair", "edit")
            }
            candidates[anchor] = variants
        else:
            variants = {
                "repair": {
                    True: raw,
                    False: anchored(raw, caps, True, True, span=span),
                },
                "edit": {
                    k: anchored(raw, caps, True, True, span=span, target_lengths=v)
                    for k, v in cap_lengths.items()
                },
            }
            candidates[anchor] = variants
        measurements = {}
        for task in refs:
            for i, (ref, g, pts, steady, expected, before) in enumerate(refs[task]):
                for keep, pat in variants[task].items():
                    valid = valid_seams(pat, g)[0]
                    xyz = samples(pat)
                    move = np.linalg.norm(xyz - initial, axis=1)
                    bad = int((move[steady] > 1).sum())
                    mae = float(np.linalg.norm(xyz - pts, axis=1).mean())
                    if task == "repair":
                        lost = len(before - valid)
                        complete = (
                            move.max() <= 1e-6
                            if i == 0
                            else keys.issubset(valid)
                            and not (keys & before)
                            and not lost
                            and not bad
                        )
                    else:
                        lost = len(expected - keys - valid)
                        hit = all(
                            abs(pat.edge(s).length() - ref.edge(s).length()) <= 3
                            for s, _ in caps
                        )
                        complete = hit and not lost and not bad
                        if anchor == "baseline":
                            saved = old["histories"][("gather", "error")[i]][
                                "observed_ratio" if keep else "equal"
                            ]
                            if not np.isclose(
                                mae, saved["boundary_mae_mm"], atol=1e-7, rtol=0
                            ) or (bad, lost, hit) != (
                                saved["unchanged_moved"],
                                saved["other_missing"],
                                saved["target_all_3mm"],
                            ):
                                raise ValueError("Archived CAD edit failed to replay")
                    measurements[task, i, keep] = (bool(complete), lost, bad, mae)
        for method, classes in policies.items():
            r = {}
            for task in refs:
                pos, neg = [
                    measurements[task, i, bool(k)] for i, k in enumerate(classes)
                ]
                r[task] = int(pos[0] and neg[0])
                r[task + "_lost"] = pos[1] + neg[1]
                r[task + "_unchanged_samples_moved"] = pos[2] + neg[2]
                r[task + "_mean_mm"] = (pos[3] + neg[3]) / 2
            r["joint"] = r["repair"] * r["edit"]
            result[method + "/" + anchor] = r
    return result


def run(a):
    p = read(a.decisions)
    e = read(a.edits / "protocol.json")
    joined = read(a.edits / "paired_tasks.json")
    if (
        p["cohort"] != digest(a.cohort / "summary.json")
        or p["placement"] != e["decisions"]
        or joined["edits"] != digest(a.edits / "summary.json")
    ):
        raise ValueError("Mismatched cohort")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "anchor": digest(Path(__file__).with_name("anchor_cap_repairs.py")),
            "decisions": digest(a.decisions),
            "joined": digest(a.edits / "paired_tasks.json"),
            "chained_cuff": a.chain,
            "primary": "fraction of remaining arm length including attached cuff depth; midpoint anchors as baseline, upper-only and fraction without cuff as controls",
        },
    )
    totals = {}
    for gid, replay in joined["methods"]["placement"]["cases"].items():
        f = gid.split("__")[-1] + ".json"
        path = a.out / f
        if not path.exists():
            rows = trial(
                read(a.cohort / f),
                read(a.edits / f),
                p["rows"][gid]["decisions"],
                a.dataset,
                chain=a.chain,
            )
            record_json(path, {"id": gid, "methods": rows})
        r = read(path)
        if r["id"] != gid or any(
            r["methods"]["logistic/baseline"][task] != replay[task]
            for task in ("repair", "edit")
        ):
            raise ValueError("Published joint trial changed")
        for k, v in r["methods"].items():
            totals.setdefault(k, Counter()).update(v)
    n = len(joined["methods"]["placement"]["cases"])
    for v in totals.values():
        for k in ("repair_mean_mm", "edit_mean_mm"):
            v[k] /= n
    record_json(a.out / "summary.json", {"eligible": n, "methods": totals})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chain", action="store_true")
    for k in ("decisions", "edits", "cohort", "dataset", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
