"""Run released panel estimators on parity-checked validation views."""

import argparse
import hashlib
import json
from pathlib import Path

import learn_named_seam_context as named
import torch
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import view_identity
from prepare_recovered_drapes import record_json


def export(a):
    torch.set_num_threads(1)
    ids = set(json.loads(a.roster.read_text())["ids"])
    frozen = selected_rows(a.parity_records, None, ids)
    checked_fit = None
    if a.external:
        roster, fit, manifest = map(Path, a.external)
        target_ids = set(json.loads(roster.read_text())["ids"])
        target = selected_rows(a.records, None, target_ids)
        checked_fit = json.loads(fit.read_text())
        if (
            len(target_ids) != 500
            or view_identity(target) != json.loads(manifest.read_text())
            or any(r["split"] != "val" for r in target.values())
            or {r["design_id"] for r in target.values()}
            & {r["design_id"] for r in frozen.values()}
        ):
            raise ValueError("Invalid independent validation cohort")
    else:
        target = selected_rows(a.records, None, ids)
    if not a.external and any(
        target[k]["split"] != "val" or target[k]["design_id"] != r["design_id"]
        for k, r in frozen.items()
    ):
        raise ValueError("Requested view is not from the same validation designs")
    a.out.mkdir(exist_ok=True, parents=True)
    source = Path(named.__file__).parent
    code = [
        hashlib.sha256((source / k).read_bytes()).hexdigest()
        for k in (
            "learn_named_seam_context.py",
            "learn_panel_seam_context.py",
            "train_paired_seam_invariance.py",
        )
    ]
    for mode in ("anonymous", "named_panels", "named_edges"):
        path = a.release / (mode + ".pt")
        state = torch.load(path, map_location="cpu", weights_only=True)
        proto = state["protocol"]
        if checked_fit and (
            checked_fit["training_sha256"],
            checked_fit["training_rows"],
            checked_fit["distinct_designs"],
        ) != (proto["train"], proto["training_rows"], proto["designs"]):
            raise ValueError(
                "External split was verified against a different training stream"
            )
        if (
            proto["mode"] != mode
            or proto["source"] != code
            or proto["torch"] != str(torch.__version__)
        ):
            raise ValueError("Incompatible estimator release")
        model = named.IdentifierModel(mode, len(proto["vocabulary"]))
        model.load_state_dict(state["weights"])
        model.eval()
        parity_prefix = a.release / (a.parity_view + "_" + mode)
        if json.loads(
            parity_prefix.with_name(parity_prefix.name + "_input.json").read_text()
        ) != view_identity(frozen):
            raise ValueError("Parity view does not match the release")
        released = selected_rows(parity_prefix.with_suffix(".jsonl"), None, ids)
        lines = []
        with torch.inference_mode():
            for rows, compare in ((frozen, True), (target, False)):
                for gid, row in rows.items():
                    cs = named.predict(
                        model, json.loads(row["geometry_text"]), proto["vocabulary"]
                    )
                    text = json.dumps({"constraints": cs})
                    if compare:
                        if released[gid]["text"] != text:
                            raise ValueError("Released prediction differs")
                    else:
                        lines.append(json.dumps({"id": gid, "text": text}) + "\n")
        dest = a.out / (mode + ".jsonl")
        content = "".join(lines).encode()
        if dest.exists() and dest.read_bytes() != content:
            raise ValueError("Conflicting exported predictions")
        if not dest.exists():
            dest.write_bytes(content)
        record_json(a.out / (mode + "_input.json"), view_identity(target))
        record_json(
            a.out / (mode + "_protocol.json"),
            {
                "weights": hashlib.sha256(path.read_bytes()).hexdigest(),
                "parity": view_identity(frozen),
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("release", "records", "parity-records", "roster", "out"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--parity-view", required=True)
    p.add_argument(
        "--external",
        nargs=3,
        metavar=("ROSTER", "VERIFIED_FIT", "VERIFIED_VIEW"),
        help="Independent designs already checked against the same complete training stream",
    )
    export(p.parse_args())
