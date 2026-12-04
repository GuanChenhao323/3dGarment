"""Follow real official length predictions and designer messages into native assembly."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import igl
import numpy as np
from calibrate_external_sleeve_length import predict
from drape_adaptive_sleeve_handoff import curves
from drape_length_mark_sleeves import clean
from drape_transverse_sleeve_repair import read_tracks
from edit_matched_cap_intents import read
from edit_sleeve_from_generated_size import transfer_size
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_generated_aipparel_sleeves import mapped_outputs
from score_released_routed_seams import curve_distance
from sleeve_length_feedback import encode
from test_external_sleeve_length_handoffs import lengthen, measurements
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def hems(doc, arm):
    pat = load_garmentcode(doc)
    ms = measurements(pat, arm)
    roles = {}
    for k, (_, _, _, ends) in ms.items():
        panel = pat.panels[k]
        (i,) = [
            idx for idx, pair in enumerate(panel.endpoints) if set(pair) == set(ends)
        ]
        roles[k] = k, len(panel.edges) - 1 - i if panel.meta.get("reversed") else i
    return roles


def run(a):
    study = read(a.drapes / "protocol.json")
    ro = read(a.roster / "registration.json")
    root = a.generation
    manifest = read(root / "input/input_manifest.json")
    targets = read(root / "targets/registered.json")
    if not (
        digest(a.roster / "registration.json")
        == study["registry"]
        == manifest["registry"]
        == targets["registry"]
    ):
        raise ValueError("Unmatched garment registries")
    n = study["rank"] + int(a.next_in_roster)
    if not 1 <= n <= len(ro["cases"]):
        raise ValueError("No next design in the registered order")
    c = ro["cases"][n - 1]
    d = a.dataset.joinpath(*c["gid"].split("__"))
    sid = d.name
    measurements_file = d / (sid + "_body_measurements.yaml")
    if a.next_in_roster:
        previous = ro["cases"][study["rank"] - 1]["gid"]
        ref_dir = a.dataset.joinpath(*previous.split("__"))
        ref_file = ref_dir / (ref_dir.name + "_body_measurements.yaml")
        if (
            d.parent.name != "default_body"
            or load_yaml(ref_file)["body"] != load_yaml(measurements_file)["body"]
        ):
            raise ValueError("The next garment requires a different avatar")
    arm = 10 * load_yaml(measurements_file)["body"]["arm_length"]
    tp = root / "targets" / f"gather{n}.json"
    if not any(
        r["history"] == "gather" and r["rank"] == n and r["target"] == digest(tp)
        for r in targets["targets"]
    ):
        raise ValueError("Target not registered")
    target = read(tp)
    want = measurements(load_garmentcode(target), arm)["right_sleeve_f"][0]
    symbol = encode(want, 5, "residue")
    docs = {"published_target": target}
    for inp, out in mapped_outputs(
        manifest, read(root / "generated/pilot_outputs.json")
    ):
        if (inp["history"], inp["rank"]) != ("gather", n) or inp["mode"] not in (
            "archived",
            "received",
        ):
            continue
        sp = root / "input" / inp["relative"]
        if digest(sp) != inp["source_sha256"]:
            raise ValueError("Input hash mismatch")
        source = read(sp)
        (g,) = out["predicted_specifications"]
        generated = read(root / "generated" / g)
        docs[inp["mode"] + "_five"] = transfer_size(
            source, generated, arm, length_message=(5, symbol)
        )[0]
        docs[inp["mode"] + "_prediction"] = transfer_size(source, generated, arm)[0]
        if inp["mode"] == "archived":
            reach = measurements(load_garmentcode(source), arm)["right_sleeve_f"][0]
            params = read(
                Path(__file__).resolve().parents[1]
                / "reports/external_length_instruction_calibration.json"
            )["parameters"]
            docs["archived_training_rule"] = lengthen(
                source, arm, predict(params, reach), "fraction"
            )
            docs["archived_given"] = lengthen(source, arm, want, "fraction")
    if len(docs) != 7:
        raise ValueError("Incomplete draping conditions")
    a.config = a.drapes / "release_config.yaml"
    if digest(a.config) != study["config"]:
        raise ValueError("Different solver settings")
    a.resolution = load_yaml(a.config)["sim"]["config"]["resolution_scale"]
    a.out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for label, doc in docs.items():
        pat = doc["pattern"]
        order = [k for k in pat["panel_order"] if k is not None]
        if len(order) != len(pat["panels"]) or set(order) != set(pat["panels"]):
            raise ValueError("Panel order mismatch")
        pat["panel_order"] = order
        doc.setdefault("parameters", {})
        doc.setdefault("parameter_order", [])
        p = a.out / label / (sid + "_specification.json")
        p.parent.mkdir(exist_ok=True)
        record_json(p, doc)
        paths[label] = p
        if len(hems(doc, arm)) != 4:
            raise ValueError("Expected four physical hem tracks")
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    record_json(
        a.out / "protocol.json",
        {
            "registry": study["registry"],
            "rank": n,
            **(
                {
                    "selection": "next gathered design in the same registered order, no drape prescreen",
                    "selected_after_rank": study["rank"],
                    "body_measurements": digest(measurements_file),
                }
                if a.next_in_roster
                else {}
            ),
            "source_selection": digest(a.drapes / "protocol.json"),
            "target": digest(tp),
            "desired_reach_mm": want,
            "symbol": symbol,
            "config": study["config"],
            "body": study["body"],
            "simulator": digest(sim),
            "cuts": {k: digest(v) for k, v in paths.items()},
            "evaluation": "Single CPU cold drape per native cut, retaining its own panel placements. Compare four hem and four cap material curves against the draped published edit. Report intersections.",
        },
    )
    if a.prepare_only:
        return
    rows = []
    ref = None
    for name, path in paths.items():
        cap, q = curves(path, 0, a, sim, False)
        state = None
        if cap is not None:
            mesh = Path(read(path.parent / "0/drape.json")["final_mesh"])
            with TemporaryDirectory(dir=a.out) as tmp:
                hem = read_tracks(
                    docs[name], mesh, a.resolution, Path(tmp), hems(docs[name], arm)
                )
            v, f = igl.read_triangle_mesh(str(mesh))
            con = intersections(v, f)["triangle_pairs"]
            state = (cap, hem, q, con)
        if name == "published_target":
            ref = state
        row = {"method": name, "completed": int(state is not None)}
        if state:
            cap, hem, q, con = state
            row.update(
                static=int(q["static"]),
                self_count=q["self_collisions"],
                body=q["body_collisions"],
                triangle_pairs=con,
            )
            if ref:
                row.update(
                    valid_pair=int(
                        clean(q) and clean(ref[2]) and not con and not ref[3]
                    ),
                    four_cap_mm=np.mean(
                        [curve_distance(v, ref[0][k]) for k, v in cap.items()]
                    ),
                    four_hem_mm=np.mean(
                        [curve_distance(v, ref[1][k]) for k, v in hem.items()]
                    ),
                )
        record_json(path.parent / "assembly_metrics.json", row)
        rows.append(row)
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "roster", "generation", "drapes", "system", "texture", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--next-in-roster",
        action="store_true",
        help="Run the immediately following gathered design without screening its drape",
    )
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
