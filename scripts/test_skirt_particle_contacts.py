"""Replay the failed diagnostic-form design with the native vertex contact term enabled."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import yaml

from localize_sleeve_damage import digest
from replay_skirt_candidate_drapes import descriptor
from resolve_sleeve_from_drape import save
from run_paired_drape import compute
from test_skirt_form_references import clean, read


def run(a):
    form = a.study / "form90/form_90"
    collider = form / "form.json"
    sid = a.design
    target = a.study / "targets" / sid
    if not target.is_dir() or not any(g.split("__")[-1] == sid for g in read(a.study / "targets/protocol.json")["ids"]):
        raise ValueError("Design is outside the registered cohort")
    save(a.out / "protocol.json", {"source": digest(Path(__file__)), "id": sid, "form": digest(collider),
         "target": digest(target / "trace.json"), "change": "enable_particle_particle_collisions=true"})
    rows = []
    for role in ("targets", "ref_0", "ref_15"):
        observed = role == "targets"
        base = a.study / role / sid
        prior = a.study / ("form90/90" if observed else role.replace("ref_", "diagnostic_")) / sid
        original = base / ("material.yaml" if observed else "candidate_material.yaml")
        config = yaml.safe_load(original.read_text())
        options = config["sim"]["config"]["options"]
        if options["enable_particle_particle_collisions"] is not False:
            raise ValueError("Expected the released vertex contact setting")
        options["enable_particle_particle_collisions"] = True
        dest = a.out / role
        dest.mkdir(exist_ok=True)
        material = dest / "material.yaml"
        if material.exists() and yaml.safe_load(material.read_text()) != config:
            raise ValueError("Saved contact configuration changed")
        material.write_text(yaml.safe_dump(config))
        setup = SimpleNamespace(config=material, texture=a.texture, system_dir=a.system_dir,
                                body_collider=collider, body_measurements=form / "measures.yaml", idle_card=True)
        for action in ("keep", "undo"):
            spec = base / action / (sid + "_specification.json")
            for repeat in (("0", "1") if observed else ("",)):
                rec = read(base / action / repeat / "result.json")["stamp"]
                if any(rec[k] != digest(v) for k, v in
                       (("source" if observed else "cut", spec), ("texture", a.texture), ("material", original))):
                    raise ValueError("Input cut, original material or texture changed")
                old = read(prior / action / repeat / "result.json")
                run_dir = dest / action / repeat
                report = run_dir / "result.json"
                if not report.exists():
                    save(report, compute(spec, None, run_dir / "simulation", setup))
                for mode, result in (("original", old), ("vertex_contacts", read(report))):
                    d = result.get("drape", {})
                    if d and d["body_collider_sha256"] != read(collider)["ply_sha256"]:
                        raise ValueError("Wrong diagnostic form")
                    measure = descriptor(result)
                    rows.append({"role": role, "arm": action, "repeat": repeat, "mode": mode, "clean": clean(d),
                                 "self": d.get("self_collisions"), "body": d.get("body_collisions"),
                                 "static": d.get("static"), "mm": measure["length_mm"] if measure else None})
    save(a.out / "summary.json", {"rows": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--design", required=True)
    for option in ("study", "out", "texture", "system-dir"):
        p.add_argument("--"+option, type=Path, required=True)
    run(p.parse_args())
