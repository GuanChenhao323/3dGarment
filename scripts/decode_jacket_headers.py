"""Small privileged count intervention on the 16 external three-panel jackets."""

import argparse
import time
from pathlib import Path

import decode_paired_development as dev
from decode_external_8b import audit_prompt, manifest
from draw_external_fronts import FAMILIES
from paired_endpoint import preflight
from predict_stitch_program import batches, digest, identity, read, record_json
from seam_fragments import signature
from stitch_greedy import Greedy
from stitch_prefix import MATCH

from sewable.gen.stitch_program import ARMS
from sewable.gen.train import generate_texts, load_model, load_processor

MODES = ("free", "panels", "both")
ORIGINAL = "812357bbd6c8dc272e46354f1942bc4f80ded9f0ffeaef66fc192b950eea0eed"
RAW = "f7f2b08e5c23c66cce10b3e8a2982dfc463d67b67ae6e0dd93f51aa39b4e9e9d"
START = '{"meta":{"units":"mm","n_panels":'
SECOND = START + '3,"n_stitches":'
FAMILY = "jacket_sleeveless"


def panel_cases(inputs):
    out = [
        r
        for j, r in enumerate(inputs["cases"])
        if FAMILIES[j % len(FAMILIES)] == FAMILY
    ]
    if len(out) != 16 or [v["rank"] for v in out] != list(range(3, 113, 7)):
        raise ValueError("Different roster")
    return out


class Counts(Greedy):
    """Preserve ordinary greedy decisions except the requested count and delimiter."""

    def __init__(self, tok, arm, batch, mode):
        super().__init__(tok, arm, batch)
        if mode not in MODES:
            raise ValueError("Unknown intervention")
        self.mode = mode
        self.force = {}
        for piece in ("3", "4", ',"'):
            ids = tok.encode(piece, add_special_tokens=False)
            if len(ids) != 1 or self.piece(ids[0]) != piece:
                raise ValueError("Incompatible tokenizer")
            self.force[piece] = ids[0]
        self.audit = [{} for _ in self.states]

    def choose(self, j, best, logits):
        if self.states[j].phase == "head":
            prefix = self.states[j].buffer
            for name, pre, value, active in (
                ("panels", START, "3", self.mode != "free"),
                ("stitches", SECOND, "4", self.mode == "both"),
            ):
                if prefix == pre:
                    target = self.force[value]
                    self.audit[j][name] = {
                        "argmax": int(best),
                        "target": target,
                        "rank": 1 + int((logits > logits[target]).sum().item()),
                    }
                    if active:
                        best = target
                elif active and prefix == pre + value:
                    best = self.force[',"']
        return super().choose(j, best, logits)


def check(group, arm, mode, r):
    dev.checked_batch(group, arm, r)
    if r["mode"] != mode or len(r["audit"]) != len(group):
        raise ValueError("Missing intervention")
    for raw, audit in zip(r["raw"], r["audit"], strict=True):
        header = MATCH["head"].match(raw)
        if mode != "free" and (not header or header[1] != "3" or "panels" not in audit):
            raise ValueError("Panel override missed")
        if mode == "both" and (header[2] != "4" or "stitches" not in audit):
            raise ValueError("Stitch override missed")


def decode(model, processor, group, arm, mode):
    from transformers import LogitsProcessorList

    guard = Counts(processor.tokenizer, arm, len(group), mode)
    start = time.monotonic()
    raw = generate_texts(
        model,
        processor,
        [dev.model_input(c) for c in group],
        dev.CAP,
        logits_processor=LogitsProcessorList([guard]),
        batch_size=len(group),
    )
    stats = guard.diagnostics(raw)
    return {
        "mode": mode,
        "ranks": [c["rank"] for c in group],
        "prompts": identity(group),
        "raw": raw,
        "texts": [t if v["complete"] else "" for t, v in zip(raw, stats, strict=True)],
        "diagnostics": stats,
        "seconds": time.monotonic() - start,
        "audit": guard.audit,
    }


def folder(root):
    out = root / "jacket_headers"
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private results only")
    return out


def collect(root, group_list, arm):
    out = folder(root)
    allrows = []
    files = {}
    for j, group in enumerate(group_list):
        for mode in MODES:
            name = f"{arm}_{j}_{mode}.json"
            row = read(out / name)
            check(group, arm, mode, row)
            if row["source"] != digest(out / "protocol.json"):
                raise ValueError("Changed protocol")
            allrows.append(row)
            files[name] = digest(out / name)
    return allrows, files


def run(study, fits, validation, pred, root, action):
    if digest(root / "plan.json") != ORIGINAL or digest(root / "decoded.json") != RAW:
        raise ValueError("Unknown external study")
    plan = read(root / "plan.json")
    _, _, frozen = preflight(study, fits, validation)
    inputs = manifest(pred)
    if (
        read(root / "inputs.json") != inputs
        or digest(root / "inputs.json") != plan["inputs"]
    ):
        raise ValueError("Changed front images")
    cases = panel_cases(inputs)
    groups = list(batches(cases, dev.BATCH))
    out = folder(root)
    out.mkdir(exist_ok=True)
    cfg = dev.load_config(study / "paired/geometry.json")
    processor = load_processor(cfg)
    audit = audit_prompt(processor, cases)
    if audit["prompt"] != plan["audit"]["prompt"]:
        raise ValueError("Different instruction")
    for arm in ARMS:
        Counts(processor.tokenizer, arm, dev.BATCH, "both")
    spec = {
        "code": digest(Path(__file__)),
        "plan": ORIGINAL,
        "raw": RAW,
        "prompt": audit,
        "helpers": signature(
            (
                "decode_paired_development",
                "decode_external_8b",
                "stitch_prefix",
                "stitch_greedy",
                "paired_endpoint",
                "predict_stitch_program",
            )
        ),
        "cases": [c["rank"] for c in cases],
        "modes": list(MODES),
        "cap": dev.CAP,
        "adapters": {a: frozen[a] for a in ARMS},
    }
    record_json(out / "protocol.json", spec)
    print("Rechecked inputs", len(cases), action, flush=True)
    if action == "audit":
        return
    if action == "seal":
        files = {}
        for arm in ARMS:
            files.update(collect(root, groups, arm)[1])
        record_json(
            out / "decoded.json",
            {"source": digest(out / "protocol.json"), "files": files},
        )
        return
    import torch
    from peft import PeftModel

    if torch.cuda.device_count() != 1:
        raise ValueError("Require one assigned device")
    arm = action
    cfg, adapter, _ = dev.trained(study, fits, arm)
    processor = load_processor(cfg)
    if audit_prompt(processor, cases) != audit:
        raise ValueError("Prompt drift")
    torch.cuda.set_per_process_memory_fraction(0.65)
    model = PeftModel.from_pretrained(
        load_model(cfg, for_training=False), str(adapter)
    ).to("cuda")
    for j, group in enumerate(groups):
        for mode in MODES:
            path = out / f"{arm}_{j}_{mode}.json"
            if path.exists():
                rec = read(path)
            else:
                rec = decode(model, processor, group, arm, mode)
                rec["source"] = digest(out / "protocol.json")
            check(group, arm, mode, rec)
            if rec["source"] != digest(out / "protocol.json"):
                raise ValueError("Protocol drift")
            record_json(path, rec)
            print(
                arm,
                j,
                mode,
                "complete batch",
                len(group),
                round(rec["seconds"], 2),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "fits", "validation", "pred", "root"):
        parser.add_argument(name, type=Path)
    parser.add_argument("action", choices=["audit", "seal", *ARMS])
    run(**vars(parser.parse_args()))
