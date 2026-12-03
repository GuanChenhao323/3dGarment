"""Prepare shifted copies and exercise AIpparel's editing tokenizer and collator on CPU."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import torch
from data.data_wrappers.collate_fns import collate_fn
from data.datasets.inference_dataset import InferenceDataset
from data.datasets.utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN
from data.patterns.panel_classes import PanelClasses
from data.patterns.pattern_converter import NNSewingPattern
from models.llava import conversation as conversation_lib
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
from transformers import AutoTokenizer


def write_once(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Existing content differs at {path}")
    else:
        with path.open("x") as f:
            json.dump(value, f, indent=2, allow_nan=False)


def shift_pattern(path, classifier, work):
    # The paper-only release omits the empty parameter table expected by the author's loader.
    doc = json.loads(path.read_text())
    doc.setdefault("parameters", {})
    doc.setdefault("parameter_order", [])
    with TemporaryDirectory(dir=work) as temporary:
        source = Path(temporary) / "source_specification.json"
        source.write_text(json.dumps(doc, allow_nan=False))
        pattern = NNSewingPattern(
            str(source), panel_classifier=classifier, template_name=None
        ).pattern
    for panel in pattern["panels"].values():
        vertices = np.asarray(panel["vertices"], dtype=float)
        offset = vertices[0].copy()
        rotation = Rotation.from_euler(
            "xyz", panel["rotation"], degrees=True
        ).as_matrix()
        translation = np.array(panel["translation"])
        shift = rotation[:, :2] @ offset
        moved = vertices - offset
        if not np.allclose(
            vertices @ rotation[:, :2].T + translation,
            moved @ rotation[:, :2].T + translation + shift,
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError("Panel placement changed")
        panel["vertices"] = moved.tolist()
        panel["translation"] = (translation + shift).tolist()
    return pattern


def tensor_signature(named):
    fingerprint = hashlib.sha256()
    for name, tensor in sorted(named.items()):
        fingerprint.update(
            json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode()
        )
        fingerprint.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return fingerprint.hexdigest()


def run(a):
    cfg = OmegaConf.load(a.code / "configs/aipparel_inference.yaml")
    model_cfg = OmegaConf.load(a.code / "configs/model/aipparel_model.yaml")
    classifier_path = a.code / cfg.panel_classification
    classifier = PanelClasses(classes_file=str(classifier_path))
    manifest = json.loads((a.input / "input_manifest.json").read_text())
    rows = []
    entries = []
    a.out.mkdir(exist_ok=True, parents=True)
    for item in manifest["rows"]:
        if not item["relative"]:
            continue
        path = a.input / item["relative"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["source_sha256"]:
            raise ValueError("Source changed")
        shifted = a.out / (path.parent.name + "_" + path.name)
        write_once(shifted, shift_pattern(path, classifier, a.out))
        entries.append(
            {
                "type": "editing",
                "inputs": {
                    "spec_path": str(shifted.resolve()),
                    "description": item["instruction"],
                },
            }
        )
        rows.append({k: item[k] for k in ("history", "rank", "mode")})
    inp = a.out / "inference.json"
    write_once(inp, entries)
    dataset = InferenceDataset(
        inference_json=str(inp),
        vision_tower=str(a.clip),
        image_size=224,
        garment_tokenizer=hydra.utils.instantiate(cfg.garment_tokenizer),
        panel_classification=str(classifier_path),
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(a.llava),
        model_max_length=cfg.model_max_length,
        padding_side="right",
        use_fast=False,
        local_files_only=True,
    )
    tokenizer.pad_token = tokenizer.unk_token
    names = dataset.get_all_token_names()
    tokenizer.add_tokens(names)
    dataset.set_token_indices(
        {v: tokenizer(v, add_special_tokens=False).input_ids[0] for v in names}
    )
    if model_cfg.use_mm_start_end:
        tokenizer.add_tokens(
            [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True
        )
    conversation_lib.default_conversation = conversation_lib.conv_templates[
        cfg.conv_type
    ]
    for i, row in enumerate(rows):
        random.seed(173)
        np.random.seed(173)
        torch.manual_seed(173)
        batch = collate_fn(
            [dataset[i]],
            tokenizer=tokenizer,
            conv_type=cfg.conv_type,
            use_mm_start_end=model_cfg.use_mm_start_end,
            local_rank=0,
            generation_only=True,
        )
        n = int(batch["question_attention_masks"].sum())
        if not 0 < n < cfg.model_max_length or entries[i]["inputs"][
            "description"
        ] not in str(batch["questions_list"]):
            raise ValueError(f"Edited input is missing or too long at {i}")
        for key, values in batch["question_param_dict"].items():
            mask = batch["question_param_masks"][key]
            if values.shape[:2] != mask.shape or mask.shape[0] != 1 or not mask.any():
                raise ValueError(
                    f"Missing or misaligned source curve parameters at {i}: {key}"
                )
        if a.audit_inputs:
            # Exact arguments delivered by scripts/inference.py to model.evaluate().
            names = (
                "images_clip",
                "question_ids",
                "question_attention_masks",
                "questions_pattern_endpoints",
                "questions_pattern_endpoints_mask",
                "questions_pattern_transformations",
                "questions_pattern_transformations_mask",
            )
            effective = {
                k: batch[k].bfloat16() if batch[k].is_floating_point() else batch[k]
                for k in names
            }
            row["evaluate_arguments"] = tensor_signature(effective)
            row["curve_parameters"] = tensor_signature(batch["question_param_dict"])
        shifted = json.loads(Path(entries[i]["inputs"]["spec_path"]).read_text())
        row.update(
            question_tokens=n,
            panels=len(shifted["panels"]),
            parameter_groups=len(batch["question_param_dict"]),
        )
    write_once(
        a.out / "preflight.json",
        {"eligible": len(manifest["rows"]), "prepared": len(rows), "rows": rows},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("code", "llava", "clip", "input", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--audit-inputs",
        action="store_true",
        help="Compare the exact BF16 model inputs and the separately collated curve parameters",
    )
    run(parser.parse_args())
