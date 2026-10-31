"""Supervised fine-tuning of Qwen3-VL (8B / 4B) with LoRA on SGSL targets.

    accelerate launch --num_processes 8 scripts/train_sft.py --config configs/sft_qwen3vl_8b.yaml
    # or: torchrun --nproc_per_node 8 scripts/train_sft.py --config ... (DeepSpeed via train.deepspeed)

The module imports without torch / transformers / peft: every heavy import happens inside a function and
fails with a clear "requires ..." message (`require`). Pure-python pieces (config, label masking, periodic
constraint P/R evaluation) are unit-tested offline.

Pipeline
- data: JSONL from `sewable.gen.data.build_sft_jsonl` (chat messages, images by path).
- chat template: `processor.apply_chat_template(messages)`; the processor expands image placeholders.
- labels: everything is masked (-100) except the assistant spans (from "<|im_start|>assistant\\n" up to and
  including "<|im_end|>"), found on token ids (`assistant_label_mask`), so system/user/image tokens never
  contribute to the loss.
- model: AutoModelForImageTextToText (Qwen3VLForConditionalGeneration), bf16, flash-attention 2 if present,
  optional frozen vision tower, LoRA on the language model's attention + MLP projections (peft).
- periodic eval: every `eval.every_steps`, greedy-decode `eval.n_generate` val samples, parse with
  `text_to_pattern` and report constraint P/R/F1 (`metrics.constraint_pr`) plus parse/grammar validity.
- checkpoints: HF Trainer `save_steps`; at the end the adapter (or full model) + processor are saved, and
  optionally merged (`lora.merge_on_save`).
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

IGNORE_INDEX = -100

DEFAULTS: Dict[str, Any] = {
    "model": {
        "id": "Qwen/Qwen3-VL-8B-Instruct",
        "dtype": "bfloat16",
        "attn_implementation": "flash_attention_2",   # falls back to sdpa when flash-attn is missing
        "freeze_vision": True,
        "min_pixels": 256 * 28 * 28,
        "max_pixels": 768 * 28 * 28,
        "trust_remote_code": False,
    },
    "lora": {
        "enabled": True,
        "r": 64,
        "alpha": 128,
        "dropout": 0.05,
        # language-model projections only (the regex keeps LoRA off the vision tower)
        "target_modules": r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        "modules_to_save": [],
        "merge_on_save": False,
    },
    "data": {
        "train": "data/sft/sft.train.jsonl",
        "val": "data/sft/sft.val.jsonl",
        "max_length": 16384,
        "tasks": None,                 # restrict to these tasks (e.g. ["geo2con"] for the E0 pilot)
        "max_train_samples": None,
        "max_val_samples": 512,
    },
    "train": {
        "output_dir": "runs/sft_qwen3vl_8b",
        "epochs": 2,
        "lr": 1.0e-4,
        "warmup_ratio": 0.03,
        "lr_scheduler": "cosine",
        "weight_decay": 0.0,
        "per_device_batch": 1,
        "grad_accum": 8,
        "gradient_checkpointing": True,
        "bf16": True,
        "logging_steps": 10,
        "save_steps": 500,
        "save_total_limit": 3,
        "eval_steps": 500,
        "seed": 0,
        "deepspeed": None,             # e.g. configs/deepspeed_zero2.json (LoRA) / zero3 (full fine-tune)
        "report_to": "none",
        "dataloader_num_workers": 4,
        "resume_from_checkpoint": None,
    },
    "eval": {
        "every_steps": 500,
        "n_generate": 64,
        "max_new_tokens": 12288,
        "constrained": False,
    },
}

ASSISTANT_START = "<|im_start|>assistant\n"
TURN_END = "<|im_end|>"


# =============================================================================================
# pure helpers (no torch)
# =============================================================================================
def require(*modules: str) -> None:
    """Raise ImportError with an actionable message when an optional ML dependency is missing."""
    missing = []
    for m in modules:
        try:
            __import__(m)
        except Exception:  # noqa: BLE001
            missing.append(m)
    if missing:
        raise ImportError(
            f"sewable.gen requires {', '.join(missing)} for this function. Install the ML extras on the GPU "
            f"server: pip install 'sewable[ml]' (torch, transformers>=4.57 for Qwen3-VL, peft, accelerate, pillow) "
            f"and optionally 'sewable[serve]' (vllm, xgrammar). Offline code paths (schema, data, metrics) do not "
            f"need them.")


def deep_update(base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path_or_dict: Any = None) -> Dict[str, Any]:
    """YAML (or JSON) config merged over DEFAULTS. A dict is merged directly."""
    if path_or_dict is None:
        return copy.deepcopy(DEFAULTS)
    if isinstance(path_or_dict, dict):
        return deep_update(DEFAULTS, path_or_dict)
    text = Path(path_or_dict).read_text()
    try:
        import yaml  # pyyaml is a core dependency
        d = yaml.safe_load(text) or {}
    except ImportError:  # pragma: no cover
        d = json.loads(text)
    return deep_update(DEFAULTS, d)


def _find(seq: Sequence[int], sub: Sequence[int], start: int) -> int:
    n, m = len(seq), len(sub)
    if m == 0:
        return -1
    first = sub[0]
    for i in range(start, n - m + 1):
        if seq[i] == first and list(seq[i:i + m]) == list(sub):
            return i
    return -1


def assistant_label_mask(input_ids: Sequence[int], start_ids: Sequence[int], end_ids: Sequence[int],
                         ignore_index: int = IGNORE_INDEX) -> List[int]:
    """Labels for causal-LM SFT: copy of input_ids inside assistant spans (after `start_ids`, up to and
    including `end_ids`), ignore_index elsewhere. Works on plain python lists (unit-tested without torch).
    An assistant span cut off by truncation is supervised up to the end of the sequence."""
    ids = list(input_ids)
    labels = [ignore_index] * len(ids)
    pos = 0
    while True:
        s = _find(ids, start_ids, pos)
        if s < 0:
            break
        a = s + len(start_ids)
        e = _find(ids, end_ids, a)
        b = len(ids) if e < 0 else e + len(end_ids)
        labels[a:b] = ids[a:b]
        pos = b
    return labels


def filter_records(records: Iterable[Dict[str, Any]], tasks: Optional[Sequence[str]] = None,
                   limit: Optional[int] = None) -> List[Dict[str, Any]]:
    out = []
    for r in records:
        if tasks and r.get("task") not in tasks:
            continue
        out.append(r)
        if limit and len(out) >= int(limit):
            break
    return out


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def target_of(record: Dict[str, Any]) -> str:
    for m in reversed(record["messages"]):
        if m["role"] == "assistant":
            return "".join(c.get("text", "") for c in m["content"] if c.get("type") == "text")
    return ""


def prompt_messages(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [m for m in record["messages"] if m["role"] != "assistant"]


def evaluate_generations(records: Sequence[Dict[str, Any]], outputs: Sequence[str],
                         check_grammar: bool = True, types: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Constraint P/R/F1 and validity of generated texts against the records' targets (pure python).

    For `geo2con` records the record's geometry_text is used to resolve references on both sides. `types`
    restricts the scored constraint types (e.g. `data.target_type_set(cfg["data_build"])`, D-005); None scores
    all ten."""
    from .grammar_check import check
    from .metrics import aggregate_pr, constraint_pr
    from .schema import is_rejected, schema_violations, text_to_pattern

    per = []
    n_rej = n_gram = n_clean = n_schema = n_con = 0
    for rec, out in zip(records, outputs):
        geo = rec.get("geometry_text") if rec.get("target_format") == "constraints" else None
        _, g_gt, _ = text_to_pattern(target_of(rec), geometry_text=geo, provenance="harvested")
        _, g_pr, probs = text_to_pattern(out, geometry_text=geo)
        if is_rejected(probs):
            n_rej += 1
        if not probs:
            n_clean += 1
        if rec.get("target_format") != "geometry_only":   # D-026: a constrained output with a schema violation
            n_con += 1
            n_schema += int(is_rejected(probs) or bool(schema_violations(probs)))
        if check_grammar and check(out, target="constraints" if geo else "full")[0]:
            n_gram += 1
        per.append(constraint_pr(g_pr, g_gt) if types is None else constraint_pr(g_pr, g_gt, types=types))
    n = max(len(per), 1)
    agg = aggregate_pr(per)
    return {"n": len(per), "reject_rate": n_rej / n, "grammar_ok_rate": n_gram / n if check_grammar else None,
            "clean_parse_rate": n_clean / n,
            "schema_rejection_rate": n_schema / n_con if n_con else None,   # D-026, over every constrained record
            "constraint_precision": agg["overall"]["precision"],
            "constraint_recall": agg["overall"]["recall"], "constraint_f1": agg["overall"]["f1"],
            "per_type": agg["per_type"]}


def training_plan(cfg: Dict[str, Any], n_train: int, world_size: int = 8) -> Dict[str, Any]:
    """Optimizer steps for a config (pure arithmetic; used by docs/gen.md and the launch scripts)."""
    t = cfg["train"]
    per_step = int(t["per_device_batch"]) * int(t["grad_accum"]) * int(world_size)
    steps = int(math.ceil(n_train / per_step)) * int(math.ceil(float(t["epochs"])))
    return {"global_batch": per_step, "steps": steps, "warmup_steps": int(steps * float(t["warmup_ratio"]))}


# =============================================================================================
# torch / transformers parts (lazy)
# =============================================================================================
def _dtype(name: str):
    import torch
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def load_processor(cfg: Dict[str, Any]):
    require("transformers")
    from transformers import AutoProcessor
    m = cfg["model"]
    kw = {"trust_remote_code": m.get("trust_remote_code", False)}
    if m.get("min_pixels"):
        kw["min_pixels"] = m["min_pixels"]
    if m.get("max_pixels"):
        kw["max_pixels"] = m["max_pixels"]
    try:
        return AutoProcessor.from_pretrained(m["id"], **kw)
    except TypeError:
        kw.pop("min_pixels", None)
        kw.pop("max_pixels", None)
        return AutoProcessor.from_pretrained(m["id"], **kw)


def load_model(cfg: Dict[str, Any], for_training: bool = True):
    """Qwen3-VL via AutoModelForImageTextToText (falls back to AutoModelForVision2Seq), LoRA if enabled."""
    require("torch", "transformers")
    import transformers
    m = cfg["model"]
    cls = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(transformers, "AutoModelForVision2Seq")
    kw = {"torch_dtype": _dtype(m.get("dtype", "bfloat16")), "trust_remote_code": m.get("trust_remote_code", False)}
    attn = m.get("attn_implementation")
    if attn == "flash_attention_2":
        try:
            import flash_attn  # noqa: F401
        except Exception:  # noqa: BLE001
            attn = "sdpa"
    if attn:
        kw["attn_implementation"] = attn
    model = cls.from_pretrained(m["id"], **kw)
    if for_training and m.get("freeze_vision", True):
        for name, p in model.named_parameters():
            if "visual" in name or "vision" in name:
                p.requires_grad_(False)
    lcfg = cfg["lora"]
    if for_training and lcfg.get("enabled", True):
        require("peft")
        from peft import LoraConfig, get_peft_model
        pc = LoraConfig(r=int(lcfg["r"]), lora_alpha=int(lcfg["alpha"]), lora_dropout=float(lcfg["dropout"]),
                        target_modules=lcfg["target_modules"], modules_to_save=lcfg.get("modules_to_save") or None,
                        bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, pc)
        model.print_trainable_parameters()
    if for_training and cfg["train"].get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.config.use_cache = False
    return model


def _load_images(record: Dict[str, Any]):
    from PIL import Image
    return [Image.open(p).convert("RGB") for p in record.get("images", []) if p]


def make_collator(processor, max_length: int):
    """Batch collator: chat template -> processor (text + images) -> assistant-only labels."""
    require("torch")
    import torch

    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    start_ids = tok.encode(ASSISTANT_START, add_special_tokens=False)
    end_ids = tok.encode(TURN_END, add_special_tokens=False)
    stats = {"truncated": 0}

    def collate(records: List[Dict[str, Any]]):
        texts, images = [], []
        for r in records:
            texts.append(processor.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False))
            images.extend(_load_images(r))
        kw = {"text": texts, "return_tensors": "pt", "padding": True}
        if images:
            kw["images"] = images
        batch = processor(**kw)
        ids = batch["input_ids"]
        if ids.shape[1] > max_length:
            # never cut through image tokens: records are pre-filtered by length, this is a safety net
            stats["truncated"] += 1
            for k in ("input_ids", "attention_mask"):
                batch[k] = batch[k][:, :max_length]
            ids = batch["input_ids"]
        labels = torch.full_like(ids, IGNORE_INDEX)
        for i in range(ids.shape[0]):
            lab = assistant_label_mask(ids[i].tolist(), start_ids, end_ids)
            labels[i] = torch.tensor(lab, dtype=ids.dtype)
        labels[batch["attention_mask"] == 0] = IGNORE_INDEX   # padding (pad_id is <|endoftext|> for Qwen)
        batch["labels"] = labels
        return batch

    collate.stats = stats  # type: ignore[attr-defined]
    return collate


def generate_texts(model, processor, records: Sequence[Dict[str, Any]], max_new_tokens: int,
                   logits_processor=None, batch_size: int = 1) -> List[str]:
    """Greedy generation for a list of SFT records (prompt = record messages without the assistant turn).

    Prompts are left-padded (a decoder-only model continues from the last position of every row) and the KV cache is
    forced on: the training model has ``config.use_cache = False`` for gradient checkpointing, and without the cache
    every new token recomputes the whole prompt + image + prefix, quadratic in the output length."""
    require("torch")
    import torch
    outs: List[str] = []
    model.eval()
    tok = getattr(processor, "tokenizer", processor)
    side = getattr(tok, "padding_side", None)
    tok.padding_side = "left"
    try:
        for i in range(0, len(records), batch_size):
            chunk = records[i:i + batch_size]
            texts = [processor.apply_chat_template(prompt_messages(r), tokenize=False, add_generation_prompt=True)
                     for r in chunk]
            images = [im for r in chunk for im in _load_images(r)]
            kw = {"text": texts, "return_tensors": "pt", "padding": True}
            if images:
                kw["images"] = images
            batch = processor(**kw).to(model.device)
            with torch.no_grad():
                gen = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                                     logits_processor=logits_processor)
            new = gen[:, batch["input_ids"].shape[1]:]
            outs.extend(processor.batch_decode(new, skip_special_tokens=True))
    finally:
        if side is not None:
            tok.padding_side = side
    return outs


def make_eval_callback(cfg: Dict[str, Any], processor, val_records: List[Dict[str, Any]]):
    require("transformers")
    from transformers import TrainerCallback

    ev = cfg["eval"]
    every = int(ev.get("every_steps", 0) or 0)
    subset = val_records[: int(ev.get("n_generate", 64))]
    out_dir = Path(cfg["train"]["output_dir"])
    from .data import target_type_set
    eval_types = target_type_set(cfg.get("data_build"))   # score the same types the targets contain (D-005)

    class ConstraintPRCallback(TrainerCallback):
        def on_step_end(self, args, state, control, model=None, **kw):
            if not every or not subset or state.global_step == 0 or state.global_step % every:
                return control
            if not state.is_world_process_zero:
                return control
            lp = None
            if ev.get("constrained"):
                from .infer import xgrammar_logits_processor
                tgt = "constraints" if all(r.get("target_format") == "constraints" for r in subset) else "full"
                lp = xgrammar_logits_processor(processor.tokenizer, model, tgt)
            outs = generate_texts(model, processor, subset, int(ev["max_new_tokens"]), logits_processor=lp,
                                  batch_size=int(ev.get("batch_size", 4)))
            res = evaluate_generations(subset, outs, types=eval_types)
            res["step"] = state.global_step
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / "constraint_eval.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(res) + "\n")
            print(f"[constraint-eval step {state.global_step}] P={res['constraint_precision']:.3f} "
                  f"R={res['constraint_recall']:.3f} F1={res['constraint_f1']:.3f} reject={res['reject_rate']:.3f}",
                  flush=True)
            model.train()
            return control

    return ConstraintPRCallback()


class _ListDataset:
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        return self.records[i]


def main(cfg_path: Any = None, argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Train from a YAML config (path or dict). Returns a summary dict."""
    if cfg_path is None:
        import argparse
        ap = argparse.ArgumentParser(description="SFT of Qwen3-VL on SGSL")
        ap.add_argument("--config", required=True)
        ap.add_argument("--set", nargs="*", default=[], help="overrides a.b=value (YAML-parsed)")
        ns = ap.parse_args(argv)
        cfg = load_config(ns.config)
        for kv in ns.set:
            k, v = kv.split("=", 1)
            import yaml
            d = cur = {}
            parts = k.split(".")
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = yaml.safe_load(v)
            cfg = deep_update(cfg, d)
    else:
        cfg = load_config(cfg_path)
    require("torch", "transformers", "peft")
    import transformers
    from transformers import Trainer, TrainingArguments

    t, d = cfg["train"], cfg["data"]
    transformers.set_seed(int(t["seed"]))
    train_recs = filter_records(read_jsonl(d["train"]), d.get("tasks"), d.get("max_train_samples"))
    val_recs = filter_records(read_jsonl(d["val"]), d.get("tasks"), d.get("max_val_samples")) if d.get("val") and \
        os.path.exists(d["val"]) else []
    processor = load_processor(cfg)
    model = load_model(cfg, for_training=True)
    collate = make_collator(processor, int(d["max_length"]))
    args = TrainingArguments(
        output_dir=t["output_dir"], num_train_epochs=float(t["epochs"]), learning_rate=float(t["lr"]),
        warmup_ratio=float(t["warmup_ratio"]), lr_scheduler_type=t["lr_scheduler"], weight_decay=float(t["weight_decay"]),
        per_device_train_batch_size=int(t["per_device_batch"]), per_device_eval_batch_size=1,
        gradient_accumulation_steps=int(t["grad_accum"]), bf16=bool(t["bf16"]), logging_steps=int(t["logging_steps"]),
        save_steps=int(t["save_steps"]), save_total_limit=int(t["save_total_limit"]),
        eval_strategy="steps" if val_recs else "no", eval_steps=int(t["eval_steps"]) if val_recs else None,
        seed=int(t["seed"]), deepspeed=t.get("deepspeed"), report_to=t.get("report_to", "none"),
        dataloader_num_workers=int(t["dataloader_num_workers"]), remove_unused_columns=False,
        gradient_checkpointing=False,  # enabled on the model in load_model (non-reentrant)
    )
    callbacks = [make_eval_callback(cfg, processor, val_recs)] if val_recs else []
    trainer = Trainer(model=model, args=args, train_dataset=_ListDataset(train_recs),
                      eval_dataset=_ListDataset(val_recs) if val_recs else None, data_collator=collate,
                      callbacks=callbacks)
    trainer.train(resume_from_checkpoint=t.get("resume_from_checkpoint"))
    final = Path(t["output_dir"]) / "final"
    trainer.save_model(str(final))
    processor.save_pretrained(str(final))
    if cfg["lora"].get("enabled") and cfg["lora"].get("merge_on_save"):
        merged = model.merge_and_unload()
        merged.save_pretrained(str(Path(t["output_dir"]) / "merged"))
        processor.save_pretrained(str(Path(t["output_dir"]) / "merged"))
    with open(Path(t["output_dir"]) / "train_config.json", "w") as fh:
        json.dump(cfg, fh, indent=1)
    return {"output_dir": t["output_dir"], "n_train": len(train_recs), "n_val": len(val_recs),
            "truncated_batches": collate.stats["truncated"]}


if __name__ == "__main__":  # pragma: no cover
    main(argv=sys.argv[1:])
