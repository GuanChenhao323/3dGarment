"""Inference: image and/or text -> SGSL text -> (Pattern, ConstraintGraph) -> optional solve.

Backends (all heavy imports are lazy and guarded):
    transformers  HF generate, greedy or beam; with `constrained=True` and xgrammar installed a logits
                  processor restricts decoding to `schema.grammar_ebnf()` (well-formedness only, never content)
    vllm          vLLM offline engine; guided decoding with `schema.json_schema()` (cfg.vllm_guided="json") or the
                  EBNF grammar (cfg.vllm_guided="grammar"); LoRA adapters through LoRARequest
    replay        no model: post-process `cfg.raw_output` (saved generations, offline evaluation, tests)

Post-processing always goes through `text_to_pattern` (never raises). If `cfg.solve` and `sewable.solver` is
importable (late import; developed in parallel) the pattern is projected onto its constraints and the solver
summary is returned in `info["solver"]`; otherwise info["solver"]["status"] == "unavailable".
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.constraints import ConstraintGraph
from ..core.pattern import Pattern
from .data import SYSTEM_PROMPT, build_messages
from .schema import grammar_ebnf, is_rejected, json_schema, text_to_pattern
from .train import require

_CACHE: Dict[Tuple, Any] = {}


@dataclass
class InferConfig:
    backend: str = "transformers"            # transformers | vllm | replay
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct"
    adapter: Optional[str] = None            # LoRA adapter dir (peft) / vLLM LoRA path
    compact_mirror: bool = False
    max_new_tokens: int = 12288
    num_beams: int = 1
    do_sample: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    constrained: bool = True                 # schema-constrained decoding when the backend supports it
    vllm_guided: str = "json"                # json | grammar
    solve: bool = True
    check_grammar: bool = True
    dtype: str = "bfloat16"
    device_map: str = "auto"
    min_pixels: Optional[int] = 256 * 28 * 28
    max_pixels: Optional[int] = 768 * 28 * 28
    vllm: Dict[str, Any] = field(default_factory=lambda: {"tensor_parallel_size": 1, "max_model_len": 32768,
                                                          "gpu_memory_utilization": 0.9})
    raw_output: Optional[str] = None         # replay backend
    system_prompt: str = SYSTEM_PROMPT

    @staticmethod
    def make(cfg: Any) -> "InferConfig":
        if cfg is None:
            return InferConfig()
        if isinstance(cfg, InferConfig):
            return cfg
        if isinstance(cfg, str):
            import yaml
            with open(cfg) as fh:
                cfg = yaml.safe_load(fh) or {}
            cfg = cfg.get("infer", cfg)
        names = {f.name for f in fields(InferConfig)}
        return InferConfig(**{k: v for k, v in dict(cfg).items() if k in names})


def infer_task(image=None, text=None, geometry_text=None, source_text=None) -> str:
    if geometry_text is not None:
        return "geo2con"
    if source_text is not None:
        return "edit"
    if image is not None and text:
        return "imgtxt2pat"
    if image is not None:
        return "img2pat"
    if text:
        return "txt2pat"
    raise ValueError("generate() needs an image, a text, a geometry_text or a source_text")


def _as_pil(image):
    if image is None:
        return None
    if isinstance(image, str):
        from PIL import Image
        return Image.open(image).convert("RGB")
    return image


# ---------------------------------------------------------------------------------------------
# constrained decoding helpers
# ---------------------------------------------------------------------------------------------
def xgrammar_logits_processor(tokenizer, model, target: str = "full"):
    """transformers LogitsProcessorList restricting generation to the SGSL EBNF, or None without xgrammar."""
    try:
        import xgrammar as xgr  # type: ignore
        from transformers import LogitsProcessorList
    except Exception:  # noqa: BLE001
        return None
    cfg = getattr(model, "config", None)
    vocab = getattr(cfg, "vocab_size", None) or getattr(getattr(cfg, "text_config", None), "vocab_size", None)
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab)
    compiled = xgr.GrammarCompiler(info).compile_grammar(grammar_ebnf(target))
    return LogitsProcessorList([xgr.contrib.hf.LogitsProcessor(compiled)])


def _vllm_guided_kwargs(target: str, mode: str) -> Dict[str, Any]:
    """SamplingParams kwargs for guided decoding across vLLM versions (guided_decoding -> structured_outputs)."""
    spec = {"json": json_schema(target)} if mode == "json" else {"grammar": grammar_ebnf(target)}
    try:
        from vllm.sampling_params import GuidedDecodingParams  # type: ignore
        return {"guided_decoding": GuidedDecodingParams(**spec)}
    except Exception:  # noqa: BLE001
        pass
    try:
        from vllm.sampling_params import StructuredOutputsParams  # type: ignore
        return {"structured_outputs": StructuredOutputsParams(**spec)}
    except Exception:  # noqa: BLE001
        return {}


# ---------------------------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------------------------
def _hf_model(cfg: InferConfig):
    key = ("hf", cfg.model_id, cfg.adapter, cfg.dtype)
    if key in _CACHE:
        return _CACHE[key]
    require("torch", "transformers")
    from .train import load_model, load_processor
    tcfg = {"model": {"id": cfg.model_id, "dtype": cfg.dtype, "attn_implementation": "flash_attention_2",
                      "freeze_vision": False, "min_pixels": cfg.min_pixels, "max_pixels": cfg.max_pixels,
                      "trust_remote_code": False},
            "lora": {"enabled": False}, "train": {"gradient_checkpointing": False}}
    from .train import load_config
    tcfg = load_config(tcfg)
    processor = load_processor(tcfg)
    model = load_model(tcfg, for_training=False)
    if cfg.adapter:
        require("peft")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, cfg.adapter)
    import torch
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    _CACHE[key] = (model, processor)
    return model, processor


def _run_transformers(items: List[Dict[str, Any]], cfg: InferConfig) -> List[str]:
    import torch
    model, processor = _hf_model(cfg)
    outs = []
    for it in items:
        prompt = processor.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True)
        kw: Dict[str, Any] = {"text": [prompt], "return_tensors": "pt"}
        if it.get("image") is not None:
            kw["images"] = [it["image"]]
        batch = processor(**kw).to(model.device)
        lp = xgrammar_logits_processor(processor.tokenizer, model, it["target"]) if cfg.constrained else None
        gen_kw: Dict[str, Any] = {"max_new_tokens": cfg.max_new_tokens, "num_beams": cfg.num_beams,
                                  "do_sample": cfg.do_sample}
        if cfg.do_sample:
            gen_kw.update(temperature=cfg.temperature, top_p=cfg.top_p)
        if lp is not None:
            gen_kw["logits_processor"] = lp
        with torch.no_grad():
            g = model.generate(**batch, **gen_kw)
        outs.append(processor.batch_decode(g[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)[0])
    return outs


def _run_vllm(items: List[Dict[str, Any]], cfg: InferConfig) -> List[str]:
    require("vllm", "transformers")
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams  # type: ignore
    key = ("vllm", cfg.model_id, cfg.adapter)
    if key not in _CACHE:
        kw = dict(cfg.vllm)
        kw.setdefault("limit_mm_per_prompt", {"image": 1})
        if cfg.adapter:
            kw["enable_lora"] = True
        _CACHE[key] = (LLM(model=cfg.model_id, **kw), AutoProcessor.from_pretrained(cfg.model_id))
    llm, processor = _CACHE[key]
    lora = None
    if cfg.adapter:
        from vllm.lora.request import LoRARequest  # type: ignore
        lora = LoRARequest("sgsl", 1, cfg.adapter)
    outs: Dict[int, str] = {}
    for target in ("full", "constraints"):
        group = [(i, it) for i, it in enumerate(items) if it["target"] == target]
        if not group:
            continue
        sp_kw: Dict[str, Any] = {"max_tokens": cfg.max_new_tokens,
                                 "temperature": cfg.temperature if cfg.do_sample else 0.0, "top_p": cfg.top_p}
        if cfg.constrained:
            sp_kw.update(_vllm_guided_kwargs(target, cfg.vllm_guided))
        reqs = []
        for _, it in group:
            prompt = processor.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True)
            r: Dict[str, Any] = {"prompt": prompt}
            if it.get("image") is not None:
                r["multi_modal_data"] = {"image": it["image"]}
            reqs.append(r)
        res = llm.generate(reqs, SamplingParams(**sp_kw), lora_request=lora)
        for (i, _), o in zip(group, res):
            outs[i] = o.outputs[0].text
    return [outs[i] for i in range(len(items))]


def _run(items: List[Dict[str, Any]], cfg: InferConfig) -> List[str]:
    if cfg.backend == "replay":
        if cfg.raw_output is None:
            raise ValueError("replay backend needs cfg.raw_output")
        return [cfg.raw_output for _ in items]
    if cfg.backend == "transformers":
        return _run_transformers(items, cfg)
    if cfg.backend == "vllm":
        return _run_vllm(items, cfg)
    raise ValueError(f"unknown backend {cfg.backend}")


# ---------------------------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------------------------
def postprocess(raw: str, cfg: Any = None, geometry_text: Optional[str] = None
                ) -> Tuple[Pattern, ConstraintGraph, Dict[str, Any]]:
    """Raw model text -> (pattern, graph, info). The pattern is the solved one when the solver ran."""
    cfg = InferConfig.make(cfg)
    pattern, graph, problems = text_to_pattern(raw, geometry_text=geometry_text)
    info: Dict[str, Any] = {"raw": raw, "problems": problems, "rejected": is_rejected(problems),
                            "n_panels": len(pattern.panels), "n_stitches": len(pattern.stitches),
                            "constraints": graph.summary()}
    if cfg.check_grammar:
        from .grammar_check import check
        info["grammar_ok"], info["grammar_msg"] = check(raw, target="constraints" if geometry_text else "full")
    info["solver"] = {"status": "skipped"}
    if cfg.solve and not info["rejected"]:
        try:
            from sewable.solver import solve  # late import: package built in parallel
        except Exception as e:  # noqa: BLE001
            info["solver"] = {"status": "unavailable", "reason": f"{type(e).__name__}: {e}"}
        else:
            t0 = time.time()
            try:
                res = solve(pattern, graph)
                info["solver"] = {"status": "converged" if res.converged else "not_converged",
                                  "max_residual_mm": float(getattr(res, "max_residual_mm", float("nan"))),
                                  "iterations": int(getattr(res, "iterations", -1)),
                                  "unsolvable": list(getattr(res, "unsolvable", [])),
                                  "seconds": time.time() - t0}
                info["unsolved_pattern"] = pattern
                pattern = res.pattern
            except Exception as e:  # noqa: BLE001
                info["solver"] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
    return pattern, graph, info


def _item(image=None, text=None, cfg: Optional[InferConfig] = None, geometry_text=None, source_text=None,
          instruction=None) -> Dict[str, Any]:
    cfg = cfg or InferConfig()
    task = infer_task(image, text, geometry_text, source_text)
    pil = _as_pil(image) if cfg.backend != "replay" else image
    msgs = build_messages(task, image="<image>" if image is not None else None, caption=text,
                          geometry=geometry_text, source_text=source_text, instruction=instruction or text,
                          compact=cfg.compact_mirror, system=cfg.system_prompt)
    return {"task": task, "messages": msgs, "image": pil, "geometry_text": geometry_text,
            "target": "constraints" if task == "geo2con" else "full"}


def generate(image=None, text=None, cfg: Any = None, *, geometry_text: Optional[str] = None,
             source_text: Optional[str] = None, instruction: Optional[str] = None
             ) -> Tuple[Pattern, ConstraintGraph, Dict[str, Any]]:
    """Generate one pattern. image: path or PIL image; text: caption (or edit instruction with source_text).
    Returns (pattern, constraint graph, info) with info = raw text, problems, grammar flag, solver summary."""
    c = InferConfig.make(cfg)
    it = _item(image, text, c, geometry_text, source_text, instruction)
    t0 = time.time()
    raw = _run([it], c)[0]
    p, g, info = postprocess(raw, c, geometry_text)
    info.update({"task": it["task"], "backend": c.backend, "gen_seconds": time.time() - t0})
    return p, g, info


def generate_many(inputs: Sequence[Dict[str, Any]], cfg: Any = None
                  ) -> List[Tuple[Pattern, ConstraintGraph, Dict[str, Any]]]:
    """Batch version: inputs are dicts with keys of `generate` (image, text, geometry_text, ...)."""
    c = InferConfig.make(cfg)
    items = [_item(d.get("image"), d.get("text"), c, d.get("geometry_text"), d.get("source_text"),
                   d.get("instruction")) for d in inputs]
    raws = _run(items, c)
    out = []
    for it, raw in zip(items, raws):
        p, g, info = postprocess(raw, c, it["geometry_text"])
        info.update({"task": it["task"], "backend": c.backend})
        out.append((p, g, info))
    return out


def config_dict(cfg: InferConfig) -> Dict[str, Any]:
    return asdict(cfg)
