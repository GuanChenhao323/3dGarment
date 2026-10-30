"""R2 generator stack: constrained-sketch text format, SFT data, Qwen3-VL fine-tuning, inference, metrics.

Runnable everywhere (numpy/stdlib): `schema`, `grammar_check`, `metrics`, `data`, `synth_data`.
`train` and `infer` import torch / transformers / peft / vllm / xgrammar lazily inside functions.
See docs/gen.md for the format spec, token budget, training recipe and the E0 pilot protocol.
"""
from .schema import (CONSTRAINT_TOKENS, FORMAT_VERSION, pattern_to_text, text_to_pattern, json_schema,  # noqa: F401
                     grammar_ebnf, token_stats, is_rejected, mirror_panel)
from .metrics import constraint_pr, geometry_delta  # noqa: F401
