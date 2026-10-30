#!/usr/bin/env python
"""Run a trained LoRA over an SFT split and write predictions in the `ours` layout for the E0 / E1 harnesses.

    CUDA_VISIBLE_DEVICES=0 python scripts/predict_sft.py --config configs/sft_qwen3vl_4b_clean.yaml \
        --records ~/sim_outputs/sft/clean/sft.test.jsonl --adapter ~/sim_outputs/runs/e0_4b_clean/final \
        --out ~/sim_outputs/pilot4b/clean [--limit 500] [--batch-size 8]

Writes `<out>/pred/<garment_id>.pattern.json + .constraints.json` (the model's output decoded with
`schema.text_to_pattern`; for geo2con the panels and stitches come from the record's input geometry), the same for
the record's target under `<out>/gt/` (provenance 'harvested', the exact supervision the model was trained on, so
D-005/D-013 filters apply to both sides), `<out>/raw.jsonl` (prompt id, raw text, decode problems) and
`<out>/summary.json` (constraint P/R from `train.evaluate_generations`, rejection and grammar rates, timing).
Without --adapter the base model is evaluated.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--records", required=True, help="SFT jsonl (e.g. sft.test.jsonl)")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    a = ap.parse_args(argv)

    from sewable.gen.data import target_type_set
    from sewable.gen.schema import text_to_pattern
    from sewable.gen.train import (evaluate_generations, generate_texts, load_config, load_model, load_processor,
                                   read_jsonl, target_of)

    cfg = load_config(a.config)
    recs = read_jsonl(os.path.expanduser(a.records))[: a.limit]
    out = Path(os.path.expanduser(a.out))
    (out / "pred").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)

    processor = load_processor(cfg)
    tok = getattr(processor, "tokenizer", processor)
    tok.padding_side = "left"                      # batched greedy decoding needs left padding
    model = load_model(cfg, for_training=False)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, os.path.expanduser(a.adapter))
    import torch
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    mnt = a.max_new_tokens or int(cfg.get("eval", {}).get("max_new_tokens", 4096))
    outs = generate_texts(model, processor, recs, mnt, batch_size=a.batch_size)
    secs = time.time() - t0

    with open(out / "raw.jsonl", "w") as raw:
        for rec, text in zip(recs, outs):
            gid = str(rec.get("garment_id") or rec["id"]).replace(":", "_")
            geo = rec.get("geometry_text") if rec.get("target_format") == "constraints" else None
            p, g, probs = text_to_pattern(text, geometry_text=geo, name=gid)
            p.save(out / "pred" / f"{gid}.pattern.json")
            g.save(out / "pred" / f"{gid}.constraints.json")
            gp, gg, _ = text_to_pattern(target_of(rec), geometry_text=geo, provenance="harvested", name=gid)
            gp.save(out / "gt" / f"{gid}.pattern.json")
            gg.save(out / "gt" / f"{gid}.constraints.json")
            raw.write(json.dumps({"id": rec["id"], "garment_id": gid, "task": rec.get("task"), "text": text,
                                  "problems": probs}) + "\n")
    ev = evaluate_generations(recs, outs, types=target_type_set(cfg.get("data_build") or {}))
    summary = {"n": len(recs), "seconds": round(secs, 1), "adapter": a.adapter, "records": a.records,
               "config": a.config, "eval": ev}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "eval"}
                     | {k: ev.get(k) for k in ("reject_rate", "constraint_precision", "constraint_recall")}, default=str))


if __name__ == "__main__":
    main()
