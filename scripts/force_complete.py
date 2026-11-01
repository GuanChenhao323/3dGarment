#!/usr/bin/env python
"""D-030 §3(a): forced completion of the bare stitches in one arm's generations (decode only).

    CUDA_VISIBLE_DEVICES=0 python scripts/force_complete.py --config configs/sft_qwen3vl_4b_f3ii.yaml \
        --records ~/sim_outputs/sft/f3ii/sft.val.jsonl --adapter ~/sim_outputs/runs/abl_4b_f3ii/final \
        --raw ~/sim_outputs/abl/f3ii/raw.jsonl --out ~/sim_outputs/abl/f3ii_forced

Reads the free generations (`raw.jsonl` from predict_sft), completes every record that has a stitch without a
seam relation with `sewable.gen.force.complete` on the same adapter, and writes `<out>/raw.jsonl` (same layout,
gradeable with ablation_grade.py) plus `<out>/forced.jsonl` (one provenance row per bare stitch: forced or the
reason it was not, the declared type, orientation and factor, the candidate scores).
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
    ap.add_argument("--records", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from sewable.gen.force import HFForcer, bare_stitches, complete
    from sewable.gen.schema import text_to_pattern
    from sewable.gen.train import _load_images, load_config, load_model, load_processor, prompt_messages, read_jsonl

    cfg = load_config(a.config)
    recs = {r["id"]: r for r in read_jsonl(os.path.expanduser(a.records))}
    raw = [json.loads(line) for line in open(os.path.expanduser(a.raw))]
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)

    processor = load_processor(cfg)
    model = load_model(cfg, for_training=False)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, os.path.expanduser(a.adapter))
    import torch
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    model.config.use_cache = True

    t0, n_rec, n_forced, n_not = time.time(), 0, 0, 0
    with open(out / "raw.jsonl", "w") as fr, open(out / "forced.jsonl", "w") as ff:
        for x in raw:
            rec = recs.get(x["id"])
            text = x["text"]
            if rec is not None and bare_stitches(text, rec["geometry_text"]):
                prompt = processor.apply_chat_template(prompt_messages(rec), tokenize=False, add_generation_prompt=True)
                imgs = _load_images(rec)
                lm = HFForcer(model, processor, prompt, imgs[0] if imgs else None)
                text, prov = complete(text, rec["geometry_text"], lm)
                n_rec += 1
                for p in prov:
                    n_forced += bool(p["forced"])
                    n_not += not p["forced"]
                    ff.write(json.dumps({"id": x["id"], **p}) + "\n")
            _, _, probs = text_to_pattern(text, geometry_text=rec["geometry_text"] if rec else None)
            fr.write(json.dumps({**x, "text": text, "problems": probs, "forced_from": x["text"] != text}) + "\n")
    summary = {"records_completed": n_rec, "relations_forced": n_forced, "not_forced": n_not,
               "seconds": round(time.time() - t0, 1), "adapter": a.adapter, "raw": a.raw}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
