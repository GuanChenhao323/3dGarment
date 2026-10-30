#!/usr/bin/env python
"""SFT of Qwen3-VL on SGSL (thin wrapper over sewable.gen.train.main).

    accelerate launch --num_processes 8 scripts/train_sft.py --config configs/sft_qwen3vl_8b.yaml
    torchrun --nproc_per_node 8 scripts/train_sft.py --config configs/sft_qwen3vl_4b_pilot.yaml \
        --set train.output_dir=runs/e0_pilot data.train=data/e0/sft.train.jsonl
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from sewable.gen.train import main  # noqa: E402

if __name__ == "__main__":
    print(main(argv=sys.argv[1:]))
