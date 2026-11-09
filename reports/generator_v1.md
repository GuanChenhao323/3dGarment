# Generator v1: full-data reference in geometry-text vocabulary v1 (D-038, D-044)

Generator v1 is the F1p recipe trained on the full freeze data in vocabulary v1 (`sgsl-1`, arc item
`["arc", r, large, side]`). D-044 accepts it as the encoding-v1 full-data reference. Generator v2 is the same
recipe in vocabulary v2 (D-042, D-043).

## 1. Training

| item | value |
|---|---|
| config | `configs/sft_qwen3vl_4b_gen_v1.yaml` (Qwen3-VL-4B, LoRA r 32, 1 epoch, cosine, warmup 3 %, seed 0) |
| train | `sft/freeze_mix`, 211,374 records, half perturbed by sha1(id) parity (105,748), lengths shown |
| val loss | `sft/freeze_len` val, first 500 |
| card | physical GPU 2 (visible 1) |
| run | 5 Nov 15:41 EST to 9 Nov 00:04 EST, 6,606 steps, 43 to 47 s/step (95 s while CPU builds ran on 5 Nov) |
| eval loss | 0.0101 (step 500), 0.0049 (2,936), 0.0038 (4,631), 0.0033 (6,402), 0.00327 (final) |
| kept | checkpoint-5500, 5750, 6000, 6250, 6500, 6606, final |

## 2. Val generations

The first 500 records of the freeze val (5,722 records, design- and body-disjoint from train) in three input
conditions with the same ids and targets (D-040). Each was predicted with the final adapter, in vocabulary v1, from
checkout 6315744, batch 8, on free cards (D-043):

- clean (`sft/freeze_len`): visible 1, 9 Nov 00:04 to 04:35;
- perturbed (`sft/freeze_pert`, seam error 2 to 10 mm at p 0.5, vertex noise 3 mm): visible 3, 00:05 to 05:06;
- sparse (`sft/freeze_sparse`, seam error 2 to 10 mm at p 0.1, at least one, no vertex noise): visible 2,
  01:37 to 06:10.

They were graded by `scripts/ablation_grade.py` at commit a63284c with the view check on. The view is the
prediction's own records, so the input condition and the vocabulary match (500 shared, 0 mismatches). Targets are
carry_declared (D-034), graded as declared.

| condition | n | P | R | rejection | seam_equal | ease | gather | mirror | dimension | gather ≤ 3 mm | rule all-correct, ≥ 2 stitches |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 500 | 0.9884 | 0.9887 | 0.4 % | 1.000 | 0.927 | 0.951 | 0.998 | 1.000 | 0.933 | 0.975 |
| perturbed | 500 | 0.9748 | 0.9761 | 0.0 % | 0.999 | 0.798 | 0.921 | 0.998 | 1.000 | 0.455 | 0.946 |
| sparse | 500 | 0.9844 | 0.9838 | 0.6 % | 1.000 | 0.885 | 0.938 | 0.992 | 1.000 | 0.840 | 0.964 |

Rejection reasons: clean 2 edge_in_two_relations, 1 stitch_without_relation. Perturbed none. Sparse 2
edge_in_two_relations, 1 stitch_without_relation, 1 gather_below_floor.

These 500 records are part of the full freeze val, not the 502-record ablation val, so they are not paired with the
10K ablation arms.

## 3. Reading across encodings (D-042, arc report §9)

- Rows that do not use the geometry can be compared row against row with generator v2 on every input: P, R,
  per-type recall, rejection and rule all-correct.
- Rows measured on the decoded geometry are gather ≤ 3 mm and the ratio guard. Here they are measured on the shown
  geometry decoded in v1, which carries the v1 arc error on arc stitches, and that error is larger on perturbed input.
  They are compared across encodings only on clean input, or with the reference geometry named.
- From the freeze on, the default reference for these rows is the shown geometry of the same condition decoded in
  v2 (D-042 iii).

## 4. Checkpoint-5500 against the final adapter (D-044 item 1)

Pending. checkpoint-5500 is to be predicted on the same 500 records, clean and perturbed, then graded paired against
the final adapter. If neither condition moves by more than 1 pp in P, R, per-type recall or rejection, no second
epoch is planned for generator v2.

## 5. S1 on the sparse val (D-044 item 2)

Pending. This is the share of GT seam_equal relations predicted ease or gather, for injected stitches, neighbours
whose shown length moved, and untouched stitches.
