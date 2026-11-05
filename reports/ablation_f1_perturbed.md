# F1 on perturbed input (D-037)

D-037 tests whether F1's declared seam types survive geometry error. Clean val cannot show this: in the clean GT the
type of an original relation is a function of the two shown lengths. Status: rule baseline done, F1 / f3ii / F1p
generations running (§4).

## 1. Sets

- Perturbed val: the 502 val ids of F1 and f3ii, D-002 parameters as E0 (seam error 2–10 mm on each stitch with
  probability 0.5, at least one; vertex and control-point noise U[−3, 3] mm per coordinate; seed 0, seeded per sample
  id). Targets unchanged. Two builds from `shards_b012`, `sft/f1_pert` with lengths (F1 config) and `sft/f3ii_pert`
  without (f3ii config). Checked over all three splits: same ids, same targets as the clean sets of both arms, every
  record perturbed, and the perturbation record identical between the two builds, so the arms see the same geometry.
- The shown lengths are the perturbed lengths: `geometry_text` takes them from `geo_pat`, the perturbed copy
  (data.py:572–574). In the data, record `garments_5000_0__default_body__rand_0ADI18HWRF` shows 431.2 / 419.8 mm
  on its first stitch where the clean record shows 431.7 / 431.7. The geometry text rounds every vertex to 1 mm, so
  lengths recomputed from the decoded text differ from the shown ones even on the clean val (first 40 records,
  1,003 stitches: median 0.33, max 2.8 mm). Over all 502 records and both edges of every stitch, lines, quads and
  cubics stay within 1.3 mm on both vals. The tail is arcs only: clean p99 3.6, max 14.9 mm (28 of 1,748 arc edges
  over 3 mm), perturbed p99 6.5, max 47.2 mm (43 over 3 mm). So the arc tokens of the geometry text lose length, on
  clean input as well, and the shown length is the exact one. This is a geometry-text precision item for arcs,
  independent of F1, not yet raised as a change.
- Seam error index: `seam_errors[k]` is the shard pattern's stitch order, the geometry text sorts stitches, so the
  split below maps k to its edge pair by rendering the clean pattern with stitch k alone (all mapped). Moving the end
  vertex of one edge also moves the next edge of that panel, so "not injected" stitches can carry a length change
  too, besides the vertex noise.
- F1p train: `sft/f1p`, the 9,891 F1 train ids, 4,948 taken from `sft/f1_pert` (sha1(id)[0] odd) and 4,943 from
  `sft/f1`; val loss on the clean F1 val. Config `configs/sft_qwen3vl_4b_f1p.yaml`.

## 2. Rule baseline (reference row, never a system component)

Type from the shown lengths alone: |la − lb| ≤ 1 mm → seam_equal; long / short ≤ 1.10 → ease with r_max = ratio − 1;
above → gather with r = ratio; long side first. Every non-seam GT constraint is copied, so the non-seam types score
1.0 by construction and only the seam rows measure the rule. Graded by `scripts/ablation_grade.py`, view b
(clean: `sft/f3ii`; perturbed: `sft/f3ii_pert`).

| set | P = R | seam_equal | ease | gather | gather ≤ 3 mm | split seams size ≥ 2 all correct |
|---|---|---|---|---|---|---|
| clean | 0.913 | 0.889 | 0.843 | 0.920 | 0.991 | 0.784 |
| perturbed | 0.424 | 0.171 | 0.323 | 0.729 | 0.988 | 0.199 |

By provenance, view b:

| set | original seam_equal (n 10,586) | original ease (1,128) | original gather (2,190) | carried seam_equal (99) | carried ease (15) | carried gather (162) |
|---|---|---|---|---|---|---|
| clean | 0.897 | 0.855 | 0.979 | 0.000 | 0.000 | 0.111 |
| perturbed | 0.173 | 0.327 | 0.774 | 0.000 | 0.000 | 0.117 |

GT seam_equal relations given ease or gather by the rule:

| set | injected stitches (n 5,246) | not injected, noise and neighbour moves only (n 5,439) |
|---|---|---|
| clean | 0.109 | 0.113 |
| perturbed | 0.897 | 0.762 |

On clean input the rule gives 10.9 % (injected) and 11.3 % (not injected) of GT seam_equal relations ease or
gather, because their shown lengths differ by more than 1 mm. That is the known clean-GT disagreement the census
measures (0.142 of seams on the 20k build, D-003 requirement); the two agree in size, on different populations and
counting units, not exactly.

Reading: on clean input the rule already reaches ease 0.84 and gather 0.92 (F1 0.92 / 0.94), so most of F1's clean
ease and gather gain is available to a ratio reader; F1 is above the rule overall (0.984 vs 0.913) mainly on
seam_equal (0.999 vs 0.889) and on the carried relations. On perturbed input a ratio reader loses most seam_equal
relations, injected or not, because 3 mm vertex noise alone breaks a 1 mm equality.

## 3. Criteria for F1 − f3ii on the perturbed val, view b (D-037)

- (P1) seam_equal recall not more than 2 pp lower.
- (P2) overall precision and recall each not more than 1 pp lower.
- Reported with n, no criterion: per-type recall; the seam_equal → ease / gather shares by injected and not
  injected, both arms; schema rejection.

## 4. Runs

| job | card (visible / physical) | start (EST) | expected end (EST) |
|---|---|---|---|
| F1 adapter, perturbed val | 1 / GPU 2 | 4 Nov 20:15 | about 00:45, 5 Nov |
| f3ii adapter, perturbed val | 1 / GPU 2, after F1 | about 00:45 | about 05:15 |
| F1p training, 930 steps | 0 / GPU 1 | 4 Nov 20:15 | about 06:30, 5 Nov |
| F1p perturbed val, then clean val | 0 / GPU 1 | about 06:30 | about 11:00, then about 15:30 |

nvidia-smi before launch (20:13): visible 0 and 1 empty, 0 MiB; visible 2 28,312 MiB and visible 3 534 MiB used by
processes that are not ours, left alone.
