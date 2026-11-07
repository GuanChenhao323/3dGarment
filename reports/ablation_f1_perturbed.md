# F1 on perturbed input (D-037)

D-037 tests whether F1's declared seam types survive geometry error. Clean val cannot show this: in the clean GT the
type of an original relation is a function of the two shown lengths. Status: F1, f3ii and F1p perturbed vals graded (§5);
F1p clean val running (§4).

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
| F1 adapter, perturbed val | 1 / GPU 2 | 4 Nov 20:15 | 4 Nov 23:58 (done) |
| f3ii adapter, perturbed val | 1 / GPU 2, after F1 | 23:58 | 5 Nov 02:58 (done) |
| F1p training, 930 steps | 0 / GPU 1 | 4 Nov 20:15 | 5 Nov 06:30 (done) |
| F1p perturbed val, then clean val | 0 / GPU 1 | 06:30, then 11:03 | 11:03, then 15:35 (done) |
| generator v1 (D-038), 6,606 steps | 1 / GPU 2 | 5 Nov 15:41 | 8 Nov about 22:00 to 24:00 (step 2,936 at 7 Nov 02:18, about 43 s per step) |
| sparse val builds (CPU), then F1p, f3ii, F1 sparse val (D-039) | 0 / GPU 1 | 15:47, F1p 15:51, f3ii 20:24, F1 00:30 | F1p 20:24, f3ii 00:30 (done), F1 about 05:00 |
| diagnostic (c) builds (CPU, nice 19), then F1p, f3ii | 0 / GPU 1, after F1 sparse | 5 Nov 22:02, F1p 6 Nov 05:08, f3ii 09:47 | F1p 09:47, f3ii 12:43 (done) |
| sparse freeze build with lengths, CPU only, no mix (D-039 item 4) | CPU | 5 Nov 15:47 | done, check passed |

nvidia-smi before launch (20:13): visible 0 and 1 empty, 0 MiB; visible 2 28,312 MiB and visible 3 534 MiB used by
processes that are not ours, left alone.

## 5. Results on the perturbed val, view b (graded 5 Nov 11:55 EST)

Paired differences against f3ii on the same 502 perturbed records, 95 % bootstrap intervals, pp.

| row | rule | f3ii | F1 | F1 − f3ii | F1p | F1p − f3ii |
|---|---|---|---|---|---|---|
| (P1) seam_equal recall (n 10,685) | 0.171 | 0.966 | 0.866 | −10.05 [−11.60, −8.52] **fail** | 0.996 | +2.96 [+2.31, +3.64] pass |
| (P2) precision | 0.424 | 0.845 | 0.813 | −3.20 [−4.97, −1.46] **fail** | 0.954 | +10.97 [+9.68, +12.27] pass |
| (P2) recall | 0.424 | 0.721 | 0.723 | +0.25 [−1.57, +2.08] pass | 0.956 | +23.55 [+22.00, +25.17] pass |
| ease recall (n 1,143) | 0.323 | 0.570 | 0.293 | −27.65 [−35.13, −19.92] | 0.683 | +11.37 [+5.15, +17.69] |
| gather recall (n 2,352) | 0.729 | 0.392 | 0.663 | +27.04 [+21.00, +33.32] | 0.872 | +47.96 [+42.41, +53.56] |
| mirror recall (n 1,285) | 1.0 (copied) | 0.114 | 0.732 | +61.87 | 0.997 | +88.33 |
| dimension recall (n 2,232) | 1.0 (copied) | 0.300 | 0.306 | +0.54 | 0.968 | +66.76 |
| dart recall (n 141) | 1.0 (copied) | 0.993 | 0.929 | −6.38 | 1.000 | +0.71 |
| gather ≤ 3 mm share, against the shown (perturbed) geometry | 0.988 | 0.182 | 0.618 | +43.60 | 0.461 | +27.91 |
| split seams size ≥ 2 all correct | 0.199 | 0.709 | 0.673 | −3.69 [−6.57, −0.79] | 0.918 | +20.86 |
| schema rejection | 0 | 0.026 | 0.379 | +35.26 [+30.68, +39.64] | 0.008 | −1.79 [−3.39, −0.40] |
| clean parse | | 0.930 | 0.590 | | 0.936 | |

Rejection reasons: f3ii stitch_without_relation 4, edge_in_two_relations 10; F1 stitch_without_relation 116,
edge_in_two_relations 117, gather_below_floor 7 (grammar failure on 4 of 502); F1p edge_in_two_relations 2,
gather_below_floor 2.

GT seam_equal relations predicted ease or gather (none = no relation on that edge pair):

| arm | injected (n 5,246): ease / gather / none | not injected, noise and neighbour moves only (n 5,439): ease / gather / none |
|---|---|---|
| rule | 0.715 / 0.183 / 0 | 0.680 / 0.083 / 0 |
| f3ii | 0.007 / 0.028 / 0.000 | 0.007 / 0.023 / 0.005 |
| F1 | 0.101 / 0.054 / 0.026 | 0.078 / 0.033 / 0.018 |
| F1p | 0.004 / 0.000 / 0 | 0.005 / 0.000 / 0 |

By provenance (recall): original seam_equal f3ii 0.966, F1 0.866, F1p 0.996; carried gather (n 162) f3ii 0.265,
F1 0.185, F1p 0.259; carried ease (n 15) f3ii 0.133, F1 0, F1p 0.

F1p − F1 on the perturbed val: P +14.17 [+13.07, +15.25], R +23.30 [+22.04, +24.42], seam_equal +13.01
[+11.55, +14.48], rejection −37.05 pp.

Reading:
- F1 fails P1 and P2 precision. Shown lengths that disagree are followed into ease and gather on 15 % of injected
  and 11 % of not-injected GT seam_equal stitches, against 3 % for f3ii. On top of that, 38 % of F1's records are
  rejected by the schema, mostly a stitch left without a relation or an edge given two. F1 sits between the rule and
  f3ii on seam_equal, which is the behaviour D-037 was built to catch.
- F1p passes P1 and P2 on this val. It keeps seam_equal through the perturbation (0.4 % turned into ease), and
  the half of its training records with perturbed input taught it to declare mirror and dimension under noise
  as well, where f3ii drops to 0.11 and 0.30. Those two types inflate its overall P and R gains, so the seam rows are
  the fair comparison: seam_equal +2.96, ease +11.37, gather +47.96 pp.
- F1p is still lower than the rule's ceiling on the gather factor (≤ 3 mm share 0.461): under perturbation the
  exact factor is not recoverable from the shown lengths, and F1p does not copy them.
- F1p clean val: §6.
- f3ii's own mirror (0.114) and dimension (0.300) recall fall on perturbed input, so the E0-style perturbed
  numbers for every arm trained on clean input only are low there; this is a property of clean training, not of F1.

Training: F1p 930 steps on visible 0 (physical GPU 1), 20:15–06:30 EST, 36,912 s; clean-val loss 0.00566 at the end
(F1 0.00508).

Diagnostic (d), relations not emitted versus wrong values (perturbed val): f3ii leaves 1,139 of 1,285 GT mirror
relations and 1,491 of 2,232 dimension quantities unemitted, so its mirror and dimension loss is omission, not wrong
values. Emitted: F1p mirror 1,281, dimension 2,161; F1 941 and 716.

Diagnostic (a), gather factor against the GT factor, as mm on the clean short side (`~/scratch/gather_factor.py`):

| arm | input | gathers typed | median mm | p90 mm | ≤ 3 mm, share of all GT gathers |
|---|---|---|---|---|---|
| rule | perturbed | 2,153 | 5.32 | 16.44 | 0.295 |
| f3ii | perturbed | 1,960 | 13.57 | 78.48 | 0.187 |
| F1 | perturbed | 1,991 | 5.13 | 18.93 | 0.304 |
| F1p | perturbed | 2,228 | 2.89 | 12.70 | 0.484 |
| rule | clean | | 0.14 | | 0.903 |
| f3ii | clean | | 11.34 | | 0.238 |
| F1 | clean | | 0.05 | | 0.912 |

Against the GT factor F1p is the closest arm on perturbed input (median 2.9 mm), below the rule's 5.3 mm, so the
0.461 share in §5 (against the shown geometry) understates it; F1p does not copy the perturbed lengths.

Diagnostic (c), larger noise than F1p was trained on: Gaussian vertex noise sigma 2.5 mm bounded at 5 mm, seam error
10–20 mm on each stitch with p 0.5, seed 0, the same 502 ids and targets (`sft/f1_ood`, `sft/f3ii_ood`, build check
passed). Generated 6 Nov 05:08–12:43 EST on visible 0, graded 7 Nov 02:15 EST. View b, F1p − f3ii paired, pp:

| row | f3ii | F1p | F1p − f3ii [95 % CI] | F1p on the §5 perturbed val |
|---|---|---|---|---|
| precision | 0.840 | 0.922 | +8.18 [+6.85, +9.63] | 0.954 |
| recall | 0.706 | 0.916 | +20.98 [+19.35, +22.64] | 0.956 |
| seam_equal recall | 0.966 | 0.974 | +0.87 [−0.17, +1.84] | 0.996 |
| ease recall | 0.560 | 0.542 | −1.84 [−7.44, +3.59] | 0.683 |
| gather recall | 0.404 | 0.759 | +35.46 [+29.42, +41.55] | 0.872 |
| mirror recall | 0.069 | 0.988 | +91.83 | 0.997 |
| dimension recall | 0.207 | 0.948 | +74.15 | 0.968 |
| split seams size ≥ 2 all correct | 0.710 | 0.853 | +14.32 [+12.06, +16.66] | 0.918 |
| schema rejection | 0.016 | 0.022 | +0.60 [−1.00, +2.19] | 0.008 |

GT seam_equal predicted ease / gather / none (`~/scratch/seam_split.py`):

| arm | injected 10–20 mm (n 5,246) | not injected (n 5,439) |
|---|---|---|
| f3ii | 0.007 / 0.027 / 0.000 | 0.010 / 0.022 / 0.005 |
| F1p | 0.014 / 0.016 / 0.002 | 0.011 / 0.007 / 0.001 |

Carried gather (n 162): F1p keeps 127 as gather, gather→ease 34; f3ii 146 and 16.

Reading: beyond its training range F1p loses part of its seam margin. Its injected seam_equal → ease or gather share
rises from 0.4 % (§5) to 3.0 %, level with f3ii's 3.4 %, and its seam_equal gain over f3ii is no longer separable
from zero; ease recall falls to f3ii's level. It does not fall below f3ii on any seam row, and it keeps the gather,
mirror and dimension gains, which f3ii loses to the noise (mirror 0.07, dimension 0.21). Rejection stays at 2 %.
So the perturbed training holds the declared type under errors up to about twice its training range, with a smaller
margin; no criterion was set for (c) and this is a record.

## 6. F1p on the clean val, view b (graded 5 Nov 15:40 EST)

D-038 start conditions, paired against f3ii on the same 502 clean records:

| condition | threshold | f3ii | F1 | F1p | F1p − f3ii [95 % CI] | result |
|---|---|---|---|---|---|---|
| overall precision | > 0.891 | 0.891 | 0.984 | 0.981 | +9.02 [+8.06, +10.04] | pass |
| overall recall | > 0.891 | 0.891 | 0.985 | 0.982 | +9.10 [+8.14, +10.10] | pass |
| seam_equal recall | ≥ 0.975 | 0.985 | 0.999 | 1.000 | +1.50 [+0.98, +2.09] | pass |
| schema rejection | ≤ 2 % | 0.2 % | 0.4 % | 1.4 % (7 of 502) | +1.20 [+0.20, +2.39] | pass |
| guard (b), carried gather full recall (plan §4, not a D-038 condition) | not > 5 pp lower | 0.327 (n 162) | 0.340 | 0.210 | −11.7 (level) | **miss**, recorded cost (D-039) |

Other rows, view b (no criterion): ease 0.884, gather 0.930, gather ≤ 3 mm share 0.955, split seams size ≥ 2 all
correct 0.964, guard (a) 0.801 (n 161). Rejections: edge_in_two_relations 5, stitch_without_relation 5 (records can
carry both). View a: P 0.973, R 0.990.

F1p − F1 on the clean val, view b: P −0.34 [−0.68, −0.03], R −0.31 [−0.63, +0.02], seam_equal +0.04 [0, +0.12], ease
−3.94 [−7.20, −1.00], gather −0.64 [−2.11, +1.00], rejection +1.00 [−0.20, +2.19], split seams size ≥ 2 −0.61
[−1.16, −0.07] pp. So the perturbed half costs F1p under 1 pp on clean P and R and about 4 pp on clean ease.

Carried gather (n 162), the signal D-037 named: full recall f3ii 0.327, F1 0.340, F1p 0.210; type kept gather f3ii
152, F1 132, F1p 108, with gather→ease 52 (f3ii 10, F1 28). On the perturbed val F1p kept 121 of 162. On clean input,
where the shown lengths are exact, F1p follows the length ratio over the declared gather on a third of the carried
gathers, more than F1. This is not one of the four D-038 conditions; by the plan §4 guard (b) threshold (not more than
5 pp below f3ii) it reads −11.7 pp, a miss. D-039 records it as a cost of the F1p recipe, not a veto by itself:
52 of 162 carried gathers declared ease on clean input, 2.2 % of the val gathers (2,352). Generator v1 keeps running
(§7). Whether the mix must change is decided by the sparse-injection test (§8).

## 7. Generator v1 start (D-038)

All four conditions in §6 hold. `sft/freeze_mix` written 14:10 EST, check passed (train 211,374, of them 105,748
perturbed and 105,626 clean; perturbed val, test and both probes same ids and same targets as the clean sets, every
record perturbed). nvidia-smi before launch: visible 1 0 MiB and no process. Started 15:41:22 EST, 5 Nov, on visible 1
= physical GPU 2 only, config `configs/sft_qwen3vl_4b_gen_v1.yaml` (1 epoch, 6,606 steps, save_total_limit 6, seed 0),
log `runs/gen_v1_4b/train.log`. First step 44 s; at 35 to 39 s per step the run ends about 8 Nov 08:00 to 16:00 EST.

## 8. Sparse injection (D-039)

Set: the 502 val ids, vertex noise 0, seam error 2–10 mm on each stitch with probability 0.1 (at least one), seed 0,
seeded per sample id, targets unchanged, lengths from the injected geometry. Two builds from `shards_b012` with the
same injection record, `sft/f1_sparse` with lengths (F1p and F1) and `sft/f3ii_sparse` without (f3ii). The perturbed
val (§1) moves every vertex, so it never shows geometry that is exact except for a few wrong seams; this set does.

Criterion (S1): on the injected GT seam_equal stitches, the share predicted ease or gather by F1p is not more than
5 pp above f3ii's, paired interval. Reported with n: the same share by error size (2–5 mm, 5–10 mm) and for the
neighbour edges that moved; per-type recall; schema rejection; the rule's row.

Order on visible 0 = physical GPU 1: F1p, then f3ii, then F1. Physical GPU 2 stays with the training run. Diagnostic
(c) follows after this test.

Build check: 502 val records, 1,440 injected stitches (at least one per record), ids, targets and injection record
identical between the two builds and to the clean sets, 0 unmapped. Classes of GT seam_equal relations
(`~/scratch/sparse_s1.py`): injected 1,066 (|delta| 2–5 mm 371, 5–10 mm 695); neighbour moved (not injected, shown
length differs from the clean val by more than 0.1 mm) 558; untouched 9,061.

F1p graded 5 Nov 21:55 EST (generation 15:51–20:24). GT seam_equal predicted ease / gather / none:

| class | n | rule | F1p | f3ii | F1 |
|---|---|---|---|---|---|
| injected | 1,066 | 0.680 / 0.189 / 0 | 0.008 / 0 / 0 | 0.003 / 0.011 / 0 | 0.105 / 0.039 / 0.049 |
| injected 2–5 mm | 371 | 0.800 / 0.073 / 0 | 0.005 / 0 / 0 | 0.003 / 0.013 / 0 |0.089 / 0.030 / 0.024 |
| injected 5–10 mm | 695 | 0.616 / 0.250 / 0 | 0.009 / 0 / 0 | 0.003 / 0.010 / 0 |0.114 / 0.045 / 0.062 |
| neighbour moved | 558 | 0.522 / 0.102 / 0 | 0.004 / 0 / 0.002 | 0.002 / 0.007 / 0 |0.066 / 0.020 / 0.023 |
| untouched | 9,061 | 0.100 / 0.011 / 0 | 0.001 / 0 / 0.000 | 0.003 / 0.011 / 0 |0.010 / 0.003 / 0.001 |

F1p gives 8 of 1,066 injected seam_equal stitches ease (0.75 %), none gather. A share is not negative, so F1p − f3ii
is at most +0.75 pp and (S1, ≤ +5 pp) holds whatever f3ii shows (D-040).

(S1) paired, F1p − f3ii, share predicted ease or gather, 95 % record bootstrap (graded 6 Nov 00:35 EST, f3ii
generated 20:24–00:30):

| class | n | f3ii | F1p | F1p − f3ii [95 % CI] |
|---|---|---|---|---|
| injected | 1,066 | 0.0141 | 0.0075 | −0.66 [−1.79, +0.39] **pass** (≤ +5) |
| injected 2–5 mm | 371 | 0.0162 | 0.0054 | −1.08 [−2.99, +0.29] |
| injected 5–10 mm | 695 | 0.0129 | 0.0086 | −0.43 [−1.53, +0.83] |
| neighbour moved | 558 | 0.0090 | 0.0036 | −0.54 [−1.69, +0.50] |
| untouched | 9,061 | 0.0147 | 0.0010 | −1.37 [−1.93, −0.86] |

f3ii's share is the same on injected and untouched seams (1.4 % and 1.5 %), so it does not react to the injected
error, and F1p is at or below it in every class. Neither arm reads the injected length difference as ease or gather;
the rule reads 87 % of them so.

Overall, view b (`sft/f3ii_sparse`): rule P = R 0.842, seam_equal 0.787, ease 0.749, gather 0.889. F1p P 0.977,
R 0.978; seam_equal 0.998, ease 0.882, gather 0.914, mirror 0.995, dimension 0.985, dart 1.0; gather ≤ 3 mm share
0.858; split seams size ≥ 2 all correct 0.952; schema rejection 1.2 % (6 of 502: stitch_without_relation 4,
edge_in_two_relations 2); clean parse 0.934. f3ii P 0.889, R 0.881; seam_equal 0.986, ease 0.584, gather 0.447,
mirror 0.887, dimension 0.974, dart 1.0; gather ≤ 3 mm share 0.286; split seams size ≥ 2 0.755; rejection 0.6 %
(3 of 502); clean parse 0.936. F1p − f3ii, view b: P +8.77 [+7.85, +9.72], R +9.71 [+8.80, +10.64], seam_equal
+1.24 [+0.71, +1.78], ease +29.83 [+24.19, +35.76], gather +46.64 [+41.68, +51.56], rejection +0.60 [−0.60, +1.79],
split seams size ≥ 2 +19.76 [+17.67, +21.96] pp. f3ii keeps 150 of 162 carried gathers as gather.

Carried gather on this set (n 162): F1p keeps gather on 110, gather→ease 50, full recall 0.216, the same as on the
clean val (108, 52, 0.210). The sparse errors elsewhere in a garment do not change it: F1p keeps the declared type
on the injected seams and follows the exact shown ratio on the carried gathers alike.

F1 (clean lengths only, no perturbed training) graded 6 Nov 05:10 EST (generation 00:30–05:06), the same paired
bootstrap against f3ii, share predicted ease or gather:

| class | n | f3ii | F1 | F1 − f3ii [95 % CI] |
|---|---|---|---|---|
| injected | 1,066 | 0.0141 | 0.1445 | +13.04 [+10.55, +15.57] |
| injected 2–5 mm | 371 | 0.0162 | 0.1186 | +10.24 [+6.65, +13.74] |
| injected 5–10 mm | 695 | 0.0129 | 0.1583 | +14.53 [+11.71, +17.60] |
| neighbour moved | 558 | 0.0090 | 0.0860 | +7.71 [+4.92, +10.48] |
| untouched | 9,061 | 0.0147 | 0.0130 | −0.17 [−0.96, +0.62] |

F1 is the arm the perturbation was added against, and it shows the failure (S1) guards. On untouched seams it is level
with f3ii; on injected seams it gives 14.5 % ease or gather, rising with the error size, and a further 4.9 % are left
without a relation. Neighbour edges moved by an injection are pulled along (8.6 %). F1 would not pass (S1); F1p,
trained with half its inputs perturbed, removes the effect (0.75 %).

Overall, view b: F1 P 0.956, R 0.947; seam_equal 0.966, ease 0.842, gather 0.889, mirror 0.945, dimension 0.966,
dart 1.0; gather ≤ 3 mm share 0.847; split seams size ≥ 2 all correct 0.896; schema rejection 13.9 % (70 of 502;
reasons stitch_without_relation 55, edge_in_two_relations 23, gather_below_floor 4). F1 − f3ii, view b: P +6.73
[+5.57, +7.89], R +6.60 [+5.46, +7.75], seam_equal −2.00 [−2.87, −1.14], ease +25.81 [+18.69, +32.69], gather +44.22
[+38.94, +49.47], rejection +13.35 [+10.16, +16.33], split seams size ≥ 2 +14.10 [+11.66, +16.55] pp. Carried gather:
F1 keeps 108 of 162, gather→ease 54. The high rejection is the injected length differences breaking the relation
structure; F1p's rejection on the same set is 1.2 %.
