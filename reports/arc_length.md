# Arc edges in the geometry text: length error, cause and options (D-037 item 4, D-041 item 5)

Measured 7 Nov 2026, finished 02:47 EST, on CPU (nice 19, one thread), `~/scratch/arc_census.py`, output
`~/sim_outputs/arc_census.json`. No encoding was changed; this report is for the supervisor's ruling.

## 1. Population

All 225,185 garments of `shards_full` (the freeze source: train 213,636, val 5,762, test 5,787); 170,714 have at
least one arc edge, 1,378,648 arc edges in all, 777,344 of them on a stitch. Shares below are of all 225,185
garments. Each arc edge is encoded the way `pattern_to_obj` does it (canonical panel vertices rounded to 1 mm,
edge parameters relative to the rounded endpoints) and its length after decoding is compared with the true length.
The simulation was checked against the real `geometry_text` → `text_to_pattern` round trip on two garments, edge by
edge (for example a skirt_front arc of 1,016.92 mm decodes to 1,022.90 mm in both).

## 2. Cause

An arc is written as `["arc", radius, large_arc, side]` with the radius rounded to 1 mm, between endpoints rounded
to 1 mm. With the radius fixed, the sweep is θ = 2 asin(c / 2r), so dL/dc = 1 / √(1 − (c / 2r)²): the length is
ill-conditioned in the chord as the arc nears a half circle. At c / 2r = 0.977 (a skirt hem, r 375 mm) a 1 mm change
of chord moves the length by about 4.7 mm; at c / 2r → 1 the decoder clamps r to c / 2 and the error is unbounded in
principle (max seen 93 mm). GarmentCode skirts and waistbands put many arcs close to a half circle.

Current-encoding errors by c / 2r of the true arc:

| c / 2r | arc edges | > 1 mm | > 3 mm |
|---|---|---|---|
| < 0.8 | 1,006,660 | 32,566 (3.2 %) | 1,778 (0.2 %) |
| 0.8–0.95 | 226,467 | 79,250 (35 %) | 5,524 (2.4 %) |
| 0.95–0.99 | 59,047 | 44,083 (75 %) | 20,627 (35 %) |
| ≥ 0.99 | 86,474 | 56,202 (65 %) | 36,785 (43 %) |

Cause split (stitched arc edges, n 777,344; garments with a stitched arc edge off by more than 3 mm):
endpoint rounding alone 5.5 %, radius rounding alone 4.3 %, both (the encoding now) 3.0 %. Both parts are
ill-conditioned on their own; the two partly cancel in the current encoding, so making only the radius finer does
not help (option A below).

## 3. Size now

| | edge p50 | edge p99 | edge max | garments > 1 mm | garments > 3 mm |
|---|---|---|---|---|---|
| all arc edges | 0.41 | 13.3 | 93.1 | 69,419 (30.8 %) | 23,734 (10.5 %) |
| stitched arc edges | 0.36 | 9.7 | 93.1 | 24,367 (10.8 %) | 6,770 (3.0 %) |

By split, any arc edge: val 1,727 / 616 of 5,762, test 1,745 / 587 of 5,787 (> 1 mm / > 3 mm). The earlier figure
(D-037: 28 of 1,748 stitched arc edges over 3 mm, 1.6 %) was the 502-record ablation val; on all stitched arc edges
it is 21,769 of 777,344 (2.8 %), the same order. Lines, quads and cubics stay within 1.3 mm (endpoint rounding).

## 4. Options

Each keeps the endpoints at 1 mm. Errors are against the true length; tokens are Qwen3-VL tokens for the edge item,
mean per arc (garments with arcs have 8.1 arcs on average).

| option | edge item | stitched p99 / max mm | garments > 1 mm, any arc | garments > 3 mm | tokens per arc | tokens per arc garment |
|---|---|---|---|---|---|---|
| now | `["arc",r,large,side]`, r at 1 mm | 9.7 / 93.1 | 30.8 % | 10.5 % | 11.09 | baseline |
| A | the same, r at 0.1 mm | 18.9 / 68.9 | 28.0 % | 9.2 % | 12.79 | +13.8 |
| B | `["arc",s]`, signed sagitta at 1 mm | 1.24 / 2.0 | 10.6 % | 0 | 5.84 | −42.4 |
| C | `["arc",s]`, signed sagitta at 0.1 mm | 0.91 / 1.30 | 0.19 % | 0 | 7.62 | −28.0 |

The sagitta s is the distance from the chord midpoint to the arc midpoint, signed by the side of the bulge; |s| > c / 2
is a large arc, so one number replaces radius, large_arc and side. Length from s is well conditioned at every sweep:
r = (s² + h²) / 2s, L = 4r·atan(s / h) with h = c / 2. Option C leaves only the endpoint rounding, the same floor as
lines (max 1.3 mm); its 428 garments over 1 mm are that floor.

Not costed further: a three-point arc (arc midpoint as an offset vector, like a quad control point) bounds the error
the same way as C at about the token cost of a quad item; C is smaller.

## 5. What a change touches

- `sewable/gen/schema.py`: `_edge_tokens`, `_decode_edge`, the JSON schema and the EBNF grammar for the edge item;
  arcs in mirrored panels (`_reflect_edge`) flip the sign of s.
- Every SFT set built from the text, including the 20 Nov freeze. F1's shown stitch lengths are computed from the
  true geometry and do not change.
- Generator v1 trains on the current encoding (geometry is its input). A change makes its inputs differ from the
  freeze build in the arc items only; it would need a rebuild of its eval inputs in the old encoding or a retrain.
- Until it is fixed or bounded, a 3 mm seam check on arcs decoded from the text is not reliable (D-037); on input,
  F1's shown lengths are exact and can be used instead.

## 6. Summary for the ruling

The loss is a conditioning problem of the radius form near half circles, not a precision problem: finer radius makes
it no better. A signed sagitta at 0.1 mm (option C) brings every arc within the 1.3 mm endpoint floor and saves about
3.5 tokens per arc; at 1 mm (B) it bounds arcs at 2.0 mm and saves 5.3. No encoding change is made before the ruling.

## 7. Ruling and v2 round trip (D-042 step i)

Option C adopted. Implemented in `sewable/gen/schema.py` (`arc_sagitta`, `arc_from_sagitta`, the edge item, JSON
schema and EBNF), tests `tests/test_gen_arc_v2.py`. Full-set round trip, `scripts/arc_v2_check.py`, finished 7 Nov
07:17 EST:

| edge type | edges | p50 mm | p99 mm | max mm | > 1 mm | > 1.3 mm |
|---|---|---|---|---|---|---|
| arc | 1,378,648 | 0.27 | 0.92 | 1.30 | 538 | 1 |
| line | 12,588,107 | 0.25 | 0.83 | 1.31 | 3,989 | 1 |
| quad | 1,442,444 | 0.31 | 0.89 | 1.41 | 1,920 | 16 |
| cubic | 1,125,552 | 0.24 | 0.91 | 1.43 | 4,314 | 40 |

Every type is within the 1.5 mm pass level. Near-flat arcs written as lines 2,434; texts not idempotent 0; panels
unmapped 0; GT schema rejections 0; grammar 4,503 of 4,503 sampled texts conform. The non-violation decoder notes
(seam relation length warnings) are the same as in v1 on a 300-garment comparison. Unit suite (CPU only): 421 tests,
one recorded pre-existing failure (`test_pipeline_xpbd` drape strain 0.1026 vs < 0.1, fails the same on the
unchanged checkout).

## 8. F1p on vocabulary v2 (D-042 step ii)

The F1p recipe retrained on the 10K sets rebuilt in v2 (same ids, targets and perturbation as v1; only arc items
differ), `configs/sft_qwen3vl_4b_f1p_v2.yaml`, 930 steps, 8 Nov 00:37 to 11:27 EST on physical GPU 5. Graded on the
502 val, view b, paired bootstrap against F1p in v1 (`abl/f1p_v2_{clean,pert}/grade_v2.json`).

| input | P | R | seam_equal | rejection | ΔP v2 − v1 | ΔR v2 − v1 | Δ rejection |
|---|---|---|---|---|---|---|---|
| clean | 0.9814 | 0.9827 | 1.000 | 0.2 % | +0.05 [−0.20, +0.30] | +0.11 [−0.13, +0.35] | −1.20 [−2.39, −0.40] |
| perturbed | 0.9557 | 0.9567 | 0.996 | 1.0 % | +0.15 [−0.37, +0.68] | +0.07 [−0.50, +0.64] | +0.20 [−0.60, +1.00] |

The perturbed row is graded with view b = `f3ii_pert` (the shown perturbed geometry), as F1p v1 was; see §9.

Gate (P and R not more than 1 pp below 0.981 / 0.982, seam_equal ≥ 0.975, rejection ≤ 2 %): passed on clean. Other
clean rows are within noise: ease +1.31 [−1.03, +3.94], gather −0.21 [−1.31, +0.88], gather ≤ 3 mm share −0.72
[−1.67, +0.23], rule all-correct (≥ 2 stitches) +0.04 [−0.44, +0.52]. Carried gathers (162) kept as gather 116,
to ease 46 (v1: 108 / 52). On perturbed input the gather ≤ 3 mm share is −1.65 [−3.45, +0.11] (0.445 vs 0.461),
within noise; a first reading of +12.5 pp was a grading error (§9).

Decoded arc-length error of the input geometry on the same 502 garments (3,123 arc edges, 1,748 stitched),
`~/cache/val_arc_err.py`:

| encoding | all arcs p50 / p99 / max mm | > 3 mm | stitched arcs p99 / max mm | > 3 mm |
|---|---|---|---|---|
| v1 | 0.41 / 12.7 / 38.2 | 164 | 3.5 / 14.9 | 28 |
| v2 | 0.27 / 0.94 / 1.03 | 0 | 0.93 / 1.03 | 0 |

The input the model sees is now within the endpoint floor on every arc, and the model scores did not move: with 28 of
1,748 stitched arcs over 3 mm in v1, the arc error was too rare on stitches to show in the relation scores. The gain
of v2 is exact arc geometry in the text, not a better constraint score.

Sparse input (view b = `f1_v2_sparse`, view check on, paired against F1p v1 sparse): P 0.9783, R 0.9796, rejection
1.0 %, seam_equal 0.9986; ΔP +0.15 [−0.16, +0.49], ΔR +0.18 [−0.12, +0.51], Δ rejection −0.20 [−1.59, +1.20].
S1 (injected seam_equal predicted ease or gather, 1,066 stitches): F1p v2 0.47 %, F1p v1 0.75 %, f3ii 1.41 %;
F1p v2 − F1p v1 −0.28 pp [−0.87, +0.20]. Step (ii) holds on all three input conditions.

## 9. The perturbed gather ≤ 3 mm row (D-042 ii, supervisor item 2)

The first perturbed grade of F1p v2 showed the gather ≤ 3 mm share +12.5 pp [+8.0, +16.7] against F1p v1. Of the
three candidate causes (the model, the grader's reference geometry, perturbed arcs less distorted in v2), it was the
reference geometry, through my error: F1p v1 perturbed had been graded with view b = `f3ii_pert`, residuals measured on
the perturbed geometry the model was shown; the first v2 grade used view b = `f3ii`, the clean geometry. P, R, recall
and rejection do not use the geometry and were the same under both; the residual rows do. Regraded with `f3ii_pert`:
−1.65 [−3.45, +0.11], within noise. The wrong grade is kept as `grade_v2_cleanview_WRONG.json`.

Split by whether the gather's stitch has an arc edge, each model graded against each encoding of the same perturbed
geometry (`abl/f1p_v2_pert/gather_split.json`, ≤ 3 mm share, n in brackets):

| model | reference | arc stitches | no arc |
|---|---|---|---|
| F1p v1 | perturbed, v1 decoded | 0.404 (555) | 0.481 (1,669) |
| F1p v1 | perturbed, v2 decoded | 0.427 (555) | 0.481 (1,669) |
| F1p v2 | perturbed, v1 decoded | 0.408 (552) | 0.457 (1,660) |
| F1p v2 | perturbed, v2 decoded | 0.409 (552) | 0.457 (1,660) |
| F1p v1 clean | clean, v1 decoded | 0.953 (580) | 0.956 (1,695) |
| F1p v1 clean | clean, v2 decoded | 0.988 (580) | 0.956 (1,695) |

Against the same reference the two models are level on arc stitches and v2 is 2.4 pp lower (unpaired) on stitches
without arcs, inside the paired interval above. So it is not the model.

The third cause is real in the geometry but small in this row. The shown stitch lengths are identical in v1 and v2
(28,100 stitched edges, 0 differ; they come from the true geometry). The length decoded from the text differs from
the shown length on stitched arc edges by up to 47.2 mm in v1 perturbed (43 over 3 mm; clean v1: 14.9 mm, 28) and by
at most 1.03 mm in v2 (0 over 3 mm, either condition). Moving the reference from v1- to v2-decoded geometry moves the
arc row by +2.3 pp for F1p v1 perturbed and +3.5 pp for F1p v1 clean, about 0.6 pp and 0.9 pp of the whole gather row.

Consequence for comparisons across encodings: rows that do not use the geometry (P, R, per-type recall, rejection)
compare row against row in v1 and v2 on every input. Rows measured on the decoded geometry (gather residual, ratio
guard) carry the v1 arc error on arc stitches, larger on perturbed input; they are compared across encodings only
with the reference geometry named, and the generator v1 reference for those rows is read on clean input.

