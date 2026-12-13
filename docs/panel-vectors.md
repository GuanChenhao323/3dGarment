# Enforcing sewing relations before closing the panel

[The bounded vertex experiment](closed-lengths.md) found many pairs whose lengths could not be reconciled even by moving endpoints independently. We test whether a generator can avoid that limit by predicting directed edge vectors first. A pattern then has two kinds of geometric requirements. Each pair of sewn curves has a length relation, and each panel has a zero sum of directed chords. Satisfying either requirement in isolation leaves the other open.

## Controlled experiment

The [dated plan](../reports/daily/2026-12-13.md) names Linked versus Free as the primary development comparison. The frozen Plain generator chooses its own panel boundaries, partners, curves and placement from the image. All variants reuse the same mean-score choice of actions. The new head receives 156 values at each boundary vertex, including frozen local states, predicted coordinates and features of incident edges and their partners. The rule slots in the input vector are zero. A 96 and 64 unit SiLU network with a zero-initialized output layer adds a two-dimensional correction to each outgoing chord, in units of 120 mm.

For each sewn pair we estimate the lengths of the two resulting curves, holding the predicted curve controls fixed. Let those lengths be l. Free keeps them as independent targets. Linked projects them to w (wᵀ l) / (wᵀ w), with w = (r, 1) or (1, r) according to which side supplies extra fabric. The frozen classifier and ratio head supply the direction and r. Other pairs use (1, 1), so the generator approximates ease by equality. Late applies the same projection to Free at inference only. Free and Late start from identical vectors. Direct is the earlier vertex baseline with residual supervision.

### Closure

For each sewn edge rescale its chord by the ratio of target to current curve length, flooring the denominator at 0.1 mm. For the resulting vectors dᵢ in one panel, set sᵢ = max(‖dᵢ‖, 0.1 mm), uᵢ = dᵢ / sᵢ and

```
Mᵢ = sᵢ (I − 0.95 uᵢ uᵢᵀ)    for sewn edges
Mᵢ = sᵢ I                     otherwise
δᵢ = −Mᵢ (Σⱼ Mⱼ)⁻¹ Σⱼ dⱼ
```

These corrections minimize Σᵢ δᵢᵀ Mᵢ⁻¹ δᵢ subject to zero vector sum. For sewn chords above the floor, axial corrections cost twenty times as much as transverse corrections of the same size. Two rounds of rescaling and balancing precede integration by double precision prefix sums. The vertices retain the original panel mean. Closure is linear in these vectors, whereas exact curve lengths need not survive balancing. We therefore measure the serialized curves separately.

Training uses smooth L1 with beta 0.1 on final asinh-transformed coordinates, plus weight 0.25 each on the raw vectors, preliminary curve lengths and final curve lengths against training geometry. Vector and length errors are in units of 120 mm. The two learned variants start from the same weights and see the same batches. After a 128-design two-epoch pilot, each trained on 10,000 designs for 18 epochs, each with 313 updates and 301,662 seams. We used seed 1212, AdamW with weight decay 0.01, a cosine schedule from 0.003 to 0.0003 and unit gradient norm clipping. Linked uses an additional previously trained predictor for instructions. The comparison matches training of the vector heads only.

### Evaluation

Downstream projection has the same 10 mm L1 budget per vertex for every arm. Each drawing is evaluated under equality alone (suffix `_eq`) and predicted rules. Vector generation itself has no displacement cap relative to frozen coordinates. The earlier [vertex placement](closed-lengths.md) capped its intermediate update at 10 mm from a learned draft. This distinction limits comparisons across studies.

All 500 development images count. Complete refers to the initial correspondence. Verification requires T2 and a stable cut under independent reassessment, including a complete match and a 3 mm directed tolerance. Exact verification additionally requires the cyclic structure to agree. Rejections contribute zero to IoU and stitch F1. Chamfer distance is conditional on validity. Confidence intervals use 10,000 paired design bootstrap draws with seed 1212. They describe one trained run on a repeatedly used cohort.

## Image-only results

![Agreement before and after closure and independently verified designs](../paper/panel_vectors.svg)

All eight arms produced 485 valid outputs and retained 15 generation failures in the denominator. The [main table](../reports/panel_vectors_500.csv) gives both projection policies. The last four columns below use predicted instructions.

| Head | Complete | T2 equal | T2 predicted | Verified equal | Verified predicted | Exact verified | IoU | Stitch F1 | CD (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 177 | 142 | 163 | 84 | 106 | 74 | 0.70410 | 0.71262 | 17.14 |
| Free | 180 | 103 | 127 | 63 | 84 | 59 | 0.70431 | 0.71362 | 17.06 |
| Late | 181 | 148 | 171 | 87 | 110 | 77 | 0.70109 | 0.71219 | 17.64 |
| Linked | 185 | 151 | 174 | 87 | 110 | 77 | 0.70204 | 0.71585 | 17.41 |

**Timing of the constraint.** Linked gained 27 verifications and lost one relative to Free, a difference of +5.2 percentage points (95% paired interval +3.2 to +7.4). T2 improved by 47 designs. Late also gained 27 and lost one relative to Free, on exactly the same initial vectors. Linked gained two and lost two against Late (0.0 points, −0.8 to +0.8). These [paired results](../reports/panel_vectors_paired_500.csv) support executing the constraint before closure. They do not establish an additional verification benefit from training through it.

**Cost and baseline.** Linked's IoU difference from Free was −0.00227 (−0.00363 to −0.00090), and its stitch F1 difference was +0.00223 (−0.00572 to +0.01033). Free lost 22 net verifications relative to Direct. Against Direct, Linked gained five and lost one (+0.8 points, 0.0 to +1.8), with IoU down 0.00206 (−0.00351 to −0.00069). A weak Free comparison exaggerates the practical gain. We retain Direct as the historical baseline.

**Coverage.** The [family table](../reports/panel_vectors_family_500.csv) splits Linked's 110 verified designs into 87 of 162 without reference gathers, 23 of 35 with every gather ratio rounding to 1.10, and zero of 303 with at least one other ratio. Only 66 of the 303 had complete initial correspondence. Switching from equality to predicted downstream instructions on the same Linked geometry recovered 23 verifications, all in the 1.10 group, without losses. No arm verified a nonmodal design. On 111 unseen graphs, Direct, Free, Late and Linked verified 3, 0, 4 and 3 designs respectively. Only Late had an exact and verified example there. This split measures unseen graph support within the dataset. It does not establish coverage outside a component library.

### Following individual seams

The first two columns of the [closure audit](../reports/panel_vectors_internal_500.csv) count violations of predicted instructions on all 13,078 sewn pairs before downstream projection. The remaining columns follow reference matches made on the integrated drawing back to the original Plain coordinates, then forward through the downstream solver. Each head can change which seams match. The counts are therefore comparable within each row, with different match sets across rows.

| Head | Target errors | Drawn errors | Matched | Plain errors | Fixed in drawing | New in drawing | Drawn reference errors | Fixed in solver | New in solver | Final reference errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Free | 9,299 | 9,287 | 8,974 | 6,443 | 1,433 | 825 | 5,835 | 4,159 | 82 | 1,758 |
| Late | 0 | 308 | 8,983 | 6,445 | 5,462 | 72 | 1,055 | 21 | 5 | 1,039 |
| Linked | 0 | 336 | 8,999 | 6,458 | 5,479 | 74 | 1,053 | 31 | 2 | 1,024 |

Only 2.57% of realized Linked pairs violated the model's own instructions. That internal success still left 1,053 reference violations on 8,999 matched pairs before projection. The mean absolute length discrepancy between quadrature and serialized measurements was below 0.001 mm per edge. The downstream solver removed just 29 net reference errors on Linked. The predicted instructions can already be well satisfied while the independent check fails.

### Geometry changes

The [motion table](../reports/panel_vectors_motion_500.csv) measures the mean norm of the raw vector sum per panel and mean Euclidean adjustment per vector. Median and p90 summarize the maximum per-vertex L1 displacement from frozen coordinates in each valid design before downstream solving. Lengths are in mm. Flips count signed area changes or zeros on the straight chord polygons among 4,639 panels. The final column counts designs failing the separate T1 check after predicted projection.

| Head | Gap per panel | Change per vector | Median max | p90 max | Designs above 20 mm | Flips | T1 fail |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free | 23.60 | 4.11 | 32.15 | 90.58 | 375 | 19 | 54 |
| Late | 23.60 | 11.01 | 39.90 | 108.67 | 422 | 27 | 64 |
| Linked | 24.40 | 11.91 | 40.56 | 106.16 | 421 | 32 | 58 |

Linked's largest displacement was 540.8 mm. The 421 designs exceeding 20 mm and 32 panel orientation flags make a bound on actual geometric drift important for subsequent comparisons. A matched downstream budget alone cannot certify a small edit.

## Why the relation matters on supplied structures

The [known-address experiment](../reports/panel_vectors_given_111.csv) supplies the correct anonymous sequence, including partners, on 111 unseen graphs drawn from the 500. Removing relation labels leaves that sequence unchanged. We check 4,716 seam pairs directly at their known addresses. Substitution takes place before panel closure. The **declared** variant substitutes reference gather directions and ratios while retaining learned vectors, predicted curve controls, and the equality approximation for other seams. The **reference lengths** variant directly supplies both original lengths. Neither variant can be used for image-only claims.

| Drawing | Errors before solving | All pairs within 3 mm | Blocked by straight pairs | Reference feasible | Clean reference solution | Joint with original prediction |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 2,876 | 0 | 56 | 18 | 16 | 11 |
| Free | 3,613 | 0 | 75 | 5 | 5 | 4 |
| Late | 1,101 | 9 | 51 | 25 | 22 | 12 |
| Linked | 1,099 | 8 | 51 | 25 | 22 | 12 |
| Free, declared | 201 | 57 | 5 | 97 | 68 | 12 |
| Linked, declared | 196 | 58 | 3 | 99 | 72 | 12 |
| Free, reference lengths | 433 | 16 | 9 | 90 | 51 | 12 |
| Linked, reference lengths | 439 | 16 | 9 | 90 | 51 | 12 |

The first column counts errors, all others count designs. The straight-edge bound checks 3,454 straight pairs with endpoint freedom, ignoring directions and closure, allowing an extra 0.01 mm for numerical error. One impossible pair rules out a design. The table uses 10 mm measured **after** generation. The 20 mm columns in the CSV are hypothetical. Reference feasibility instead uses the full fixed-direction solver with 10 mm per vertex. Clean means its particular solution passed the cut checks. Joint asks if both reference and original predicted instructions can hold together, regardless of the rules used to form the drawing.

On identical Linked vectors, declared gathers recovered 74 designs without losses, a +66.7 percentage point change in reference feasibility (paired 95% interval +57.7 to +75.7). Free gained 72 relative to Late without losses. Linked and Late had identical feasibility decisions using predictions. See the [paired results](../reports/panel_vectors_given_paired_111.csv). In the earlier [bounded experiment](../reports/closed_lengths_given_111.csv), Late went from 16 to 17 with declarations. Differences in learned geometry and internal movement limits prevent attribution of the cross-study difference to closure alone.

Even the 99 feasible examples include 27 where the returned solution failed cut checks. Moreover, restoring the original predicted instructions to the joint test leaves only 12 compatible cases. None of the 93 designs with a nonmodal gather are among those 12. Better geometric realization can expose a conflict in the instructions themselves.

### Is the correct gather location enough?

We repeat the intervention on the Free vector head and change **both** the pre-closure target and the extra instructions used in the joint test. The independent reference always retains its original directed gathers and ease. The predicted and fully declared drawings replay exactly from the preceding experiment. The intermediate substitutions were planned after the eight-design pilot. They are exploratory.

| Input to closure and joint check | Reference feasible / 111 | Reference feasible / 93 | Clean / 93 | Joint / 93 |
|---|---:|---:|---:|---:|
| Predicted | 25 | 12 | 10 | 0 |
| True amount only on correctly located and directed gathers | 36 | 23 | 20 | 19 |
| True roles, 1.10 throughout | 25 | 7 | 6 | 0 |
| True roles, predicted amounts where roles were correct, 1.10 elsewhere | 40 | 22 | 19 | 2 |
| True roles and true amounts | 97 | 79 | 52 | 78 |

The [substitution table](../reports/panel_vectors_rules_111.csv) separates the 93 nonmodal designs from the other 18. With correct roles, replacing the fixed 1.10 by the declared amount recovers **72 of 93** for reference feasibility without losses. Keeping available predicted ratios still leaves 57 recoverable designs. The 18 remaining designs are all feasible under either the fixed or true amount with correct roles. A modal-only evaluation would hide the discrepancy. The single gap between 79 feasible and 78 jointly feasible remains under the approximation of ease by equality. Clean and joint evaluate different conditions and may concern different solutions.

This points to a specific next test. Hold the vector decoder, the action choices and the source of role predictions fixed. Compare a constant ratio, the existing amount prediction and a learned estimate conditioned on image evidence local to the two panels. Check against a shuffled-image control and use the same inputs and training budget across learned heads. Any change must survive independent verification on the nonmodal designs. If it helps only with supplied addresses, investigate transfer of role and ratio supervision to generated edges before expanding the model. The supplied-role results cannot establish that the amounts are identifiable from one image.

## Related evidence

[SewFusion, Section 4](https://arxiv.org/html/2609.23548v1) studies the difference between training with annotated topology and generating with predicted topology. Its Panel-Forcing strategy conditions a panel geometry model on generated topology during training. [AutoSew, Section 3](https://arxiv.org/html/2602.22052v1) and its [official implementation](https://github.com/RenderZone-URJC/AutoSew) study edge matching on supplied contours. Here, even after fixing correspondence, the target direction and amount of gathering remain unknown. The known-address control isolates this question. It cannot estimate how either published system would score under our evaluation.

## Reproduction

Use the environment and variables from [the preceding study](incident-rules.md#reproduction) and an empty server home output path. `args` contains features, training data, serial checkpoint, Plain checkpoint and relation heads. `Rcv` holds the archived receiver fits. Keep the full per-case proofs, weights and geometry on the server.

```bash
set -e
H="$V/panel_vectors"
mkdir -p "$H"
for mode in small full; do
  opts=()
  if [[ "$mode" == small ]]; then opts=(--small); fi
  "${py[@]}" scripts/train_panel_vectors.py "${args[@]}" "$Rcv/$mode/fit" "$H/$mode" "${opts[@]}"
done
draw=("$A/full/pred" "$Rcv/full/draw" "$V/draw")
"${py[@]}" scripts/draw_panel_vectors.py "${args[@]}" "$Rcv/small/fit" "$H/small" "${draw[@]}" "$H/pilot" --first --workers 2
for flag in --first ""; do
  "${py[@]}" scripts/draw_panel_vectors.py "${args[@]}" "$Rcv/full/fit" "$H/full" "${draw[@]}" "$H/draw" --workers 3 $flag
  "${py[@]}" scripts/grade_panel_vectors.py "$PAIR" "$REF" "$Rcv/full/draw" "$V/draw" "$V/grade" "$W/replay" "$H/draw" "$H/grade" --workers 4 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/check_panel_vectors.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$PAIR" "$W/given" "$W/addresses" "$H/draw" "$H/check" $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/ablate_vector_rules.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$PAIR" "$W/given" "$H/check" "$H/roles" $flag
done
```

The repository includes only aggregate CSVs from grade, check and roles. To check the totals locally use `python -B -m unittest discover -s tests -p test_panel_vector_tables.py`. The paired tables report method minus control in millionths. A change in counts is divided by the number of designs. The worst-error contrast is in millionths of a millimetre.

The [spatial ratio experiment](spatial-ratio.md) tests the directed query, a shared query, an image shift and constant 1.10 on the same initial Free vectors.
