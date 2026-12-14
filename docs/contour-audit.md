# Which failures can mapping or projection repair?

We reused the [388 contact-order development images](role-amount.md) and their sealed width-eight beams. The mean log probability selector generated 371 plans. The learned early policy obtained complete initial correspondence on 120. The 17 empty beams remain in the denominator. We separate three questions. Can the generated graph match the target at all? If so, does the assignment change the required sewing rule? Can the closed drawing meet those rules within 10 mm?

![Contact graph failures and conditional feasibility](../paper/contour_audit.svg)

## Necessary conditions for correspondence

A complete geometric match is a bijection on seams that respects panel and edge assignments. Replace each sewn panel by a vertex and each seam by an undirected edge. Ignore isolated panels, keep loops and parallel edge counts. Because the geometric matcher is one-to-one, complete seam transfer requires isomorphism of these multigraphs. The converse fails because edge positions still matter. We also compare the cyclic boundary successor and partner maps, with and without flip. These last tests include all panels. They are stricter structural questions than the original geometric check, which ignores flip and can match seams despite free-edge subdivisions.

Among 251 incomplete learned drawings, 128 have too few seams, 50 too many and 14 have the right count but incompatible panel links. **192 of 251 cannot be fixed by changing the geometric assignment alone.** The remaining 59 include 31 exact signed graphs. They need an edge-level audit. Of 120 complete geometric matches only 81 recover the exact signed graph. The [full partition](../reports/beam_contact_coverage.csv) also records 1,170 predicted seams missing an endpoint match and 2,363 with no corresponding declared seam after endpoint matching.

## Can an image choose a better candidate?

Across 2,939 plans, 632 repeat an exact signed graph already in the same beam. An oracle could select 154 correct signed graphs, compared with the original 112. Among incomplete plans the ceiling is 56 versus 31 selected, leaving 25 recoverable. Of 76 designs with an unsigned graph absent in training, only one beam contains the exact graph and the original selector already finds it.

The [contrastive selector](../scripts/contrast_contact_beam.py) starts an edge label with its panel size, flip or free marker and self-seam bit. Two refinement steps append ordered predecessor, successor and mate information. We count occurrences at each depth, retaining repeated edges. A fourth histogram records panel and seam counts. We take square roots of normalized frequencies before dropping coordinates outside the 4,096 most frequent features by training design count. The representation is invariant to panel renaming and cyclic start. Different graphs can share it.

Two encoders map the 1,440 image features and graph histogram to 96 unit-normalized coordinates via 192 hidden units. Training uses symmetric batch cross entropy on cosine scores divided by 0.07. Every example with the same exact signed graph is a positive with equal mass. We train 18 epochs on 10,000 images with 3,533 distinct signed graphs, AdamW, batch size 128, seed 1212 and a cosine schedule from 0.003 to 0.0003. The training permutation control uses the same initial weights, graph order and schedule. Shift rolls the development images by half a split at selection only. Image, Shuffled and Shift select the highest cosine, breaking ties by original mean event log probability. No reference enters selection.

| Policy | Changed index | Seam count | Multigraph | Unsigned cycle | Signed cycle | Recovered / 25 |
|---|---:|---:|---:|---:|---:|---:|
| Mean | 0 | 193 | 179 | 113 | 112 | 0 |
| Image | 270 | 201 | 183 | 67 | 67 | 12 |
| Shuffled | 302 | 145 | 121 | 29 | 29 | 4 |
| Shift | 294 | 144 | 130 | 40 | 40 | 6 |

Image gains 17 and loses 62 exact graphs against Mean. Its paired difference is −11.60 percentage points (95% design bootstrap interval −15.98 to −7.22). The two controls show that aligned images supply selection information. The original selector still performs better. The [decision rule](../reports/daily/2026-12-14.md) therefore stops this selector before drawing. See [choices](../reports/contrast_contact_choices.csv) and [paired contrasts](../reports/contrast_contact_changes.csv). The latter resample 10,000 times with seed 1212. Sign tests are rounded to millionths and zero in that column denotes rounding. All comparisons are exploratory.

## Assess every signed correspondence

We return to the original selections. A signed graph preserves oriented boundary succession, seam partners and flips. Within a connected component, the image of one edge determines every image by following successor and partner. Testing every target root therefore enumerates all possible mappings of that component. We partition the drawing into components and compare only equal rooted transition tables. Every valid component pairing extends to a full assignment because the two graphs have equal multiplicities of each component type.

For a component pair, [the auditor](../scripts/audit_contour_orbits.py) takes the minimum and maximum numbers of directed residuals above 3 mm over compatible roots. Two linear assignments on the component costs give the best and worst achievable totals **on the same solved drawing**. This enforces a consistent bijection, even for repeated disconnected pieces. Conservative success requires an exact signed graph, no cut failure and zero errors for every assignment. This supplementary diagnostic leaves geometric verification and the original T2 score unchanged.

On 112 exact graphs, 140 of 2,068 seams can change reference pair. Only 48 can change their executable declaration, including 32 where type or direction varies. This affects 22 designs. Across all three policies the choice of assignment sometimes changes the error count but never changes the cut-aware binary result.

| Early closure policy | Errors, min to max | Original verified with exact graph | Conservative / 388 | Among 31 initially incomplete exact graphs |
|---|---:|---:|---:|---:|
| Equality | 354–355 | 34 | 37 | 3 |
| Learned | 279–281 | 50 | 55 | 5 |
| Lookup | 324–327 | 50 | 56 | 6 |

All original verified exact cases pass the conservative check. Among exact plans where Learned initially matches incompletely, only five more pass under this structural criterion. On all exact graphs Learned gains 20 and loses two against Equality, but gains one and loses two against Lookup. All three policies score **zero on the 51 exact graphs containing a nonmodal gather**, defined by at least one reference ratio differing from 1.1 by over 0.000001. See [assignment results](../reports/contour_orbits.csv). Columns for geometric verification and T2 in this table count only exact plans even on the all-input row.

## What could a perfect final projection achieve?

For each original pre-projection drawing we now give a diagnostic LP every reference declaration induced by any valid mapping at each address. A single geometry must satisfy their union. This is equivalent to requiring that every complete mapping pass simultaneously. Ambiguity can make this deliberately conservative test physically inappropriate for a particular asymmetric design. We also report the 36 nonmodal designs with unique declarations under the graph action.

The [LP](../scripts/bound_contour_orbits.py) minimizes maximum L1 motion under the existing fixed sewn-edge directions, curve support constraints and free turning of eligible unstitched lines. Each directed seam tolerance is 3 mm. We reconstruct every solution inside 10 mm, recheck residuals with 0.00001 mm numerical slack and inspect cut failures. The isolated-edge relaxation bounds what each edge can achieve ignoring shared vertices. Failing that relaxation certifies an obstruction under this motion model. The joint-only group passes every individual bound but fails the LP. The LP does not optimize cuts, IoU, rematching or T2.

| Starting drawing, 51 nonmodal | Within 10 mm | Cut-clean witness | Single seam blocks | Joint only | Within 10 mm on 36 unambiguous |
|---|---:|---:|---:|---:|---:|
| Equality | 4 | 4 | 46 | 1 | 4 |
| Learned | 17 | 17 | 32 | 2 | 16 |
| Lookup | 7 | 6 | 43 | 1 | 6 |

Learned admits 13 more solutions than Equality with no losses, and gains 11 while losing one against Lookup. **Feasibility with reference information is not blind success.** The predicted instructions still fail on all 51. The initial closure changes between policies, so these counts compare the starting drawings they create. The 10 mm cap covers only the final projection.

Among the 36 unambiguous designs Learned has 19 single-seam blocks, one joint-only block and 16 feasible drawings. Of the 19, 13 have at least one blocked nonmodal gather with the donor predicted correctly. Eight have only this category of individual block. Missed gathers affect eight designs, reversals one, and false gathers four, with overlap. These are address classifications, not causal attribution. The amount-conditioned closure also depends on neighboring edges. In the 15 ambiguous designs, all 13 single-seam failures occur only at ambiguous addresses. We keep these separate from amount estimation. See [bounds](../reports/contour_orbit_bounds.csv) and [block categories](../reports/contour_orbit_blocks.csv).

The next method should test the precision of continuous transfer before closure on unambiguous addresses. The sharpest counterexample would be to correct the amount while holding the donor and initial vectors fixed, yet leave the same individual obstruction. The [previous oracle](contact-amount.md) uses geometric correspondence and covers a different set of addresses.

## Replay

Start with the [role exchange archive](role-amount.md#replay) and a new private directory V under the home directory. The helper runs each pilot first. The contrast pilot uses 128 training images and eight validation images with its own fits. The last classification pilot selects the first eight eligible designs. Other evaluation pilots use ranks 113–120. All training data and per-design records remain on the research server.

```bash
both scripts/diagnose_contact_beam.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$V/beam"
both scripts/contrast_contact_beam.py "${args[@]:0:4}" "$Z/draw" "$V/rank"
both scripts/score_contrast_contact.py "$Z/draw" "$V/beam" "$V/rank" "$V/score"
both scripts/audit_contour_orbits.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$V/orbits"
both scripts/bound_contour_orbits.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$V/orbits" "$V/bounds"
both scripts/classify_orbit_limits.py "$Z/draw" "$V/bounds" "$V/orbits" "$V/labels"
cmp "$V/beam/all/coverage.csv" reports/beam_contact_coverage.csv
cmp "$V/score/all/choices.csv" reports/contrast_contact_choices.csv
cmp "$V/score/all/changes.csv" reports/contrast_contact_changes.csv
cmp "$V/orbits/all/orbits.csv" reports/contour_orbits.csv
cmp "$V/bounds/all/bounds.csv" reports/contour_orbit_bounds.csv
cmp "$V/labels/all/blocks.csv" reports/contour_orbit_blocks.csv
python -B scripts/plot_contour_audit.py
PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH" python -B -m pytest -q -p no:cacheprovider tests/test_{diagnose_contact_beam,contrast_contact_beam,audit_contour_orbits,contour_coverage_tables}.py
```

## Paired intervention on invariant declarations

We ran the [amount counterfactual](../scripts/intervene_contour_orbits.py) on the 36 exact nonmodal plans with invariant declarations. We first reproduced the archived learned closure, projection, individual blocks and LP feasibility. We held the selected plan and predicted unclosed edge vectors fixed. For every correctly directed nonmodal gather we then replaced the amount during closure and projection. Exact uses the declaration. Rounded chooses the nearest of 129 uniform removal fractions between 1 − 1/1.1 and 1 − 1/3, clipping to the endpoints. Roles additionally corrects all gather flags, sides and amounts. Ease remains equality in the proposed instructions and the evaluator still tests true ease.

| Policy | Single-seam block | LP feasible | Target errors / 195 | All errors | Directed pass | Also clean cuts |
|---|---:|---:|---:|---:|---:|---:|
| Original learned | 19 | 16 | 157 | 237 | 0 | 0 |
| Rounded reference | 12 | 23 | 3 | 83 | 18 | 17 |
| Exact reference | 12 | 23 | 3 | 83 | 18 | 17 |
| Correct all gathers | 2 | 34 | 3 | 6 | 34 | 32 |

Only the first row is blind. The 195 targets occur on 31 designs. Every target changes by over 0.000001 in ratio between Rounded and Exact. The two have identical membership for both feasible and cut-clean passes. This small test provides no reason to increase the number of bins. Of the eight designs where every single-seam block was a correctly directed nonmodal gather, seven lose their blocks, seven become feasible and six pass with clean cuts. The remaining blocked design contradicts the idea that the right amount alone always suffices.

Changing closure moves the starting drawing by over 10 mm on 19 designs for amount replacement and 27 for full gather replacement. The final solver retains the 10 mm budget from each new start. These [conditional results](../reports/contour_replacement.csv) use independent reference declarations as interventions. They provide neither an end-to-end win nor a new T2 score.

Replay after the preceding stages. The pilot uses the first eight eligible ranks. The final check reads only private records, validates their hashes and prints aggregate changes.

```bash
both scripts/intervene_contour_orbits.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$Z/draw" "$V/bounds" "$V/change"
cmp "$V/change/all/replacement.csv" reports/contour_replacement.csv
PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH" python -B -m pytest -q -p no:cacheprovider tests/test_intervene_contour_orbits.py
python -B - "$V/change" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])
def read(f): return json.loads((root/f).read_bytes())
changed=0
values=[]
for f,h in read('all/done.json')['files'].items():
    assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
    if not f.startswith("case_"):continue
    row=read(f)
    rules=row["rules"]
    dif=[abs(a[2]-b[2]) for a,b in zip(rules['exact'],rules['rounded'],strict=True) if a and a!=b]
    values+=dif
    changed+=int(bool(dif))
print(changed,len(values),sum(v>1e-6 for v in values),max(values,default=0))
PY
```
