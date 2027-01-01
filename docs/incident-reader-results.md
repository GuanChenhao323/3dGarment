# S480–481. Inferring an executable operation from the two incident loops

[Training design](incident-reader.md) · [Reader](../experiments/structure/incident_reader.py) · [Training script](../experiments/structure/fit_incident_reader.py) · [Internal results](../reports/incident_fit_scores.csv) · [Internal changes](../reports/incident_fit_pairs.csv)

## What the reader learns

Each generated stitch supplies two edge addresses and an orientation flag. Traverse the nearest two sewn positions in either direction on each panel. Pair records the focal edge counts, occupied positions, contact multiplicity, loops, flips, free gaps and which adjacent stitches return to a focal panel. Incident adds the external partners' sizes, number of sewn positions, distinct contacts, recurrences and multiplicities. Pair zeros those 27 channels in each 50-dimensional endpoint description. A common network evaluates both orders of the endpoints. It averages the equality logits and preserves the identity of the donor for the other four classes. The numerical heads predict which grid points pass when applied to the training receiver. Neither loop coordinates nor absolute addresses enter the network. Names are only used to trace adjacency. Equal role logits tied for first default to equality.

The source gives numerical instructions and receiver lengths for training. With parameter r and receiver length L in mm, a candidate s passes the numerical part of the test when |s − r| L ≤ 3(r + b), with b = 1 for ease and b = 0 for gathering. This checks the upper limit for ease. At inference the reader chooses a role first, then its highest-scoring grid point. A numerical estimate per seam can still be inconsistent with the rest of the pattern.

## Selection without development outcomes

Three rounds of graph color refinement produced 1,807 groups. Hashing held out 388 groups with 1,663 designs and 56,102 seams. The two models each trained on 8,337 designs with 245,560 seams. All rows evaluate **given training structures**. Every command on an example has to pass at the supplied addresses. The same feature normalization, random seed and batch order were used in both arms.

| Reader | Types correct | With donors | With numbers | Wrong donor at correct type, seams | Numerically correct seams including role |
|---|---:|---:|---:|---:|---:|
| Pair | 427 | 369 | 226 | 1,289 | 42,179 |
| Incident | 452 | 435 | 220 | 626 | 42,277 |

Incident added 92 complete directed programs and lost 26 (+3.97 percentage points, 95% group interval +0.90 to +7.64). Numerical success gained five and lost eleven (−0.36 points, −1.83 to +0.48). This reduction triggered the planned safeguard. Pair was selected. Both models were refitted from scratch on all 301,662 training seams with the original 12-epoch schedule. Independent reruns reproduced the weights and the internal validation outputs.

## Transfer to image-generated plans

[Transfer design](incident-transfer.md) · [Predictions](../experiments/structure/incident_transfer.py) · [Scores](../reports/incident_transfer_scores.csv) · [Paired changes](../reports/incident_transfer_pairs.csv) · [Failure stages](../reports/incident_transfer_paths.csv) · [Decision](../reports/incident_transfer_gate.csv)

Hold Height's autonomous image plans fixed. They produced 323 correct signed sewing orders and 195 structures with free positions preserved on 500 drawings. Direct emits one command per stitch. Mix multiplies the original conditional image probability for each bundle by the geometric mean of the role probabilities assigned to its stitches. It retains the median amounts of the chosen code. Grid takes the same roles but issues the learned numerical prediction at each site.

| Method | Correct types | With donors | With numbers | With numbers and free positions | With donors on the 42 |
|---|---:|---:|---:|---:|---:|
| Height | 211 | 201 | 119 | 78 | 0 |
| S478 Both | 215 | 199 | 127 | 85 | 0 |
| Pair direct | 119 | 108 | 89 | 59 | 0 |
| Incident direct | 130 | 125 | 98 | 66 | 0 |
| Pair Mix | 221 | 210 | 118 | 77 | 1 |
| Incident Mix | 222 | 213 | 118 | 77 | 2 |
| Pair Grid | 221 | 210 | 115 | 78 | 1 |
| Incident Grid | 222 | 213 | 114 | 77 | 2 |

Against Height the selected Pair Mix gained 14 directed programs and lost five. None of those gains passed the numerical test. Incident Mix gained 17 and lost five. Comparing the two Mix arms gave five directed gains and two losses for Incident (+0.60 points, paired interval −0.42 to +1.63). The full numerical successes were identical. The two unfamiliar graph cases with correct Incident Mix directions still had wrong amounts. Pair Mix failed the [drawing criteria](incident-transfer.md). The [crossed numerical comparison](incident-amounts.md) keeps these decisions while changing the source of amounts.

## Reproduction

Use the [S478 environment](layout-reader-results.md#reproduction) and the single-thread run_stage helper for transfer. Keep training weights and indexed records in the private study directory. The pilot uses the first 128 examples and two epochs. The first attempt at d55a479c encountered a different December study's existing protocol before writing a record. The renamed private path at de6a364a avoids that collision.

```bash
for flag in "" "--full" "--refit"; do
  python -B -m experiments.structure.fit_incident_reader "$ROOT" "$PAIRED" $flag
  python -B -m experiments.structure.fit_incident_reader "$ROOT" "$PAIRED" $flag --published
done
REFIT=4b3f937a87ded56dff9f1e541e60afbd00f4a9c9f9c0086bbddc3e371b3055cf
DRAW=72c24978ec6b738263c65f87de6fa5c651a26de17a882f394f98029872ffa1be
run_stage experiments.structure.incident_transfer "$ROOT" "$REFIT"
run_stage experiments.structure.grade_incident_transfer "$ROOT" "$PAIRED" "$REFS" "$DRAW"
python -B -m pytest -q -p no:cacheprovider tests/test_incident_reader.py tests/test_incident_fit_tables.py tests/test_incident_transfer*.py
```

Training registration 22222d86, implementation de6a364a, held-out fit `b9a399ec131681e0234b3252f3fea790bb42cd6d4b5a2fb4f62dc031eea69c62`. Transfer registration and internal tables 5de0dd0b, predictions 043e28e0, grading 3339509c, checked tables d4092815. Full transfer grade `eb6f78c6ec387762bc54d179985cefb366da083294766c16cb4e55f0fbcec2d0`.
