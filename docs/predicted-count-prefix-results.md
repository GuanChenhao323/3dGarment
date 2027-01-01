# S502–503. Do global quantities steer local sewing instructions?

[Image protocol](predicted-count-prefix.md) · [Image scores](../reports/count_prefix_scores.csv) · [Paired changes](../reports/count_prefix_pairs.csv) · [Decision](../reports/count_prefix_gate.csv)

## One model, four equal budgets

Train on 10,000 image programs with 301,662 stitches and 3,159 distinct joint counts. One classifier predicts the number of panels, stitches, contacts between distinct panels, ease instructions and gather instructions. Each training batch uses the original Height order. The layout network gets zero, three or five counts per example, sampled uniformly. The image encoder used for the count classifier never sees those hints. We replayed the initialization, 18 training epochs and all predictions. Prediction uses only image features and the training vocabulary.

Triple chooses four structural count triples by marginal probability. Expanded adds the most likely operation counts for each triple. Hidden and Five allocate the four attempts by joint probability, hiding or exposing the operation counts. They can repeat a structural triple. All four use the same model and exact cover constraints. The counts are learned inputs to the layout network. Search can return different counts. Each hint is decoded once per image and identical requests share that output. Repeats consume budget. Empty omits all counts. Historical Height has a different objective and fewer parameters.

### Correct designs among 500 development images

| Allocation | Rank one signed | Directed | Full | Any signed | Directed | Full |
|---|---:|---:|---:|---:|---:|---:|
| Triple | 322 | 206 | 118 | 343 | 224 | 122 |
| Expanded | 320 | 207 | 117 | 343 | 229 | 122 |
| Hidden | 323 | 207 | 119 | 342 | 221 | 122 |
| Five | 321 | 208 | 118 | 342 | 229 | 122 |
| Empty | 322 | 207 | 120 | — | — | — |
| Height | 323 | 201 | 119 | — | — | — |

Signed requires the correct cyclic order of sewn positions with partners and flips. Directed also requires every operation and donor. Full adds the independent 3 mm amount test under the same correspondence. These tests ignore intervening free edges. Exact in the CSV restores the discrete contour. Lookup uses the most frequent training instruction at each chosen connection. No predicted or reference coordinates enter the layout decoder. Reference receiver lengths enter the amount test. There is no post-projection geometric verification here. Any is an upper bound for each metric separately using reference selection over four. It is never a deployed choice.

At rank one, Expanded lost one full program and gained none (−0.20 percentage points, 95% interval −0.65 to 0). At four, neither paired comparison changed which images had a full program. Each primary arm covered 343 signed orders. They shared 340, with three gained and three lost. Directed coverage rose by seven gains and two losses, including six gains and one loss among those 340 shared orders (+1.00 point overall, −0.19 to 2.25). Five gained nine and lost one directed program against Hidden (+1.60 points, 0.40 to 2.94). Intervals resample 325 target contour groups 10,000 times with seed 1212. This secondary result offers no gain in full programs. On the 111 unfamiliar designs both contrasts gained two directed cases at four, lost one signed order and remained at five full programs. None of the 42 new multigraphs had a directed hit in any learned list. None of the four gates opened.

## Where the right instruction counts disappear

Only 51 of 111 unfamiliar targets had a complete count tuple in training, compared with 98 for three structural fields. With four attempts Expanded included the correct triple for 22 and the correct five fields for 12. On the same attempt as a correct five-field hint, four designs realized all five totals, three matched every operation and donor, and two also matched the amounts. A decoder can ignore a wrong hint. Across all four attempts, even with wrong hints, Expanded realized the correct five totals for 16 and had a full program for five. On the 42 novel graphs only five true tuples were in training and neither five-field allocation proposed any of them. The archive retains predictions, controls, rejected cases and per-rank checks in the private study directory.

## Supplying the correct counts

[Intervention protocol](reference-count-prefix.md) · [Scores by training support](../reports/reference_prefix_scores.csv) · [Paired changes](../reports/reference_prefix_pairs.csv) · [Decision](../reports/reference_prefix_gate.csv)

We reused 344 matching triples and 278 matching five-field prefixes across all 500 designs, including matches outside the primary allocation. The remaining 156 and 222 were decoded with the same frozen model. All field values fit the embeddings. True3 and True5 are privileged single attempts. The target geometry, edge assignments and local instructions remained hidden from the model.

| Inputs on 111 unfamiliar contours | Correct three totals | Graph | Signed | Correct five totals | Directed | Full |
|---|---:|---:|---:|---:|---:|---:|
| Empty | 36 | 34 | 29 | 11 | 7 | 4 |
| Predicted Expanded | 38 | 36 | 30 | 11 | 7 | 4 |
| True3 | 44 | 42 | 35 | 13 | 9 | 4 |
| True5 | 42 | 40 | 34 | 14 | 9 | 4 |

True3 recovered six additional signed orders without losing one against Empty (+5.41 points, 1.80 to 9.91). The registered threshold was ten designs. With True5, 38 designs missed even the panel count, 30 more had the correct panel count but missed the stitch count, one more missed the contact count, two more had incorrect graphs, and six more missed signed order. Of the 34 remaining designs, 25 missed at least one operation type. Nine had all operations and donors and four passed the amount check. Correct five totals and signed order are separate tests. The corresponding counts cannot be subtracted to obtain a failure rate.

True5 gained no directed hit over True3 and lost one signed order. Even on the 51 designs with familiar tuples, True5 realized all five totals only 11 times and recovered seven directed programs. Across the whole 500, True5 gave 219 directed and 120 full programs against 215 and 120 for True3. The full successes were identical between these two arms. None of the 42 new multigraphs recovered a directed program even with True5.

Stop optimizing the soft hints. Both the rare combinations and the weak response to correct hints matter. Supplying correct totals does not force their realization or locate the operations. A useful next comparison should change how the model selects local sewn positions and keeps their roles consistent across panels. The [earlier hard-count diagnostic](novel-counts-results.md) already shows why two totals alone can leave many graphs indistinguishable. A privileged input here measures sensitivity of one decoder. Its performance places no bound on other architectures. These are repeated development studies, with no claim about the reserved test or the ability to fabricate a garment.

## Reproduction

Use the [server environment and variables](sewn-spacing-replay.md) through the definition of `vectors`. The Height, Regional and visual archives must retain their original hashes. All processing stays on the server. For a new study directory run each stage without flags for its pilot, then with only `--published` to replay the pilot, then with only `--full` to write all cases. The commands below verify the published studies. The first one retrains from initialization.

```bash
images=("$ft" "$data" "$serial" "$plain")
views=("$v/features" "$HOME/sim_outputs/visual_a15c70a/features")
fit=37e34e298d8c4f1482c3ad4fb342b743540b041ebceeb64abebc3264bfc0cf38
plans=4e0c826be9c6083a178620559ec2b31ff8bc6bfa941fffaf23cecc7fe8ad852d
"${cpu[@]}" -m experiments.structure.fit_count_prefix "${images[@]}" "$paired" "$star" "${views[@]}" --full --published
"${cpu[@]}" -m experiments.structure.predict_count_prefix "${images[@]}" "$star" "${views[@]}" "$fit" --full --published
"${cpu[@]}" -m experiments.structure.grade_count_prefix "$star" "$paired" "$refs" "$plans" --full --published
"${cpu[@]}" -m experiments.structure.reference_count_prefix "${images[@]}" "$star" "${views[@]}" "$paired" "$refs" --full --published
```

The scoring receipts for S502 and S503 are `1eab2de7145203d6d8507a4932a14243afaf83c25983b10076ebdbccb77f26bf` and `3065dbbe9dc2b68f151c2c8f12dbbad48ef1696c5d2e55390a074810328eba2b`.
