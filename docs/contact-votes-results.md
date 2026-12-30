# S393. Nearest images seldom propose the counts needed by an unfamiliar graph

With [three counts supplied](distinct-contacts-results.md), the Joint planner recovered 27 of the 42 unfamiliar multigraphs. With the counts estimated by voting among 16 training images it recovered eight, exactly the original eight. The [registered test](contact-votes.md) did not justify a new drawing run.

## A limit on this candidate set

![Count support among 42 unfamiliar graphs](../paper/contact_vote_bound.svg)

The three counts are the number of panels, total number of stitches and number of distinct external contacts. A multigraph match requires all three, even after panel renaming. The original planner matched the triple on eight of 42 cases and recovered the graph on all eight. For the other 34, the [first obstacle](../reports/contact_vote_paths.csv) was always before the solver decided between proposals.

| First obstacle on the 34 | Designs |
|---|---:|
| No training design had the required triple |13|
| Present in training but absent from the 16 nearest images |19|
| Among the neighbors but lost the vote |2|
| Won the vote but missed the graph |0|

Even an oracle choosing among the original and **any** of these neighbors' triples could recover at most 10 of 42 graphs. At least 11 were required to advance. This bound follows by counting the eight current successes and the two remaining cases with a correct candidate. It requires no assumption about the solver's accuracy. It applies only when a candidate must satisfy one whole proposed triple. It does not extend to a model that can construct new combinations. On the 14 unfamiliar external graphs no neighbor had the right triple. The same restriction would permit at most the original three correct graphs.

The pair control dropped the third count. The original planner had both totals right on nine of 42 cases. On the remaining 33, five targets were absent from training, 23 were absent from the neighborhood and five lost the vote. Both modes were wrong on all 42. Each policy changed only one plan in that group. Both lost one previously correct pair of totals. The original proposal on that case already missed the multigraph.

## Autonomous results on 500 development images

| Source | Correct two totals | Correct triples | Graph | Signed order | Exact contour | Correct type and donor | Full program |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint |355|353|347|336|211|209|117|
| Two-count vote |354|353|347|336|211|209|117|
| Three-count vote |355|354|348|337|212|210|117|

The pair and triple modes each matched their own target counts on 213 designs. A mode is a training-neighbor proposal, not the final answer. Adding the third count improved the first two proposed totals on three cases and worsened them on two. At the final decision it gained one correct pair of totals with no loss against the two-count method. Both policies retained the original decision on 495 designs. They required 254 and 259 extra solves respectively, including five accepted alternatives each. There were no rejections, node-limit failures or infeasible proposals.

Of 147 wrong initial triples, 13 were absent from training, 76 absent from the neighborhood and 49 lost the vote. The original tied the correct mode on another three, its structural score kept five more and one graph was recovered. Across all 500 images the triple policy gained one graph and one signed order without losing either metric on any design. The paired signed-order difference was +0.20 percentage points (95% contour bootstrap interval 0.00 to +0.65). Both votes preserved 41 graphs, 35 signed orders and four full programs on 111 unfamiliar contours. All three methods recovered zero full programs on the 42 unfamiliar graphs.

The [gate](../reports/contact_votes_gate.csv) failed on unfamiliar graphs and signed order. Retain Joint and stop adjusting count proposals. Any future structural intervention on this cohort must allow proposals beyond nearby complete training tuples. The test uses an image planner with learned slots. It gives no score for continuous geometry, fabrication or E1.

## Evidence and replay

[Blind proposals](../experiments/structure/predict_contact_votes.py) · [Independent grading](../experiments/structure/grade_contact_votes.py) · [Audit design](contact-vote-audit.md) · [Witness checks](../experiments/structure/audit_contact_votes.py)

[Scores](../reports/contact_votes_scores.csv) · [Decisions](../reports/contact_votes_choices.csv) · [Transitions](../reports/contact_votes_changes.csv) · [Paired intervals](../reports/contact_votes_pairs.csv)

Use the single-thread environment and private archives from the [S390 replay](image-rival-margin-results.md#reproduction). The prediction program needs no development reference file. Run the following on the server with the same receipt and draw definitions. The second pilot invocation checks the first eight archived predictions. Use `--full --published` for a complete replay of an existing stage.

```bash
python -B -m experiments.structure.predict_contact_votes "${draw[@]}"
python -B -m experiments.structure.predict_contact_votes "${draw[@]}" --published
python -B -m experiments.structure.predict_contact_votes "${draw[@]}" --full
plans=$(receipt contact_vote_plans)
for phase in "" "--full"; do
  python -B -m experiments.structure.grade_contact_votes "$ROOT" "$PAIRED" "$REFS" "$DATA" "$plans" $phase
done
grades=$(receipt grade_contact_votes)
for phase in "" "--full"; do
  python -B -m experiments.structure.audit_contact_votes "${draw[@]}" "$REFS" "$plans" "$grades" $phase
done
```

The audit regenerates the neighbor list and training counts, recounts votes and checks all stored choices against the image scores. It independently checks graph isomorphism with loops and multiplicities. It does not rerun the integer optimization.

| Stage | SHA-256 of done.json |
|---|---|
| Predictions | `fb13c2f04de1fc8ee2ec98c278cad1e6afe62bc024f031122b77e946f9ada67c` |
| Grades | `6a05c0a99eaaf8b930d77265511c783a9f9363a5284bc7a13a1929cf8241614c` |
| Paths | `577bfcc876a2e8408c135ebc5096d7f56caf38c8b55ba58876153bed6c3015d1` |
