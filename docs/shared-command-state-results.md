# S360–361. A garment-wide decision improves role recovery more than numerical recovery

[Protocol](shared-command-state.md) · [Scores](../reports/command_state_scores.csv) · [Paired changes](../reports/command_state_pairs.csv) · [Decision](../reports/command_state_gate.csv) · [Supplied-graph intervention](shared-state-intervention.md)

We applied a shared latent choice to a legal refinement at every active panel pair, including loops. Each refinement describes a whole ordered vector of commands. The full image, chosen masks and stitch addresses are the same for every reader. In every case the single Joint layout comes from the image. All readers therefore share the same 336 signed orders and 211 exact discrete boundaries among 500 attempts. There is no proposal selection using target scores.

## Learning and decoding

[Li et al.](https://proceedings.mlr.press/v48/lij16.html) describe conditional mixtures of Bernoulli products for dependent labels. Our variables are categorical, the input determines the number of variables and their domains, and a legal choice can set several seam roles at once. The mixture construction itself is established. Its use here tests whether a decision shared across panel pairs improves selection of a complete sewing program.

On 10,000 training layouts, 8,818 had at least one ambiguous bundle and 86,395 bundle instances had more than one legal refinement. Across 692 ambiguous structural options the 1,992 refinements share 505 distinct output labels after dropping absolute edge indices. The model has 2,406,376 parameters. The Independent and Shared networks and the zero-image Layout control started at the same weights and took the same 18 epochs. Aligned is the earlier count classifier, with a different output layer. All numerical values use fixed training medians.

We maximize the whole conditional mixture by bounding each unfinished product with its best remaining factors. Independent and Marginal take the best marginal at every active variable. Marginal uses the trained Shared model. All searches finished. The largest search visited 146 nodes, including partial assignments. Tests compare both likelihoods and the optimizer to enumeration. This procedure optimizes exact refinement agreement. Several refinements may still have the same directed role, and a reference scorer may accept several correspondences.

## One autonomous prediction per image

| Reader | Types | Also donor | Also values | Perfect scale on chosen roles | Exact boundary with values |
|---|---:|---:|---:|---:|---:|
| Mode |179|169|112|167|76|
| Emitted |222|209|117|208|79|
| Aligned |234|217|122|216|82|
| Independent |239|225|119|223|80|
| Shared |246|230|122|229|81|
| Marginal |241|226|122|224|81|
| Layout |206|192|119|190|81|
| Shift |181|171|113|170|76|

Perfect scale gives the scorer access to the desired values within the training range for each chosen bundle vector. This is a numerical upper bound before fitting any coordinates. On all selected layouts the available refinements allow 321 directed programs and 131 complete median programs.

- **Matched training.** Shared gained 19 and lost 14 directed programs against Independent. The difference was +1.00 percentage point, 95% contour-cluster interval [−1.17, +3.15]. Complete programs rose by three. The exploratory learning criterion passed, with uncertainty about the sign.
- **Decoding alone.** On the same Shared weights, whole-vector maximization changed 43 programs relative to marginal decoding. It gained five directed matches and lost one. No complete numerical result changed.
- **Visual input.** Shared exceeded Layout by 38 directed programs and Shift by 59. Both retain indirect image information through the predicted layout.
- **Previous reader.** Against Aligned, Shared gained 28 directed programs and lost 15, +2.60 points [+0.20, +5.03]. The two readers exchanged three complete successes each. Of the 230 correct directed choices, changing numbers alone within the observed ranges could satisfy an additional 107 beyond 122. The remaining one falls outside that numerical family.

The 111 unfamiliar contour designs had 15 correct directed programs with Shared versus 12 for Aligned, with seven complete programs each. Among the 42 unfamiliar graphs just seven had the required signed order. All seven admitted a directed choice on those addresses. Shared selected one, Aligned two. The loss of one violated the prespecified safeguard. Shared therefore did not enter geometric execution. The 309 designs with a signed match from both Height and Joint accounted for all thirteen net gains over Aligned. That subset describes overlapping predictions, not an independent replication.

## Supplied graph counts

We [replayed](../reports/state_intervention.csv) the original operations on all 500 cases and then changed the structural input on the 42 to S358's graph-constrained Joint layouts. This supplies the exact named panel graph, including multiplicities and loops. Prediction still chooses the masks and actual sewing positions. The 25 signed orders include 21 where a complete choice of directed roles exists. The readers used no target role or amount. Aligned required no fallback.

| Reader | Directed on original 42 | Types with graph supplied | Directed with graph supplied | Complete with graph supplied |
|---|---:|---:|---:|---:|
| Mode |2|8|6|0|
| Emitted |0|3|3|0|
| Aligned |2|4|4|1|
| Shared |1|6|5|1|
| Independent |3|6|5|1|
| Layout |2|6|5|1|
| Shift |2|6|4|1|
| Marginal |1|5|4|1|

With the supplied graph, Shared [gained four and lost zero directed matches](../reports/state_intervention_pairs.csv) relative to its own image-only predictions. It gained two and lost three against Mode under that same condition. No reader recovered all donor sides on any of the 14 unfamiliar external graphs, despite six signed matches and four permitting the directed requests. No learned reader reached eleven on 42. This motivates the [local seam evidence test](local-command-evidence.md). The results use the same development set for repeated diagnosis and do not establish performance on the reserved cohort.

## S362. Local evidence from the initial pattern

[Design](local-command-evidence.md) · [Scores](../reports/local_command_scores.csv) · [Transitions](../reports/local_command_pairs.csv) · [Decision](../reports/local_command_gate.csv)

At the exact S360 stitch addresses we added a bounded difference of scores from two [existing seam readers](masked-seam-results.md) to the log probability of the entire command sequence. Each reader estimates directed roles in local neighborhoods of the unprojected Free drawing. A bundle receives the average probability of its assigned roles. The offset applies once to each latent state's log product before summation. The sum of log probabilities and local offsets is a ranking score. The whole sequence is reoptimized by the same search as S360.

| Additive evidence | Changed programs | All types | Also donor | Also value | Directed gains / losses |
|---|---:|---:|---:|---:|---:|
| None |0|246|230|122|0 / 0|
| Visible minus Structure |58|245|234|123|7 / 3|
| Context minus Structure |39|244|229|123|4 / 5|
| Visible minus Context |53|245|233|122|5 / 2|
| Structure |46|247|231|122|4 / 3|

The training program files behind the readers had the same digest. Structure has no lengths. Context removes both central lengths everywhere in each local window. Visible restores them. None required a construction fallback. The primary Visible minus Structure comparison gained four net directed programs, +0.80 points [−0.40, +2.13], with one additional full numerical program. Every correction retained only one directed program on 42 unfamiliar graphs. Both the five-gain and unfamiliar-graph criteria failed. The numerical study therefore retains the previous Aligned decision policy.

## Reproduction

Use the single-thread environment and directory variables from [S356](both-endpoints-results.md#reproduction) including the functions `stages`, `run` and `receipt`. Set **q** to the 8B study root that contains the frozen masked seam models and the matching training programs. The commands below use a clean experiment directory with the named parent archives. No new 8B training is needed.

```bash
run train_command_state "${train[@]}" --first
run train_command_state "${train[@]}" --first
run train_command_state "${train[@]}"
state=("${images[@]}" "${views[@]}" "$(receipt command_state_fit)")
stages predict_command_state "${state[@]}"
check=("$star" "$paired" "$refs" "$data")
stages grade_command_state "${check[@]}" "$(receipt command_state_plans)"
intervention=("${images[@]}" "${views[@]}" "$(receipt command_state_plans)")
stages state_intervention "${intervention[@]}"
stages grade_state_intervention "${check[@]}" "$(receipt state_intervention)" "$(receipt grade_command_state)"
stages local_command_plans "${images[@]}" "${views[@]}" "$paired" "$q"
stages grade_local_commands "${check[@]}" "$(receipt local_command_plans)"
python -B -m pytest -q tests/test_command_state*.py tests/test_state_intervention_tables.py tests/test_local_command*.py
```

The double pilot checks loss and parameter replay. Append `--full --published` to each individual prediction or grading invocation to reproduce the complete archive. Receipts for training fbec4dd6 (specification), c427df1f (code) start 592df232 and e237cb53. Predictions 3f952a81 / 57decdf4 and grades 18b391d0 / e1952c0f cover autonomous decisions. The supplied graph predictions are 087062f1 / 0b5b97f7 and scores d9635223 / 1280d482. The local predictions are b50f4ac4 / 9bf9e694 and scores 23371156 / 7a9c135e.
