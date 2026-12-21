# How much of an unfamiliar sewing graph can existing predictions recover?

**Fifteen of the 42 unfamiliar panel multigraphs can be assembled from decisions made by the image models.** The original proposal pool contained ten. Ranking by local panel neighborhoods recovered all 15 within 64 candidates per design. Only five of the 42 were correct as its first choice. Coverage with reference selection is an upper bound on prediction within that pool.

We use the 500 development images of [S27](contact-image-results.md). A novel graph is absent from the 10,000 training designs up to renaming panels, with parallel contacts and self joins preserved. It may use familiar components from the same procedural generator. The 42 form a subset of 111 designs with previously unseen oriented contours. These are exploratory results on a repeatedly inspected development set.

## S35. Which errors can recombination address?

We first replayed Coupled, the graph used before S34. Among the 42 designs, 17 had an incorrect panel count, 16 had the right count but wrong simple graph, and three had the right simple graph but wrong multiplicity. Of six correct multigraphs five recovered the signed cyclic order of stitches and three also recovered the free positions. None recovered every operation type. A repair of vertex coordinates cannot by itself restore the missing discrete choices.

The [recombination protocol](contact-recombination.md) uses only the unshifted S27 spatial predictions on the same image. We count each distinct named graph once. Panel presence and the number of stitches between two present panels give separate empirical frequencies. Without any observation of the two panels together we can only predict zero. Each choice uses generated slot names. The evaluator can rename panels. Fixed preserves one of the original panel lists. Free also allows independent panel presence decisions. We include all original proposals and then fill the remaining slots by decreasing product of frequencies. For the first prediction we report the highest scoring graph before retaining the originals.

| Generation or diagnostic | Graphs on 500 | Graphs on 111 | Graphs on 42 | Proposals on 42 |
|---|---:|---:|---:|---:|
| Coupled, single | 321 | 33 | 6 | 42 |
| Fixed, single | 250 | 19 | 1 | 42 |
| Free, single | 239 | 18 | 1 | 42 |
| Original pool | 398 | 52 | 10 | 324 |
| Fixed, up to 64 | 406 | 57 | 12 | 2,060 |
| Free, up to 64 | 401 | 54 | 10 | 2,230 |
| Fixed, any supported combination | 414 | 61 | 15 | Exhaustive feasibility |
| Free, any supported combination | 420 | 65 | 15 | Exhaustive feasibility |

Cyclically shifting either expanded list to the next image gave two graph hits on 500 and none on 42. Both expansions used the same output cap. The larger Free search space consumed slots without improving recall. There were no enumeration cutoffs.

### Checking the upper bound

For every image the evaluator tries to assign each reference panel to a different proposed slot. It allows a slot only when the number of internal stitches is supported and there are enough possible neighbors for every incident count. At each assignment it intersects the other domains with the allowed counts, **including zero**, and removes the chosen slot. It branches on the smallest remaining domain and rejects a branch if required slots can no longer be used. Fixed iterates the original rosters, Free only requires slots present in every proposal. The recorded witnesses pass an independent check of all counts. A search cutoff would have been unknown. There were none. We checked the implementation against exhaustive slot permutations on 160 small cases.

For the 27 unreachable designs, using the original reference names to localize missing options gave five with only roster problems, 15 with only contact problems, and seven with both. Among slots present somewhere in the proposals, 13 designs lacked a required positive contact, seven could not remove a contact, and eleven lacked a required positive multiplicity on an existing contact. These last counts overlap. They depend on slot names. The impossibility results above allow renaming.

[Graph recall](../reports/recombined_graphs.csv) · [Reachability](../reports/recombined_capacity.csv) · [First failure](../reports/recombined_path.csv) · [Missing options](../reports/recombined_missing.csv)

## S36. Rank by locally observed panel connections

For each original roster we enumerate count assignments in descending conditional frequency, visiting the rosters round-robin. We examine at most 4,096 nonempty assignments per design. This generated 68,735 trials over the 42 images. Fourteen images reached that cap. Retaining all originals gave 68,761 distinct graphs across images before pruning. The three [rankings](rank-recombined.md) emit exactly the same number of proposals per image. Balanced ranks by the conditional frequency product alone. Degree first minimizes the number of panels with an unseen degree for their predicted name. Star requires the entire local multiset of partner names with stitch multiplicities. It prioritizes fewer unsupported panels and uses the same conditional score for ties. Neither training support check uses a validation label. Internal joins count twice toward degree and once in the multiset.

| Ranking | First on 500 | First on 42 | Pool on 500 | Pool on 111 | Pool on 42 |
|---|---:|---:|---:|---:|---:|
| Balanced | 273 | 5 | 405 | 57 | 12 |
| Degree | 281 | 5 | 407 | 58 | 13 |
| Star | 297 | 5 | 412 | 61 | 15 |

Star gained three unfamiliar graphs against Fixed without losing any. It met the prespecified condition for studying image-based selection. Its first choice remained weaker than Coupled. These policies have the same output budget as Fixed but examine more internal assignments.

### Where the five additional graphs lead

For diagnostic evaluation only, we sent every distinct graph-correct candidate on the 42 through the S27 signed-order decoder. We reused previously sealed plans. The reference selected candidates for this analysis but supplied no operation, boundary order or amount to the decoder. Every endpoint must be attained by one candidate. Exact contour checks the cyclic positions including free edges, without continuous coordinates. Full program requires signed sewn order, operations, donors and numerical agreement within 3 mm. Common requires contour and full program under one cyclic assignment.

| Candidate pool | Correct candidates | Images with a graph | Signed order | Exact contour | Types | Types and donors | Full | Common |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 11 | 10 | 8 | 4 | 1 | 1 | 0 | 0 |
| Fixed | 13 | 12 | 8 | 4 | 1 | 1 | 0 | 0 |
| Degree | 14 | 13 | 9 | 5 | 2 | 2 | 1 | 1 |
| Star | 16 | 15 | 10 | 6 | 2 | 2 | 1 | 1 |
| Only the five newly reached images | 5 | 5 | 2 | 2 | 1 | 1 | 1 | 1 |

The additional full program was already available under Degree. The extra Star hits improved graph coverage without adding a second full program. The one reference-assisted embedding per feasible design gave the same image counts. It is just one assignment per design and gives no bound on alternative stitch decodings.

[Proposal recall](../reports/ranked_graphs.csv) · [Search cost](../reports/ranked_search.csv) · [Order and commands](../reports/ranked_order.csv) · [Decision](../reports/ranked_gate.csv)

## S37. Can a single image select the right graph?

We froze the [selection test](select-contact-graph.md) before inspecting the ranks. All readers use the same image features, the same kernel regression weights and the same training images. Pair scores agreement on panel presence and on every pair count. Degree predicts panel absence or degree. Star predicts absence or the panel's full neighborhood. Each field contributes its estimated agreement with the proposed graph. We subtract the score of the default state for each field, which leaves the ranking unchanged. Original applies the Star reader to the unexpanded pool. Shift applies the next image's Star scores to the current pool. The S36 prior uses training support and proposal frequencies alone.

![First choice and pool coverage on unfamiliar sewing graphs](../paper/graph_selection.svg)

| Choice | First on 500 | First on 111 | First on 42 | Gains / losses vs Coupled on 42 | Top 4 on 42 | Top 16 on 42 |
|---|---:|---:|---:|---:|---:|---:|
| Coupled | 321 | 33 | 6 | 0 / 0 | — | — |
| S36 prior | 297 | 27 | 5 | 2 / 3 | — | — |
| Pair | 307 | 28 | 3 | 3 / 6 | 4 | 6 |
| Degree | 339 | 33 | 3 | 2 / 5 | 6 | 10 |
| Star | 336 | 31 | 2 | 2 / 6 | 6 | 10 |
| Shift | 244 | 16 | 0 | 0 / 6 | 2 | 4 |
| Original | 333 | 30 | 1 | 1 / 6 | 7 | 10 |

**We retain Coupled.** Star gained 53 and lost 38 on all 500, but needed eight hits on the 42 and had two. Degree also lost ground on the 42. Neither selected the sole common program first. Both ranked it 13th, Pair ranked it 18th and Shift ranked it 61st. The original pool did not contain it. Selecting the correct graph with a reference anywhere in the first 16 gave ten graph hits under Star, the same count as Original.

### Can the newly recovered program be executed?

We sent the 16 graph hits from S36 through both frozen S29 coordinate predictors. They span 15 designs. Both heads produced valid output for every candidate, with no solver failures or relation rejections. Just four designs per head had a candidate with complete independent geometric correspondence. The Free head had cut failures on six designs, Direct on eight. Counts describe each endpoint separately. We skipped graphs known to be incorrect and cannot estimate partial seam compliance or end-to-end T2 on the 42 from this test.

One candidate passed the joint cyclic check. It also passed independent geometric verification after solving the predicted program with either head. The diagnostic found all 53 stitch pairs without any panel reassignment. Seam pairing F1 was 1.000 and panel IoU was 0.779 for Free and 0.780 for Direct. No isolated instruction exceeded the 10 mm budget, even fixing chord direction. The raw and equality-only drawings failed verification for both heads. The training mode also verified the geometry but missed the full reference program. Consequently the single case establishes feasibility under reference selection. It supplies no evidence that the predicted program improves initial geometry over the mode. No first choice recovered a full program.

The main obstacle on this split is earlier than the coordinate solve. Even perfect ranking within the current pool would leave 27 missing graphs. Within the 15 available graphs, only two designs admitted a decoded candidate with every operation type correct. A useful next test would change the source of candidate contacts on the same images and hold the proposal count fixed. It should measure whether previously unreachable designs gain correct graphs and retain signed order, while tracking losses among the current hits.

[Selection](../reports/selected_graphs.csv) · [Rank and program](../reports/selected_order.csv) · [Execution](../reports/selected_geometry.csv) · [Correspondence and feasibility](../reports/selected_diagnosis.csv) · [Decision](../reports/selected_gate.csv)

### Reproducibility correction

The first selector accumulated contributions in the iteration order of a Python set. The frozen scores, geometry and summaries replayed exactly from stored ranks. Recomputing scores in another process changed some near ties. We preserved the original archive. The corrected reader sorts the individual contributions, sums with `math.fsum`, rounds to 12 decimal places and resolves ties by the same canonical graph text. We fixed this rule before grading the revision. Two independent processes with Python hash seeds 37 and 91 reproduced every corrected score and rank exactly.

Across the 500 images the canonical version changed the first candidate once for Degree and once for Shift. Neither change altered graph correctness. Star retained every first choice. Its top four changed membership once and its top sixteen twice. Rechecking all changed rankings left every published aggregate entry unchanged, including the position of the one full program and the decision to retain Coupled. The [change counts](../reports/canonical_changes.csv) count images separately per reader. The 43,079 scores include evaluations of the same proposals under several readers.

## Reproduction

Start with the [server variables](heldout-choice-replay.md#commands-on-the-research-server), S27 [features and frozen fits](contact-image-results.md#reproduction) and the sealed S27 proposals, orders and labels. The named variables below refer to the same private server archives. Only the aggregate tables and figure are needed to read the results. Run the following from the research checkout to replay existing stages.

```bash
s=experiments/structure
"${cpu[@]}" "$s/recombine_contacts.py" "$star" "$paired" --published
"${cpu[@]}" "$s/grade_recombined_contacts.py" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/rank_recombined.py" "$star" "$paired" --published
"${cpu[@]}" "$s/grade_ranked_contacts.py" "${args[@]}" "$refs" --published
PYTHONHASHSEED=91 "${cpu[@]}" "$s/replay_contact_selection.py" "${args[0]}" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_selected_graph.py" "${args[@]}" "$relations" "$fit" "$vectors" "$refs" --published
"${cpu[@]}" "$s/audit_selected_geometry.py" "${args[0]}" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/check_canonical_choice.py" "${args[0]}" "$star" "$paired" "$refs" --published
python -B -m experiments.structure.plot_graph_selection
```

The commands verify the existing private stages. The historical image selector used unordered sums and requires its archived predictions. Its grading command verifies the sealed historical ranks and repeats the geometry solves. For a fresh canonical selection in a private checkout with the S36 inputs, omit `--published` from the replay command and set `PYTHONHASHSEED=37`. That command writes both the pilot and full predictions, then the command above checks them with seed 91. The comparison script checks each input and uses the original per-candidate scores for geometry. It recomputes graph matches on every image with any ranking change and verifies all final tables.

| Stage | Revision | Pilot | Full |
|---|---|---|---|
| Recombine | 169daed5 | 096386d2 | ff574e2d |
| Assess capacity | ff263b8d | a3161b98 | 665d904f |
| Rank by training support | 334baecf | 2ab2cd82 | cd25b6ac |
| Recover sewing programs | 6500d99f | 733c2b87 | 349687d8 |
| Image selection | d41f63c3 | cae242ad | 4a5afcda |
| Evaluate selected graphs | a44ea7ab | f6978c25 | bbabbe15 |
| Canonical selection | 0b46636c | a8fae2cf | a28d7fc1 |
