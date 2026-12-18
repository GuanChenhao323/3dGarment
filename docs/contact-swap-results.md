# Reassigning the boundary of a generated panel replacement

The [earlier structural search](gather-generation-results.md) allowed the target to choose replacements. Here both candidate drawings come from the image. We use the [registered comparison](contact-swap.md) on 500 development images. No selector sees target coordinates, declarations, matching, or membership in an evaluation stratum. This is exploratory work on a repeatedly examined split.

## A common set of proposals

The primary host is a Program prediction with its own named panels, edges, stitches and instructions. Geometry supplies a second host for checking structure. The donor is the Joint planner's optional panel prediction and its Free geometry before length compensation. We invert anonymous serialization by reading the selected panel slots in order. We require the reconstructed stream to reproduce the donor's edge counts, pairs, order and flips. Both models are frozen. This approach depends on a shared slot convention and the donor's learned vocabulary. It does not establish coverage outside the drafting library.

We enumerate up to two outgoing and two incoming panels. A replacement of a common name uses one of each. We keep the host's other panel coordinates and mutual stitches exactly, including every rule on those stitches. Each new panel carries all its predicted stitches to the donor's other imported panels and to named edges on the retained panels. A missing edge or duplicate claim invalidates the edit. At least half of both the original and the new stitch inventories must consist of unchanged stitches. We require the new panel to have at least one contact, which can be a self-link. New requests come from the Procedure lookup trained on drafting declarations.

For the same pool of edits, Fixed keeps every previously occupied position on retained panels occupied and every free position free. Free can move, add or drop these contacts. Both use the same trained image logits over panel masks and stitch bundles, keeping the host unless the edit improves the score. Rotated keeps the original proposals and substitutes the next image's logits for scoring. Thus it tests whether the ranking uses the right image, conditional on already having the right image for both generators.

There were 32 original Program rejections and 26 Geometry rejections. We retained each in every denominator for its host. Fixed, Free and Rotated edited 152, 296 and 247 Program drawings respectively. All selected edits parsed successfully. The corresponding counts for Geometry were 144, 281 and 239. We verified all three sets of proposed edits without filtering by subgroup. After deduplication on the same input there were 499 changed Program drawings requiring new projection. The 10 mm L1 budget applies to each vertex of the edited drawing during projection. It does not restrict the amount of change caused by replacing a panel.

## Better connections and worse verification

![Paired structural gains and verification losses](../paper/contact_swap.svg)

| Program policy | Incident graph | Signed order | Exact contour | Complete | T2 | Verified | Joint | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Host | 185 | 182 | 109 | 126 | 108 | 76 | 64 | .6712 | .6105 |
| Fixed | 188 | 185 | 110 | 131 | 91 | 64 | 56 | .6718 | .6170 |
| Free | 223 | 212 | 127 | 141 | 92 | 66 | 59 | .6687 | .6292 |
| Rotated | 204 | 195 | 117 | 134 | 109 | 74 | 64 | .6613 | .6232 |

Incident graph counts use one node per panel involved in a stitch, including all loops and parallel edges. Requiring all panels including isolates reduces Free from 223 to 221. Signed order also requires the cyclic order of sewn positions and the flip of each stitch. Exact contour further preserves every free edge, without testing dimensions. The intact Joint donor reached 316 incident graphs, 301 signed orders and 177 exact contours. Its whole output already has better structural coverage than these edits. On the separate Geometry host the incident graph count increased from 192 to 225 with Free, compared with 201 for Fixed and 210 for Rotated. See [structural scores](../reports/contact_graphs.csv).

Relative to Program, Free gained 44 incident graphs and lost six, a difference of +7.6 percentage points. The 95% paired interval resampling 325 signed contour groups 10,000 times with seed 1212 was [+4.85, +10.71] points. Free improved by 7.0 points versus Fixed [+4.34, +10.00] and 3.8 versus Rotated [+1.99, +5.78]. Of the 44 gains, 37 already had a compatible donor. Seven combined two incompatible graphs to obtain a compatible one. Among the 220 cases where neither 8B model recovered the required connections, Free obtained 28 compatible incident graphs, 20 signed orders and 11 exact contours. The 28 here measure a weaker criterion than the earlier 28 reference-assisted matches. Of the 135 failures shared with the donor, Free recovered six incident graphs and one exact contour. None of the six reached complete correspondence.

Of the 44 new compatible graphs, 15 reached complete correspondence and three verified. Thirty-seven of the 44 had an independently excluded predicted seam within the current solver budget. Across all 500 the net gain in complete matches was 15, yet T2 fell by 16 (four gains, 20 losses) and verification fell by ten (three gains, 13 losses). Twelve of the 13 verification losses retained a complete match and failed T2. All eight Joint losses also failed T2. On the 42 novel panel graphs, Free recovered one exact contour and zero complete matches. On the 303 nonmodal designs, verification and Joint both remained at one. The [registered criterion](../reports/contact_decision.csv) rejects unconditional adoption. See [transitions](../reports/contact_turnover.csv), [first failures](../reports/contact_outcomes.csv) and [paired intervals](../reports/contact_pairs.csv).

## What do instructions contribute on the same geometry?

We applied the same solver to all four request sources on exactly the same Free drawings, including unchanged designs. The mixed policy retains the original emitted instructions and uses Procedure only on incoming stitches. The other three policies replace all instructions. Procedure uses labels recorded during drafting. Length uses labels inferred from training geometry with the same lookup structure. Joint success requires independent verification, recovery of all reference requests and satisfaction of the method's own program.

| Policy on Free | T2 | Verified | All requests recovered | Joint | Cutting failures | Repairs / harms |
|---|---:|---:|---:|---:|---:|---:|
| Equality | 79 | 51 | 37 | 30 | 66 | 632 / 157 |
| Length | 77 | 53 | 47 | 45 | 40 | 408 / 86 |
| Procedure | 89 | 63 | 67 | 55 | 45 | 504 / 81 |
| Mixed | 92 | 66 | 69 | 59 | 52 | 577 / 140 |

Mixed gained five verifications over Procedure and lost two, with a paired difference of +0.6 percentage points [−.42, +2.00]. It gained four Joint successes with no losses [+0.19, +1.61] points, but incurred seven more cutting failures. These differences include unchanged drawings on which the original emission also competes against Procedure. They cannot be attributed solely to new contacts. The [execution table](../reports/contact_execution.csv) includes rejections, no match, repair and harm counts for each policy. In the files, emitted denotes Mixed for edited inputs and the original program otherwise.

## Which seams block the edit?

The [GarmageJigsaw implementation](https://github.com/Style3D/garmagejigsaw-impl) predicts correspondences using silhouettes and spatial information. Even with contact sites specified, the lengths can disagree. [Suzuki et al.](https://arxiv.org/html/2612.24894v1#S6) describe curved seam discrepancies after matching panel heights. Here the edit mixes two drawings, so the question is whether the selected lengths can meet their predicted requests within the projection budget.

For each changed drawing we classified a stitch by how many endpoints belonged to introduced panels, counting both sides of a self-link. The [independent-edge relaxation](free-seam-bounds.md) permits different positions for shared vertices and keeps curve controls and circular arc endpoints fixed. An exclusion means no allowed endpoint solution can meet that predicted request within 3 mm. The test is specific to this solver family. It does not establish whether the predicted request agrees with the design.

| Seams on 296 Free edits | Total seams | Excluded | Still violated after projection | Designs with an exclusion |
|---|---:|---:|---:|---:|
| Between retained panels | 7,327 | 1,360 | 2,083 | 203 |
| Crossing the replacement boundary | 1,551 | 512 | 881 | 175 |
| Inside the replacement | 335 | 52 | 144 | 37 |
| All | 9,213 | 1,924 | 3,108 | 262 |

The last column overlaps. Crossing seams were excluded more frequently than retained seams (33.0% versus 18.6%). Yet even perfect repair of every incoming stitch would leave an excluded retained stitch on 203 of 296 drawings if its endpoints and rule remained subject to the same limits. On Fixed edits 134 of 152 had at least one exclusion. These are different selected subsets. See [before and after counts](../reports/contact_limits.csv).

## Can the system decline harmful edits?

Before inspecting the independent grades we [compared selectors](contact-selection.md) that accept only drawings passing their own requests and cutting checks, preferring lower motion when both pass. Mixed accepted just six replacements, five with fewer stitches than their hosts. Only one of the six verified. This policy achieved 77 verifications and 65 Joint successes overall. Using Procedure, Length or equality to make the selection but returning the Mixed projection achieved 78 and 66 each. A reference choosing between the two Mixed outputs could reach 79 and 67. This [selection comparison](../reports/contact_choice.csv) and its [paired intervals](../reports/contact_choice_pairs.csv) do not establish a selection advantage from the emitted instructions.

After seeing the twelve T2 losses on complete matches, we tested a [retrospective filter](contact-graph-change.md). Keep the host if the proposed incident graph is isomorphic to the original one. By construction this retains all three verification gains, since each changed an incompatible graph into a compatible one. It also rejects those twelve harmful edits since both graphs were compatible. This is a consequence of the observed transitions. The comparison with simpler filters is informative about what the graph test added.

| Accept Free when | Edits | Incident graph | Complete | T2 | Verified | Joint | Cuts failed | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Never | 0 | 185 | 126 | 108 | 76 | 64 | 38 | .6712 | .6105 |
| Always | 296 | 223 | 141 | 92 | 66 | 59 | 52 | .6687 | .6292 |
| Retained contacts change | 225 | 223 | 138 | 108 | 78 | 67 | 48 | .6681 | .6272 |
| Stitch count changes | 217 | 220 | 138 | 108 | 78 | 67 | 46 | .6683 | .6283 |
| Either count changes | 219 | 221 | 138 | 108 | 78 | 67 | 46 | .6683 | .6280 |
| Incident graph changes | 229 | 223 | 138 | 108 | 78 | 67 | 47 | .6683 | .6287 |

Either count refers to the number of stitches or incident panels. The four nontrivial filters agree on every individual T2, verification and Joint outcome, despite making different choices. Against the unchanged host, the graph filter gained three verifications and lost one (95% paired difference −.42 to +1.49 percentage points). All gains were on familiar graphs already available from the donor. None had a nonmodal gather. The filter still added nine cutting failures. The simpler stitch-count filter achieved identical whole-design outcomes on those three metrics. See [filter outcomes](../reports/replacement_gates.csv), [source of the gains](../reports/replacement_gains.csv) and [paired comparisons](../reports/replacement_pairs.csv).

This supports testing a different prediction target on the new connections. The current model copies donor coordinates independently of the retained panel's curved edge length. A direct test would condition the replacement outline on the retained boundary and its predicted operation before projection. A geometry-only version must receive the same boundary coordinates and generated partners. Keep the original deployment rule and reserved comparison intact pending fresh evidence.

## Replay

Use the [single-threaded CPU setup and twice function](typed-links-results.md#replay), with the four projected image and training directories in the shell array d. The sealed [paired development outputs](paired8-results.md), [Joint predictions](conditional-links.md), [initial matches](chord-reach-results.md) and [previous structural audit](gather-generation-results.md) must exist. The [daily journal](../reports/daily/2026-12-18.md) has the hashes of the two passes. Keep all per-design records in private storage.

```bash
export CUDA_VISIBLE_DEVICES=""
z="$HOME/sim_outputs/stitch_8b_fb129a5"
val="$z/validation_0bdd7f0f"
a="$z/address_65cde9b2/canonical_fd036c34"
draw="$a/inputs/generated"
lookup="$a/grade/generated"
fit="$z/address_65cde9b2/fit"
twice scripts/plan_contact_swap.py "${d[@]}" "$val" "$draw" "$fit" "$star"
twice scripts/execute_contact_swap.py "$z/paired" "$fit" "$star"
twice scripts/grade_contact_swap.py "$paired" "$val" "$lookup" "$refs" "$star"
twice scripts/select_contact_swap.py "$val" "$draw" "$star"
twice scripts/audit_swap_contacts.py "$star"
nice -n19 "$py" -B scripts/summarize_contact_swap.py "$star" "$lookup"
twice scripts/contact_graph_change.py "$val" "$star"
nice -n19 "$py" -B scripts/grade_graph_change.py "$star" "$lookup"
```

On the existing archives, verify the sealed records and byte-compare the regenerated tables to their published copies with the following commands. The plot reads only the released summaries.

```bash
nice -n19 "$py" -B scripts/summarize_contact_swap.py "$star" "$lookup" --published
nice -n19 "$py" -B scripts/grade_graph_change.py "$star" "$lookup" --published
"$py" -B scripts/plot_contact_swap.py
```
