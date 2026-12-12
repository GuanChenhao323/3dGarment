# Image-conditioned sewing graphs

## Question and scope

Given a single render, can we recover a new arrangement of panels by predicting which boundary edges need partners and choosing those partners together? The archived generator often failed before geometry optimization could help. This diagnostic generates panel counts, names, boundary slots and seam pairs from image features. It then draws curves and predicts executable relations on the generated edges. It uses the 10,000 training and 500 development inputs of the [visual study](visual-mate-study.md). The reserved test cohort plays no role.

The named slot vocabulary limits generalization. The decoder may recombine local states into a sewing graph absent from training. It cannot invent an unseen named seam pair. The coordinate estimate interpolates training panels. The independently trained visual heads attach relations after drawing. A jointly trained free-form image generator remains a separate comparison.

## Local prediction and global decoding

The training labels mark each present panel name, each boundary mask and each undirected pair of named edges with its flip. A mask is one bit per cyclic edge of a named panel. A one marks an edge that needs a stitch. We fit 3,259 binary outputs with a shared two-hidden-layer network using the cached 1,440-dimensional image descriptor. Standardization uses training statistics. Training uses 32 epochs, batch size 128, AdamW and seed 1212. The 128-design implementation check uses three epochs and the first 32 validation inputs. Its features and weights are separate from the 500-design results.

A selected name earns 1.5 times its estimated probability minus one. A selected mask earns half its probability. A selected seam earns its probability multiplied by the mean of the inverse maximum numbers of sewn slots for its two panel names in training. This normalization limits the influence of finely segmented panels. The scores are heuristic utilities. All decoders receive the same scores.

* Retrieval selects the highest-scoring complete training graph.
* Sequential decoding selects the best positive combined name and mask score for each name, then runs maximum-weight matching on the active slots. Unpaired slots remain free in the output. We count them separately.
* Joint decoding uses binary decisions for names, masks and seams. For each name the sum of selected masks equals its presence. For each address the number of selected incident seams equals its selected occupancy. The integer optimizer can always select a training graph. We check that its optimum scores at least as highly as retrieval. An empty result or unsuccessful search counts as failure.
* The exploratory tied variant adds equality between decisions that have identical columns across training designs. We introduced this restriction after inspecting validation errors. It keeps all training graphs and may lose new combinations. A feasible previous optimum can be reused directly.

Panel graph recovery compares undirected simple connectivity including isolated vertices. Run recovery merges each consecutive run of free edges before comparing oriented contours. Exact recovery keeps all slots and flips, allowing renaming, panel permutation and cyclic shifts. The roster compares names and boundary sizes. The column tp counts exact named edge pairs with correct flip and differs from geometric stitch F1. Supported counts designs whose reference local factors occur in training under their original names. Available additionally requires the learned equalities. Neither is an accuracy measure. Novel means the predicted cyclic structure is absent from training.

## Drawing, grading and cut checks

Use the original joint graph for the geometry experiment. For each predicted name and boundary size we rank corresponding training panels by standardized image mean squared distance plus twice the fraction of disagreeing boundary neighbors, including flips. We retain at most 12 panels. The best and last neighbors receive relative weights 1 and exp(−2), interpolated in distance with a minimum bandwidth of 1e−6. Vertices and translations use weighted means in millimeters. A weighted vote selects the edge type and the corresponding subset predicts the controls. Rotation follows the nearest panel. The solver receives either equalities, predicted relations learned from geometric ratios, predictions trained on program declarations, or matched reference declarations for a privileged diagnostic. It also leaves one copy unchanged.

Correspondences come from the unchanged prediction and the independent full validation reference. Recompute IoU, Chamfer and stitch F1 after moving the geometry. Keep T2, T2 with complete correspondence, the complete directed 3 mm check, and the same directed check with exact topology separate. A blocked seam exceeds the optimistic length interval bound for the frozen degrees of freedom. The ceiling counts complete predictions without such a certificate. It can overestimate attainable success.

The cut study uses the visual program predictions. Each comparison begins with the same linear-program step. Global backtracking additionally rejects a new T1 failure. Local backtracking separates moving vertices into connected components using all predicted relations, including those already within tolerance. Each component must lower its predicted excess residual without breaking a previously satisfied prediction. Recheck all affected panels together. For any new T1 failure reduce the step of every component incident on the affected panel. Both variants allow scale factors 1, 1/2, 1/4, 1/8 and zero. A new issue is an additional failure at a panel, check and optional edge or vertex. Self-intersection uses panel-level presence. This check does not certify the absence of intersections in a panel that already failed. Introduced counts only previously passing designs that now fail. Cut-directed requires both T1 and complete directed success. The cut study is exploratory and was prompted by initial validation failures.

## Reproduction

Run inside the server research environment. Reuse the full paired directory, feature cache and the pilot and full visual fits from [the visual protocol](visual-mate-study.md). Set PAIR, FEATURES and VISUAL to these directories, REF to the original frozen sft.val.jsonl and OUT to a fresh directory under home. Keep all examples, models, generated panels and traces on the server. Run from the repository root.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/scripts:$PWD:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for split in pilot all
do
  args=()
  if [[ "$split" == pilot ]]; then args=(--pilot); fi
  f="$OUT/fit/$split"
  g="$OUT/graphs/$split"
  a="$OUT/structure/$split"
  d="$OUT/draw/$split"
  r="$OUT/rules/$split"
  s="$OUT/score/$split"
  c="$OUT/cut/$split"
  python -B scripts/fit_image_incidence.py "$PAIR" "$FEATURES" "$f" "${args[@]}"
  python -B scripts/decode_image_incidence.py "$f" "$g" "${args[@]}"
  python -B scripts/score_image_incidence.py "$PAIR" "$f" "$g" "$a" "${args[@]}"
  python -B scripts/tie_image_incidence.py "$f" "$g" "$OUT/tied/$split" "${args[@]}"
  python -B scripts/draw_image_incidence.py "$PAIR" "$FEATURES" "$f" "$g" "$d" "${args[@]}"
  python -B scripts/infer_incidence_rules.py "$FEATURES" "$f" "$g" "$d" "$VISUAL" "$r" "${args[@]}"
  python -B scripts/score_incidence_rules.py "$PAIR" "$REF" "$d" "$r" "$s" "${args[@]}"
  python -B scripts/summarize_incidence_rules.py "$s" "$a" "$OUT/summary/$split" "${args[@]}"
  python -B scripts/replay_cut_guard.py "$PAIR" "$REF" "$d" "$r" "$s" "$c" "${args[@]}"
  python -B scripts/summarize_cut_guard.py "$s" "$c" "$OUT/cut_summary/$split" "${args[@]}"
done
python -B scripts/score_image_incidence.py "$PAIR" "$f" "$OUT/tied/all" "$OUT/tied/grade"
python -B scripts/compare_tied_incidence.py "$PAIR" "$f" "$g" "$a" "$OUT/tied" "$OUT/compare"
```

Summary differences use the same 10,000 paired design resamples and seed 1212 throughout. The ppm fields multiply means by one million, including mean counts for violation comparisons. Lower violation counts and fewer harms are preferable. For binary endpoints divide ppm by 10,000 for percentage points. The structural contrasts use joint minus the stated control, tied contrasts use tied minus joint, and the five-arm solver contrasts use visual program minus the stated control. The cut tables give both names explicitly. Intervals describe sampling designs for fixed fitted models. They do not include model refitting or correct for exploring multiple choices.

## Drawing with known connectivity

To isolate coordinate errors, supply the correct panel names, boundary counts, stitches and flips on all 500 development inputs. Keep the coordinates, curves and learned relation predictions image conditioned. Retain direct named indices for independent scoring. Geometric rematching is a separate measurement. Of 111 designs with a cyclic structure absent from training, only 23 have full geometric correspondence, even when supplied the correct connectivity. See the [named scores](../reports/given_incidence_summary_500.csv), [overlap audit](../reports/given_incidence_overlap_500.csv) and [motion bounds](../reports/curve_motion_ceiling_500.csv).

For the unseen group, estimate one vector of interpolation weights per panel jointly across all panels. Freeze donor sets, curve tokens, stitch references and the two heads' predictions on the original draft. Linearize length residuals at the draft using the donor displacements. Penalize seam slack beyond 1 mm with unit weight and the L1 change in interpolation coefficients with weight 2. Each panel stays on the simplex, with each coefficient between 0.25 and 2 times its initial value and total variation at most 0.5. Continuous vertices move at most 40 mm in L1 from the initial mean. Rounding both drawings to integer coordinates can add up to 2 mm. Apply the same 10 mm endpoint step to each drawing. The drawing budget changes between independent and coupled runs. Compare relation sources within the same drawing mode.

Run after the full split above. The first four unseen designs are replayed from their checkpoints during the full run. Use new output roots for independent reruns.

```bash
set -euo pipefail
u="$OUT/given"
q="$u/score"
b="$u/coupled"
python -B scripts/given_incidence.py "$PAIR" "$FEATURES" "$f" "$u"
python -B scripts/infer_incidence_rules.py "$FEATURES" "$f" "$u/given" "$u/draw" "$VISUAL" "$u/rules"
for part in pilot all; do
  opt=()
  if [[ "$part" == pilot ]]; then opt=(--pilot); fi
  python -B scripts/score_given_incidence.py "$PAIR" "$REF" "$a" "$u" "$q" "${opt[@]}"
done
python -B scripts/summarize_given_incidence.py "$q" "$a" "$s" "$u/summary"
for part in pilot all; do
  opt=()
  if [[ "$part" == pilot ]]; then opt=(--pilot); fi
  python -B scripts/curve_motion_ceiling.py "$d" "$r" "$s" "$u" "$q" "$u/motion/$part" "${opt[@]}"
  python -B scripts/generate_coupled_panels.py "$PAIR" "$FEATURES" "$f" "$u" "$q" "$b/panels" "${opt[@]}"
  python -B scripts/score_coupled_panels.py "$PAIR" "$REF" "$u" "$q" "$b/panels" "$b/score" "${opt[@]}"
  python -B scripts/check_coupled_shapes.py "$PAIR" "$REF" "$u" "$q" "$b/panels" "$b/score" "$b/shape" "${opt[@]}"
done
python -B scripts/summarize_coupled.py "$b/score/scores.csv" "$b/endpoints"
python -B scripts/summarize_coupled.py "$b/shape/shapes.csv" "$b/contours" --shape
```

Each arm must retain every design. The endpoint replay checks the exact vertices and failing seam indices of all four independent controls. The shape audit restores the final coordinates, verifies the same named failures, and recomputes boundary matching, panel IoU, symmetric Chamfer and stitch F1. Summary fields ending in um use micrometres and ppm fields use one million units per point on the 0–1 scale. In the coupled contrast tables divide the three x1e6 columns by one million to recover the mean paired difference and percentile limits in the **original column units**, including for metrics already expressed in ppm. Higher and lower count designs and always compare A against B.

## Separate archived-output comparison

The archived bridge starts from 453 previously evaluated generations and a second-stage predictor. Keep it separate from the 500 validation renders above. Set BRIDGE to the original full prediction directory produced by predict_generated_relations.py and ARCHIVE_REF to the original freeze_v2_len test JSONL on the server. Use a new results directory B. The archive is development evidence because it has been analyzed repeatedly.

```bash
python -B scripts/score_generated_relations.py "$BRIDGE" "$ARCHIVE_REF" "$B/score"
python -B scripts/summarize_generated_relations.py "$B/score/scores.csv" --all
python -B scripts/compare_bridge_outputs.py "$B/score/scores.csv" "$B/paired"
python -B scripts/diagnose_generated_gather_ratios.py "$BRIDGE" "$B/score" "$ARCHIVE_REF" "$B/ratio"
python -B scripts/audit_directed_seams.py "$BRIDGE" "$B/score" "$B/directed" --bridge
```

The paired table uses prediction minus each control. The all rows retain failed inputs and invalid programs. Common rows condition on successful scoring in every arm. Chamfer includes only the reported cd_n designs. Ratios from reference declarations and the matched-declaration arm are privileged diagnostics. The direction audit rechecks all matched seams on the original four outputs. It keeps missing or invalid outputs as failures.

## Coupling the image-predicted graph

This rerun uses the complete 500-image development split. The graph decoder, training donor neighborhoods, two relation predictors and projection code are frozen. Generation receives only the image features and previously generated structure, drawing and rule proposals, plus the training library. No declared arm participates. Independent arms reuse the verified scores from the original image study.

Use the full-split variables from the first code block and a fresh directory. Eight pilot inputs are included in the 500 after verification. All case files, predictions and references stay on the server.

```bash
set -euo pipefail
z="$OUT/image_coupled"
for part in pilot full; do
  opt=()
  if [[ "$part" == pilot ]]; then opt=(--pilot); fi
  python -B scripts/couple_image_drawings.py "$PAIR" "$FEATURES" "$f" "$g" "$d" "$r" "$z/panels" "${opt[@]}"
  python -B scripts/score_coupled_images.py "$PAIR" "$REF" "$d" "$r" "$s" "$z/panels" "$z/score" "${opt[@]}"
  python -B scripts/summarize_coupled_images.py "$s" "$z/score" "$a" "$z/tables/$part" "${opt[@]}"
  python -B scripts/rematch_coupled_images.py "$PAIR" "$REF" "$d" "$s" "$z/panels" "$z/score" "$z/rematch" "${opt[@]}"
  python -B scripts/summarize_coupled_images.py "$s" "$z/score" "$a" "$z/tables/${part}_shapes" --rematch "$z/rematch" "${opt[@]}"
done
```

The first score freezes the assignment from the original draft. Each generated stitch keeps its original transferred reference, even if the drawing changes. The directed endpoint requires complete correspondence and checks all matched relations with the declared argument order. The cut endpoint adds T1. The second score independently rematches each final drawing, verifies the archived shape metrics and records changes of reference edge or direction for each original stitch. Stable success requires passing both directed checks and keeping every ordered reference edge pair. Failed designs remain in success, IoU and F1 denominators. Chamfer uses the valid count. Image-only contrast columns ending in ppm are differences on the native scale multiplied by one million, including for IoU and F1.

## Diagnosing archived address failures

Use the archived variables from the previous section with the original predictions and scores.

```bash
python -B scripts/audit_bridge_addresses.py "$BRIDGE" "$B/score" "$B/addresses"
python -B scripts/audit_bridge_connectivity.py "$BRIDGE" "$B/score" "$B/addresses" "$B/connectivity"
```

The address flags may overlap. A duplicate means that the response named the same unordered pair twice. Reuse means the input geometry assigned one edge to multiple stitches. These are distinct errors. The shared rejection sensitivity table counts each design with edge reuse as failed in every arm. Its input counts (including matched and complete) still describe the original pre-check geometry. Only eligibility, pass outcomes, geometry scores and executed checks change. All official archived results are retained.

## How much can local subdivision or partner choice recover?

For the archived bridge, run the following after the address and reuse audit. This is a structural upper bound within a restricted family of splits. The number of sub-edges is exactly the original endpoint multiplicity. We retain every link, flip and unstitched edge and enumerate local orders after checking counts. We do not change the original evaluations.

```bash
python -B scripts/audit_bridge_subdivision.py "$BRIDGE" "$B/score" "$B/connectivity" "$ARCHIVE_REF" "$B/subdivision"
```

For the 500 validation images, retain the full study variables and the original coupled output z. The intervention replaces the panel names, then also the number of edges, then also the boundary positions used in seams. The prior control takes the last condition and replaces image scores by training frequency. For the new pairing method, let M be the number of training examples with both endpoint masks and H the number that also contain the proposed named pair and flip. Its score before the original normalization is (H + 8p)/(M + 8), where p is the original predicted probability. The decoder still enforces exactly one partner per active position. Only the image-only rerun enters drawing.

```bash
v="$OUT/inventory"
y="$OUT/conditioned"
for part in pilot full; do
  opt=()
  if [[ "$part" == pilot ]]; then opt=(--pilot); fi
  python -B scripts/diagnose_image_inventory.py "$PAIR" "$f" "$g" "$a" "$v" "${opt[@]}"
  python -B scripts/condition_image_pairs.py "$PAIR" "$f" "$g" "$v" "$v/conditional" "${opt[@]}"
done
python -B scripts/decode_conditioned_graphs.py "$f" "$g" "$y/graphs"
python -B scripts/draw_image_incidence.py "$PAIR" "$FEATURES" "$f" "$y/graphs" "$y/draw"
python -B scripts/infer_incidence_rules.py "$FEATURES" "$f" "$y/graphs" "$y/draw" "$VISUAL" "$y/rules"
python -B scripts/reuse_unchanged_drawings.py "$d" "$r" "$s" "$z/panels" "$z/score" "$z/shape" "$y" initial
python -B scripts/couple_image_drawings.py "$PAIR" "$FEATURES" "$f" "$y/graphs" "$y/draw" "$y/rules" "$y/panels" --pilot
python -B scripts/couple_image_drawings.py "$PAIR" "$FEATURES" "$f" "$y/graphs" "$y/draw" "$y/rules" "$y/panels"
python -B scripts/score_incidence_rules.py "$PAIR" "$REF" "$y/draw" "$y/rules" "$y/old"
bash scripts/finish_conditioned_images.sh "$(command -v python)" "$PAIR" "$REF" "$f" "$y" "$d" "$r" "$s" "$z"
```

Use directories on the same home filesystem. Unchanged immutable derived cases use hard links. The comparison checks both proposals and the full drawing before sharing results. In the second stage the saved input digests must also agree. Keep the two studies' checkpoints immutable.

## Compare final shapes and jointly choose boundary positions

Continue with the full validation variables above. Use separate pilot and full folders for the two comparison tables. The inference step considers the masks of the original and retrieved graphs and the four highest scoring masks per candidate name. Additional names require predicted presence of at least 0.2. Each candidate link requires its two active endpoint masks. Each occupied position has exactly one partner. Use the original image probabilities, the conditioned probabilities above, and their centered version with 0.5 subtracted before normalization. Each solve has limits of 2,000 nodes and 12 seconds. Only the uncentered conditional output continues to drawing. The reference enters scoring after the proposals are fixed.

```bash
jb="$OUT/boundary"
jbd="$jb/drawing"
for part in pilot full; do
  opt=()
  if [[ "$part" == pilot ]]; then opt=(--pilot); fi
  python -B scripts/compare_image_reranking.py "$s" "$z/score" "$a" "$z/shape" "$y" "$y/comparison/$part" "${opt[@]}"
  python -B scripts/joint_boundary_partners.py "$f" "$g" "$jb" "${opt[@]}"
  python -B scripts/score_joint_boundary.py "$PAIR" "$f" "$g" "$y/graphs" "$a" "$jb" "$jb/score/$part" "${opt[@]}"
done
python -B scripts/export_joint_boundary.py "$g" "$jb" "$jbd/graphs"
python -B scripts/draw_image_incidence.py "$PAIR" "$FEATURES" "$f" "$jbd/graphs" "$jbd/draw"
python -B scripts/infer_incidence_rules.py "$FEATURES" "$f" "$jbd/graphs" "$jbd/draw" "$VISUAL" "$jbd/rules"
args=("$PAIR" "$REF" "$FEATURES" "$f" "$y" "$jbd" "$jbd/evaluation")
python -B scripts/evaluate_joint_drawings.py "${args[@]}" --pilot
python -B scripts/evaluate_joint_drawings.py "${args[@]}"
```

The paired evaluation reuses a design only if its drawing and its predicted relations match. Failed searches contribute zero to success, IoU and F1. Chamfer distance is conditional on valid geometry. Preserve the output directory between the eight-design pilot and the full run. Use fresh directories for a changed protocol.

## Edit the first proposed gather

Return to the original coupled drawings. The first study uses the 18 stable designs with a predicted gather. The audit tests the first proposal in generated edge order on all 500 inputs. Apply a 5% relative increase to the predicted ratio, measured ratio or training mode. For evaluation, multiply the independent reference ratio by 1.05. Require the correct target, type and direction, a residual within 3 mm, no newly broken matched seam and no new cutting failure. The assembly control uses the two preselected designs, their original reference patterns and the same procedural body. Run in the server environment with Warp, CGAL and ezdxf.

```bash
ed="$OUT/gather_edits"
for part in pilot full; do
  opt=()
  if [[ "$part" == pilot ]]; then opt=(--pilot); fi
  python -B scripts/edit_image_gathers.py "$r" "$z/panels" "$z/score" "$z/shape" "$ed" "${opt[@]}"
done
for part in pilot full; do
  opt=()
  if [[ "$part" == pilot ]]; then opt=(--pilot); fi
  python -B scripts/assemble_image_edits.py "$ed" "$ed/assembly" "${opt[@]}"
done
for part in pilot full; do
  opt=()
  if [[ "$part" == pilot ]]; then opt=(--pilot); fi
  python -B scripts/control_image_edits.py "$PAIR" "$REF" "$ed" "$ed/assembly" "$ed/control" "${opt[@]}"
  python -B scripts/audit_image_edit_targets.py "$PAIR" "$r" "$z/panels" "$z/score" "$z/shape" "$ed" "$ed/audit" "${opt[@]}"
done
```

## Isolating search and scoring errors

These commands use the full validation variables above, with the conditional drawing replay completed. The objective audit recomputes the stored feasible score under the same image probabilities and training counts. It then scores the named reference assignment for evaluation alone. A deficit greater than 0.00002 rules out recovering that named assignment by expanding the pool under an unchanged objective and exact search. An alternative indexing of the same cyclic structure may still succeed.

```bash
for part in pilot full; do
  opt=()
  if [[ "$part" == pilot ]]; then opt=(--pilot); fi
  python -B scripts/audit_boundary_objective.py "$PAIR" "$f" "$g" "$jb" "$jb/score/full" "$jb/objective/$part" "${opt[@]}"
  python -B scripts/audit_joint_disagreements.py "$y" "$jbd" "$jbd/evaluation" "$jbd/discordance/$part" "${opt[@]}"
  python -B scripts/tighten_predicted_ease.py "$PAIR" "$REF" "$FEATURES" "$f" "$y" "$jbd" "$jbd/evaluation" "$jbd/intersection" "${opt[@]}"
done
```

The discordance audit uses the original frozen reference matches. It counts a seam when the losing design violates its independent directed tolerance and the winning design satisfies it. It records the reverse separately. Each design may have multiple seam categories. The interval experiment retains the model proposals in their original files. During drawing and projection it uses equality in place of predicted ease, which satisfies either orientation of the ease interval. A prediction with no ease reuses the program solution. A prediction with ease and no gather reuses the equality solution. A mixed design is drawn, projected and independently rematched. All three arms are scored against identical original declarations. For every matched reference ease seam we also compare the final signed length difference with the corresponding signed difference in the reference geometry. Only designs valid in all arms with such a match contribute to this error. The reported units are micrometres. The bootstrap for this error uses per-design means in mm, stored as millionths of a mm.

## Matched joint image encoders

Use the frozen training and validation inputs. The trainable trunk, conditional mask head, link indices, architecture, seed and batch order are matched. The amount head sees the shared image representation and an embedding of a single link including the flip. It predicts one of five categories and the log length ratio or log of one plus the ease bound. Geometry supervision derives categories and amounts from the measured training curves with a 0.1 mm floor for ratios. Program supervision uses the ordered declaration on the same stitch. The recorded counts of floored and zero-length pairs refer to the geometry arm. Cross both heads on each generated graph, including self-seams. Run both heads before the draw is scored. The initializer for contours still interpolates training panels and both models share the named factor vocabulary.

```bash
joint="$OUT/joint_intent"
for part in pilot full; do
  opt=()
  if [[ "$part" == pilot ]]; then opt=(--pilot); fi
  python -B scripts/fit_joint_intent.py "$PAIR" "$FEATURES" "$joint/$part" "${opt[@]}"
  for arm in geometry program; do
    dir="$joint/$part/$arm"
    python -B scripts/decode_image_incidence.py "$dir" "$dir/decode" "${opt[@]}"
    if [[ "$part" == pilot ]]; then
      python -B scripts/draw_image_incidence.py "$PAIR" "$FEATURES" "$dir" "$dir/decode" "$dir/draw" --pilot
      python -B scripts/infer_joint_intent.py "$FEATURES" "$joint/$part" "$arm" "$dir/decode" "$dir/draw" "$dir/rules"
      python -B scripts/score_incidence_rules.py "$PAIR" "$REF" "$dir/draw" "$dir/rules" "$dir/score" --pilot
    else
      python -B scripts/score_image_incidence.py "$PAIR" "$dir" "$dir/decode" "$dir/structure"
    fi
  done
done
bash scripts/replay_joint_intent.sh "$(command -v python)" "$PAIR" "$REF" "$FEATURES" "$joint/full" "$(git rev-parse HEAD)"
python -B scripts/compare_joint_structures.py "$joint/full" "$joint/comparison"
```

The replay fixes the predicted boundary positions and reranks their partners before drawing. Structural scoring includes the original and reranked graphs. The image-only replay grades seven outcomes on each source graph. They are the unmodified drawing and the three rule choices (equality and the two predicted heads) with either independent or coupled drawing. The names visual_geometry and visual_program identify the two new joint heads in these tables. Both sources are checked against the same reference designs. The raw drawing has zero displacement. Coupled drawing is limited to 42 mm vertex L1 movement during drawing and the final solver to 10 mm. Compare within a drawing mode when isolating the contribution of the relation head. Record failures as zero success and zero IoU and F1, and condition Chamfer on valid drawings.

For the separate 16-step image-language model pilots, run the following with STUDY equal to the directory containing smoke, validation8 and score_validation8. This audit checks eight validation generations only. It preserves the generated panels, stitches and relations, including invalid lists. The original score remains frozen.

```bash
python -B scripts/audit_stitch_counts.py "$STUDY" "$REF" "$STUDY/count_diagnostic"
```

## Final projection with a reserved ease margin

Continue after the intersection study. Preserve all original predictions and the program-conditioned panels. For a predicted upper bound e and drawn receiving length B in mm, the final solver uses max(0, (1+e)B/(B+3) − 1) internally. If B stays fixed and this bound is positive, the 3 mm solver tolerance extends to the originally predicted upper limit. Recheck the actual nonlinear solution because B can move. The external reference, grading threshold and 10 mm endpoint budget stay fixed. The paired excess-length error compares signed arc differences for the same matched reference ease seams.

```bash
args=("$PAIR" "$REF" "$y" "$jbd" "$jbd/evaluation" "$jbd/intersection" "$jbd/margin")
python -B scripts/reserve_ease_margin.py "${args[@]}" --pilot
python -B scripts/reserve_ease_margin.py "${args[@]}"
```

For the separate generator without named masks or named seam candidates, follow the [anonymous pattern study](anonymous-pattern-study.md).
