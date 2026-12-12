# Anonymous boundary generation from an image

This development study removes the list of named panel masks and named seam candidates from the image model. The model has to generate a panel count, a cyclic contour for each panel, the partner edges including flips, and a program to solve on those edges. We keep the training file order of panels and the original cyclic start of each contour. The ordering can convey structural regularities. No one has established generalization to a different ordering or a new drafting system.

## Representation

A boundary event consumes one edge. It leaves that edge free, opens a seam or closes a live seam. An opening stores the flip and which of the two ordered sides will come first in the compiled stitch. A closure uses the rank from the most recently opened live seam. Removing the pointer immediately prevents reusing its edge. A seam may join two edges of the same panel. The program head emits one code at the opening. The compiler keeps the code attached to its ordered edge pair through sorting and renaming.

A separator is legal after three edges. Termination also requires at least one completed seam and no pending pointer. Each panel receives an ordinal identifier upon construction. The plan has a 320-event budget and at most 128 open pointers. The masks prevent invalid actions but permit sequences that fail to terminate. We retain the failed sequences in the archive and score them as failures. The unmasked control stops at the first illegal action. Each successful stream defines the length of every vertex list, curve list and placement array.

Each edge carries a starting vertex relative to the panel centroid, a line, quadratic, cubic or circular-arc type, and up to four curve parameters. The network also predicts a centroid and a six-coordinate placement per edge, averaged within each panel. The targets use a fixed scale per coordinate followed by the inverse hyperbolic sine. The final edge ends at the initial vertex. We use the existing parser to reject malformed geometry. A closed loop alone does not establish a positive area, a valid cut or a usable assembled garment.

## Training and separation of information

The input is the cached 1,440-dimensional image descriptor of the [image study](image-incidence-study.md). No additional render or source pattern is provided at inference. Training geometry is stripped of names. Each data arm is read separately. Only the program arm receives the ordered declaration. The geometry arm computes classes and log ratios from arc lengths, with a 0.1 mm ratio floor, a 1 mm equality threshold and a 1.10 ratio threshold. The geometry pass creates the shared coordinate and event arrays. The program pass must reproduce their ordered checksum before its labels can be used.

An image encoder provides 48 features per design. A 96-unit causal LSTM predicts boundary actions from the image, prior action and three counts (panel index, local edge index and number of pending pointers). Count embeddings saturate at 48. The legal-action mask uses the actual counts. A second 96-unit LSTM reads the completed event stream in reverse. The two contexts feed the rule head and continuous drawing head. At an opener, the drawing head receives the model's predicted rule distribution and amount outputs. Teacher forcing supplies training actions, never the correct relation as drawing input. At inference both directions process the model's proposed structure. The two trained heads are evaluated on both generated structures to isolate the effect of changing the solver inputs with geometry held fixed.

Training uses a single CPU thread. The two arms share initialization seed 1212, batch size 32, the same length-bucketed order, AdamW, cosine decay from 0.003 to 0.0003 and gradient norm clipping at 1.0. Loss terms in log order are event cross entropy, curve cross entropy, vertex error, curve parameter error, centre and placement error, rule class cross entropy and amount error. Their weights are 1, 0.4, 1.5, 0.8, 0.6, 0.4 and 1.0. Pilot training uses 128 designs for six epochs. Full development training uses 10,000 designs for 18 epochs. Inference uses the final models only.

## Reproduction

Use the server environment and the PAIR, FEATURES and REF variables from the image study. REF must identify the frozen validation source. Place OUT under the user's home directory. All intermediate targets, models, per-case evidence and predictions stay on that server. The preparation step reads the existing training records and image feature cache. Leave the separate test reservation untouched.

```bash
export PYTHONPATH="$PWD/scripts:$PWD:$HOME/GarmentCode"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for part in pilot full; do
  opt=()
  if [[ "$part" == pilot ]]; then opt=(--pilot); fi
  d="$OUT/anonymous/$part"
  python -B scripts/prepare_anonymous.py "$PAIR" "$FEATURES" "$d/data" "${opt[@]}"
  python -B scripts/train_anonymous.py "$FEATURES" "$d/data" "$d/fit"
  python -B scripts/predict_anonymous.py "$FEATURES" "$d/data" "$d/fit" "$d/pred"
  if [[ "$part" == full ]]; then
    python -B scripts/score_anonymous.py "$PAIR" "$REF" "$d/pred" "$d/score" --first
  fi
  python -B scripts/score_anonymous.py "$PAIR" "$REF" "$d/pred" "$d/score"
done
```

The full study first checks eight cases and then reuses them in the 500-design replay. The primary diagnostic compares the program model with its own predicted rules against the unmodified geometry model. Additional comparisons apply equality or either learned head to the same generated drawing. The declared arm uses independent matched reference declarations and is privileged. Results for the unmasked control are separate. The paired score intervals resample designs. Unmatched, rejected and nonterminating designs remain in all success rates. Chamfer distance is conditional on valid drawings. A stable pass requires all reference and generated seams to match, directed residuals within tolerance before and after rematching, unchanged identities and a passing cut check. This development diagnostic is separate from the reserved 2,000-design comparison.

## Topology and search diagnostics

The structural audit reads the image proposals after they are written. It computes exact cyclic keys independently of panel names and contour start, with the same seam involution and flip convention used in the earlier image study. A novel proposal contributes to exact recovery only if its key matches the input design's reference key. Matching after collapsing consecutive free edges is a separate endpoint.

```bash
d="$OUT/anonymous/full"
python -B scripts/audit_anonymous_plans.py "$PAIR" "$d/pred" "$d/topology"
for part in pilot full; do
  opt=()
  if [[ "$part" == pilot ]]; then opt=(--pilot); fi
  python -B scripts/beam_anonymous.py "$FEATURES" "$d/data" "$d/fit" "$d/pred" "$d/beam" "${opt[@]}"
  python -B scripts/score_anonymous_beam.py "$PAIR" "$d/pred" "$d/beam" "$d/beam_score/$part" "${opt[@]}"
done
```

Width one must reproduce the archived masked actions on the first eight inputs. At each step we retain eight prefixes with the largest cumulative log probabilities under the original network distribution. Illegal actions cannot enter the beam. Terminated prefixes persist without further cost and can be displaced by higher-scoring prefixes. Unfinished candidates at step 320 are discarded. We compare the highest cumulative score with the largest mean log probability per event within the same final set. The any column uses the reference to check each metric independently across candidates. It is a diagnostic upper bound for this beam. It cannot serve as an image-only model or establish cut quality. The greedy decoder is a separate run and may be absent from that final set.

## Prefix and image checks

```bash
d="$OUT/anonymous/full"
for part in pilot full; do
  opt=()
  if [[ "$part" == pilot ]]; then opt=(--first); fi
  python -B scripts/audit_anonymous_prefix.py "$PAIR" "$FEATURES" "$d/data" "$d/fit" "$d/pred" "$d/prefix/$part" "${opt[@]}"
done
```

Use the 500 development images, with the first eight as a replay check. The shifted control gives design i the image at i−1 modulo 500. Both evaluations provide the correct previous actions, panel index, edge index and open-seam count. The legal greedy decisions with the aligned image must reproduce each saved trajectory through the first reference disagreement. A step in the prefix has its entire history and next action in one training example. The branch is the first action that breaks that support. The suffix contains all subsequent actions. Negative log probabilities in the event table are means per token in millionths of a natural log unit after masking. Rows overlap across event partitions.

A ring discards geometry, starts at the least cyclic rotation and records free edges, self-seam offsets, stitch flips and repeated neighbour identity within a panel. It omits the neighbour's edge index. Every ring can be present separately even if no training garment instantiates the target pairing or relative phase. A complete component retains both directed successor and stitch involution. Encoding disagreement is sensitive to order, so structural success is assessed separately.

Of 111 designs with novel exact cyclic keys, 104 have support for every individual ring. Only three have support for every complete component. The geometry and program models first disagree within a supported prefix on 107 and 108 of these designs, respectively. With the correct history, the program model misses 60 of 111 first unsupported decisions. It misses 1,011 of 12,906 events overall with aligned images and 2,431 after shifting images. The gap establishes image dependence under teacher forcing. It does not measure free-running recovery. See the [design counts](../reports/anonymous_prefix_500.csv) and [event counts](../reports/anonymous_prefix_events_500.csv).

## Neighbour votes from aligned and shifted image embeddings

The frozen pre-run decision and the [prefix counts](../reports/anonymous_prefix_500.csv) were committed in 3a549ef. For each model we compute cosine similarities of the validation and training images using its frozen image embedding. The 32 nearest designs are ranked with stable ties in training order. At each step a neighbour contributes its next action if the panel ordinal, current panel's action prefix, and number of live seams match and that action is legal. Its previous panels may differ. When three or more neighbours qualify, their empirical distribution receives weight 0.25 and the masked network distribution receives 0.75. The original network supplies all drawing and relation outputs. Neither model reads validation labels at inference.

In the shifted condition only the neighbour list is shifted by one across the full 500 validation images. The recurrent model keeps its own image. For each network we first disable voting and require exact reproduction of all previously saved masked actions and termination statuses. The pilot takes the first eight images. Run the complete comparison only after the pilot passes.

```bash
d="$OUT/anonymous/full"
for part in pilot full; do
  opt=()
  if [[ "$part" == pilot ]]; then opt=(--pilot); fi
  v="$d/vote/$part"
  python -B scripts/panel_vote.py "$FEATURES" "$d/data" "$d/fit" "$d/pred" "$v" "${opt[@]}"
  python -B scripts/score_panel_vote.py "$PAIR" "$d/pred" "$v" "$v/grade"
done
```

The scoring pass independently reconstructs training support and validation keys. Rejected drawings and limit failures contribute zero. The eligible and changed columns count designs with at least one qualifying vote or at least one changed action, respectively. The paired differences use aligned votes minus the indicated control. All image indices, per-design records and network outputs remain on the server.

## Independent solver outcomes on the serial drawings

The [full development table](../reports/anonymous_solver_summary_500.csv) includes masked and unmasked decoding. We focus on the grammar-masked program generator. It returned 498 parsed drawings for 500 images. After independent transfer, 147 drawings had complete correspondence. This criterion uses the geometric matcher and differs from exact graph isomorphism. Two rejected generations remain in the denominator. Thirteen valid drawings lack any matched seam.

| Model producing the geometry | Intervention | Independent T2 | T2 with complete correspondence | Stable directed pass | Mean IoU | Pairing F1 |
|---|---|---:|---:|---:|---:|---:|
| Program | Raw | 0 | 0 | 0 | 0.6787 | 0.6650 |
| Program | Equality | 30 | 19 | 18 | 0.6780 | 0.6664 |
| Program | Measured-length head | 24 | 17 | 12 | 0.6792 | 0.6686 |
| Program | Program head | 36 | 25 | 24 | 0.6791 | 0.6671 |
| Program | Reference declarations on matched seams | 31 | 25 | 26 | 0.6795 | 0.6589 |
| Measured-length supervision | Equality | 39 | 25 | 25 | 0.6680 | 0.6584 |

Stable directed pass requires complete transfer, passing directed residuals before and after rematching, unchanged correspondence and a passing T1 cut check. It does not itself require T2. Consult the [T2 source replay](../reports/t2_sources_serial_summary_500.csv) and [paired transitions](../reports/t2_sources_serial_paired_500.csv) for the intersection. The program's native T2 count of 39 becomes 38 after transfer, 36 after requiring evidence of a match, 25 after requiring complete correspondence and 24 after adding stability.

On the same program geometry, [paired changes](../reports/anonymous_solver_contrasts_500.csv) in stable pass were seven gains and one loss, or +1.2 percentage points. The 95% paired bootstrap interval was +0.2 to +2.4 points. Only eight images were discordant. The two-sided exact binomial probability for seven versus one under equal chances is 0.0703. These are exploratory estimates on repeatedly examined development data. Across generators, the program result instead has nine gains and ten losses against equality on the measured-length model. The latter has auxiliary supervision and is not the formal plain comparator.

Among 111 unseen structures, 109 program drawings parsed and five had complete correspondence. No intervention achieved a stable pass on this subset. Relative to equality the program repaired 131 and lost 177 passing matched seams here. The [rule audit](../reports/program_use_serial_500.csv) counts 1,897 unmatched non-equality predictions overall, including 897 on the unseen subset. Their correctness remains unidentified.

### Precision audit

The bytewise comparison of two equality projections stopped on differing endpoint order. We retained the original files and added a separate check. Only for wholly equal programs, when every archived outcome and every violating seam index agrees, do we count displacements of at most 1e-10 mm per coordinate as numerically unchanged. Thirteen designs qualified. Their maximum coordinate difference was 5.68434e-14 mm. This convention affects a binary use diagnostic only. All original scores, failed cases, tolerances and vertex arrays are preserved.

```bash
a="$OUT/anonymous/full"
for flag in --first ""; do
  python -B scripts/replay_t2_sources.py serial "$a/pred" "$a/score" "$a/replay" $flag
  python -B scripts/audit_vertex_precision.py serial "$a/pred" "$a/score" "$a/precision$flag" $flag
done
```

See the [fragment study](anonymous-fragments.md) for an attempt to produce new structures and an independent test of local backtracking.
