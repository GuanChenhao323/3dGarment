# Does supervision on panel identity help generate unseen sewing structures?

The [mixed panel study](panel-sequence.md) recovered no new oriented orders with its primary selection. A missing panel or a mismatched number of sewn endpoints frequently ruled out success before assignment. We test training signals that predict the identity and degree of a panel immediately before its first edge. We reuse the stronger [complete action generator](joint-assignment.md) and its original image representation.

## Matched training

Training has 10,000 designs, 109,440 panels and 843,748 actions per epoch. The small test uses 128 designs and two epochs. We check that each name is unique within the design, that the panel roster is sorted, that each delimiter occurs after the expected number of edges and that recompiling the action sequence recovers every training partner, endpoint order and flip. Panel degree counts sewn endpoints, including both ends of a dart. The name head treats 75 observed names as categories. It never reads a language embedding. The degree head has 31 classes starting at zero.

The image, previous action and indices of the current panel, edge and number of live seams are inputs to a causal LSTM. At the first edge of each panel, before seeing that edge, two linear heads read its 96-dimensional hidden state. Classification losses are means over panels. The main cross-entropy is a mean over actions. We never feed either head's output back into the generator. A correct role guess therefore does not constrain future degrees. All arms use the same 382,737 generator parameters. There are 10,282 additional classifier parameters during training. We keep the same batch order, AdamW schedule, seed 1212, projected images and 18 epochs. Each variant starts from the same generator initialization. Auxiliary weights are fixed before evaluation.

| Arm | Action | Name | Degree |
|---|---:|---:|---:|
| Plain | 1 | 0 | 0 |
| Identity | 1 | 0.10 | 0 |
| Degree | 1 | 0 | 0.10 |
| Both | 1 | 0.05 | 0.05 |

We compared every tensor in the retrained plain generator against the archived dense model before using its predictions. The maximum absolute difference was zero. Blind action generation loads only the generator weights. All methods predict every edge, partner, order and flip from an image. We retain rejections in each denominator. The primary comparison uses Both versus Plain, width eight, choosing mean log probability per action with the original assignments. We separately apply the same frozen global assignment to each arm's positions. The any-of-eight columns are candidate coverage under reference selection. They do not describe the accuracy of a single output.

## Blind development results

The [structural scores](../reports/part_aux_500.csv) and [paired contrasts](../reports/part_aux_paired_500.csv) retain all 500 images. Degree checks the multiset of sewn endpoint counts across panels. Oriented checks sewing order and flips after removing free edges. Rings checks the multiset of cyclic occupied positions on each boundary. Exact compares the entire cyclic sewing graph including the free edges. A new order is absent in the 10,000 training designs even after removing all free edges.

| Training | Valid | Degrees | Oriented | Rings | Exact | Any exact | Unseen exact / 111 | New oriented / 62 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | 485 | 280 | 267 | 192 | 183 | 269 | 2 | 1 |
| Identity | 488 | 282 | 270 | 177 | 171 | 253 | 2 | 1 |
| Degree | 480 | 281 | 270 | 176 | 170 | 253 | 4 | 2 |
| Both | 492 | 278 | 266 | 168 | 164 | 248 | 3 | 0 |

Both gained nine exact graphs and lost 28 relative to Plain. The difference was −3.8 percentage points (95% paired bootstrap interval approximately −6.2 to −1.6). Under global reassignment, exact scores for the same four rows were 182, 172, 171 and 164. The difference therefore persisted after replacing the original assignment rule. On the 111 unseen graphs, Both recovered 15 oriented orders versus seven for Plain. This apparent gain disappeared on the 62 genuinely new orders. It provides little support for improved structural extrapolation.

Among the 28 exact losses, 13 still matched after collapsing consecutive runs of free edges, 12 missed the degree multiset and three more lost the oriented sewing order. Among nine gains, the corresponding counts on the losing Plain side were two, six and one. These categories describe structural discrepancies and do not determine how much the physical outline changed.

## Auxiliary head diagnostic

We evaluate a separate [reference-prefix probe](../reports/part_prefix_500.csv). It supplies previous true anonymous actions up to the beginning of the current panel. The current and future actions are hidden by causal shifting. This privileged history can expose the next panel in a consistent ordering. It is excluded from the generation metrics. Unknown categories count as errors. The first event is the exact first action including any pointer, order or orientation attributes.

We test three conditions. Aligned uses the recipient's own image. Shifted retains the same reference prefix but replaces the render by the previous development image, wrapping around at the beginning. Exchange uses the exact uniform expectation across all images in a group with the identical preceding action sequence, including the identity. With equal prefixes, identical previous actions and indices give the same recurrent inputs apart from the image. The exchange expectation can therefore be obtained by cross-tabulating predictions against targets in each group. The ambiguous subset includes later panels only, and requires at least two distinct next targets for that particular metric. It is defined using reference labels after generation. Different metrics have different denominators. No independence test treats the panels from one garment as independent observations.

For Both, aligned images recovered 4,613 of 5,095 panel identities and 4,252 degrees. Shifted images recovered 2,930 and 2,636. On the 743 later panels in 82 ambiguous identity groups, the aligned count was 574 versus 416.615 expected under within-prefix exchange. On 757 panels in 104 ambiguous degree groups, it was 552 versus 443.016. The first panel on each image was particularly predictable, with 498 of 500 identities and 414 degrees correct. Nevertheless, Plain and Both each predicted the first edge's exact action on 4,760 of the 5,095 true prefixes. The additional signal is visible in the auxiliary outputs. It does not ensure that the sequence decoder executes the implied degree.

## From actions to independently checked patterns

The two prespecified generators supply their own actions. We run the same frozen [coordinate and ratio model](receiver.md) and [pair classifiers](pair-readout.md) on each action sequence. In 180 cases all three streams, including the earlier greedy prefix stream, agree. We check replay against the earlier drawing and reuse identical paths within a design. Each policy starts from the same unsolved drawing for its generator and has a 10 mm vertex displacement limit. Equality imposes equal lengths everywhere. A predicted role specifies whether to gather and which side supplies extra cloth. Other pairs are treated as equal in these interventions. We compare the training mode of 1.10 with a predicted amount on exactly the same program-trained roles.

The evaluator transfers independent reference instructions to matched addresses. It receives no instructions from the model. T2 checks reported seam constraints and can pass when the generated graph omits reference stitches. Whole-design verification additionally requires complete correspondence, directed residuals within 3 mm, passing the cut check and retaining correspondence on independent rematching. Exact and verified further requires the original cyclic graph to match exactly. Neither check establishes physical performance.

![T2 passes and whole-design verification on the same 500 development inputs](../paper/part_aux.svg)

The [raw scores](../reports/part_raw_500.csv) and [changes after solving](../reports/part_raw_paired_500.csv) include rejected generations. The [projected scores](../reports/part_verify_500.csv) and [paired comparisons](../reports/part_verify_paired_500.csv) use the same 500 rows. IoU and F1 are means over all inputs with zero for failure. T2 and verified are counts.

| Training | Instruction | T2 | Verified | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|
| Plain | Unsolved | 8 | 6 | 0.70662 | 0.71117 |
| Plain | Equality | 142 | 84 | 0.70148 | 0.71179 |
| Plain | Length-trained roles, 1.10 | 159 | 105 | 0.70183 | 0.71225 |
| Plain | Program-trained roles, 1.10 | 164 | 106 | 0.70175 | 0.71443 |
| Plain | Program-trained roles, learned ratio | 163 | 106 | 0.70410 | 0.71262 |
| Both | Unsolved | 8 | 5 | 0.71373 | 0.70876 |
| Both | Equality | 141 | 77 | 0.70837 | 0.70862 |
| Both | Length-trained roles, 1.10 | 156 | 97 | 0.70897 | 0.70863 |
| Both | Program-trained roles, 1.10 | 162 | 99 | 0.70886 | 0.70878 |
| Both | Program-trained roles, learned ratio | 162 | 100 | 0.71088 | 0.70859 |

On Plain, applying learned ratios gained 100 verified designs and lost none relative to the untreated drawings. Much of that gain was also available with equality. Mean IoU changed by −0.00252 relative to the raw drawing (95% paired bootstrap interval −0.00332 to −0.00172). The corresponding stitch F1 change was +0.00145 (−0.00492 to +0.00787). Compared with equality projection, the learned policy retained more outline area overlap (+0.00262 IoU, interval +0.00130 to +0.00390). These are exploratory design-level comparisons from a single training seed on a repeatedly examined development set.

With predicted amounts, Plain gained 27 T2 passes and lost six against equality. It gained 22 verified designs and lost none, a 4.4 percentage point difference (paired 95% bootstrap interval 2.8 to 6.2). Among 8,980 matched operations, 3,945 were initially outside tolerance. Projection repaired 2,745 and introduced 56 new violations, leaving 1,256. Equality repaired 2,684 and introduced 121. Against fixed 1.10 on the same predicted roles, a learned amount removed 29 net violations and lost one T2 pass. The exact same 106 designs verified with either amount.

Under learned amounts, Both gained two verified designs and lost eight against Plain. The difference was −1.2 points (−2.4 to 0.0). Both traded higher mean IoU for lower stitch F1. Plain and Both had 15 and eight generation failures respectively, with zero additional relation rejections or solver failures. Among 111 unseen graphs, Plain and Both verified three and one, respectively. Neither verified an exact graph there. The [structural transitions](../reports/part_verify_transition_500.csv) illustrate why an exact loss is insufficient to diagnose usability. Of 13 losses associated with splitting free runs, three Plain and two Both drawings verified. Among 12 losses with a different degree multiset, complete correspondence fell from three to zero.

### Which designs benefited?

The [family audit](../reports/part_verify_family_500.csv) groups by **all** reference declarations, including those missing from generated drawings. Ratios are rounded to five decimals. Both audit tables store sums of per-design IoU and F1 in millionths. Divide by the number of cases and one million for a mean.

| Reference gathers | Designs | Plain complete | Plain verified, equal / fixed / learned | Both complete | Both verified, equal / fixed / learned |
|---|---:|---:|---:|---:|---:|
| None | 162 | 92 | 84 / 84 / 84 | 87 | 77 / 76 / 76 |
| Only 1.10 | 35 | 23 | 0 / 22 / 22 | 23 | 0 / 23 / 23 |
| At least one other ratio | 303 | 62 | 0 / 0 / 0 | 65 | 0 / 0 / 1 |

For Plain the entire verification gain over equality came from the 35 designs with only 1.10 gathers. In the largest group, even the 62 complete Plain correspondences yielded no verified drawing. Both's one success there lacked an exact graph. A gain over equality here cannot establish recovery of variable gather amounts.

### Does the source of the role labels matter?

In an additional [role comparison](../reports/part_role_500.csv) with [paired changes](../reports/part_role_paired_500.csv), we replace the program-trained classifier with its length-trained counterpart at the same ratio of 1.10. The two classifiers use the same architecture, schedule and frozen inputs. Here `declared` denotes **training** with program labels. No model receives the reference roles at inference. We replay the program-trained predictions, seal both policies before projection and reuse the existing score if the instructions agree. Both arms keep the same independent coordinate model trained with a program-based metric loss. The constant 1.10 was also derived from training declarations. The independent coordinate path does not require the role logits to draw the vertices. This comparison isolates the classifier intervention and cannot establish what happens when program supervision is removed from the entire pipeline.

For Plain, 312 decisions changed across 141 designs. The program-trained classifier gained six T2 passes and lost one against the length-trained classifier. It gained one verified design and lost none (difference +0.2 points, interval 0.0 to 0.6). For Both, 319 decisions changed across 149 designs, with seven gains and one loss on T2 and two gains without losses on verification (+0.4 points, interval 0.0 to 1.0). The program-trained heads reduced the number of violations by 21 and 20 respectively.

In each generator, the two classifiers verified exactly the same designs in the 1.10 group (22 for Plain, 23 for Both). All additional verified cases from program-trained roles had no reference gathers and also passed with equality. Neither fixed policy verified a design with another required ratio. This is weak evidence for any whole-design advantage from the source of the role labels.

### Interpreting the result

Retain the Plain action model for this comparison. Preserve equality and the 1.10 controls. Training auxiliary labels at panel starts gave no evidence of better generalization to new orders. The current evidence does not justify claiming that the model recovered variable gather intent or resolved the tradeoff between style freedom and cross-panel consistency.

The earlier [panel count study](panel-counts.md) already imposed hard opening, closing and free-edge quotas. Even the true counts produced no correct oriented sequences among 62 new orders. We will avoid another count-only decoder. The next decision concerns the 62 complete Plain drawings with at least one nonmodal ratio, a different subset from the 62 new orders. Repeat the [privileged feasibility diagnostic](inverse-gather.md) on these drawings, matching by design to the earlier greedy paths. Hold geometry, initial addresses, cut checks and the 10 mm limit fixed. Replace amounts on correctly identified gathers, then supply all matched declarations and compare with a geometric feasibility bound. If exact instructions remain infeasible, changing only the relation predictor cannot solve these cases. If feasible declarations fail in projection, inspect the solver. If substituting amounts closes most of the gap, test whether design input carries enough information to identify them. Preserve all 500 designs in the overall scores and keep this conditional diagnostic separate. The formal 2,000 inputs remain sealed.

## Reproduction

Use the [assignment paths](joint-assignment.md#reproduction), including fixed development manifests PAIR, reference archive REF, position probe D/order and the original J directory for assignment models, stream fits, generated paths and grades. A is a new directory under the server home. The original checkpoint and the rerun must match exactly. We used the same A800 environment with PyTorch 2.5.1, one training process and CPU inference. The eight-case prefix from the full fit is checked against the full 500 designs. The separate 128-design smoke fit is never used to make claims.

```bash
set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8
base=("${args[@]:0:4}")
for m in small full; do
  flags=()
  passes=(--first "")
  if test "$m" = small; then flags=(--small); passes=(--first); fi
  s="$A/$m"
  "${py[@]}" scripts/train_part_aux.py "${base[@]}" "$PAIR" "$s/fit" --cuda "${flags[@]}"
  for flag in "${passes[@]}"; do
    "${py[@]}" scripts/predict_part_aux.py "${base[@]}" "$J/$m/net" "$s/fit" "$J/$m/stream" "$J/$m/generated" "$s/pred" $flag
    "${py[@]}" scripts/score_part_aux.py "$PAIR" "$REF" "$s/pred" "$D/order" "$J/$m/generated" "$J/full/structure" "$s/grade" $flag
  done
done
for flag in --first ""; do
  "${py[@]}" scripts/probe_part_aux.py "${base[@]}" "$PAIR" "$D/order" "$A/full/fit" "$A/probe" $flag
done
```

The server-side archives use case_001.json to case_500.json in frozen development order. Only aggregate tables are distributed.

The [prefix](prefix-beam.md#reproduction), [receiver](receiver.md) and [panel count](panel-counts.md) runs supply Q, Rcv and D. The following commands use only the full scheduled checkpoint of the two prespecified geometry arms.

```bash
s="$A/full"
V="$A/verification"
for flag in --first ""; do
  "${py[@]}" scripts/verify_part_aux.py draw "${args[@]}" "$Rcv/full/fit" "$s/pred" "$Q/full/decode/blind" "$Rcv/full/draw" "$V/draw" --workers 2 $flag
  "${py[@]}" scripts/verify_part_aux.py grade "$PAIR" "$REF" "$V/draw" "$s/grade" "$D/audit" "$Rcv/full/grade" "$V/grade" --workers 3 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/audit_part_aux.py "$PAIR" "$D/order" "$s/grade" "$V/grade" "$V/audit" $flag
  r=("$PAIR" "$REF" "$Rcv/full/draw" "$V/draw" "$V/grade" "$V/raw")
  "${py[@]}" scripts/grade_part_raw.py "${r[@]}" $flag
  "${py[@]}" scripts/grade_part_raw.py "${r[@]}" --collect $flag
  c=("${args[@]}" "$s/pred" "$V/draw" "$Rcv/full/draw" "$V/roles")
  "${py[@]}" scripts/part_role_control.py "${c[@]}" $flag
  "${py[@]}" scripts/part_role_control.py "${c[@]}" --project $flag
  "${py[@]}" scripts/grade_part_roles.py "$PAIR" "$REF" "$Rcv/full/draw" "$V/draw" "$V/grade" "$V/roles" "$V/control" $flag
done
```

### Checks on the distributed tables

From the repository root run the following commands with Python 3.10 or newer. The tests use the standard library. Recreating the figure also requires Matplotlib.

```bash
PYTHONPATH=scripts python -B -m unittest discover -s tests -p test_part_tables.py
python -B scripts/plot_part_aux.py
```

To audit the intersections on the private server, run this after the reproduction steps. Each key records three binary outcomes in order, equality, length-trained roles and program-trained roles, both role policies using 1.10. Each triple counts designs, including rejections.

```bash
"${py[@]}" - "$V/audit" "$V/control" <<'PY'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json, sys
def read(path):
    return json.loads(path.read_bytes())
def archive(root):
    files = read(root / "all/done.json")["files"]
    for i in range(1, 501):
        path = root / f"case_{i:03d}.json"
        data = path.read_bytes()
        assert sha256(data).hexdigest() == files[path.name]
        row = json.loads(data)
        assert row["rank"] == i
        yield row
bins = Counter()
a, b = map(Path, sys.argv[1:])
for family, role in zip(archive(a), archive(b), strict=True):
    assert family["input"] == role["input"]
    for m in ("plain", "both"):
        s, r = family["scores"][m], role[m]
        for k in ("verified", "t2"):
            e = s["equal"][k]
            l = r["measured"][k]
            p = r["declared"][k]
            assert p == s["program_fixed"][k]
            bins[m, family["family"], k, e, l, p] += 1
for m in ("plain", "both"):
    for group in ("ordinary", "modal", "other"):
        for k in ("verified", "t2"):
            print(m, group, k, {"".join(map(str, key[3:])): bins[key]
                                  for key in sorted(bins) if key[:3] == (m, group, k)})
PY
```

## Follow-up

The [declaration replay and beam audit](plain-limits.md) tests the proposed counterfactuals and checks the frozen candidate lists for unseen designs.
