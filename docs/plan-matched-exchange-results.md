# S223. Image-specific choices survive exchange within identical generated layouts

[Analysis plan](plan-matched-exchange.md) · [Implementation](../experiments/structure/plan_matched_exchange.py) · [Results](../reports/plan_exchange_counts.csv) · [Exact distribution](../reports/plan_exchange_null.csv) · [Decision](../reports/plan_exchange_gate.csv)

Can a reader identify which of two images needs a gather when the predicted panel and stitch sequence is the same? We held every generated action, ordered stitch address and target assignment fixed. Only the command vector varied. The 500 images had 308 different generated streams. Of these, 67 streams each appeared on at least two images. There were 259 such images, of which 197 had compatible signed sewing orders. The 241 singletons cannot inform this exchange.

![Distribution of whole-program exchanges and the paired gain at each stage](../paper/plan_exchange.svg)

## Where image-specific information helps

The entries below count designs, including failures. Random assignment permits fixed points. Other excludes the original image from each row's average. The last two columns allow access to the answers. Constant chooses the best single command vector per layout, with arbitrary continuous gather ratios. Pool picks a vector separately for each image but can only reuse one already predicted in the same group. Their different restrictions explain why neither column bounds the other.

| Required on every gather, n = 259 | Aligned | Random assignment | Other | Constant | Pool |
|---|---:|---:|---:|---:|---:|
| Correct number |159|142.99|139.05|163|175|
| Exact locations |159|142.70|138.70|163|173|
| Locations and donors |157|140.20|136.24|163|170|
| Also correct amounts |114|105.51|103.42|144|120|

For locations and donors the difference was **6.49 percentage points** with a 95% interval of [2.60, 10.60] from resampling generated streams. The conditional probability of at least 157 hits under uniform assignment within streams was 0.00000358. The test treats the command vectors as exchangeable within streams under the null. Dependence between designs can affect that interpretation. It does not estimate the effect of adding images during training, since the original image already contributed to planning.

In 20 groups compatible targets needed different directed instructions under the frozen assignments. In eight groups the reader recovered more complete directed sets than any single vector could. Across the 67 groups together, the aligned count was six below the sum of those label-informed maxima. Picking an observed vector per image with reference access could repair another 13 directed misses. Compatible targets sometimes have interchangeable panels, so the constant bound applies only to the fixed assignment.

## What the comparison leaves unresolved

On all 500, original directed hits were 212 against 195.20 expected, with all of the difference coming from repeated layouts. On 296 targets separated from 1.10, the figures were 70 and 61.39. Requiring the correct amounts reduced these to 2 and 1.71. A target-specific choice from the pool reached only five. The 111 unfamiliar contours had just 16 images with any alternative source. They gave seven aligned directed hits against 7.67 expected over all 111. No source recovered a complete directed set on any of the 42 new graphs. This diagnostic scores gather declarations, treating ease and plain as non-gathers. It does not evaluate final geometry.

The registered primary comparison passes all three conditions. Test whether a matched-layout training loss can improve directed requests. Keep amounts and the original directions available as controls. Require evidence on full programs before considering a new drawing policy.

## Reproduction

The [figure script](../experiments/structure/plot_plan_exchange.py) takes only the three public CSVs. Run `python -B -m experiments.structure.plot_plan_exchange` at the repository root.

Under the [server setup](sewn-spacing-replay.md), keep the archived S217 predictions and grades, S209 groups, S206 assignments and Joint action streams in place. The held layout includes the ordered action prefix and stitch addresses. The [reader](../scripts/draw_signed_feed.py) receives a fixed action stream and the image representation. The frozen commands therefore permit exact exchange within these groups without rerunning the network. Use `--published` on the second command to verify existing results.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_plan_matched_exchange.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.plan_matched_exchange "$star" "$paired" "$refs"
python -B -m pytest -q -p no:cacheprovider tests/test_plan_matched_exchange_reports.py
```

We group the 500 predictions before the first eight target checks, so those checks can draw a command from a later image. Their original assignments are unchanged. The script independently scores the original and exchanged commands, checks the original diagonal against S217 and verifies identical generated stitch addresses. The 199 incompatible orders have no signed address map. They contribute zero successes to every column. The private archive contains the exchange blocks and target requirements. The public null table gives integer counts of assignments for every attainable total.

The pilot and full receipts begin with `fe387fea` and `0fbb8bb7`. All 1,734 target and source combinations were retained. A separate exhaustive subset check recovered the continuous constant bound in each of the five reported populations.
