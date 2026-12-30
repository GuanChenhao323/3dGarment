# S392. Knowing the contact count helps more alongside the other totals

We ran the [registered comparison](distinct-contacts.md) on the same 42 development images with unfamiliar multigraphs. K counts the unordered pairs of distinct panels that touch. A repeated stitch adds nothing to K, and neither does a self seam. T supplies the number of panels and the total number of stitches including repetitions and self seams.

| Supplied information | External graph | Multigraph | Signed order | Exact contour | Correct types and donors | Signed order on 14 unfamiliar external graphs |
|---|---:|---:|---:|---:|---:|---:|
| None |13|8|7|4|0|2|
| K |26|16|11|8|1|4|
| T |21|20|14|9|2|3|
| T and K |30|27|20|11|3|5|
| Also panel names |32|29|20|11|3|5|
| Also named external pairs |42|39|24|11|3|6|
| Full named multigraph |42|42|25|11|3|6|

The first row is autonomous. The last row determines the multigraph by construction. All four new restrictions yielded a legal plan on every case. Of 168 decisions, 111 reused the preceding optimum and 57 required another solve. Every row had zero complete instruction sets within tolerance. The nested group of 14 had zero correct types and donors in every arm.

K by itself added four signed orders and lost none. Its gain of two in the smaller group cleared the secondary threshold, but four fell short of the required five overall. From T, the successive gains were six for K, zero for panel names, four for named partners and one for parallel counts and self seams. No signed orders were lost. The lead of six over four falls short of the required three-order difference. These increments depend on the order of the restrictions. They do not identify one dominant cause.

With all three counts given, the correct names emerged in 35 cases. Supplying names then recovered two more graphs without changing any signed-order outcome. Supplying partners next recovered ten more graphs but only four more orders. The signed-order gap between three counts and the entire named graph was five designs. This motivates a limited test of joint count evidence without access to the answers.

[Marginal counts](../reports/distinct_contacts.csv) · [Paired changes](../reports/distinct_contacts_pairs.csv) · [Implementation](../experiments/structure/distinct_contacts.py)

Use the [S389 environment](image-rival-margin-results.md#reproduction) with [S391](fixed-two-totals-results.md) sealed. The pilot also checks the first eight qualifying cases. Add `--published` to replay each phase.

```bash
python -B -m experiments.structure.distinct_contacts "${diag[@]:0:10}" "$(receipt fixed_two_totals)"
python -B -m experiments.structure.distinct_contacts "${diag[@]:0:10}" "$(receipt fixed_two_totals)" --full
```

The full receipt is `ef31e9fee1aac763a7f6a905dd2de1dc18df64b93f20ebc47654239c8fb55910`.
