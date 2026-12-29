# S263. Choosing among available numbers cannot recover the new directed plans

[Protocol](branch-reader-cover.md) · [Implementation](../experiments/structure/branch_reader_cover.py) · [Counts](../reports/reader_cover_counts.csv) · [Error types](../reports/reader_cover_types.csv) · [Decision](../reports/reader_cover_gate.csv)

The [four numerical readers](branch-axis-results.md) each passed two of the 32 plans that Global newly recovered by direction relative to Height. Even a reference selecting a different reader on each panel pair passed only two. Since that choice includes each individual reader, all four passed exactly the same two plans in this subset. No selector restricted to these candidate vectors can produce a third success under this matching rule.

## Checking the bound

For a generated panel pair, keep the entire vector of a reader's decisions on that pair. A bundle fails if any amount is outside the 3 mm tolerance. For each pair of connected components, try each possible counterpart of a fixed root, propagating the two links at each vertex through the next sewn edge and its partner. Reject a mapping that violates a flip, a type or a donor. At a given mapping each bundle can choose its own reader. All its edges belong to one connected component, so this step is separable. Minimize failed bundles over the component assignments using linear assignment. Recheck each complete witness against both endpoints, the cyclic order, signed links and directed commands. We reproduced all individual pass indicators from S262.

The second objective minimizes the number of failures involving a particular operation among assignments with minimum failed bundles. We ran it once for gathering and once for ease. A positive secondary minimum means that all minimum-error assignments need that correction. The two witnesses may differ.

## How many bundles still fail?

Of 500 images, 221 had all directed decisions correct under at least one signed correspondence. The remaining 279 cannot pass by changing amounts. The table partitions the 221 and the 32 newly directed designs within them. The two selection rows use the reference.

| Subset | Numerical choice | Zero | One | Two | Three or more | Total failing bundles |
|---|---|---:|---:|---:|---:|---:|
| 221 | Median | 118 | 8 | 40 | 55 | 400 |
| | Axis | 114 | 11 | 43 | 53 | 391 |
| | Best reader per design | 121 | 15 | 33 | 52 | 362 |
| | Best reader per bundle | 121 | 16 | 33 | 51 | 358 |
| 32 | Median | 2 | 3 | 6 | 21 | 157 |
| | Axis | 2 | 6 | 4 | 20 | 144 |
| | Best reader per design | 2 | 8 | 2 | 20 | 139 |
| | Best reader per bundle | 2 | 8 | 2 | 20 | 137 |

With bundle selection, 100 designs still failed among the 221. Of these, 86 required correction of gathers alone, eleven required ease alone and three required both. Among the 30 residual failures on newly directed plans, these counts were 24, four and two. On twenty of those thirty, changing amounts on one or two panel pairs cannot complete the program even with the other choices selected optimally. This explains why the lower bundle error count can coexist with unchanged full recovery.

## Decision

Stop selection among these four candidates for the newly directed group. The [training-range diagnostic](branch-amount-results.md) admitted 31 of the 32 programs and selection admitted two. A useful next experiment must produce new amounts. Given the prevalence of multi-bundle gather failures, distinguish repeated requests controlled by one drafting quantity from independent gathering instructions before predicting one number per group. This conclusion concerns the existing numerical menu and does not imply that those numbers are visible from a single rendering.

## Reproduction

Follow [S262](branch-axis-results.md#reproduction). Reuse the sealed proposals and scores. For an already published full run add `--published` to the last line.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.branch_reader_cover "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.branch_reader_cover "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.branch_reader_cover "$star" "$paired" "$refs" --full
```

Protocol `a560af04`, implementation `89bab99b`. First and full receipts begin with `a56aa203004f1242` and `d2acce40fc884059`.
