# S354. No fixed median program covers the fourteen unseen external graphs

[Design](contact-dictionary.md) · [Full dictionary](../reports/contact_dictionary.csv) · [Fixed Joint layout](../reports/contact_fixed_menu.csv)

We joined the [S353 contact inventory](connectivity-levels-results.md) to the [earlier constrained dictionary search](ordered-dictionary-results.md). We verified identical slot names, options, operation refinements, median values, training counts and parent labels across the Typed and regional banks. A design passes a column if one common assignment of panels, cyclic positions, sewing partners and allowed commands satisfies every requirement at that level. Each column may use a different assignment. The reference informs this calculation. No solver or image model receives the chosen assignment.

| First difference from training | Designs | Signed order | Directed roles | Fixed median | 3 bits | 5 bits | Continuous |
|---|---:|---:|---:|---:|---:|---:|---:|
| External connection |14|14|12|0|1|9|11|
| Panel with self stitch |19|19|18|2|3|13|15|
| Multiplicity |9|9|9|1|2|6|8|
| Familiar multigraph |458|457|454|177|289|422|445|
| All |500|499|493|180|295|450|479|

The signed test allows free-edge subdivision differences. The numerical tolerance is 3 mm on the independent reference receiver. The original median is specific to the local structure and role vector. The nested grids retain that median. The continuous column allows one shared scalar per bundle for varying entries within their observed training range. With exact discrete contour required, the fourteen have thirteen valid structures, eleven directed role programs, zero complete median programs, eight 5-bit programs and ten continuous programs.

Consequently, even perfect selection of a legal graph and its role vectors cannot recover a complete signed program for any of those fourteen with this fixed bank. All fourteen have a legal signed structure in the search. Two have no correctly directed role program. One more fails even with continuous amounts. The finite bank and the signed correspondence test delimit this result. Other generators, other tolerance definitions and the geometric verification score are outside its scope.

On the original Joint predictions only two of the fourteen have the right signed order. Both could express the directed roles through an alternative choice on those same edges, but neither emitted the correct operation types. Extending the range of numbers alone cannot rescue those original outputs. This motivates a [fixed-layout analysis](layout-scale-reach.md).

## Reproduction

Use the [historical search archives](ordered-dictionary-results.md#reproduction), the [S319 menu](boundary-command-support-results.md#reproduction) and the [S353 inventory](connectivity-levels-results.md#reproduction). This stage replays the joins and the numerical support checks on the archived records. Repeating the underlying dictionary searches is a separate operation.

```bash
set -e
for flag in "" "--published" "--full" "--full --published"; do
  python -m experiments.structure.contact_dictionary "$star" "$paired" "$refs" $flag
done
python -m pytest -q tests/test_contact_dictionary*.py
```

Code 2c23c1ab produced pilot c92eb283 and full 66da3c6e. The full join was replayed against the two published tables in c26075d6.
