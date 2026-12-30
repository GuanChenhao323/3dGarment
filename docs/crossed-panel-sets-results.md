# S357–S359. What remains when the correct connections are supplied?

[Panel sets](crossed-panel-sets.md) · [Connectivity](supplied-connectivity.md) · [Instructions](supplied-instructions.md) · [Single-image control](both-endpoints-results.md)

![Image-only and supplied-input results for the original Joint reader](../paper/contact_interventions.svg)

## Swapping the generated panel sets

The readers chose identical named sets on 425 of 500 images. Joint picked 391 exact sets and Both picked 393. A correct panel count can conceal different identities. The [first letter](../reports/crossed_sets.csv) identifies who supplied the panel names, the second who scored the masks, links and commands. The rows marked Reference give the true names only. All 500 plans compiled in every row.

| Names | Reader | Graph | Signed order | Complete program | Graph on 42 | Signed on 42 |
|---|---|---:|---:|---:|---:|---:|
|Joint|Joint|347|336|117|8|7|
|Both|Joint|343|330|117|8|6|
|Joint|Both|336|327|117|5|5|
|Both|Both|333|320|116|4|3|
|Reference|Joint|387|372|124|12|9|
|Reference|Both|381|364|123|11|9|

Replacing the Joint roster alone [gained 12 graphs and lost 16](../reports/crossed_sets_pairs.csv). Changing the remaining reader alone gained eight and lost 19. The two changes interact. In particular, the four fewer unfamiliar matches cannot be explained by a drop in exact named panel sets, which rose from 20 to 21 on 42. Both readers fell short of 21 correct graphs even when given every panel name.

## Which parts of sewing are determined by the panel graph?

The [42 unfamiliar multigraphs](../reports/supplied_connectivity.csv) all admit legal covers with their original names and stitch counts. Neither operation vectors nor coordinates enter that feasibility claim. There were no missing options, infeasible covers or timeouts. A correct multigraph under the final intervention follows by construction. Signed sewing order still requires choosing particular edges, their cyclic order and flip flags.

| Reader and supplied information | Graph | Signed order | Full discrete boundary | Correct types | Correct directed roles | Complete program |
|---|---:|---:|---:|---:|---:|---:|
|Joint, names|12|9|5|1|1|0|
|Joint, also external neighbors|27|16|9|2|2|0|
|Joint, also all multiplicities and loops|42|25|11|3|3|0|
|Both, names|11|9|8|1|1|0|
|Both, also external neighbors|22|14|11|1|1|0|
|Both, also all multiplicities and loops|42|24|17|2|2|0|

For Joint the two interventions added [seven and nine signed matches](../reports/supplied_connectivity_pairs.csv), with no lost matches. For Both the gains were five and ten, also with no losses. On the 14 unfamiliar external graphs, giving the multigraph yielded six signed orders for each reader and no correct complete type vectors. These supplied-input results quantify sensitivity to the given information. They do not measure autonomous generation or performance on unseen components.

## Correct connections still leave the instruction open

[Fixed-address audit](../reports/supplied_instructions.csv). On Joint's 25 signed matches with the entire graph supplied, 23 permit correct operation types, 21 permit correct donor sides too, 18 permit one continuous scale per bundle with alternative roles, and one permits a complete program at a fixed training median. Joint chose all roles correctly on three. The training mode did so on six. Giving only the emitted roles perfect within-range scales could complete two designs. For Both's 24 signed matches, 22 permit the types, 20 the directed roles, 16 a shared scale and one the fixed median. Both emitted correct roles on two versus four for its mode. Perfect scaling with the emitted roles could complete one. None of these choices emitted a complete median-valued program on the 42.

The signed test ignores unsewn subdivisions. At every level a single correspondence must satisfy the entire program. A different optimum may be used at different levels. The additional freedom to change a scale is restricted to the observed training range. Feasibility in this audit does not imply drawable coordinates or successful assembly.

## Implication for method design

An improved roster alone leaves most unfamiliar designs unresolved. The image reader needs both partner identities and multiplicities. On the resulting edges the command predictor needs to resolve role and donor ambiguity before fitting numbers. A useful next comparison would supervise these two decisions on the same proposed connections with a matched lookup control. The current experiments do not justify deploying Both.

[Wang et al.](https://arxiv.org/abs/2607.21213) reconstruct coarse connectivity and then seam correspondence given 2D geometry. [Rodriguez](https://arxiv.org/abs/2610.20651) models segment correspondences and construction properties on existing vector patterns. [SewFusion](https://arxiv.org/abs/2609.23548) separates topology and continuous panel geometry during generation. Here the supplied inputs stop at names or connectivity. The image reader still chooses boundary masks and sewing addresses. No head-to-head results with those methods are implied.

## Replay

Use the shell functions and variables in [S356](both-endpoints-results.md#reproduction). Keep prediction and reference-assisted experiments in separate directories. No held-out test images, raw data or weights are published.

```bash
stages crossed_sets "${sealed[@]}"
stages crossed_sets "${sealed[@]}" --supplied "$paired" "$refs" "$(receipt crossed_sets)"
grade=("$star" "$paired" "$refs" "$(receipt grade_both)" "$(receipt supplied_sets)")
stages grade_crossed_sets "${grade[@]}"
links=("${readers[@]}" "$paired" "$refs" "$(receipt grade_crossed_sets)")
stages supplied_connectivity "${links[@]}"
ops=("$star" "$paired" "$refs" "$data" "$(receipt supplied_connectivity)")
stages supplied_instructions "${ops[@]}"
run grade_crossed_sets "${grade[@]}" --full --published
run supplied_connectivity "${links[@]}" --full --published
run supplied_instructions "${ops[@]}" --full --published
python -B scripts/plot_contact_interventions.py --check
```

Receipts for the pilot and full phases start 89824f35 / 7914921a (exchange), 6439d771 / d87f8296 (supplied names), 274e8a00 / e51015ab (scores), f8d937b1 / 165ff521 (connectivity), and a16adffb / 55af12d0 (instructions). S358 additionally checks a digest for each of the first eight unfamiliar designs against full evaluation.
