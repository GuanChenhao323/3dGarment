# S343. Optional descriptions improve the masked reader but fall short of Joint

[Registered comparison](description-programs.md) · [Scores](../reports/description_program_scores.csv) · [Paired contrasts](../reports/description_program_pairs.csv) · [Decision](../reports/description_program_gate.csv)

We trained two regional readers with identical initial weights, 2,821,596 parameters, 10,000 single images, 301,662 stitch targets and 18 identical epoch orders. Each learned the Joint panel loss and the original operation refinements. Aligned saw up to one matching description per garment. Shuffled rotated the 7,556 nonempty training descriptions while leaving missing rows untouched. At evaluation Silent removes the descriptions from Aligned and Shift rotates them. Joint uses the original 2,035,164-parameter image model. Its frozen predictions were checked again.

The [AIpparel supplement, S1.1](https://igl.ethz.ch/projects/aipparel/aipparel_paper.pdf#page=14) describes parameter-derived keywords and renders used to produce GCD-MM captions. The [filter](amount-text.md) screens for measurements and the encoder removes tokens containing digits. This leaves a potentially informative channel from source design attributes. Of 500 development inputs, 337 had text, 112 were outside the earlier join and 51 lacked a usable description. The last 163 produced identical plans and commands across Aligned, Silent and Shift.

## Independently generated structure and instructions

| Reader | Graph | Signed order | Exact contour | Named program | Signed program | Graph /42 |
|---|---:|---:|---:|---:|---:|---:|
| Joint |347|336|211|77|117|8|
| Aligned |330|322|210|73|111|3|
| Shuffled |315|305|189|72|113|6|
| Silent |310|299|181|68|109|4|
| Shift |275|262|158|65|100|1|

The first five columns use all 500 cases. There were no decoder rejections. Signed programs must recover all commands together under one favorable signed cyclic correspondence and the independent 3 mm tolerance. Exact contour tests the discrete boundary including free edges. It does not test coordinates.

* At fixed weights, restoring text gained 34 graphs and lost 14 (+4.00 percentage points, 95% contour interval +1.22 to +6.92). Exact contours gained 51 and lost 22. Signed program gains and losses were six and four (+0.40 points, −0.86 to +1.65).
* Against Shuffled, Aligned gained 48 graphs and lost 33 (+3.00 points, −0.43 to +6.41). Against Joint it gained 32 and lost 49 (−3.40 points, −7.20 to +0.18). The intervals cover the fixed development predictions and exclude training variability.
* On the 337 described cases, Aligned gave 159 exact contours versus Joint's 147 but only 76 signed programs versus 80. On 111 unfamiliar contours it recovered five exact contours versus Joint's 13. On 42 unfamiliar graphs no reader recovered a full signed program.

In the [116 selected image misses](description-rescue-results.md), Aligned recovered 16 graphs versus ten for Silent. It recovered zero full signed programs versus two for Silent. Among the 30 new graphs within this subset both readers recovered one graph. Selection on earlier image failures favors different readers. This conditional count cannot establish overall superiority.

Retain Joint. The registration precludes new coordinate generation here. The [fixed-address test](description-commands-results.md) separately measured operations on existing drawings. It also missed its threshold.

## Reproduction

Use the [S314 private paths](boundary-energy-results.md#reproduction), the sealed S342 grade and the [earlier filtered description cache](amount-text.md#replay) as `words`. The two required receipts start with b6cc8155 and dbff8d55. Keep all inputs, fitted weights, mappings and per-design records in private storage. Keep the same deterministic one-thread CPU environment. Train the two-epoch pilot before the 18-epoch fits. For prediction and grading, run each command without flags, followed by `--published`, `--full` and then `--full --published` on the sealed archive.

```bash
python -m pytest -q -p no:cacheprovider tests/test_description_programs.py
python -m experiments.structure.train_description_programs "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" "$words" --first
python -m experiments.structure.train_description_programs "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" "$words"
python -m experiments.structure.predict_description_programs "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$words" "$(sha256sum "$star/description_program_fit/all/done.json"|cut -d' ' -f1)"
python -m experiments.structure.grade_description_programs "$star" "$paired" "$refs" "$(sha256sum "$star/description_program_plans/all/done.json"|cut -d' ' -f1)"
```

Training commit 8d728d27 produced pilot b52a92e3 and fit c260313b. Prediction and scoring commit 1bd5d800 yielded 1ca4f2ea and 79a668bf. The first eight predictions reproduced receipt df3886f2. The full scoring replay checks the outputs and public tables independently of training.
