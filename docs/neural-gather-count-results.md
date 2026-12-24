# S217. The right count recovers 34 directed sets but no additional amounts on separated designs

[Plan](neural-gather-count.md) · [Predictions](../experiments/structure/predict_neural_gather_count.py) · [Grading](../experiments/structure/grade_neural_gather_count.py) · [Tables](../reports/neural_gather_counts.csv) · [Decision](../reports/neural_gather_gate.csv)

The neural reader assigns a flat request or one of two gather directions to each proposed seam. Does a failure to select all gather sites come from choosing how many to gather or from ranking the wrong seams first? We kept the first Joint plan and the original Free correspondence. We ranked seams by the odds of the more probable donor against flat. At the original number of predicted gathers this reproduced all 500 sets of commands. The oracle changed only the number of seams taken from this ranking. It never supplied their identities.

## Separated population

Of 296 designs, 143 had compatible signed orders. There were 67 initial site errors on these orders. Of the 67, 34 had too few gathers and 32 too many. Just one placed the right number at incorrect sites. Even when the count is wrong, the ranking may also be wrong.

| Count choice | Correct count | Exact sites | Exact donors | Donor gains / losses | All amounts |
|---|---:|---:|---:|---:|---:|
| Original |77|76|70|0 / 0|2|
| Marginal |76|76|70|0 / 0|2|
| Mode |49|45|42|2 / 30|1|
| Expectation |49|44|41|4 / 33|1|
| Supplied |143|114|104|34 / 0|2|

The independent Bernoulli model for the count lost 28 net directed hits. Giving the count to the frozen ranking added 38 exact sites and 34 directed successes. It left 29 incorrect site sets among the 143, plus ten more with incorrect donors. Neither this intervention nor any blind arm exceeded two complete gather programs on the 296. This is an instruction test before construction.

## Transfer and decision

On all 500 the original, marginal, mode, expectation and supplied policies recovered 212, 212, 166, 155 and 256 directed sets. Complete amounts were 144, 144, 125, 115 and 154. The ten additional complete programs with supplied counts therefore all occurred outside the separated population. Among 111 unfamiliar contours, supplying counts increased directed recovery from seven to 14 and complete amounts from four to five. None of the methods recovered the directed set on any of the 42 new graphs.

Mode does not qualify for construction. Supplied recovered 34 of the 67 previous site misses with the correct direction, meeting the half threshold by the smallest possible margin. It exceeded every autonomous arm by at least 34 on the 296. Test a learned score over counts on the same ordered proposals. Count gains without better directions or amounts cannot support a claim of improved construction.

## Replay

Use [the server variables](sewn-spacing-replay.md) and retain the private prediction and scoring directories. Append `--published` to recheck sealed runs. Full prediction starts with `962fbe06` and full grade with `e14fdf2e`.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_predict_neural_gather_count.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_neural_gather_count "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_grade_neural_gather_count.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_neural_gather_count "$star" "$paired" "$refs" "$(sha256sum "$star/predict_neural_gather_count/all/done.json"|cut -d' ' -f1)"
python -B -m pytest -q -p no:cacheprovider tests/test_neural_gather_reports.py
```
