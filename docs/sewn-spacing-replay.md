# Reproducing the sewn-edge spacing comparison

[Registered development protocol](sewn-spacing-training.md) · [Training](../experiments/structure/train_sewn_spacing.py) · [Generation](../experiments/structure/draw_sewn_spacing.py) · [Evaluation](../experiments/structure/grade_sewn_spacing.py)

The [S201](vector-seam-location-results.md) through [S204](intrinsic-seam-spacing-results.md) scripts each take the same three arguments in the order ROOT, PAIRED, REFS. The original sealed inputs must remain available on the research server. Use the existing environment with the repository, scripts and GarmentCode on PYTHONPATH, one CPU thread per math library and the same training cache. Use an empty study output for a new fit. The original replay command requires exact parent hashes. Compute only on the server. Do not relocate private inputs or export weights, images or case records.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
cpu=(nice -n19 "$HOME/venvs/sewable/bin/python" -B)
refs="$HOME/sim_outputs/sft/freeze_v2_len/sft.val.jsonl"
star="$HOME/sim_outputs/anonymous_e786812/boundary_projected_99f89d8a/conditional_131e9c7c"
v="$HOME/sim_outputs/visual_a15c70a/frozen_e127656"
pr="$v/project_6eb8869/full"
ft="$pr/features"
data="$pr/data"
serial="$pr/fit"
plain="$v/plain_fb1ddfe/full/fit"
paired="$HOME/sim_outputs/stitch_program_0f9e492/paired"
tr="$v/plain_fb1ddfe/transfer_e1629c4"
relations="$tr/full/relations"
vertex="$tr/vertex_d795ce8"
receiver="$vertex/receiver_7aedf34"
vectors="$receiver/inverse_4ea3e58/prefix_7cc0a1b6/address_855d7633/plan_9a7eafd1/check_78a3613/order_89582e3/assign_d5dd1276/parts_1e4b200b/blind_c33a0efc/verify_41557e29/pool_8aca902a/vectors_81af82e1"
args=("$ft" "$data" "$serial" "$plain" "$relations")
for part in small full;do
 extra=()
 if [[ "$part" == small ]];then extra=(--small);fi
 taskset -c 27 "${cpu[@]}" -m experiments.structure.train_sewn_spacing "${args[@]}" "$receiver/$part" "$vectors/$part" "$star" "${extra[@]}"
done
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_sewn_spacing "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_sewn_spacing "$star" "$paired" "$refs"
```

The three new scripts use the original Free training order, image plans and paired validation set. Pilot training replays the control weights, checks 3,971 stitches per epoch and locks the target loss configuration before full training. Full training verifies 301,662 stitches per epoch. The raw training loss log stores the four parent terms followed by the Chord and Spacing penalties. The generated predictions are sealed independently of their reference scores. Use `--published` on the last two commands to verify existing archives after exporting the approved aggregate tables. Do not launch duplicate training while a fit is active.

The fixed-map analysis compares the same sewn endpoints in each arm. If a drawing fails, we record an obstruction and sort its RMS after all finite values for the median. The ordinary geometric assignment remains independent of this diagnostic. Paired binary contrasts use the mean of within-image differences. RMS contrasts use a difference of medians and the same resampled image indices in both arms. Use `python -B -m paper.plot_seam_spacing` to regenerate the example and observed obstruction counts from the public S204 table.

## Control checks

Run `python -B -m pytest -p no:cacheprovider -q tests/test_seam_spacing_reports.py` to check consistency of the S201–S204 aggregate tables without server data. To check the generation and grading interfaces with the same archived Free head in both slots, use the variable definitions above and run the following separately. It keeps all control draws in memory. It does not evaluate a new head.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.replay_spacing_control "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$refs"
```

## Training receipts

The matched pilot (128 drawings and two epochs) reproduced the original Free weights. Its receipt is `b1d5e9c045106115da26371f18f644eb93636f2990689ccbaea59b99f0f13087`. The [trainer](../experiments/structure/train_sewn_spacing.py) then completed 18 full epochs on 10,000 designs. In every epoch the archive contains 301,662 stitches and 2,084,378 unordered pairs of sewn edges within panels. All six tracked loss terms remained finite. The full receipt is `46246542a9d42b9df2f929a74040aeba5911565a32acba1f066cc944b210c2e9`.

| Final head | SHA-256 of private weights |
|---|---|
| Chord | `029ff8ca9536a4117789f5271541b064f348bff4ea59a8ca430929fc284785fe` |
| Spacing | `e9205e2cad1e78208e8db651c2fa42215e01fdcb2171741dd9abb8aa02d5dbe6` |

The control replay in 6083d45f reproduced the first eight archived drawings and their score vectors. Four of the eight had signed maps and also reproduced the location measures. The first eight images for the new heads produced 16 projections. The prediction receipt `ad3a3491de5a590c5111116e7913c342c29bcddd623bd80ffc00a1c349cc7af7` links to the full fit. Training checks alone cannot establish a change in design fidelity or sewing outcomes.

## Reproducing the 17-image subgroup

The first grading run reached 500 but stopped before writing aggregate results. Its subgroup filter counted all 21 between-only cases among 301 mapped images. The [registered 17](intrinsic-seam-spacing-results.md) also had to pass the earlier Joint test. We verified the original records directly. Intersecting the 21 with either the 109 diagnostic passes or the 87 original passes returns exactly the same 17 designs. Commit 83a3ba58 checks these memberships before scoring, saves individual records and writes a new archive under `grade_sewn_spacing_joint`. Use the same grading command above. The first pilot and log remain separate. The frozen predictions, scoring criteria, cohorts and decision rule are unchanged.
