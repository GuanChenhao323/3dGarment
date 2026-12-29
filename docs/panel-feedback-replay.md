# Replaying normalized panel feedback

[Preregistered comparison](panel-feedback.md) · [Network](../experiments/structure/panel_feedback.py) · [Training](../experiments/structure/train_panel_feedback.py) · [Evaluation](../experiments/structure/evaluate_feedback.py) · [Tests of the decision criteria](../experiments/structure/feedback_stats.py)

Use the server environment from [the supplied-plan replay](novel-realization-replay.md) with completed S272 training, drawings and S274 archives. The evaluation code at `cf69a232` contains training at `03f18eb9`. The supplied plan may enter only the diagnostic arm. Autonomous rendering uses the sealed Height predictions. The original drawing acts as a check on the regenerated curve classes, controls, placement and coordinates. In each condition the original score is read from the same rank in S274. Both new drawings are sealed with the solution steps, scores and rematching traces in the private case record.

### Training

```bash
export PYTHONHASHSEED=264
taskset -c 27 "${cpu[@]}" -m pytest -p no:cacheprovider -q tests/test_panel_feedback.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_panel_feedback "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/small" "$vectors/small" "$star" --small
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_panel_feedback "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$star"
```

Both arms add 14,786 trainable parameters. A linear map followed by SiLU encodes 160 inputs in 48 channels. The three 48-channel vectors enter a 48-unit SiLU layer and a zero-initialized two-output layer. Tanh bounds the displacements. Both models used the same 313 batches per epoch in the full fit and four batches per epoch for the pilot. The normalized training loss decreased from .019123 in the first epoch to .018660 for Local and .018645 for Neighbor in the eighth. These loss values average the batches within each epoch.

| File | SHA-256 |
|---|---|
| Pilot training receipt | `48b02cb9f50d2863982611d260865bc7ff7de56c323016317aeef3e43d2716c1` |
| Full training receipt | `ac353f67ef28fc8f95f8ac1d59654376a67add39685ce1d803ef61789fdf453e` |
| Local weights | `b1fa0b016099094d24fae3f6b231cb4a8905e5c159ffe7b4c4077e4ab938ca1f` |
| Neighbor weights | `c21bf8f5ab1ee408d41ea384ad0fa3998bf16bdbabbe53cac4a12d43dd6d844d` |

### Evaluation

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.evaluate_feedback "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.evaluate_feedback "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.evaluate_feedback "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$refs" --full
sha256sum "$star/panel_feedback"/{first,all}/done.json
```

The two pilot calls must have identical receipts. As in S274, there are 500 index records but only 42 cases enter the totals. Seven additional familiar designs run in the pilot. All aggregate fidelity sums in parts per million or micrometres require division by 42 before unit conversion. A fixed-address score of −1 indicates that the method produced its own layout. The paired tables use numerical increases and decreases, so an increase in cut failures counts against the model.

First evaluation receipt `872f23a24cca7ba3c36fabca8c9c3a6284b3bd36ca664f0028f286fb7d47690e`. Full receipt `6adabb21b2da68e597588e445b94e8a140995a436c43fec59d2a9bde1e73596d`. The three S278 CSV files use the prefix `panel_feedback_` in the repository and `feedback_` in the private evaluation folder. The shorter name was already used by a different experiment in the repository. The files have identical contents under either prefix.

### Post hoc assignment and cut replay

From `e5d13455` run the [trace](../experiments/structure/feedback_trace.py) on the sealed outputs.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.feedback_trace "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.feedback_trace "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.feedback_trace "$star" "$paired" "$refs" --full
sha256sum "$star/feedback_trace"/{first,all}/done.json
```

First trace receipt `3697d03d65542302f45bce503f2eebb111dde38605218d44a0ac41cb0587f3a2`. Full trace receipt `d978dff207af1661aac7673e0ba779a2aa32ce31e93f4c2739e07e69f4ee0026`. The two supplied gains use distinct designs. Both autonomous losses concern the one originally complete design. Interpret each comparison as a paired perturbation, not an independent sample.
