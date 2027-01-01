# S474. Reconcile directed commands on paired reflected seams

[S473](reflected-stitches.md) leaves 1,365 unordered pairs with two distinct stitches, shared flip and a predicted reflection, of which 173 disagree in operation, donor or value. Swapping the commands preserves the disagreement. Test whether **sharing** one command instead can help, and whether a better selector over these choices could change our decision.

## Before scoring

Use the same sealed image plans and learned links. Index each eligible orbit once by canonical ordered endpoint tuples. Transport the second command into the first frame, reversing its donor iff necessary. Only act on disagreements under S473 (absolute amount difference at least 1e-6 when kind and donor match). Keep the flip, operands, free positions and panel counts. Retain Height. First and Second each copy one command to both sides. Midpoint shares the arithmetic mean if kind and donor already agree, otherwise leaves both untouched. Confidence copies the command with higher [S461](bundle-success.md) original bundle probability, falling back to Midpoint for ties. This score describes the entire bundle, without calibration for a single operand or amount. No answers, geometry, refits or reserved cases enter these actions.

## Independent checks and stop condition

Use the same S458 consistent correspondence and tolerance as S473 on all 500, 111 and 42. Record per-design gains and losses for type, direction and full numerical programs under both treatments of free positions. Reproduce the parent and ensure unchanged structures. As an answer-assisted **upper bound** for this particular menu, enumerate independent choices per disagreement among unchanged, First, Second and Midpoint. Maximize each ordered score separately over complete programs. Deduplicate choices. A program with incorrect structure cannot pass. For more than 4096 combinations on any structurally viable design, count that case as an optimistic pass and report it separately. Never use this diagnostic as a prediction.

Pilot eight, replay, then run and replay the full cohort at both stages. Advance the best blind choice (highest net sewn full, then exact full, then order above) to a drawing test if it adds five net sewn full overall or two on unfamiliar graphs, without losing net exact full or sewn direction overall. If only the bound reaches the numerical threshold, investigate choice evidence before any geometry test. If even the bound fails, close selection among these commands. All analyses are exploratory on development.
