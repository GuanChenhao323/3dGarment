# Replaying the stitch-count search after a solver limit

The initial [distinct-count search](count-frontier.md) at a0e842d5 completed the eight-case pilot. After the progress message for input 300, SciPy raised an unrecognized status for HiGHS 16, solution limit reached. The process stopped before saving the full predictions. The two downstream jobs exited without grading. No unfinished search results informed the change.

Commit b6001d08 handles that exact message in the interval query. As with the node limit, the list ends at the last certified prefix. An incumbent from an unfinished interval is never used. The two limit types have separate counts. The count row, costs, proposal width, 2,000 node budget and evaluation rule stay fixed. Unexpected solver errors propagate. Each completed case is now installed by atomic rename. A recovered run checks the protocol digest, input digests and rank before using an existing case. Published replay recomputes every case.

The original pilot receipt was `08b10b0c02bed3f22b7c1fbcfd375b7c7aa879eeb279cf287e28edd24106f696`. The recovery archive uses the separate directory `count_frontier_checked`. Its pilot receipt is `beaf6b6e41907e9614a0662562960cad41c8f709ee23d07e7718e3b926fd781e`. All eight records agree with the original after excluding the protocol digest, including the candidate order, commands, scores, interval history and stop reason.

## Private inputs

Use the [development environment](degree-coverage-verification.md) with the frozen paired training stream, validation reference and study root. The feature, data and serial directories belong to the same projected visual experiment. In particular the feature protocol digest begins with `4d3a3d80`, the data digest with `badc148c`, and the plain fit receipt with `9c58a4ef`. The model verifies complete hashes.

```bash
set -euo pipefail
v="$HOME/sim_outputs/visual_a15c70a/frozen_e127656"
pr="$v/project_6eb8869/full"
ft="$pr/features"
data="$pr/data"
serial="$pr/fit"
plain="$v/plain_fb1ddfe/full/fit"
paired="$HOME/sim_outputs/stitch_program_0f9e492/paired"
python -B -m experiments.structure.count_frontier "$ft" "$data" "$serial" "$plain" "$star" "$paired" --full
python -B -m experiments.structure.grade_count_frontier "$star" "$paired" "$refs"
python -B -m experiments.structure.count_displacement "$star" "$paired" "$refs"
```

Run sequentially, starting with the eight-case prefix as part of the prediction command. For a full audit of existing results append `--published` to each invocation. Keep the private inputs, weights, predictions and per-image evidence on the research server.
