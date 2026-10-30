# Core change requests

Requests against the frozen `sewable/core` package. Each one names the workaround in use, so nothing is blocked.

## From agent H (harvest), 2026-10-30

1. **Expose the CW->CCW edge remap from `load_garmentcode`.** The loader computes
   `remaps[pname] = panel.reverse()` but discards it. Request: store it as `panel.meta['edge_remap']`
   (spec index -> final index), or return it. *Workaround:* `harvest.hooks.spec_to_final_edge_maps` recomputes it
   with `panel.copy().reverse()` for panels with `meta['reversed']` (the map depends only on the edge count).

2. **`seam_relations_from_stitches` should put the gathered side first.** For `type == 'gather'` it uses
   `a = stitch.a`, but `gather` requires `a` = gathered (longer) side. Request: honour `stitch.meta['gathered_side']`
   when present, else document that callers must orient. *Workaround:* `harvest.reinstantiate.fallback_graph`
   swaps `a`/`b` after the call.

3. **Document `expr` as an optional `dimension` arg.** CONVENTIONS §8.1 says `value` *or* `expr`, but
   `Constraint.validate` requires `value`. Harvest always writes both (`value` in mm, `expr` as a mm-expression over
   `body.<name>` / `design.<a>.<b>`). Request: list `expr` as optional in the docstring / §8.1 so consumers expect it.

4. **`ConstraintGraph.validate_against` could check the dart apex.** Currently it only checks that the apex
   vertex exists. Request: also require that the apex is the shared endpoint of `leg1` and `leg2`.
   *Workaround:* `harvest.consistency` reports it as an `inf` residual.

5. **Optional vertex correspondence on `mirror`.** The solver eliminates `panel_b` through `panel_a`, which needs
   a vertex map. Request: allow `args['vertex_map']` (b-index -> a-index) as an optional field. Harvest can fill it
   from program order once agreed. *Workaround:* none needed for harvest, because consistency uses nearest
   neighbours.
