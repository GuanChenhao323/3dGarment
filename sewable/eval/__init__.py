"""R5 evaluation: metrics, baseline converters, E0–E5 harnesses, SSR reliability statistics, manufacturability index.

See docs/eval.md. Submodules:
  metrics      panel_iou_cd, stitch_f1, chamfer_3d, coverage
  baselines    load_aipparel, load_sewingldm, load_sewformer, load_chatgarment, load_garmentx, load_garmentgpt,
               load_patterngsl, register_baseline, load_baseline, baseline_graph
  sewability   seam_census, aggregate_spr, spr_from_report
  stats        kappa, pabak, fleiss_kappa, mcnemar, wilson_ci, bootstrap_ci, threshold_sweep, test_retest,
               cross_simulator_matrix, association, mcnemar_power, write_prereg
  index        manufacturability_index
  protocols    run_e0_spike, run_e1, run_e2_editing, run_e3_solver, run_e4_reliability, run_e5_forms
  report       pareto_plot, stratified_table, write_markdown
  fixtures     synthetic fixtures and format encoders (tests / dry runs only)
Only numpy / scipy / stdlib are needed at import time; matplotlib, pandas, yaml and statsmodels load lazily.
"""
from .metrics import panel_iou_cd, stitch_f1, chamfer_3d, coverage, evaluate_pair  # noqa: F401
from .baselines import (load_aipparel, load_sewingldm, load_sewformer, load_chatgarment, load_garmentx,  # noqa: F401
                        load_garmentgpt, load_patterngsl, register_baseline, load_baseline, baseline_graph)
from .sewability import seam_census, aggregate_spr, spr_from_report  # noqa: F401
from .stats import (kappa, pabak, fleiss_kappa, mcnemar, wilson_ci, bootstrap_ci, threshold_sweep,  # noqa: F401
                    test_retest, cross_simulator_matrix, association, write_prereg)
from .index import manufacturability_index  # noqa: F401

EVAL_VERSION = 1
