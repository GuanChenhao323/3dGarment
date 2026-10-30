"""R1 — constraint harvesting from pygarment programs.

Instruments pygarment (GarmentCode) so that every interface stitch, mirror copy, dart helper, curve
projection and body-derived parameter is recorded as a typed constraint (provenance 'harvested') while
GarmentCodeData designs are re-instantiated from their stored parameters. See docs/harvest.md.

Public API (docs/INTERFACES.md, section "harvest"):
    HARVEST_VERSION
    hooks:         TARGETS, HarvestRecorder, install_hooks, uninstall_hooks, TrackedFloat, track_design,
                   evaluate_expr, EdgeResolver, spec_to_final_edge_maps, final_edge_index
    reinstantiate: harvest_design, harvest_garment_dir, fallback_graph, harvest_directory, find_garment_dirs
    consistency:   check_consistency
    dataset:       build_shards, assign_split, check_split_hygiene
    stub:          FakePygarment, write_fake_gcd
"""
HARVEST_VERSION = "0.1.1"

__all__ = ["HARVEST_VERSION"]
