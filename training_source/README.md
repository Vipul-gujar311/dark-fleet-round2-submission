# Original modelling source

Files are source snapshots of the pipeline used during the competition. They preserve the relative layout `training_source/<core>.py` and `training_source/work_antigravity_transfer_20261211/<stage>.py`.

Main stages: `domain_v3_features.py` and `temporal_v3_features.py` (observation/temporal inputs); `physical_v4_features.py`; `build_stationary_features.py`; `build_target_mech_features.py`; `build_encounter_graph.py`; `run_m5_stage1_and_nested.py`; `run_m5_stage2_and_candidates.py`; `run_m5_catd6_and_cats2_pure.py` (CatBoost Stage-2 and blend generation). The last script's title mentions CatD6; its inspected winning body loads the existing three-model Stage-1. Expanded-stage scripts are exploratory snapshots, not components of the0.4085winner.

Full retraining needs the original provided-data directory; the historical0.3933 bundle's feature/probability exports and source; observationA/B caches; temporal/physical/position features; and stage-specific outputs. `run_domain_shift_ablation.py` resolves data/bundle under `work_antigravity_transfer_20261211/ref_cache/`. Other modules retain original workspace assumptions; review these paths before running. Do not run all scripts blindly or overwrite the winning outputs.

The public notebook does not claim to regenerate missing historical teammate components. It provides the immutable outputs required to verify the exact submitted prediction map. Component probability files and the final decision policy are separately available for inspection.
