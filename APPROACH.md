# Dark Fleet Round 2 approach

Team Code_WithAI

We treated Dark Fleet as an 18-class ship-behaviour classification problem with substantial Arabian Sea-to-Bay of Bengal shift. We combined track motion and temporal features with registry, licence, protected-zone and port context, current-aligned slow-motion features, pre-gap reception features and encounter-partner evidence. M5 applied training-fold source transforms and label-free Bay of Bengal marginal transforms to selected shifted features, with explicit raw/mixed speed views. Stage-1 combined CatBoost, LightGBM and ExtraTrees; residual LightGBM and CatBoost graph Stage-2 models added partner predictions and stationary-specialist context. Our best observed public upload was a hierarchical geometric blend: 65% of a 65:35 LightGBM/CatBoost M5 Stage-2 blend, 10% historical Ours, and 25% historical Vishwajeet probabilities, followed by saved regularized class multipliers and physical evidence rules. We used spatial folds and reception-thinned source views for model development; the final multi-pipeline blend uses cached OOF and decision-layer meta-validation, not fully nested end-to-end CV. Its recorded public macro-F1 was 0.4085. The notebook rebuilds all 15,000 labels from the saved pre-decision components and verifies the exact submitted CSV SHA-256. Source/stress results and public/private results are reported separately; private performance is not claimed.## Winning architecture

1. M5 Stage-1: 50% CatBoost depth5,35% LightGBM,15% ExtraTrees, geometrically blended. Original and two reception-thinned views remain in the same ship partition.
2. Graph Stage-2: regularized residual LightGBM and CatBoost trained with Stage-1 log-probability baselines, encounter-partner probabilities, a four-way stationary specialist and normalized context. CatBoost Stage-2 uses240iterations/depth5/lr0.055/L2=14.
3. M5c35: geometric65%LightGBM Stage-2 +35%CatBoost Stage-2.
4. Team blend: geometric65%M5c35 +10%historicalOurs +25%historicalVishwajeet. Equivalent probability exponents, ignoring intermediate rounding:42.25%,22.75%,10%,25%.
5. Apply frozen class multipliers and evidence rules in order: fuel_transfer,catch_transshipment,gps_spoofing,identity_swap (last wins). Test raw-view classes are purse_seining,at_anchor,rendezvous_wait,drifting_breakdown,fuel_transfer.

## What made the difference

Target-aware feature treatment, encounter/side-table evidence and complementary model probabilities were useful together. The M5 team blend reached0.4060 public; the CatBoost-diverse reweighted blend reached0.4085. Multiple changes were made together, so these scores do not isolate a causal gain from any single feature or model. TCN/MLP blends and several larger variants failed transfer and were not selected. More models did not consistently improve the public score.

## Validation limits

Spatial partitions and reception-stress views were used during development. Some Stage-2 fits exclude each outer validation fold via leave-two-fold-out upstream predictions. However, older components use differing OOF folds, reference calibration reuses OOF, inner stacking has additional dependence, and repeated model selection used those results. Thus the final team meta-CV must not be described as fully nested end-to-end or an untouched target test. Train labels contain reported noise; target/private labels were unavailable. No external AIS labels or manual test labelling was used.

## Reproducibility scope

The executed notebook and portable Python entry point reproduce the exact winning CSV from included frozen component probability exports, saved class weights and evidence flags. `training_source/` contains the original feature, training and graph scripts. Retraining those components requires official data, the historical teammate feature/probability bundle and intermediate caches; these are not all reconstructed by the portable notebook. This is explicitly prediction-level reproduction plus original modelling source, not a claim of a self-contained raw-data retraining notebook. The included CatBoost Stage-2 models alone also require the upstream feature/probability matrices.

## Score attribution

Public0.4085 is supported by the team's supplied leaderboard evidence and exact CSV filename. Final private score/rank and which upload remained active at closure must be read from the competition workspace. This repository does not claim that the public-best file was necessarily the last valid upload. The larger five-model Stage-1 experiment and its lower-scoring test variants are not part of the chosen best-public pipeline.
