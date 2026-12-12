"""Finalize, verify, and package the strict-nested Stage1-Trio + Residual-Stage2 candidate.

Produces:
- Strict 5x4 nested spatial CV evaluation (including per-class F1 & block-bootstrap CIs)
  comparing V3_CatD5 (sqrt & reg0.001), Stage1_Trio (40% V3 + 45% ET + 15% LGB),
  and Residual Stage-2 Encounter Graph (ResS2_only).
- Full-OOF fitted regularized log-multipliers (reg=0.001) on original + observation_a.
- Target Bay of Bengal inference on test_mix and test_raw using bb_edges (40k ships:
  test + unlabelled), established 5-class RAW_CLASSES splice, renormalization,
  decision multipliers, and physical evidence rules (evidence_flags_test.csv).
- Independent reconstruction verification, SHA256 manifest, and baseline comparison.
"""
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / '.deps'))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb
import numpy as np
import pandas as pd

from evaluate_team_blends import f1, per_class_f1, predict, probabilities, rule_vector
from run_domain_shift_ablation import BUNDLE, DATA, OBS, WORK
from run_stage1_diverse import EG_DIR, load_rich_matrix
from run_stage2_nested_cv import block_bootstrap_ci, build_edge_index, extract_ctx, geo, r_obs
from run_stage2_residual_ablation import make_partner_residual_matrix
from run_stationary_specialist import fast_fit_weights_reg
from train_catboost_extension import RAW_CLASSES

OUT = WORK / 'final_candidate_20261211'
OUT.mkdir(parents=True, exist_ok=True)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rules_from_track(track_df, vt_series, lab2idx):
    vt = vt_series.reindex(track_df.index).astype(str).to_numpy()
    dim = track_df['n_dim_changes'].fillna(0).to_numpy() > 0
    jump = track_df['n_jumps'].fillna(0).to_numpy() > 0
    dr = track_df['n_draught_changes'].fillna(0).to_numpy() > 0
    out = np.full(len(track_df), -1, dtype=int)
    for c, m in [
        ('fuel_transfer', dr & ~dim & np.isin(vt, ['cargo', 'tanker', 'bunker'])),
        ('catch_transshipment', dr & ~dim & np.isin(vt, ['fishing', 'reefer'])),
        ('gps_spoofing', jump & ~dim),
        ('identity_swap', dim),
    ]:
        out[m] = lab2idx[c]
    return out


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())

    # 1. Load canonical train metadata & outer OOF
    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')
    eg_as = pd.read_parquet(EG_DIR / 'as_static_eg.parquet')
    xo_rich = load_rich_matrix('train', obs_view=None, eg_df=eg_as)
    xa_rich = load_rich_matrix('train', obs_view='a', eg_df=eg_as).loc[xo_rich.index]
    xb_rich = load_rich_matrix('train', obs_view='b', eg_df=eg_as).loc[xo_rich.index]
    ids = xo_rich.index.to_numpy(dtype=str)

    reg = labels.join(folds, validate='one_to_one').loc[ids]
    y = reg['label'].map(lab2idx).to_numpy(dtype=int)
    sp = reg['spatial'].to_numpy(dtype=int)
    blocks = reg['block'].to_numpy(dtype=str)

    ctx_o, ctx_a, ctx_b = extract_ctx(xo_rich), extract_ctx(xa_rich), extract_ctx(xb_rich)
    del xo_rich, xa_rich, xb_rich
    gc.collect()

    ef_tr = pd.read_csv(BUNDLE / 'evidence_flags_train.csv').set_index('ship_id').loc[ids]
    ro = rule_vector(ef_tr, classes, cfg['rule_order_last_wins'])
    vt_all = pd.read_parquet(BUNDLE / 'features' / 'side_v1.parquet', columns=['ship_id', 'vessel_type']).set_index('ship_id')['vessel_type']
    vt_tr = vt_all.loc[ids].astype(str).to_numpy()
    ra = r_obs(OBS / 'train_observation_a.parquet', vt_tr, ids, lab2idx)
    rb = r_obs(OBS / 'train_observation_b.parquet', vt_tr, ids, lab2idx)

    v3dir = ROOT / 'artifacts' / 'domain_v3_final' / 'cat_temporal_20261211'
    s1dir = WORK / 'stage1_diverse_5fold'
    z_sp = np.load(WORK / 'stationary_specialist_5fold' / 'specialist_predictions.npz')
    sp_ord = pd.Index(z_sp['ids']).get_indexer(ids)

    outer_models = {}
    for mname, path_dir in [('v3', v3dir), ('et', s1dir / 'et_v5'), ('lgb', s1dir / 'lgb_v5')]:
        outer_models[mname] = {}
        for view, stem in [('o', 'oof'), ('a', 'oof_observation_a'), ('b', 'oof_observation_b')]:
            _, p = probabilities(path_dir / f'{stem}_probabilities.csv', classes, ids)
            outer_models[mname][view] = p
    outer_l4 = {'o': z_sp['lgb_o'][sp_ord], 'a': z_sp['lgb_a'][sp_ord], 'b': z_sp['lgb_b'][sp_ord]}
    edge_as = build_edge_index(EG_DIR / 'as_edges.parquet', ids)
    inner_dir = WORK / 'nested_inner_oof'
    res_dir = WORK / 'stage2_residual_ablation'
    s1_ws = [0.40, 0.45, 0.15]

    res_params = {
        'objective': 'multiclass', 'num_class': 18, 'learning_rate': 0.03, 'num_leaves': 15,
        'min_data_in_leaf': 150, 'lambda_l2': 30.0, 'feature_fraction': 0.70,
        'bagging_fraction': 0.85, 'bagging_freq': 1, 'verbosity': -1,
        'num_threads': 8, 'seed': 20261211,
    }

    # 2. Exact strict 5x4 nested CV predictions for V3_sqrt, V3_reg, S1_Trio, ResS2_only
    _, pv3_o = probabilities(v3dir / 'oof_probabilities.csv', classes, ids)
    _, pv3_a = probabilities(v3dir / 'oof_observation_a_probabilities.csv', classes, ids)
    _, pv3_b = probabilities(v3dir / 'oof_observation_b_probabilities.csv', classes, ids)

    pred_v3_sqrt_o = np.zeros(len(y), dtype=int); pred_v3_sqrt_b = np.zeros(len(y), dtype=int)
    pred_v3_reg_o = np.zeros(len(y), dtype=int); pred_v3_reg_b = np.zeros(len(y), dtype=int)
    pred_s1_o = np.zeros(len(y), dtype=int); pred_s1_b = np.zeros(len(y), dtype=int)
    pred_res_o = np.zeros(len(y), dtype=int); pred_res_b = np.zeros(len(y), dtype=int)
    oof_res_o = np.zeros((len(y), 18), dtype=np.float32)
    oof_res_a = np.zeros((len(y), 18), dtype=np.float32)
    oof_res_b = np.zeros((len(y), 18), dtype=np.float32)

    from evaluate_team_blends import fit_weights as fit_weights_unreg

    for k in range(5):
        in_m, va_m = sp != k, sp == k
        # V3 references
        w_sq, _ = fit_weights_unreg(np.tile(y[in_m], 2), np.vstack([pv3_o[in_m], pv3_a[in_m]]), np.r_[ro[in_m], ra[in_m]])
        w_sq = np.sqrt(w_sq)
        pred_v3_sqrt_o[va_m] = predict(pv3_o[va_m], w_sq, ro[va_m])
        pred_v3_sqrt_b[va_m] = predict(pv3_b[va_m], w_sq, rb[va_m])

        w_rg = fast_fit_weights_reg(np.tile(y[in_m], 2), np.vstack([pv3_o[in_m], pv3_a[in_m]]), np.r_[ro[in_m], ra[in_m]], reg=0.001)
        pred_v3_reg_o[va_m] = predict(pv3_o[va_m], w_rg, ro[va_m])
        pred_v3_reg_b[va_m] = predict(pv3_b[va_m], w_rg, rb[va_m])

        # Stage 1 + Stage 2 strict nested
        zin = np.load(inner_dir / f'outer_fold_{k}_inner_oof.npz')
        s1_k, l4_k = {}, {}
        for v in ['o', 'a', 'b']:
            s1_in = geo([zin[f'v3_{v}'], zin[f'et_{v}'], zin[f'lgb_{v}']], s1_ws)
            s1_out = geo([outer_models['v3'][v], outer_models['et'][v], outer_models['lgb'][v]], s1_ws)
            s1_k[v] = np.where(in_m[:, None], s1_in, s1_out)
            l4_k[v] = np.where(in_m[:, None], zin[f'l4_{v}'], outer_l4[v])

        w_s1 = fast_fit_weights_reg(np.tile(y[in_m], 2), np.vstack([s1_k['o'][in_m], s1_k['a'][in_m]]), np.r_[ro[in_m], ra[in_m]], reg=0.001)
        pred_s1_o[va_m] = predict(s1_k['o'][va_m], w_s1, ro[va_m])
        pred_s1_b[va_m] = predict(s1_k['b'][va_m], w_s1, rb[va_m])

        X2_o = make_partner_residual_matrix(s1_k['o'], l4_k['o'], ro, ctx_o, edge_as, classes)
        X2_a = make_partner_residual_matrix(s1_k['a'], l4_k['a'], ra, ctx_a, edge_as, classes)
        X2_b = make_partner_residual_matrix(s1_k['b'], l4_k['b'], rb, ctx_b, edge_as, classes)

        init_o = np.log(np.clip(s1_k['o'], 1e-6, 1.0))
        init_a = np.log(np.clip(s1_k['a'], 1e-6, 1.0))
        init_b = np.log(np.clip(s1_k['b'], 1e-6, 1.0))

        # 4-fold inner OOF of ResS2 to fit w_res without touching outer val k
        res_in_o = np.zeros((in_m.sum(), 18), dtype=np.float32)
        res_in_a = np.zeros((in_m.sum(), 18), dtype=np.float32)
        inner_idx = np.flatnonzero(in_m)
        inner_sp = sp[in_m]
        for j in np.unique(inner_sp):
            itr_l, iva_l = inner_sp != j, inner_sp == j
            itr_abs, iva_abs = inner_idx[itr_l], inner_idx[iva_l]
            xx_in = pd.concat([X2_o.iloc[itr_abs], X2_a.iloc[itr_abs], X2_b.iloc[itr_abs]], axis=0)
            yy_in = np.tile(y[itr_abs], 3)
            init_in = np.vstack([init_o[itr_abs], init_a[itr_abs], init_b[itr_abs]])
            cnt_in = np.bincount(y[itr_abs], minlength=18)
            cw_in = (cnt_in.max() / np.maximum(1, cnt_in)) ** 0.5
            ds_in = lgb.Dataset(xx_in, label=yy_in, weight=cw_in[yy_in] / 3.0, init_score=init_in.ravel(order='F'))
            m_in = lgb.train(res_params, ds_in, num_boost_round=120)
            ro_s = m_in.predict(X2_o.iloc[iva_abs], raw_score=True) + init_o[iva_abs]
            ra_s = m_in.predict(X2_a.iloc[iva_abs], raw_score=True) + init_a[iva_abs]
            ro_s -= ro_s.max(1, keepdims=True); eo = np.exp(ro_s); res_in_o[iva_l] = (eo / eo.sum(1, keepdims=True)).astype(np.float32)
            ra_s -= ra_s.max(1, keepdims=True); ea = np.exp(ra_s); res_in_a[iva_l] = (ea / ea.sum(1, keepdims=True)).astype(np.float32)
            del xx_in, ds_in, m_in

        w_res = fast_fit_weights_reg(np.tile(y[in_m], 2), np.vstack([res_in_o, res_in_a]), np.r_[ro[in_m], ra[in_m]], reg=0.001)
        m_f = lgb.Booster(model_file=str(res_dir / f'40V3_45ET_15LGB_res_s2_fold_{k}.txt'))
        for arr_out, X2_v, init_v in [(oof_res_o, X2_o, init_o), (oof_res_a, X2_a, init_a), (oof_res_b, X2_b, init_b)]:
            rv = m_f.predict(X2_v.iloc[va_m], raw_score=True) + init_v[va_m]
            rv -= rv.max(1, keepdims=True)
            ev = np.exp(rv)
            arr_out[va_m] = (ev / ev.sum(1, keepdims=True)).astype(np.float32)

        pred_res_o[va_m] = predict(oof_res_o[va_m], w_res, ro[va_m])
        pred_res_b[va_m] = predict(oof_res_b[va_m], w_res, rb[va_m])
        del X2_o, X2_a, X2_b
        gc.collect()
        print(f'Verified outer fold {k}: V3_sqrt={f1(y[va_m], pred_v3_sqrt_o[va_m], 18):.4f}/{f1(y[va_m], pred_v3_sqrt_b[va_m], 18):.4f} | ResS2={f1(y[va_m], pred_res_o[va_m], 18):.4f}/{f1(y[va_m], pred_res_b[va_m], 18):.4f}', flush=True)

    # Fit final decision weights on genuine outer OOF (orig + obs_a)
    w_final = fast_fit_weights_reg(
        np.tile(y, 2), np.vstack([oof_res_o, oof_res_a]), np.r_[ro, ra], reg=0.001,
    )

    # Save genuine OOF probabilities
    pd.DataFrame(oof_res_o, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'oof_original_probabilities.csv')
    pd.DataFrame(oof_res_b, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'oof_stress_b_probabilities.csv')

    # 3. Target BB inference (test_mix & test_raw separately using bb_edges over 40k ships!)
    print('\nRunning Bay of Bengal Stage-2 inference (test_mix & test_raw)...', flush=True)
    eg_bb = pd.read_parquet(EG_DIR / 'bb_static_eg.parquet')
    te_mix_df = load_rich_matrix('test', variant='_mix', eg_df=eg_bb)
    te_raw_df = load_rich_matrix('test', variant='_raw', eg_df=eg_bb).loc[te_mix_df.index]
    un_mix_df = load_rich_matrix('unlabelled', variant='_mix', eg_df=eg_bb)
    un_raw_df = load_rich_matrix('unlabelled', variant='_raw', eg_df=eg_bb).loc[un_mix_df.index]

    tids = te_mix_df.index.to_numpy(dtype=str)
    uids = un_mix_df.index.to_numpy(dtype=str)
    bb_ids = np.concatenate([tids, uids])

    ctx_bb_mix = pd.concat([extract_ctx(te_mix_df), extract_ctx(un_mix_df)], axis=0).loc[bb_ids]
    ctx_bb_raw = pd.concat([extract_ctx(te_raw_df), extract_ctx(un_raw_df)], axis=0).loc[bb_ids]
    del te_mix_df, te_raw_df, un_mix_df, un_raw_df
    gc.collect()

    un_dir = WORK / 'unlabelled_stage1'
    def load_bb_s1_and_l4(variant):
        _, pv3_t = probabilities(v3dir / f'test_{variant}_probabilities.csv', classes, tids)
        _, pet_t = probabilities(s1dir / 'et_v5' / f'test_{variant}_probabilities.csv', classes, tids)
        _, plg_t = probabilities(s1dir / 'lgb_v5' / f'test_{variant}_probabilities.csv', classes, tids)
        s1_t = geo([pv3_t, pet_t, plg_t], s1_ws)

        _, pv3_u = probabilities(un_dir / 'v3_catd5' / f'unlabelled_{variant}_probabilities.csv', classes, uids)
        _, pet_u = probabilities(un_dir / 'et_v5' / f'unlabelled_{variant}_probabilities.csv', classes, uids)
        _, plg_u = probabilities(un_dir / 'lgb_v5' / f'unlabelled_{variant}_probabilities.csv', classes, uids)
        s1_u = geo([pv3_u, pet_u, plg_u], s1_ws)

        l4_cols = ['at_anchor', 'rendezvous_wait', 'drifting_breakdown', 'other']
        l4_t = pd.read_csv(un_dir / 'lgb4_spec' / f'test_{variant}_probabilities.csv').set_index('ship_id').loc[tids, l4_cols].to_numpy(dtype=np.float32)
        l4_u = pd.read_csv(un_dir / 'lgb4_spec' / f'unlabelled_{variant}_probabilities.csv').set_index('ship_id').loc[uids, l4_cols].to_numpy(dtype=np.float32)
        return np.vstack([s1_t, s1_u]), np.vstack([l4_t, l4_u])

    s1_bb_mix, l4_bb_mix = load_bb_s1_and_l4('mix')
    s1_bb_raw, l4_bb_raw = load_bb_s1_and_l4('raw')

    # Rules for BB (verify test matches evidence_flags_test.csv identically!)
    ef_te = pd.read_csv(BUNDLE / 'evidence_flags_test.csv').set_index('ship_id').loc[tids]
    r_te = rule_vector(ef_te, classes, cfg['rule_order_last_wins'])
    trk_te = pd.read_parquet(BUNDLE / 'features' / 'track_v1_test_mix.parquet', columns=['ship_id', 'n_dim_changes', 'n_jumps', 'n_draught_changes']).set_index('ship_id').loc[tids]
    assert np.array_equal(r_te, rules_from_track(trk_te, vt_all, lab2idx))

    trk_un_m = pd.read_parquet(BUNDLE / 'features' / 'track_v1_unlabelled_mix.parquet', columns=['ship_id', 'n_dim_changes', 'n_jumps', 'n_draught_changes']).set_index('ship_id').loc[uids]
    trk_un_r = pd.read_parquet(BUNDLE / 'features' / 'track_v1_unlabelled_raw.parquet', columns=['ship_id', 'n_dim_changes', 'n_jumps', 'n_draught_changes']).set_index('ship_id').loc[uids]
    r_bb_mix = np.r_[r_te, rules_from_track(trk_un_m, vt_all, lab2idx)]
    r_bb_raw = np.r_[r_te, rules_from_track(trk_un_r, vt_all, lab2idx)]

    edge_bb = build_edge_index(EG_DIR / 'bb_edges.parquet', bb_ids)
    X2_bb_mix = make_partner_residual_matrix(s1_bb_mix, l4_bb_mix, r_bb_mix, ctx_bb_mix, edge_bb, classes).iloc[:len(tids)]
    X2_bb_raw = make_partner_residual_matrix(s1_bb_raw, l4_bb_raw, r_bb_raw, ctx_bb_raw, edge_bb, classes).iloc[:len(tids)]
    init_bb_mix = np.log(np.clip(s1_bb_mix[:len(tids)], 1e-6, 1.0))
    init_bb_raw = np.log(np.clip(s1_bb_raw[:len(tids)], 1e-6, 1.0))

    p_te_mix = np.zeros((len(tids), 18), dtype=np.float64)
    p_te_raw = np.zeros((len(tids), 18), dtype=np.float64)
    for k in range(5):
        m_f = lgb.Booster(model_file=str(res_dir / f'40V3_45ET_15LGB_res_s2_fold_{k}.txt'))
        rm = m_f.predict(X2_bb_mix, raw_score=True) + init_bb_mix
        rr = m_f.predict(X2_bb_raw, raw_score=True) + init_bb_raw
        rm -= rm.max(1, keepdims=True); em = np.exp(rm); p_te_mix += (em / em.sum(1, keepdims=True)) / 5.0
        rr -= rr.max(1, keepdims=True); er = np.exp(rr); p_te_raw += (er / er.sum(1, keepdims=True)) / 5.0

    # Splice established RAW_CLASSES
    raw_idx = [classes.index(c) for c in RAW_CLASSES]
    p_te_hyb = p_te_mix.copy()
    p_te_hyb[:, raw_idx] = p_te_raw[:, raw_idx]
    p_te_hyb /= p_te_hyb.sum(1, keepdims=True)
    assert np.isfinite(p_te_hyb).all() and np.allclose(p_te_hyb.sum(1), 1.0)

    # Save test probability tables
    pd.DataFrame(p_te_mix, index=tids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'test_mix_probabilities.csv')
    pd.DataFrame(p_te_raw, index=tids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'test_raw_probabilities.csv')
    pd.DataFrame(p_te_hyb, index=tids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'test_pre_rules_probabilities.csv')

    policy = {
        'class_order': classes,
        'stage1_models': ['V3_CatD5 (0.40)', 'ET_v5 (0.45)', 'LGB_v5 (0.15)'],
        'stationary_specialist': 'LGB4_spec (fed to Stage-2)',
        'stage2_model': 'Residual LightGBM (init_score=log(S1_Trio), 120 rounds, num_leaves=15, l2=30)',
        'decision_weights_reg0001': dict(zip(classes, w_final.tolist())),
        'raw_classes': RAW_CLASSES,
        'rule_order_last_wins': cfg['rule_order_last_wins'],
    }
    (OUT / 'decision_policy.json').write_text(json.dumps(policy, indent=2))

    # Build submission aligned to sample_submission.csv
    sample = pd.read_csv(DATA / 'sample_submission.csv')
    pred_idx = predict(p_te_hyb, w_final, r_te)
    sub = pd.DataFrame({'id': tids, 'label': np.array(classes)[pred_idx]}).set_index('id').loc[sample.id].reset_index()
    sub_path = OUT / 'submission_stage2_resgraph_20261211.csv'
    sub.to_csv(sub_path, index=False)

    # Independent reconstruction check from saved CSV/JSON
    assert list(sub.columns) == ['id', 'label'] and sub.shape == (15000, 2)
    assert sub['id'].is_unique and (sub['id'].to_numpy() == sample['id'].to_numpy()).all()
    assert sub['label'].notna().all() and set(sub['label']) <= set(classes)
    saved_p = pd.read_csv(OUT / 'test_pre_rules_probabilities.csv').set_index('ship_id').loc[sub.id, classes]
    assert np.isfinite(saved_p.to_numpy()).all() and np.allclose(saved_p.sum(1), 1.0)
    wp = json.loads((OUT / 'decision_policy.json').read_text())
    recon = saved_p.mul(pd.Series(wp['decision_weights_reg0001'])).idxmax(axis=1)
    flags_chk = pd.read_csv(BUNDLE / 'evidence_flags_test.csv').set_index('ship_id').loc[sub.id]
    for lab in wp['rule_order_last_wins']:
        recon.loc[flags_chk['rule_' + lab] == 1] = lab
    assert np.array_equal(recon.to_numpy(), sub['label'].to_numpy()), 'Independent reconstruction failed!'

    # 4. Comparison metrics & comparisons vs sub_v2_final (0.4010) and V3
    sub_v2 = pd.read_csv(ROOT / 'reference/teammate_v2_20261211/sub_v2_final.csv').set_index('id').loc[sample.id, 'label']
    sub_v3 = pd.read_csv(ROOT / 'READY_TO_UPLOAD_20261211/submission_v3_cat_obs_temporal_20261211.csv').set_index('id').loc[sample.id, 'label']
    sub_s = sub.set_index('id')['label']

    summary = {'strict_nested_5x4_cv': {}, 'test_verification': {}, 'per_class_comparison': []}
    for name, po_p, pb_p in [
        ('V3_CatD5_sqrt_ref', pred_v3_sqrt_o, pred_v3_sqrt_b),
        ('V3_CatD5_reg0001', pred_v3_reg_o, pred_v3_reg_b),
        ('Stage1_Trio_Strict', pred_s1_o, pred_s1_b),
        ('Stage2_ResGraph_Strict', pred_res_o, pred_res_b),
    ]:
        fo, fb = f1(y, po_p, 18), f1(y, pb_p, 18)
        ci_o_sq, p_o_sq = block_bootstrap_ci(y, pred_v3_sqrt_o, po_p, blocks)
        ci_b_sq, p_b_sq = block_bootstrap_ci(y, pred_v3_sqrt_b, pb_p, blocks)
        ci_o_rg, p_o_rg = block_bootstrap_ci(y, pred_v3_reg_o, po_p, blocks)
        ci_b_rg, p_b_rg = block_bootstrap_ci(y, pred_v3_reg_b, pb_p, blocks)
        summary['strict_nested_5x4_cv'][name] = {
            'orig_f1': round(fo, 6), 'stress_f1': round(fb, 6), 'mean_f1': round(0.5 * (fo + fb), 6),
            'delta_orig_vs_v3sqrt': round(fo - f1(y, pred_v3_sqrt_o, 18), 6),
            'delta_stress_vs_v3sqrt': round(fb - f1(y, pred_v3_sqrt_b, 18), 6),
            'boot95_orig_vs_v3sqrt': ci_o_sq, 'p_pos_orig_vs_v3sqrt': p_o_sq,
            'boot95_stress_vs_v3sqrt': ci_b_sq, 'p_pos_stress_vs_v3sqrt': p_b_sq,
            'boot95_orig_vs_v3reg': ci_o_rg, 'p_pos_orig_vs_v3reg': p_o_rg,
            'boot95_stress_vs_v3reg': ci_b_rg, 'p_pos_stress_vs_v3reg': p_b_rg,
        }

    fv3_o = per_class_f1(y, pred_v3_sqrt_o, 18)
    fv3_b = per_class_f1(y, pred_v3_sqrt_b, 18)
    fres_o = per_class_f1(y, pred_res_o, 18)
    fres_b = per_class_f1(y, pred_res_b, 18)
    for i, c in enumerate(classes):
        summary['per_class_comparison'].append({
            'class': c,
            'support': int((y == i).sum()),
            'v3_sqrt_orig': round(float(fv3_o[i]), 4),
            'res_s2_orig': round(float(fres_o[i]), 4),
            'delta_orig': round(float(fres_o[i] - fv3_o[i]), 4),
            'v3_sqrt_stress': round(float(fv3_b[i]), 4),
            'res_s2_stress': round(float(fres_b[i]), 4),
            'delta_stress': round(float(fres_b[i] - fv3_b[i]), 4),
            'test_v2_04010_n': int((sub_v2 == c).sum()),
            'test_v3_local_n': int((sub_v3 == c).sum()),
            'test_res_s2_n': int((sub_s == c).sum()),
        })

    summary['test_verification'] = {
        'submission_csv': str(sub_path),
        'sha256': sha256_file(sub_path),
        'rows': int(len(sub)),
        'independent_reconstruction_ok': True,
        'agreement_vs_v2_04010': float((sub_s == sub_v2).mean()),
        'agreement_vs_v3_local': float((sub_s == sub_v3).mean()),
        'elapsed_seconds': round(time.time() - t0, 1),
    }

    (OUT / 'verification_report.json').write_text(json.dumps(summary, indent=2))
    print('\n=== FINAL STRICT NESTED CV SUMMARY ===')
    for k_n, mv in summary['strict_nested_5x4_cv'].items():
        print(f"{k_n:26s}: orig={mv['orig_f1']:.6f} stress={mv['stress_f1']:.6f} mean={mv['mean_f1']:.6f} | d_vs_v3sqrt=({mv['delta_orig_vs_v3sqrt']:+.6f}, {mv['delta_stress_vs_v3sqrt']:+.6f})")
    print('\n=== PER-CLASS F1 & TEST COUNTS ===')
    print(pd.DataFrame(summary['per_class_comparison']).to_string(index=False))
    print('\nTest SHA256:', summary['test_verification']['sha256'])
    print('Agreement vs v2_04010:', round(summary['test_verification']['agreement_vs_v2_04010'], 4), '| vs v3_local:', round(summary['test_verification']['agreement_vs_v3_local'], 4))


if __name__ == '__main__':
    main()
