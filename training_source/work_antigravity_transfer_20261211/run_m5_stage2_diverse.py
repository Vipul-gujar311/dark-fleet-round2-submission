"""Diverse Stage-2 Residual Ensemble (LightGBM-v2 + CatBoost-Residual) on M5_seastd
with targeted physical-unit recovery features for drifting_breakdown,
unlicensed_fishing, research_survey, and gps_spoofing under strict 5x4 nested CV.
"""
import gc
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
from catboost import CatBoostClassifier, Pool

from evaluate_team_blends import f1, predict, probabilities, rule_vector
from finalize_candidate_20261211 import rules_from_track
from run_domain_shift_ablation import BUNDLE, DATA, OBS, WORK
from run_stage1_diverse import EG_DIR, load_rich_matrix
from run_stage2_nested_cv import block_bootstrap_ci, build_edge_index, extract_ctx, geo, r_obs
from run_stage2_residual_ablation import make_partner_residual_matrix
from run_stationary_specialist import fast_fit_weights_reg
from test_m5_seastd_fold0 import apply_m5_source, apply_m5_target
from train_catboost_extension import RAW_CLASSES

S1M5 = WORK / 'stage1_m5_5fold'
S2M5 = WORK / 'final_m5_candidates_20261211'
OUT = WORK / 'stage2_m5_diverse'
OUT.mkdir(parents=True, exist_ok=True)


def extract_recovery_feats(df_raw, side_df):
    cols = [
        'st_drift_speed_ratio', 'st_drift_resid_kn', 'st_sog_half1_med', 'st_sog_half2_med',
        't3_grid_straight_leg_median_h', 't3_grid_opposite_leg_pair_share',
        'p4_position_noise_cruise30_rel', 'p4_error60_burst_peak_ratio',
    ]
    out = pd.DataFrame(index=df_raw.index)
    for c in cols:
        if c in df_raw.columns:
            out[f'raw_{c}'] = df_raw[c].to_numpy(dtype=np.float32)
    s_sub = side_df.reindex(df_raw.index)
    f_lic = df_raw['f_lic'].to_numpy(dtype=np.float32) if 'f_lic' in df_raw.columns else np.zeros(len(df_raw), np.float32)
    lic_val = s_sub['lic_n_valid_track'].fillna(0).to_numpy(dtype=np.float32)
    lic_n = s_sub['lic_n'].fillna(0).to_numpy(dtype=np.float32)
    out['raw_lic_unlic_mismatch'] = (f_lic * (lic_val == 0)).astype(np.float32)
    out['raw_lic_no_lic_in_sec'] = (f_lic * (lic_n == 0)).astype(np.float32)
    return out


def softmax_rows(x):
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return (e / e.sum(1, keepdims=True)).astype(np.float32)


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())

    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')
    side_full = pd.read_parquet(BUNDLE / 'features' / 'side_v1.parquet').set_index('ship_id')
    vt_all = side_full['vessel_type']

    eg_as = pd.read_parquet(EG_DIR / 'as_static_eg.parquet')
    xo_rich = load_rich_matrix('train', obs_view=None, eg_df=eg_as).copy()
    xa_rich = load_rich_matrix('train', obs_view='a', eg_df=eg_as).loc[xo_rich.index].copy()
    xb_rich = load_rich_matrix('train', obs_view='b', eg_df=eg_as).loc[xo_rich.index].copy()
    ids = xo_rich.index.to_numpy(dtype=str)

    reg = labels.join(folds, validate='one_to_one').loc[ids]
    y = reg['label'].map(lab2idx).to_numpy(dtype=int)
    sp = reg['spatial'].to_numpy(dtype=int)
    blocks = reg['block'].to_numpy(str)

    ef_tr = pd.read_csv(BUNDLE / 'evidence_flags_train.csv').set_index('ship_id').loc[ids]
    ro = rule_vector(ef_tr, classes, cfg['rule_order_last_wins'])
    vt_tr = vt_all.loc[ids].astype(str).to_numpy()
    ra = r_obs(OBS / 'train_observation_a.parquet', vt_tr, ids, lab2idx)
    rb = r_obs(OBS / 'train_observation_b.parquet', vt_tr, ids, lab2idx)

    rec_o = extract_recovery_feats(xo_rich, side_full)
    rec_a = extract_recovery_feats(xa_rich, side_full)
    rec_b = extract_recovery_feats(xb_rich, side_full)

    ctx_by_fold = {}
    for k in range(5):
        in_m = sp != k
        xo_k, xa_k, xb_k = apply_m5_source(xo_rich, xa_rich, xb_rich, in_m)
        ctx_by_fold[k] = (
            pd.concat([extract_ctx(xo_k), rec_o], axis=1),
            pd.concat([extract_ctx(xa_k), rec_a], axis=1),
            pd.concat([extract_ctx(xb_k), rec_b], axis=1),
        )
        del xo_k, xa_k, xb_k
    del xo_rich, xa_rich, xb_rich
    gc.collect()

    outer = {}
    for mname, pdir in [('cat', S1M5 / 'cat_d5_m5'), ('lgb', S1M5 / 'lgb_m5'), ('et', S1M5 / 'et_m5')]:
        outer[mname] = {}
        for v, stem in [('o', 'oof'), ('a', 'oof_observation_a'), ('b', 'oof_observation_b')]:
            _, outer[mname][v] = probabilities(pdir / f'{stem}_probabilities.csv', classes, ids)

    z_l4 = np.load(S1M5 / 'lgb4_m5_specialist.npz')
    l4_ord = pd.Index(z_l4['ids'].astype(str)).get_indexer(ids)
    outer_l4 = {'o': z_l4['l4_o'][l4_ord], 'a': z_l4['l4_a'][l4_ord], 'b': z_l4['l4_b'][l4_ord]}
    edge_as = build_edge_index(EG_DIR / 'as_edges.parquet', ids)
    in_m5_dir = S1M5 / 'nested_inner_oof_m5'
    mlist, mws = ['cat', 'lgb', 'et'], [0.50, 0.35, 0.15]

    lgb_v2_params = {
        'objective': 'multiclass', 'num_class': 18, 'learning_rate': 0.03, 'num_leaves': 23,
        'min_data_in_leaf': 120, 'lambda_l2': 25.0, 'feature_fraction': 0.70,
        'bagging_fraction': 0.85, 'bagging_freq': 1, 'verbosity': -1,
        'num_threads': 8, 'seed': 20261600,
    }
    cat_s2_params = {
        'iterations': 220, 'depth': 5, 'learning_rate': 0.06, 'l2_leaf_reg': 12,
        'loss_function': 'MultiClass', 'random_seed': 20261600, 'thread_count': 8,
        'verbose': 0, 'allow_writing_files': False, 'random_strength': 1,
        'border_count': 64,
    }

    oof_lgb_o = np.zeros((len(y), 18), np.float32); oof_lgb_a = np.zeros_like(oof_lgb_o); oof_lgb_b = np.zeros_like(oof_lgb_o)
    oof_cat_o = np.zeros((len(y), 18), np.float32); oof_cat_a = np.zeros_like(oof_cat_o); oof_cat_b = np.zeros_like(oof_cat_o)
    cat_cols_s2 = ['vessel_type']

    for k in range(5):
        ft0 = time.time()
        in_m, va_m = sp != k, sp == k
        zin = np.load(in_m5_dir / f'outer_fold_{k}_inner_oof.npz')
        s1_k, l4_k = {}, {}
        for v in ('o', 'a', 'b'):
            s1_in = geo([zin[f'{m}_{v}'] for m in mlist], mws)
            s1_out = geo([outer[m][v] for m in mlist], mws)
            s1_k[v] = np.where(in_m[:, None], s1_in, s1_out)
            l4_k[v] = np.where(in_m[:, None], zin[f'l4_{v}'], outer_l4[v])

        ctx_o, ctx_a, ctx_b = ctx_by_fold[k]
        X2_o = make_partner_residual_matrix(s1_k['o'], l4_k['o'], ro, ctx_o, edge_as, classes)
        X2_a = make_partner_residual_matrix(s1_k['a'], l4_k['a'], ra, ctx_a, edge_as, classes)
        X2_b = make_partner_residual_matrix(s1_k['b'], l4_k['b'], rb, ctx_b, edge_as, classes)

        init_o = np.log(np.clip(s1_k['o'], 1e-6, 1.0))
        init_a = np.log(np.clip(s1_k['a'], 1e-6, 1.0))
        init_b = np.log(np.clip(s1_k['b'], 1e-6, 1.0))

        xx_f = pd.concat([X2_o.iloc[in_m], X2_a.iloc[in_m], X2_b.iloc[in_m]], axis=0)
        yy_f = np.tile(y[in_m], 3)
        init_f = np.vstack([init_o[in_m], init_a[in_m], init_b[in_m]])
        cnt_f = np.bincount(y[in_m], minlength=18)
        cw_f = (cnt_f.max() / np.maximum(1, cnt_f)) ** 0.5
        w_f = (cw_f[yy_f] / 3.0).astype(np.float32)

        # 1. Stage-2 LGB v2
        m_lgb = lgb.train(lgb_v2_params, lgb.Dataset(xx_f, label=yy_f, weight=w_f, init_score=init_f.ravel(order='F')), num_boost_round=160)
        m_lgb.save_model(str(OUT / f'lgb_s2_v2_fold_{k}.txt'))
        for arr_out, X2_v, init_v in [(oof_lgb_o, X2_o, init_o), (oof_lgb_a, X2_a, init_a), (oof_lgb_b, X2_b, init_b)]:
            arr_out[va_m] = softmax_rows(m_lgb.predict(X2_v.iloc[va_m], raw_score=True) + init_v[va_m])
        del m_lgb

        # 2. Stage-2 CatBoost Residual (with baseline=init_score)
        xx_c = xx_f.copy()
        for c in cat_cols_s2:
            xx_c[c] = xx_c[c].astype(str)
        m_cat = CatBoostClassifier(**cat_s2_params)
        m_cat.fit(Pool(xx_c, yy_f, cat_features=cat_cols_s2, weight=w_f, baseline=init_f))
        m_cat.save_model(str(OUT / f'cat_s2_fold_{k}.cbm'))
        for arr_out, X2_v, init_v in [(oof_cat_o, X2_o, init_o), (oof_cat_a, X2_a, init_a), (oof_cat_b, X2_b, init_b)]:
            xv = X2_v.iloc[va_m].copy()
            for c in cat_cols_s2:
                xv[c] = xv[c].astype(str)
            raw_m = m_cat.predict(Pool(xv, cat_features=cat_cols_s2, baseline=init_v[va_m]), prediction_type='RawFormulaVal')
            arr_out[va_m] = softmax_rows(raw_m)
        del xx_f, xx_c, X2_o, X2_a, X2_b, m_cat
        gc.collect()
        print(f'Diverse S2 fold {k} done in {time.time()-ft0:.1f}s | LGBv2_arg={f1(y[va_m], oof_lgb_o[va_m].argmax(1), 18):.4f} CatS2_arg={f1(y[va_m], oof_cat_o[va_m].argmax(1), 18):.4f}', flush=True)

    pd.DataFrame(oof_lgb_o, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'lgb_s2_v2_oof.csv')
    pd.DataFrame(oof_lgb_a, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'lgb_s2_v2_oof_a.csv')
    pd.DataFrame(oof_lgb_b, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'lgb_s2_v2_oof_b.csv')
    pd.DataFrame(oof_cat_o, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'cat_s2_oof.csv')
    pd.DataFrame(oof_cat_a, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'cat_s2_oof_a.csv')
    pd.DataFrame(oof_cat_b, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'cat_s2_oof_b.csv')

    _, res_o = probabilities(S2M5 / 'm5_res_oof_original_probabilities.csv', classes, ids)
    _, res_a = probabilities(S2M5 / 'm5_res_oof_obs_a_probabilities.csv', classes, ids)
    _, res_b = probabilities(S2M5 / 'm5_res_oof_stress_b_probabilities.csv', classes, ids)

    for name, ps, ws in [
        ('ResS2_M5_orig', [res_o], [1.0]),
        ('LGB_S2_v2', [oof_lgb_o], [1.0]),
        ('Cat_S2', [oof_cat_o], [1.0]),
        ('50ResM5_50CatS2', [res_o, oof_cat_o], [0.5, 0.5]),
        ('40ResM5_30LGBv2_30CatS2', [res_o, oof_lgb_o, oof_cat_o], [0.4, 0.3, 0.3]),
        ('35LGBv2_65CatS2', [oof_lgb_o, oof_cat_o], [0.35, 0.65]),
    ]:
        po = geo(ps, ws)
        pa = geo([res_a if p is res_o else (oof_lgb_a if p is oof_lgb_o else oof_cat_a) for p in ps], ws)
        pb = geo([res_b if p is res_o else (oof_lgb_b if p is oof_lgb_o else oof_cat_b) for p in ps], ws)
        p_o, p_b = np.zeros(len(y), int), np.zeros(len(y), int)
        for k in range(5):
            tr, va = sp != k, sp == k
            wk = fast_fit_weights_reg(np.tile(y[tr], 3), np.vstack([po[tr], pa[tr], pb[tr]]), np.r_[ro[tr], ra[tr], rb[tr]], reg=0.0005)
            p_o[va] = predict(po[va], wk, ro[va])
            p_b[va] = predict(pb[va], wk, rb[va])
        fo, fb = f1(y, p_o, 18), f1(y, p_b, 18)
        print(f'{name:25s} | orig={fo:.6f} stress={fb:.6f} mean={0.5*(fo+fb):.6f}', flush=True)

    print(f'DONE Diverse S2 in {time.time()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
