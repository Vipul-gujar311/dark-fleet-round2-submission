"""Fold-0 check of M5_seastd (fixing shifted st_*/p4_*/gd_*/t3_*/eg_* columns +
eg_p1_length_n / 0.80 BB scaling) across CatD5, LGB, and fast ET.
"""
import gc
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
from sklearn.ensemble import ExtraTreesClassifier

from evaluate_team_blends import f1
from run_domain_shift_ablation import (
    BUNDLE, DATA, SEA_COORD_DROP, rank_transform_col,
)
from run_stage1_diverse import EG_DIR, load_rich_matrix
from test_m4_seastd_fold0 import M4_RANK_COLS, show_counts
from train_catboost_extension import CATS

M5_EXTRA_RANK = [
    'st_slow_net_disp_km', 'st_slow_speed_geom_kn', 'st_drift_speed_ratio',
    'st_drift_resid_kn', 'st_slow_rgyr_km', 'st_slow_hdg_cog_mis',
    'st_sog_half1_med', 'st_sog_half2_med', 'st_slow_dur_h', 'st_max_drop_1h',
    'gd_gap_dist_excess_km', 'gd_n_gap90m', 'gap2h_max_km',
    'p4_30m_coverage_share', 'p4_60m_coverage_share', 'p4_120m_coverage_share',
    'p4_telemetry_lag_gain_rel',
    'jump_step_max', 'jump_km_max', 'dim_len_mis_max',
    't3_grid_low_turnrate_mean_deg_per_h', 't3_tw_rel_accel_mean_per_h',
    't3_tw_rel_accel_q90_per_h', 't3_grid_cruise_run_median_h',
    't3_grid_cruise_run_max_share', 't3_grid_straight_leg_q90_h',
    't3_grid_straight_leg_max_h', 't3_grid_straight_leg_median_h',
    'turn_rate_p90', 'lat_std', 'dt_med',
    'enc_dmin', 'd_portcom_min', 'd_port_min',
    'eg_top1_mean_dsog', 'eg_top1_min_dist_km', 'eg_top1_mean_dist_km',
]
M5_RANK_COLS = list(dict.fromkeys(M4_RANK_COLS + M5_EXTRA_RANK))


def apply_m5_source(xo, xa, xb, tr_mask):
    drops = [c for c in SEA_COORD_DROP if c in xo.columns]
    xo_m, xa_m, xb_m = xo.drop(columns=drops), xa.drop(columns=drops), xb.drop(columns=drops)
    for c in M5_RANK_COLS:
        if c in xo_m.columns:
            ref = xo_m[c].to_numpy()[tr_mask]
            xo_m[c] = rank_transform_col(ref, xo_m[c].to_numpy())
            xa_m[c] = rank_transform_col(ref, xa_m[c].to_numpy())
            xb_m[c] = rank_transform_col(ref, xb_m[c].to_numpy())
    return xo_m, xa_m, xb_m


def apply_m5_target(df_t, df_u):
    df_t, df_u = df_t.copy(), df_u.copy()
    for col in ('enc_best_plen', 'eg_p1_length_n'):
        if col in df_t.columns:
            df_t[col] = (df_t[col] / 0.80).astype(np.float32)
            df_u[col] = (df_u[col] / 0.80).astype(np.float32)
    drops = [c for c in SEA_COORD_DROP if c in df_t.columns]
    df_t, df_u = df_t.drop(columns=drops), df_u.drop(columns=drops)
    for c in M5_RANK_COLS:
        if c in df_t.columns:
            df_t[c] = rank_transform_col(df_u[c].to_numpy(), df_t[c].to_numpy())
    return df_t


def geo(ps, ws):
    out = np.zeros_like(ps[0], dtype=np.float64)
    for p, w in zip(ps, ws):
        out += w * np.log(np.clip(p, 1e-9, 1.0))
    out = np.exp(out)
    return out / out.sum(1, keepdims=True)


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')

    eg_as = pd.read_parquet(EG_DIR / 'as_static_eg.parquet')
    eg_bb = pd.read_parquet(EG_DIR / 'bb_static_eg.parquet')
    xo_base = load_rich_matrix('train', obs_view=None, eg_df=eg_as)
    xa_base = load_rich_matrix('train', obs_view='a', eg_df=eg_as).loc[xo_base.index]
    xb_base = load_rich_matrix('train', obs_view='b', eg_df=eg_as).loc[xo_base.index]
    te_mix0 = load_rich_matrix('test', variant='_mix', eg_df=eg_bb)[xo_base.columns]
    un_mix0 = load_rich_matrix('unlabelled', variant='_mix', eg_df=eg_bb)[xo_base.columns]
    te_mix = apply_m5_target(te_mix0, un_mix0)
    del te_mix0, un_mix0
    gc.collect()

    reg = labels.join(folds, validate='one_to_one').loc[xo_base.index]
    y = reg['label'].map(lab2idx).to_numpy(dtype=int)
    sp = reg['spatial'].to_numpy(dtype=int)
    tr_m, va_m = sp != 0, sp == 0
    xo, xa, xb = apply_m5_source(xo_base, xa_base, xb_base, tr_m)
    cats = [c for c in CATS if c in xo.columns]
    yy = np.tile(y[tr_m], 3)
    cnt = np.bincount(y[tr_m], minlength=18)
    cw = (cnt.max() / np.maximum(1, cnt)) ** 0.5

    # 1. CatD5_M5
    t1 = time.time()
    xo_s, xa_s, xb_s, tm_s = xo.copy(), xa.copy(), xb.copy(), te_mix.copy()
    for c in cats:
        for d in (xo_s, xa_s, xb_s, tm_s):
            d[c] = d[c].astype(str)
    m_cat = CatBoostClassifier(
        iterations=450, depth=5, learning_rate=0.075, l2_leaf_reg=8,
        loss_function='MultiClass', random_seed=20261211, thread_count=8,
        verbose=0, allow_writing_files=False, random_strength=1,
        bootstrap_type='Bayesian', bagging_temperature=1,
        one_hot_max_size=255, border_count=64,
    )
    m_cat.fit(Pool(pd.concat([xo_s.loc[tr_m], xa_s.loc[tr_m], xb_s.loc[tr_m]]), yy, cat_features=cats, weight=cw[yy] / 3.0))
    co = m_cat.predict_proba(Pool(xo_s.loc[va_m], cat_features=cats))
    cb = m_cat.predict_proba(Pool(xb_s.loc[va_m], cat_features=cats))
    ctm = m_cat.predict_proba(Pool(tm_s, cat_features=cats))
    print(f'CatD5_M5 fold0: orig_arg={f1(y[va_m], co.argmax(1), 18):.4f} stress_arg={f1(y[va_m], cb.argmax(1), 18):.4f} ({time.time()-t1:.1f}s)', flush=True)
    show_counts('CatD5_M5', ctm, classes)
    del xo_s, xa_s, xb_s, tm_s, m_cat
    gc.collect()

    # 2. ET_M5 (fast max_features=0.15, min_samples_leaf=4)
    t2 = time.time()
    num_c = [c for c in xo.columns if c not in cats]
    meds = xo.loc[tr_m, num_c].median().fillna(0.0)
    vocabs = {c: {v: i for i, v in enumerate(sorted(set(xo.loc[tr_m, c].astype(str))))} for c in cats}
    def to_np(df):
        a = df[num_c].fillna(meds).to_numpy(dtype=np.float32)
        cc = np.column_stack([df[c].astype(str).map(vocabs[c]).fillna(-1).to_numpy(dtype=np.float32) for c in cats])
        return np.hstack([a, cc])
    clf_et = ExtraTreesClassifier(n_estimators=400, max_features=0.15, min_samples_leaf=4, n_jobs=8, random_state=20261211)
    clf_et.fit(np.vstack([to_np(xo.loc[tr_m]), to_np(xa.loc[tr_m]), to_np(xb.loc[tr_m])]), yy, sample_weight=cw[yy] / 3.0)
    eo = clf_et.predict_proba(to_np(xo.loc[va_m]))
    eb = clf_et.predict_proba(to_np(xb.loc[va_m]))
    etm = clf_et.predict_proba(to_np(te_mix))
    print(f'ET_M5    fold0: orig_arg={f1(y[va_m], eo.argmax(1), 18):.4f} stress_arg={f1(y[va_m], eb.argmax(1), 18):.4f} ({time.time()-t2:.1f}s)', flush=True)
    show_counts('ET_M5', etm, classes)
    del clf_et
    gc.collect()

    # 3. LGB_M5 (max_bin=127 for speed)
    t3 = time.time()
    tm_l = te_mix.copy()
    for c in cats:
        levels = sorted(set(xo[c].astype(str)) | set(xa[c].astype(str)) | set(xb[c].astype(str)) | set(tm_l[c].astype(str)))
        for d in (xo, xa, xb, tm_l):
            d[c] = pd.Categorical(d[c].astype(str), categories=levels)
    m_lgb = lgb.train(
        {'objective': 'multiclass', 'num_class': 18, 'learning_rate': 0.04, 'num_leaves': 47,
         'min_data_in_leaf': 90, 'lambda_l2': 6, 'feature_fraction': 0.60,
         'bagging_fraction': 0.85, 'bagging_freq': 1, 'max_bin': 127,
         'verbosity': -1, 'num_threads': 8, 'seed': 20261211},
        lgb.Dataset(pd.concat([xo.loc[tr_m], xa.loc[tr_m], xb.loc[tr_m]]), label=yy, weight=cw[yy] / 3.0),
        num_boost_round=450,
    )
    lo = m_lgb.predict(xo.loc[va_m])
    lb = m_lgb.predict(xb.loc[va_m])
    ltm = m_lgb.predict(tm_l)
    print(f'LGB_M5   fold0: orig_arg={f1(y[va_m], lo.argmax(1), 18):.4f} stress_arg={f1(y[va_m], lb.argmax(1), 18):.4f} ({time.time()-t3:.1f}s)', flush=True)
    show_counts('LGB_M5', ltm, classes)

    for label, ws in [('45C_35L_20E', [.45, .35, .20]), ('50C_35L_15E', [.50, .35, .15]), ('55C_45L', [.55, .45, .0])]:
        bo = geo([co, lo, eo], ws)
        bb = geo([cb, lb, eb], ws)
        btm = geo([ctm, ltm, etm], ws)
        print(f'{label:12s} fold0: orig_arg={f1(y[va_m], bo.argmax(1), 18):.4f} stress_arg={f1(y[va_m], bb.argmax(1), 18):.4f}', flush=True)
        show_counts(label, btm, classes)


if __name__ == '__main__':
    main()
