"""Build label-free encounter-mechanics features and train 3 diverse Stage-1 models
across the 5 spatial folds (ExtraTrees, LightGBM-M3, CatBoost-D6).

Each model saves fold-level caches and full OOF (orig, a, b) + test (mix, raw)
probabilities with explicit ship_id and official 18-class order.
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
from sklearn.ensemble import ExtraTreesClassifier

from evaluate_team_blends import f1, predict, probabilities, rule_vector
from run_domain_shift_ablation import (
    BUNDLE, DATA, OBS, RANK_CADENCE, RANK_ENC, RANK_ENV, SEA_COORD_DROP, WORK,
    load_v3_float32, rank_transform_col,
)
from run_stationary_specialist import fast_fit_weights_reg
from train_catboost_extension import CATS

OUT = WORK / 'stage1_diverse_5fold'
OUT.mkdir(parents=True, exist_ok=True)
P4_DIR = ROOT / 'artifacts' / 'physical_v4_features'
ST_DIR = WORK / 'stationary_features'
TM_DIR = WORK / 'target_mech_features'
EG_DIR = WORK / 'encounter_graph'
RANK_COLS = RANK_ENV + RANK_CADENCE + RANK_ENC


def build_eg_static(edges_path, track_paths, side_path, out_path):
    if out_path.exists():
        return pd.read_parquet(out_path)
    edges = pd.read_parquet(edges_path)
    # Partner covariates from track + side (label-free)
    tr_df = pd.concat([
        pd.read_parquet(p, columns=['ship_id', 'n_draught_changes', 'n_dim_changes', 'n_jumps', 'f_nav2', 'sog_med', 'dur_h'])
        for p in track_paths
    ], ignore_index=True).set_index('ship_id')
    side_df = pd.read_parquet(side_path, columns=['ship_id', 'vessel_type', 'length_n', 'has_imo']).set_index('ship_id')
    cov = tr_df.join(side_df, how='left')

    # Aggregate ship-level edge stats + top-1 strongest encounter mechanics
    edges = edges.sort_values(['ship_a', 'weight'], ascending=[True, False])
    top1 = edges.drop_duplicates('ship_a').set_index('ship_a')
    deg = edges.groupby('ship_a').agg(
        eg_n_edges5=('ship_b', 'size'),
        eg_n_edges2=('n_slots_2km', lambda s: int((s > 0).sum())),
        eg_sum_weight=('weight', 'sum'),
    )
    res = pd.DataFrame(index=cov.index)
    res['eg_n_edges5'] = deg['eg_n_edges5'].reindex(res.index).fillna(0).astype(np.float32)
    res['eg_n_edges2'] = deg['eg_n_edges2'].reindex(res.index).fillna(0).astype(np.float32)
    res['eg_sum_weight'] = deg['eg_sum_weight'].reindex(res.index).fillna(0).astype(np.float32)

    for col in ['n_slots_5km', 'n_slots_2km', 'n_slots_1km', 'n_slots_05km', 'min_dist_km', 'mean_dist_km', 'mean_dsog', 'span_h', 'weight']:
        res[f'eg_top1_{col}'] = top1[col].reindex(res.index).astype(np.float32)
    res['eg_top1_both_slow_share'] = (top1['both_slow_slots'] / np.maximum(1, top1['n_slots_5km'])).reindex(res.index).astype(np.float32)
    res['eg_top1_asym_share'] = (top1['asym_speed_slots'] / np.maximum(1, top1['n_slots_5km'])).reindex(res.index).astype(np.float32)

    partners = top1['ship_b'].reindex(res.index)
    valid_p = partners.notna()
    p_cov = cov.reindex(partners[valid_p].to_numpy())
    p_cov.index = partners.index[valid_p]
    for c in ['n_draught_changes', 'n_dim_changes', 'n_jumps', 'f_nav2', 'sog_med', 'length_n', 'has_imo']:
        res[f'eg_p1_{c}'] = p_cov[c].reindex(res.index).astype(np.float32)

    res.index.name = 'ship_id'
    res.to_parquet(out_path)
    print(f'Built {out_path.name}: {res.shape}', flush=True)
    return res


def load_rich_matrix(split, variant='', obs_view=None, eg_df=None):
    x = load_v3_float32(split, variant=variant, obs_view=obs_view)
    stem = f'train_observation_{obs_view}_features' if (split == 'train' and obs_view in ('a', 'b')) else f'{split}_features'
    for d in [P4_DIR, ST_DIR, TM_DIR]:
        extra = pd.read_parquet(d / f'{stem}.parquet')
        if 'ship_id' in extra.columns:
            extra = extra.set_index('ship_id')
        extra = extra.loc[x.index]
        for c in extra.columns:
            x[c] = pd.to_numeric(extra[c], errors='coerce').astype(np.float32).replace([np.inf, -np.inf], np.nan)
    if eg_df is not None:
        eg_sub = eg_df.loc[x.index]
        for c in eg_sub.columns:
            x[c] = pd.to_numeric(eg_sub[c], errors='coerce').astype(np.float32).replace([np.inf, -np.inf], np.nan)
    return x


def prep_m3(xo, xa, xb, tr_mask):
    drops = [c for c in SEA_COORD_DROP if c in xo.columns]
    xo, xa, xb = xo.drop(columns=drops), xa.drop(columns=drops), xb.drop(columns=drops)
    for c in RANK_COLS + ['eg_n_edges5', 'eg_n_edges2', 'eg_sum_weight']:
        if c in xo.columns:
            xo[c] = rank_transform_col(xo[c].to_numpy()[tr_mask], xo[c].to_numpy())
            xa[c] = rank_transform_col(xa[c].to_numpy()[tr_mask], xa[c].to_numpy())
            xb[c] = rank_transform_col(xb[c].to_numpy()[tr_mask], xb[c].to_numpy())
    return xo, xa, xb


def prep_m3_target(df_t, df_u):
    df_t, df_u = df_t.copy(), df_u.copy()
    if 'enc_best_plen' in df_t:
        df_t['enc_best_plen'] = (df_t['enc_best_plen'] / 0.80).astype(np.float32)
        df_u['enc_best_plen'] = (df_u['enc_best_plen'] / 0.80).astype(np.float32)
    drops = [c for c in SEA_COORD_DROP if c in df_t.columns]
    df_t, df_u = df_t.drop(columns=drops), df_u.drop(columns=drops)
    for c in RANK_COLS + ['eg_n_edges5', 'eg_n_edges2', 'eg_sum_weight']:
        if c in df_t.columns:
            df_t[c] = rank_transform_col(df_u[c].to_numpy(), df_t[c].to_numpy())
    return df_t


def save_model_outputs(mdir, ids, tids, classes, po, pa, pb, ptm, ptr):
    mdir.mkdir(parents=True, exist_ok=True)
    for name, p in [('oof', po), ('oof_observation_a', pa), ('oof_observation_b', pb)]:
        pd.DataFrame(p, index=ids, columns=classes).rename_axis('ship_id').to_csv(mdir / f'{name}_probabilities.csv')
    for name, p in [('test_mix', ptm), ('test_raw', ptr)]:
        pd.DataFrame(p, index=tids, columns=classes).rename_axis('ship_id').to_csv(mdir / f'{name}_probabilities.csv')


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())

    print('1. Building static encounter-mechanics features...', flush=True)
    eg_as = build_eg_static(
        EG_DIR / 'as_edges.parquet',
        [BUNDLE / 'features' / 'track_v1_train.parquet'],
        BUNDLE / 'features' / 'side_v1.parquet',
        EG_DIR / 'as_static_eg.parquet',
    )
    eg_bb = build_eg_static(
        EG_DIR / 'bb_edges.parquet',
        [BUNDLE / 'features' / 'track_v1_test_mix.parquet', BUNDLE / 'features' / 'track_v1_unlabelled_mix.parquet'],
        BUNDLE / 'features' / 'side_v1.parquet',
        EG_DIR / 'bb_static_eg.parquet',
    )

    print('2. Loading rich 400+ feature matrices...', flush=True)
    xo_base = load_rich_matrix('train', obs_view=None, eg_df=eg_as)
    xa_base = load_rich_matrix('train', obs_view='a', eg_df=eg_as).loc[xo_base.index]
    xb_base = load_rich_matrix('train', obs_view='b', eg_df=eg_as).loc[xo_base.index]

    te_mix_v3 = load_rich_matrix('test', variant='_mix', eg_df=eg_bb)[xo_base.columns]
    te_raw_v3 = load_rich_matrix('test', variant='_raw', eg_df=eg_bb).loc[te_mix_v3.index, xo_base.columns]
    un_mix_v3 = load_rich_matrix('unlabelled', variant='_mix', eg_df=eg_bb)[xo_base.columns]
    un_raw_v3 = load_rich_matrix('unlabelled', variant='_raw', eg_df=eg_bb)[xo_base.columns]

    te_mix_m3 = prep_m3_target(te_mix_v3, un_mix_v3)
    te_raw_m3 = prep_m3_target(te_raw_v3, un_raw_v3)
    del un_mix_v3, un_raw_v3
    gc.collect()

    ids = xo_base.index.to_numpy(dtype=str)
    tids = te_mix_v3.index.to_numpy(dtype=str)
    reg = labels.join(folds, validate='one_to_one').loc[ids]
    y = reg['label'].map(lab2idx).to_numpy(dtype=int)
    sp = reg['spatial'].to_numpy(dtype=int)

    cats = [c for c in CATS if c in xo_base.columns]

    # ---- Model A: ExtraTrees (M3 + rich physics/eg) ----
    et_dir = OUT / 'et_v5'
    et_dir.mkdir(exist_ok=True)
    po_et = np.zeros((len(y), 18), dtype=np.float32)
    pa_et = np.zeros_like(po_et); pb_et = np.zeros_like(po_et)
    ptm_et = np.zeros((len(tids), 18), dtype=np.float32); ptr_et = np.zeros_like(ptm_et)
    for k in range(5):
        fc = et_dir / f'fold_{k}.npz'
        tr_m, va_m = sp != k, sp == k
        if fc.exists():
            z = np.load(fc)
            po_et[va_m], pa_et[va_m], pb_et[va_m] = z['o'], z['a'], z['b']
            ptm_et += z['tm'] / 5.0; ptr_et += z['tr'] / 5.0
            print(f'Cached ET fold {k}', flush=True)
            continue
        ft0 = time.time()
        xo, xa, xb = prep_m3(xo_base, xa_base, xb_base, tr_m)
        tm, tr_df = te_mix_m3.copy(), te_raw_m3.copy()
        num_c = [c for c in xo.columns if c not in cats]
        # Simple median fill for ExtraTrees + integer-encoded cats (UNK -> -1)
        meds = xo.loc[tr_m, num_c].median().fillna(0.0)
        vocabs = {c: {v: i for i, v in enumerate(sorted(set(xo.loc[tr_m, c].astype(str))))} for c in cats}
        def to_np(df):
            a = df[num_c].fillna(meds).to_numpy(dtype=np.float32)
            cc = np.column_stack([df[c].astype(str).map(vocabs[c]).fillna(-1).to_numpy(dtype=np.float32) for c in cats])
            return np.hstack([a, cc])
        Xtr = np.vstack([to_np(xo.loc[tr_m]), to_np(xa.loc[tr_m]), to_np(xb.loc[tr_m])])
        yy = np.tile(y[tr_m], 3)
        cnt = np.bincount(y[tr_m], minlength=18)
        cw = (cnt.max() / np.maximum(1, cnt)) ** 0.5
        clf = ExtraTreesClassifier(
            n_estimators=400, max_features=0.15, min_samples_leaf=4,
            n_jobs=8, random_state=20261211 + k,
        )
        clf.fit(Xtr, yy, sample_weight=cw[yy] / 3.0)
        eo = clf.predict_proba(to_np(xo.loc[va_m])).astype(np.float32)
        ea = clf.predict_proba(to_np(xa.loc[va_m])).astype(np.float32)
        eb = clf.predict_proba(to_np(xb.loc[va_m])).astype(np.float32)
        etm = clf.predict_proba(to_np(tm)).astype(np.float32)
        etr = clf.predict_proba(to_np(tr_df)).astype(np.float32)
        np.savez_compressed(fc, o=eo, a=ea, b=eb, tm=etm, tr=etr)
        po_et[va_m], pa_et[va_m], pb_et[va_m] = eo, ea, eb
        ptm_et += etm / 5.0; ptr_et += etr / 5.0
        print(f'Trained ET fold {k} in {time.time()-ft0:.1f}s | orig_arg={f1(y[va_m], eo.argmax(1), 18):.4f}', flush=True)
        del xo, xa, xb, tm, tr_df, Xtr, clf
        gc.collect()
    save_model_outputs(et_dir, ids, tids, classes, po_et, pa_et, pb_et, ptm_et, ptr_et)

    # ---- Model B: LightGBM (M3 + rich physics/eg) ----
    lgb_dir = OUT / 'lgb_v5'
    lgb_dir.mkdir(exist_ok=True)
    po_lgb = np.zeros((len(y), 18), dtype=np.float32)
    pa_lgb = np.zeros_like(po_lgb); pb_lgb = np.zeros_like(po_lgb)
    ptm_lgb = np.zeros((len(tids), 18), dtype=np.float32); ptr_lgb = np.zeros_like(ptm_lgb)
    lgb_params = {
        'objective': 'multiclass', 'num_class': 18, 'learning_rate': 0.04, 'num_leaves': 47,
        'min_data_in_leaf': 90, 'lambda_l2': 6, 'feature_fraction': 0.70,
        'bagging_fraction': 0.85, 'bagging_freq': 1, 'verbosity': -1,
        'num_threads': 8, 'seed': 20261211,
    }
    for k in range(5):
        fc = lgb_dir / f'fold_{k}.npz'
        tr_m, va_m = sp != k, sp == k
        if fc.exists():
            z = np.load(fc)
            po_lgb[va_m], pa_lgb[va_m], pb_lgb[va_m] = z['o'], z['a'], z['b']
            ptm_lgb += z['tm'] / 5.0; ptr_lgb += z['tr'] / 5.0
            print(f'Cached LGB fold {k}', flush=True)
            continue
        ft0 = time.time()
        xo, xa, xb = prep_m3(xo_base, xa_base, xb_base, tr_m)
        tm, tr_df = te_mix_m3.copy(), te_raw_m3.copy()
        for c in cats:
            levels = sorted(set(xo[c].astype(str)) | set(xa[c].astype(str)) | set(xb[c].astype(str)) | set(tm[c].astype(str)))
            for d in [xo, xa, xb, tm, tr_df]:
                d[c] = pd.Categorical(d[c].astype(str), categories=levels)
        xx = pd.concat([xo.loc[tr_m], xa.loc[tr_m], xb.loc[tr_m]], axis=0)
        yy = np.tile(y[tr_m], 3)
        cnt = np.bincount(y[tr_m], minlength=18)
        cw = (cnt.max() / np.maximum(1, cnt)) ** 0.5
        m = lgb.train(lgb_params, lgb.Dataset(xx, label=yy, weight=cw[yy] / 3.0), num_boost_round=450)
        m.save_model(str(lgb_dir / f'fold_{k}.txt'))
        lo = m.predict(xo.loc[va_m]).astype(np.float32)
        la = m.predict(xa.loc[va_m]).astype(np.float32)
        lb = m.predict(xb.loc[va_m]).astype(np.float32)
        ltm = m.predict(tm).astype(np.float32)
        ltr = m.predict(tr_df).astype(np.float32)
        np.savez_compressed(fc, o=lo, a=la, b=lb, tm=ltm, tr=ltr)
        po_lgb[va_m], pa_lgb[va_m], pb_lgb[va_m] = lo, la, lb
        ptm_lgb += ltm / 5.0; ptr_lgb += ltr / 5.0
        print(f'Trained LGB fold {k} in {time.time()-ft0:.1f}s | orig_arg={f1(y[va_m], lo.argmax(1), 18):.4f} stress_arg={f1(y[va_m], lb.argmax(1), 18):.4f}', flush=True)
        del xo, xa, xb, tm, tr_df, xx, m
        gc.collect()
    save_model_outputs(lgb_dir, ids, tids, classes, po_lgb, pa_lgb, pb_lgb, ptm_lgb, ptr_lgb)

    # ---- Model C: CatBoost Depth-6 (V3 + rich physics/eg, enc_best_plen scaled in BB) ----
    cat_dir = OUT / 'cat_d6_v5'
    cat_dir.mkdir(exist_ok=True)
    # Fix enc_best_plen in BB target for CatBoost_D6
    te_mix_c = te_mix_v3.copy()
    te_raw_c = te_raw_v3.copy()
    if 'enc_best_plen' in te_mix_c:
        te_mix_c['enc_best_plen'] = (te_mix_c['enc_best_plen'] / 0.80).astype(np.float32)
        te_raw_c['enc_best_plen'] = (te_raw_c['enc_best_plen'] / 0.80).astype(np.float32)
    for c in cats:
        te_mix_c[c] = te_mix_c[c].astype(str)
        te_raw_c[c] = te_raw_c[c].astype(str)
        xo_base[c] = xo_base[c].astype(str)
        xa_base[c] = xa_base[c].astype(str)
        xb_base[c] = xb_base[c].astype(str)
    del te_mix_v3, te_raw_v3
    gc.collect()

    po_cat = np.zeros((len(y), 18), dtype=np.float32)
    pa_cat = np.zeros_like(po_cat); pb_cat = np.zeros_like(po_cat)
    ptm_cat = np.zeros((len(tids), 18), dtype=np.float32); ptr_cat = np.zeros_like(ptm_cat)
    cat_params = {
        'iterations': 550, 'depth': 6, 'learning_rate': 0.065, 'l2_leaf_reg': 10,
        'loss_function': 'MultiClass', 'random_seed': 20261211, 'thread_count': 8,
        'verbose': 0, 'allow_writing_files': False, 'random_strength': 1,
        'bootstrap_type': 'Bayesian', 'bagging_temperature': 1,
        'one_hot_max_size': 255, 'border_count': 64,
    }
    mix_pool = Pool(te_mix_c, cat_features=cats)
    raw_pool = Pool(te_raw_c, cat_features=cats)
    for k in range(5):
        fc = cat_dir / f'fold_{k}.npz'
        tr_m, va_m = sp != k, sp == k
        if fc.exists():
            z = np.load(fc)
            po_cat[va_m], pa_cat[va_m], pb_cat[va_m] = z['o'], z['a'], z['b']
            ptm_cat += z['tm'] / 5.0; ptr_cat += z['tr'] / 5.0
            print(f'Cached CatD6 fold {k}', flush=True)
            continue
        ft0 = time.time()
        xx = pd.concat([xo_base.loc[tr_m], xa_base.loc[tr_m], xb_base.loc[tr_m]], axis=0)
        yy = np.tile(y[tr_m], 3)
        cnt = np.bincount(y[tr_m], minlength=18)
        cw = (cnt.max() / np.maximum(1, cnt)) ** 0.5
        m = CatBoostClassifier(**cat_params)
        m.fit(Pool(xx, yy, cat_features=cats, weight=cw[yy] / 3.0))
        m.save_model(str(cat_dir / f'fold_{k}.cbm'))
        co = m.predict_proba(Pool(xo_base.loc[va_m], cat_features=cats)).astype(np.float32)
        ca = m.predict_proba(Pool(xa_base.loc[va_m], cat_features=cats)).astype(np.float32)
        cb = m.predict_proba(Pool(xb_base.loc[va_m], cat_features=cats)).astype(np.float32)
        ctm = m.predict_proba(mix_pool).astype(np.float32)
        ctr = m.predict_proba(raw_pool).astype(np.float32)
        np.savez_compressed(fc, o=co, a=ca, b=cb, tm=ctm, tr=ctr)
        po_cat[va_m], pa_cat[va_m], pb_cat[va_m] = co, ca, cb
        ptm_cat += ctm / 5.0; ptr_cat += ctr / 5.0
        print(f'Trained CatD6 fold {k} in {time.time()-ft0:.1f}s | orig_arg={f1(y[va_m], co.argmax(1), 18):.4f} stress_arg={f1(y[va_m], cb.argmax(1), 18):.4f}', flush=True)
        del xx, m
        gc.collect()
    save_model_outputs(cat_dir, ids, tids, classes, po_cat, pa_cat, pb_cat, ptm_cat, ptr_cat)

    # ---- Evaluation under strict 5-fold spatial nested fit_weights_reg ----
    v3dir = ROOT / 'artifacts' / 'domain_v3_final' / 'cat_temporal_20261211'
    _, po_v3 = probabilities(v3dir / 'oof_probabilities.csv', classes, ids)
    _, pa_v3 = probabilities(v3dir / 'oof_observation_a_probabilities.csv', classes, ids)
    _, pb_v3 = probabilities(v3dir / 'oof_observation_b_probabilities.csv', classes, ids)

    ef = pd.read_csv(BUNDLE / 'evidence_flags_train.csv').set_index('ship_id').loc[ids]
    ro = rule_vector(ef, classes, cfg['rule_order_last_wins'])
    vt = pd.read_parquet(BUNDLE / 'features' / 'side_v1.parquet', columns=['ship_id', 'vessel_type']).set_index('ship_id').loc[ids, 'vessel_type'].astype(str).to_numpy()
    def r_obs(name):
        df = pd.read_parquet(OBS / f'train_observation_{name}.parquet', columns=['ship_id', 'n_dim_changes', 'n_jumps', 'n_draught_changes']).set_index('ship_id').loc[ids]
        dim, jump, dr = df['n_dim_changes'].fillna(0).to_numpy() > 0, df['n_jumps'].fillna(0).to_numpy() > 0, df['n_draught_changes'].fillna(0).to_numpy() > 0
        out = np.full(len(df), -1, dtype=int)
        for c, m in [('fuel_transfer', dr & ~dim & np.isin(vt, ['cargo', 'tanker', 'bunker'])),
                     ('catch_transshipment', dr & ~dim & np.isin(vt, ['fishing', 'reefer'])),
                     ('gps_spoofing', jump & ~dim), ('identity_swap', dim)]:
            out[m] = lab2idx[c]
        return out
    ra, rb = r_obs('a'), r_obs('b')

    def geo(ps, ws):
        out = np.zeros_like(ps[0], dtype=np.float64)
        for p, w in zip(ps, ws):
            out += w * np.log(np.clip(p, 1e-9, 1.0))
        out = np.exp(out)
        return out / out.sum(1, keepdims=True)

    candidates = [
        ('V3_CatD5', po_v3, pa_v3, pb_v3),
        ('ET_v5', po_et, pa_et, pb_et),
        ('LGB_v5', po_lgb, pa_lgb, pb_lgb),
        ('CatD6_v5', po_cat, pa_cat, pb_cat),
        ('Blend_50V3_50CatD6', geo([po_v3, po_cat], [.5, .5]), geo([pa_v3, pa_cat], [.5, .5]), geo([pb_v3, pb_cat], [.5, .5])),
        ('Blend_40V3_40CatD6_20LGB', geo([po_v3, po_cat, po_lgb], [.4, .4, .2]), geo([pa_v3, pa_cat, pa_lgb], [.4, .4, .2]), geo([pb_v3, pb_cat, pb_lgb], [.4, .4, .2])),
        ('Blend_35V3_40CatD6_15LGB_10ET', geo([po_v3, po_cat, po_lgb, po_et], [.35, .40, .15, .10]), geo([pa_v3, pa_cat, pa_lgb, pa_et], [.35, .40, .15, .10]), geo([pb_v3, pb_cat, pb_lgb, pb_et], [.35, .40, .15, .10])),
    ]

    rows = []
    for name, po, pa, pb in candidates:
        pred_o = np.zeros(len(y), dtype=int)
        pred_b = np.zeros(len(y), dtype=int)
        for k in range(5):
            tr, va = sp != k, sp == k
            w = fast_fit_weights_reg(np.tile(y[tr], 2), np.vstack([po[tr], pa[tr]]), np.r_[ro[tr], ra[tr]], reg=0.001)
            pred_o[va] = predict(po[va], w, ro[va])
            pred_b[va] = predict(pb[va], w, rb[va])
        fo, fb = f1(y, pred_o, 18), f1(y, pred_b, 18)
        row = {
            'name': name,
            'orig_argmax': round(f1(y, po.argmax(1), 18), 6),
            'stress_argmax': round(f1(y, pb.argmax(1), 18), 6),
            'orig_reg': round(fo, 6),
            'stress_reg': round(fb, 6),
            'mean_reg': round(0.5 * (fo + fb), 6),
        }
        rows.append(row)
        print('STAGE1_EVAL', json.dumps(row), flush=True)

    (OUT / 'summary.json').write_text(json.dumps({'candidates': rows, 'elapsed_seconds': round(time.time() - t0, 1)}, indent=2))
    print(f'DONE Stage-1 diverse in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
