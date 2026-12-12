"""Generate genuine 5x4 leave-two-folds-out inner OOF for strict nested spatial CV.

Trains the 10 unordered pair exclusions (a, b) with 0 <= a < b <= 4 on
(spatial != a) & (spatial != b) for:
  - V3_CatD5 (293 features)
  - ET_v5 (M3 + 409 rich features)
  - LGB_v5 (M3 + 409 rich features)
  - LGB4_spec (4-way stationary specialist, M3 + p4 + st)

Saves per-pair caches and assembles outer_fold_{k}_inner_oof.npz for each k=0..4,
so NO outer-validation fold k labels ever enter inner OOF, Stage-2, blends, or calibration.
"""
import gc
import itertools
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

from run_domain_shift_ablation import (
    BUNDLE, DATA, RANK_CADENCE, RANK_ENC, RANK_ENV, SEA_COORD_DROP, WORK,
    load_v3_float32, rank_transform_col,
)
from run_stage1_diverse import EG_DIR, P4_DIR, ST_DIR, TM_DIR, load_rich_matrix
from train_catboost_extension import CATS

OUT = WORK / 'nested_inner_oof'
OUT.mkdir(parents=True, exist_ok=True)
RANK_COLS = RANK_ENV + RANK_CADENCE + RANK_ENC + ['eg_n_edges5', 'eg_n_edges2', 'eg_sum_weight']
FAM = ['at_anchor', 'rendezvous_wait', 'drifting_breakdown']


def prep_m3_mask(xo, xa, xb, tr_mask):
    drops = [c for c in SEA_COORD_DROP if c in xo.columns]
    xo_m, xa_m, xb_m = xo.drop(columns=drops), xa.drop(columns=drops), xb.drop(columns=drops)
    for c in RANK_COLS:
        if c in xo_m.columns:
            xo_m[c] = rank_transform_col(xo_m[c].to_numpy()[tr_mask], xo_m[c].to_numpy())
            xa_m[c] = rank_transform_col(xa_m[c].to_numpy()[tr_mask], xa_m[c].to_numpy())
            xb_m[c] = rank_transform_col(xb_m[c].to_numpy()[tr_mask], xb_m[c].to_numpy())
    return xo_m, xa_m, xb_m


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    fam_idx = [lab2idx[c] for c in FAM]
    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')

    print('Loading source matrices for 10 leave-pair-out inner models...', flush=True)
    eg_as = pd.read_parquet(EG_DIR / 'as_static_eg.parquet')
    xo_rich = load_rich_matrix('train', obs_view=None, eg_df=eg_as)
    xa_rich = load_rich_matrix('train', obs_view='a', eg_df=eg_as).loc[xo_rich.index]
    xb_rich = load_rich_matrix('train', obs_view='b', eg_df=eg_as).loc[xo_rich.index]

    # Exact 293 V3 column subset for V3_CatD5
    v3_cols = list(load_v3_float32('train', obs_view=None).columns)
    # Stationary specialist column subset (M3 + p4 + st)
    p4_cols = list(pd.read_parquet(P4_DIR / 'train_features.parquet').columns)
    st_cols = list(pd.read_parquet(ST_DIR / 'train_features.parquet').columns)
    spec_cols = [c for c in v3_cols if c not in SEA_COORD_DROP] + p4_cols + st_cols

    ids = xo_rich.index.to_numpy(dtype=str)
    reg = labels.join(folds, validate='one_to_one').loc[ids]
    y18 = reg['label'].map(lab2idx).to_numpy(dtype=int)
    sp = reg['spatial'].to_numpy(dtype=int)
    y4 = np.where(y18 == fam_idx[0], 0, np.where(y18 == fam_idx[1], 1, np.where(y18 == fam_idx[2], 2, 3)))

    cats = [c for c in CATS if c in xo_rich.columns]
    for d in (xo_rich, xa_rich, xb_rich):
        for c in cats:
            d[c] = d[c].astype(str)

    cat_params = {
        'iterations': 400, 'depth': 5, 'learning_rate': 0.075, 'l2_leaf_reg': 8,
        'loss_function': 'MultiClass', 'random_seed': 20261211, 'thread_count': 8,
        'verbose': 0, 'allow_writing_files': False, 'random_strength': 1,
        'bootstrap_type': 'Bayesian', 'bagging_temperature': 1,
        'one_hot_max_size': 255, 'border_count': 64,
    }
    lgb_params = {
        'objective': 'multiclass', 'num_class': 18, 'learning_rate': 0.04, 'num_leaves': 47,
        'min_data_in_leaf': 90, 'lambda_l2': 6, 'feature_fraction': 0.70,
        'bagging_fraction': 0.85, 'bagging_freq': 1, 'verbosity': -1,
        'num_threads': 8, 'seed': 20261211,
    }
    lgb4_params = {
        'objective': 'multiclass', 'num_class': 4, 'learning_rate': 0.04, 'num_leaves': 31,
        'min_data_in_leaf': 105, 'lambda_l2': 6, 'feature_fraction': 0.75,
        'bagging_fraction': 0.85, 'bagging_freq': 1, 'verbosity': -1,
        'num_threads': 8, 'seed': 20261211,
    }

    pairs = list(itertools.combinations(range(5), 2))
    for a, b in pairs:
        pair_path = OUT / f'pair_{a}_{b}.npz'
        if pair_path.exists():
            print(f'Cached pair ({a},{b})', flush=True)
            continue
        pt0 = time.time()
        tr_m = (sp != a) & (sp != b)
        va_a = sp == a
        va_b = sp == b
        yy18 = np.tile(y18[tr_m], 3)
        cnt18 = np.bincount(y18[tr_m], minlength=18)
        cw18 = (cnt18.max() / np.maximum(1, cnt18)) ** 0.5

        yy4 = np.tile(y4[tr_m], 3)
        cnt4 = np.bincount(y4[tr_m], minlength=4)
        cw4 = (cnt4.max() / np.maximum(1, cnt4)) ** 0.5

        # 1. V3_CatD5 (293 features, unmodified V3)
        xx_v3 = pd.concat([xo_rich.loc[tr_m, v3_cols], xa_rich.loc[tr_m, v3_cols], xb_rich.loc[tr_m, v3_cols]], axis=0)
        m_cat = CatBoostClassifier(**cat_params)
        m_cat.fit(Pool(xx_v3, yy18, cat_features=cats, weight=cw18[yy18] / 3.0))
        v3_ao = m_cat.predict_proba(Pool(xo_rich.loc[va_a, v3_cols], cat_features=cats)).astype(np.float32)
        v3_aa = m_cat.predict_proba(Pool(xa_rich.loc[va_a, v3_cols], cat_features=cats)).astype(np.float32)
        v3_ab = m_cat.predict_proba(Pool(xb_rich.loc[va_a, v3_cols], cat_features=cats)).astype(np.float32)
        v3_bo = m_cat.predict_proba(Pool(xo_rich.loc[va_b, v3_cols], cat_features=cats)).astype(np.float32)
        v3_ba = m_cat.predict_proba(Pool(xa_rich.loc[va_b, v3_cols], cat_features=cats)).astype(np.float32)
        v3_bb = m_cat.predict_proba(Pool(xb_rich.loc[va_b, v3_cols], cat_features=cats)).astype(np.float32)
        del xx_v3, m_cat
        gc.collect()

        # Prepare M3 rich matrices fit ONLY on tr_m
        xo_m, xa_m, xb_m = prep_m3_mask(xo_rich, xa_rich, xb_rich, tr_m)

        # 2. ET_v5 (M3 + 409 rich features)
        num_c = [c for c in xo_m.columns if c not in cats]
        meds = xo_m.loc[tr_m, num_c].median().fillna(0.0)
        vocabs = {c: {v: i for i, v in enumerate(sorted(set(xo_m.loc[tr_m, c].astype(str))))} for c in cats}
        def to_np(df):
            arr = df[num_c].fillna(meds).to_numpy(dtype=np.float32)
            cc = np.column_stack([df[c].astype(str).map(vocabs[c]).fillna(-1).to_numpy(dtype=np.float32) for c in cats])
            return np.hstack([arr, cc])
        Xtr_et = np.vstack([to_np(xo_m.loc[tr_m]), to_np(xa_m.loc[tr_m]), to_np(xb_m.loc[tr_m])])
        clf_et = ExtraTreesClassifier(
            n_estimators=400, max_features=0.15, min_samples_leaf=4,
            n_jobs=8, random_state=20261211 + a * 10 + b,
        )
        clf_et.fit(Xtr_et, yy18, sample_weight=cw18[yy18] / 3.0)
        et_ao = clf_et.predict_proba(to_np(xo_m.loc[va_a])).astype(np.float32)
        et_aa = clf_et.predict_proba(to_np(xa_m.loc[va_a])).astype(np.float32)
        et_ab = clf_et.predict_proba(to_np(xb_m.loc[va_a])).astype(np.float32)
        et_bo = clf_et.predict_proba(to_np(xo_m.loc[va_b])).astype(np.float32)
        et_ba = clf_et.predict_proba(to_np(xa_m.loc[va_b])).astype(np.float32)
        et_bb = clf_et.predict_proba(to_np(xb_m.loc[va_b])).astype(np.float32)
        del Xtr_et, clf_et
        gc.collect()

        # 3. LGB_v5 (M3 + 409 rich features)
        for c in cats:
            levels = sorted(set(xo_m[c].astype(str)) | set(xa_m[c].astype(str)) | set(xb_m[c].astype(str)))
            for d in (xo_m, xa_m, xb_m):
                d[c] = pd.Categorical(d[c].astype(str), categories=levels)
        xx_lgb = pd.concat([xo_m.loc[tr_m], xa_m.loc[tr_m], xb_m.loc[tr_m]], axis=0)
        m_lgb = lgb.train(lgb_params, lgb.Dataset(xx_lgb, label=yy18, weight=cw18[yy18] / 3.0), num_boost_round=450)
        lgb_ao = m_lgb.predict(xo_m.loc[va_a]).astype(np.float32)
        lgb_aa = m_lgb.predict(xa_m.loc[va_a]).astype(np.float32)
        lgb_ab = m_lgb.predict(xb_m.loc[va_a]).astype(np.float32)
        lgb_bo = m_lgb.predict(xo_m.loc[va_b]).astype(np.float32)
        lgb_ba = m_lgb.predict(xa_m.loc[va_b]).astype(np.float32)
        lgb_bb = m_lgb.predict(xb_m.loc[va_b]).astype(np.float32)
        del xx_lgb, m_lgb
        gc.collect()

        # 4. LGB4_spec (M3 + p4 + st)
        xx_l4 = pd.concat([xo_m.loc[tr_m, spec_cols], xa_m.loc[tr_m, spec_cols], xb_m.loc[tr_m, spec_cols]], axis=0)
        m_l4 = lgb.train(lgb4_params, lgb.Dataset(xx_l4, label=yy4, weight=cw4[yy4] / 3.0), num_boost_round=400)
        l4_ao = m_l4.predict(xo_m.loc[va_a, spec_cols]).astype(np.float32)
        l4_aa = m_l4.predict(xa_m.loc[va_a, spec_cols]).astype(np.float32)
        l4_ab = m_l4.predict(xb_m.loc[va_a, spec_cols]).astype(np.float32)
        l4_bo = m_l4.predict(xo_m.loc[va_b, spec_cols]).astype(np.float32)
        l4_ba = m_l4.predict(xa_m.loc[va_b, spec_cols]).astype(np.float32)
        l4_bb = m_l4.predict(xb_m.loc[va_b, spec_cols]).astype(np.float32)
        del xx_l4, m_l4, xo_m, xa_m, xb_m
        gc.collect()

        np.savez_compressed(
            pair_path,
            ids_a=ids[va_a], ids_b=ids[va_b],
            v3_ao=v3_ao, v3_aa=v3_aa, v3_ab=v3_ab, v3_bo=v3_bo, v3_ba=v3_ba, v3_bb=v3_bb,
            et_ao=et_ao, et_aa=et_aa, et_ab=et_ab, et_bo=et_bo, et_ba=et_ba, et_bb=et_bb,
            lgb_ao=lgb_ao, lgb_aa=lgb_aa, lgb_ab=lgb_ab, lgb_bo=lgb_bo, lgb_ba=lgb_ba, lgb_bb=lgb_bb,
            l4_ao=l4_ao, l4_aa=l4_aa, l4_ab=l4_ab, l4_bo=l4_bo, l4_ba=l4_ba, l4_bb=l4_bb,
        )
        print(f'Completed pair ({a},{b}) in {time.time()-pt0:.1f}s (elapsed {time.time()-t0:.1f}s)', flush=True)

    # Assemble per-outer-fold leak-free inner OOF tables
    for k in range(5):
        n_tot = len(ids)
        in_mask = sp != k
        arrs = {
            name: np.zeros((n_tot, 4 if name.startswith('l4_') else 18), dtype=np.float32)
            for name in ['v3_o', 'v3_a', 'v3_b', 'et_o', 'et_a', 'et_b', 'lgb_o', 'lgb_a', 'lgb_b', 'l4_o', 'l4_a', 'l4_b']
        }
        for j in range(5):
            if j == k:
                continue
            a, b = (k, j) if k < j else (j, k)
            side_tag = 'b' if k < j else 'a'
            z = np.load(OUT / f'pair_{a}_{b}.npz')
            va_j = sp == j
            assert np.array_equal(z[f'ids_{side_tag}'], ids[va_j])
            for m in ['v3', 'et', 'lgb', 'l4']:
                for v in ['o', 'a', 'b']:
                    arrs[f'{m}_{v}'][va_j] = z[f'{m}_{side_tag}{v}']
        np.savez_compressed(OUT / f'outer_fold_{k}_inner_oof.npz', ids=ids, sp=sp, y18=y18, y4=y4, in_mask=in_mask, **arrs)
    print(f'DONE all 10 pairs and 5 outer_fold_k_inner_oof files in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
