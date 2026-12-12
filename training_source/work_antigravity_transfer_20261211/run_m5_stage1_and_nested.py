"""Train full 5-fold outer + 10 leave-two-out inner M5_seastd Stage-1 models:
- CatD5_M5 (depth 5, 450 iter, all CATS)
- LGB_M5 (450 rounds, max_bin=127)
- ET_M5 (400 trees, max_features=0.15, min_samples_leaf=4)
- LGB4_M5 (4-way stationary specialist {at_anchor, rendezvous_wait, drifting_breakdown, other})

Produces outer OOF (orig, obs_a, obs_b), test (mix, raw), unlabelled (mix, raw),
and strict 5x4 outer_fold_{k}_inner_oof.npz for Stage-2 Residual Encounter Graph.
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

from evaluate_team_blends import f1
from run_domain_shift_ablation import BUNDLE, DATA, WORK
from run_stage1_diverse import EG_DIR, load_rich_matrix
from run_stationary_specialist import FAM
from test_m5_seastd_fold0 import apply_m5_source, apply_m5_target
from train_catboost_extension import CATS

OUT = WORK / 'stage1_m5_5fold'
OUT.mkdir(parents=True, exist_ok=True)


def save_probs(mdir, ids, tids, uids, classes, po, pa, pb, ptm, ptr, pum, pur):
    mdir.mkdir(parents=True, exist_ok=True)
    for name, p in [('oof', po), ('oof_observation_a', pa), ('oof_observation_b', pb)]:
        pd.DataFrame(p, index=ids, columns=classes).rename_axis('ship_id').to_csv(mdir / f'{name}_probabilities.csv')
    for name, p in [('test_mix', ptm), ('test_raw', ptr)]:
        pd.DataFrame(p, index=tids, columns=classes).rename_axis('ship_id').to_csv(mdir / f'{name}_probabilities.csv')
    for name, p in [('unlabelled_mix', pum), ('unlabelled_raw', pur)]:
        pd.DataFrame(p, index=uids, columns=classes).rename_axis('ship_id').to_csv(mdir / f'{name}_probabilities.csv')


def fit_predict_fold(
    xo_base, xa_base, xb_base, tr_m, eval_masks, y, y4, cats, num_c,
    te_mix_m5=None, te_raw_m5=None, un_mix_m5=None, un_raw_m5=None,
    seed=20261211, save_model_dir=None, fold_tag='0',
):
    """Fit CatD5_M5, ET_M5, LGB_M5, LGB4_M5 on tr_m; predict on eval_masks (+ optional targets)."""
    xo, xa, xb = apply_m5_source(xo_base, xa_base, xb_base, tr_m)
    xo, xa, xb = xo.copy(), xa.copy(), xb.copy()

    yy = np.tile(y[tr_m], 3)
    cnt = np.bincount(y[tr_m], minlength=18)
    cw = (cnt.max() / np.maximum(1, cnt)) ** 0.5
    w18 = (cw[yy] / 3.0).astype(np.float32)

    yy4 = np.tile(y4[tr_m], 3)
    cnt4 = np.bincount(y4[tr_m], minlength=4)
    cw4 = (cnt4.max() / np.maximum(1, cnt4)) ** 0.5
    w4 = (cw4[yy4] / 3.0).astype(np.float32)

    has_target = te_mix_m5 is not None
    res = {name: {} for name in ('cat', 'et', 'lgb', 'l4')}

    # 1. CatD5_M5
    t1 = time.time()
    xo_s, xa_s, xb_s = xo.copy(), xa.copy(), xb.copy()
    for c in cats:
        xo_s[c] = xo_s[c].astype(str)
        xa_s[c] = xa_s[c].astype(str)
        xb_s[c] = xb_s[c].astype(str)
    m_cat = CatBoostClassifier(
        iterations=450, depth=5, learning_rate=0.075, l2_leaf_reg=8,
        loss_function='MultiClass', random_seed=seed, thread_count=8,
        verbose=0, allow_writing_files=False, random_strength=1,
        bootstrap_type='Bayesian', bagging_temperature=1,
        one_hot_max_size=255, border_count=64,
    )
    m_cat.fit(Pool(pd.concat([xo_s.loc[tr_m], xa_s.loc[tr_m], xb_s.loc[tr_m]], axis=0), yy, cat_features=cats, weight=w18))
    if save_model_dir is not None:
        (save_model_dir / 'cat_d5_m5').mkdir(parents=True, exist_ok=True)
        m_cat.save_model(str(save_model_dir / 'cat_d5_m5' / f'fold_{fold_tag}.cbm'))
    for ek, em in eval_masks.items():
        res['cat'][f'{ek}_o'] = m_cat.predict_proba(Pool(xo_s.loc[em], cat_features=cats)).astype(np.float32)
        res['cat'][f'{ek}_a'] = m_cat.predict_proba(Pool(xa_s.loc[em], cat_features=cats)).astype(np.float32)
        res['cat'][f'{ek}_b'] = m_cat.predict_proba(Pool(xb_s.loc[em], cat_features=cats)).astype(np.float32)
    if has_target:
        for tname, df_t in [('tm', te_mix_m5), ('tr', te_raw_m5), ('um', un_mix_m5), ('ur', un_raw_m5)]:
            dt_s = df_t.copy()
            for c in cats:
                dt_s[c] = dt_s[c].astype(str)
            res['cat'][tname] = m_cat.predict_proba(Pool(dt_s, cat_features=cats)).astype(np.float32)
            del dt_s
    dt_cat = time.time() - t1
    del xo_s, xa_s, xb_s, m_cat
    gc.collect()

    # 2. ET_M5
    t2 = time.time()
    meds = xo.loc[tr_m, num_c].median().fillna(0.0)
    vocabs = {c: {v: i for i, v in enumerate(sorted(set(xo.loc[tr_m, c].astype(str))))} for c in cats}
    def to_np(df):
        a = df[num_c].fillna(meds).to_numpy(dtype=np.float32)
        cc = np.column_stack([df[c].astype(str).map(vocabs[c]).fillna(-1).to_numpy(dtype=np.float32) for c in cats])
        return np.hstack([a, cc])
    Xtr_et = np.vstack([to_np(xo.loc[tr_m]), to_np(xa.loc[tr_m]), to_np(xb.loc[tr_m])])
    clf_et = ExtraTreesClassifier(n_estimators=400, max_features=0.15, min_samples_leaf=4, n_jobs=8, random_state=seed)
    clf_et.fit(Xtr_et, yy, sample_weight=w18)
    for ek, em in eval_masks.items():
        res['et'][f'{ek}_o'] = clf_et.predict_proba(to_np(xo.loc[em])).astype(np.float32)
        res['et'][f'{ek}_a'] = clf_et.predict_proba(to_np(xa.loc[em])).astype(np.float32)
        res['et'][f'{ek}_b'] = clf_et.predict_proba(to_np(xb.loc[em])).astype(np.float32)
    if has_target:
        for tname, df_t in [('tm', te_mix_m5), ('tr', te_raw_m5), ('um', un_mix_m5), ('ur', un_raw_m5)]:
            res['et'][tname] = clf_et.predict_proba(to_np(df_t)).astype(np.float32)
    dt_et = time.time() - t2
    del Xtr_et, clf_et
    gc.collect()

    # 3. LGB_M5 & 4. LGB4_M5 (fit categories strictly on tr_m!)
    t3 = time.time()
    tr_levels = {c: sorted(set(xo.loc[tr_m, c].astype(str))) for c in cats}
    for c in cats:
        lv = tr_levels[c]
        for d in (xo, xa, xb):
            d[c] = pd.Categorical(d[c].astype(str), categories=lv)
    xx_tr = pd.concat([xo.loc[tr_m], xa.loc[tr_m], xb.loc[tr_m]], axis=0)

    m_lgb = lgb.train(
        {
            'objective': 'multiclass', 'num_class': 18, 'learning_rate': 0.04, 'num_leaves': 47,
            'min_data_in_leaf': 90, 'lambda_l2': 6, 'feature_fraction': 0.60,
            'bagging_fraction': 0.85, 'bagging_freq': 1, 'max_bin': 127,
            'verbosity': -1, 'num_threads': 8, 'seed': seed,
        },
        lgb.Dataset(xx_tr, label=yy, weight=w18),
        num_boost_round=450,
    )
    if save_model_dir is not None:
        (save_model_dir / 'lgb_m5').mkdir(parents=True, exist_ok=True)
        m_lgb.save_model(str(save_model_dir / 'lgb_m5' / f'fold_{fold_tag}.txt'))
    for ek, em in eval_masks.items():
        res['lgb'][f'{ek}_o'] = m_lgb.predict(xo.loc[em]).astype(np.float32)
        res['lgb'][f'{ek}_a'] = m_lgb.predict(xa.loc[em]).astype(np.float32)
        res['lgb'][f'{ek}_b'] = m_lgb.predict(xb.loc[em]).astype(np.float32)
    dt_lgb = time.time() - t3

    t4 = time.time()
    m_l4 = lgb.train(
        {
            'objective': 'multiclass', 'num_class': 4, 'learning_rate': 0.04, 'num_leaves': 31,
            'min_data_in_leaf': 105, 'lambda_l2': 6, 'feature_fraction': 0.70,
            'bagging_fraction': 0.85, 'bagging_freq': 1, 'max_bin': 127,
            'verbosity': -1, 'num_threads': 8, 'seed': seed,
        },
        lgb.Dataset(xx_tr, label=yy4, weight=w4),
        num_boost_round=300,
    )
    for ek, em in eval_masks.items():
        res['l4'][f'{ek}_o'] = m_l4.predict(xo.loc[em]).astype(np.float32)
        res['l4'][f'{ek}_a'] = m_l4.predict(xa.loc[em]).astype(np.float32)
        res['l4'][f'{ek}_b'] = m_l4.predict(xb.loc[em]).astype(np.float32)
    if has_target:
        for tname, df_t in [('tm', te_mix_m5), ('tr', te_raw_m5), ('um', un_mix_m5), ('ur', un_raw_m5)]:
            dt_l = df_t.copy()
            for c in cats:
                dt_l[c] = pd.Categorical(dt_l[c].astype(str), categories=tr_levels[c])
            res['lgb'][tname] = m_lgb.predict(dt_l).astype(np.float32)
            res['l4'][tname] = m_l4.predict(dt_l).astype(np.float32)
            del dt_l
    dt_l4 = time.time() - t4
    print(f'  [{fold_tag}] timings: cat={dt_cat:.1f}s et={dt_et:.1f}s lgb={dt_lgb:.1f}s l4={dt_l4:.1f}s', flush=True)
    del xo, xa, xb, xx_tr, m_lgb, m_l4
    gc.collect()
    return res


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')

    print('1. Loading rich matrices and precomputing M5 target views...', flush=True)
    eg_as = pd.read_parquet(EG_DIR / 'as_static_eg.parquet')
    eg_bb = pd.read_parquet(EG_DIR / 'bb_static_eg.parquet')
    xo_base = load_rich_matrix('train', obs_view=None, eg_df=eg_as).copy()
    xa_base = load_rich_matrix('train', obs_view='a', eg_df=eg_as).loc[xo_base.index].copy()
    xb_base = load_rich_matrix('train', obs_view='b', eg_df=eg_as).loc[xo_base.index].copy()

    te_mix_v3 = load_rich_matrix('test', variant='_mix', eg_df=eg_bb)[xo_base.columns].copy()
    te_raw_v3 = load_rich_matrix('test', variant='_raw', eg_df=eg_bb).loc[te_mix_v3.index, xo_base.columns].copy()
    un_mix_v3 = load_rich_matrix('unlabelled', variant='_mix', eg_df=eg_bb)[xo_base.columns].copy()
    un_raw_v3 = load_rich_matrix('unlabelled', variant='_raw', eg_df=eg_bb).loc[un_mix_v3.index, xo_base.columns].copy()

    te_mix_m5 = apply_m5_target(te_mix_v3, un_mix_v3)
    un_mix_m5 = apply_m5_target(un_mix_v3, un_mix_v3)
    te_raw_m5 = apply_m5_target(te_raw_v3, un_raw_v3)
    un_raw_m5 = apply_m5_target(un_raw_v3, un_raw_v3)

    ids = xo_base.index.to_numpy(dtype=str)
    tids = te_mix_v3.index.to_numpy(dtype=str)
    uids = un_mix_v3.index.to_numpy(dtype=str)
    del te_mix_v3, te_raw_v3, un_mix_v3, un_raw_v3
    gc.collect()

    reg = labels.join(folds, validate='one_to_one').loc[ids]
    y = reg['label'].map(lab2idx).to_numpy(dtype=int)
    sp = reg['spatial'].to_numpy(dtype=int)
    fam_idx = [lab2idx[c] for c in FAM]
    y4 = np.where(y == fam_idx[0], 0, np.where(y == fam_idx[1], 1, np.where(y == fam_idx[2], 2, 3)))

    cats = [c for c in CATS if c in te_mix_m5.columns]
    num_c = [c for c in te_mix_m5.columns if c not in cats]

    # ---- Phase A: 5 Outer Folds ----
    outer_cache = OUT / 'outer_folds'
    outer_cache.mkdir(parents=True, exist_ok=True)
    n, nt, nu = len(ids), len(tids), len(uids)

    buf = {}
    for m in ('cat', 'et', 'lgb', 'l4'):
        kdim = 4 if m == 'l4' else 18
        buf[m] = {
            'o': np.zeros((n, kdim), np.float32), 'a': np.zeros((n, kdim), np.float32), 'b': np.zeros((n, kdim), np.float32),
            'tm': np.zeros((nt, kdim), np.float32), 'tr': np.zeros((nt, kdim), np.float32),
            'um': np.zeros((nu, kdim), np.float32), 'ur': np.zeros((nu, kdim), np.float32),
        }

    print('2. Training 5 outer spatial folds (CatD5_M5, ET_M5, LGB_M5, LGB4_M5)...', flush=True)
    for k in range(5):
        fc = outer_cache / f'fold_{k}.npz'
        tr_m, va_m = sp != k, sp == k
        if fc.exists():
            z = np.load(fc)
            for m in ('cat', 'et', 'lgb', 'l4'):
                for v in ('o', 'a', 'b'):
                    buf[m][v][va_m] = z[f'{m}_{v}']
                for tv in ('tm', 'tr', 'um', 'ur'):
                    buf[m][tv] += z[f'{m}_{tv}'] / 5.0
            print(f'Cached outer fold {k}', flush=True)
            continue

        res = fit_predict_fold(
            xo_base, xa_base, xb_base, tr_m, {'val': va_m}, y, y4, cats, num_c,
            te_mix_m5=te_mix_m5, te_raw_m5=te_raw_m5, un_mix_m5=un_mix_m5, un_raw_m5=un_raw_m5,
            seed=20261211 + k, save_model_dir=OUT, fold_tag=str(k),
        )
        save_dict = {}
        for m in ('cat', 'et', 'lgb', 'l4'):
            for v in ('o', 'a', 'b'):
                buf[m][v][va_m] = res[m][f'val_{v}']
                save_dict[f'{m}_{v}'] = res[m][f'val_{v}']
            for tv in ('tm', 'tr', 'um', 'ur'):
                buf[m][tv] += res[m][tv] / 5.0
                save_dict[f'{m}_{tv}'] = res[m][tv]
        np.savez_compressed(fc, **save_dict)
        print(
            f'Outer fold {k} done ({time.time()-t0:.1f}s) | '
            f'Cat orig={f1(y[va_m], res["cat"]["val_o"].argmax(1), 18):.4f} '
            f'LGB orig={f1(y[va_m], res["lgb"]["val_o"].argmax(1), 18):.4f} '
            f'ET orig={f1(y[va_m], res["et"]["val_o"].argmax(1), 18):.4f}',
            flush=True,
        )

    del te_mix_m5, te_raw_m5, un_mix_m5, un_raw_m5
    gc.collect()

    save_probs(OUT / 'cat_d5_m5', ids, tids, uids, classes, **{'po': buf['cat']['o'], 'pa': buf['cat']['a'], 'pb': buf['cat']['b'], 'ptm': buf['cat']['tm'], 'ptr': buf['cat']['tr'], 'pum': buf['cat']['um'], 'pur': buf['cat']['ur']})
    save_probs(OUT / 'et_m5', ids, tids, uids, classes, **{'po': buf['et']['o'], 'pa': buf['et']['a'], 'pb': buf['et']['b'], 'ptm': buf['et']['tm'], 'ptr': buf['et']['tr'], 'pum': buf['et']['um'], 'pur': buf['et']['ur']})
    save_probs(OUT / 'lgb_m5', ids, tids, uids, classes, **{'po': buf['lgb']['o'], 'pa': buf['lgb']['a'], 'pb': buf['lgb']['b'], 'ptm': buf['lgb']['tm'], 'ptr': buf['lgb']['tr'], 'pum': buf['lgb']['um'], 'pur': buf['lgb']['ur']})
    np.savez_compressed(
        OUT / 'lgb4_m5_specialist.npz', ids=ids, tids=tids, uids=uids,
        **{f'l4_{k2}': v2 for k2, v2 in buf['l4'].items()},
    )
    print(
        f'All 5 outer folds saved ({time.time()-t0:.1f}s) | Full OOF argmax: '
        f'CatD5_M5={f1(y, buf["cat"]["o"].argmax(1), 18):.4f}/{f1(y, buf["cat"]["b"].argmax(1), 18):.4f}, '
        f'LGB_M5={f1(y, buf["lgb"]["o"].argmax(1), 18):.4f}/{f1(y, buf["lgb"]["b"].argmax(1), 18):.4f}, '
        f'ET_M5={f1(y, buf["et"]["o"].argmax(1), 18):.4f}/{f1(y, buf["et"]["b"].argmax(1), 18):.4f}',
        flush=True,
    )

    # ---- Phase B: 10 Leave-Two-Out Inner Pairs for Strict 5x4 Nested CV ----
    in_dir = OUT / 'nested_inner_oof_m5'
    pairs_dir = in_dir / 'pairs'
    pairs_dir.mkdir(parents=True, exist_ok=True)
    pairs = list(itertools.combinations(range(5), 2))
    print(f'3. Training {len(pairs)} leave-two-out inner models for strict 5x4 nested CV...', flush=True)

    for a, b in pairs:
        pfile = pairs_dir / f'pair_{a}_{b}.npz'
        if pfile.exists():
            print(f'Cached pair ({a},{b})', flush=True)
            continue
        tr_m = (sp != a) & (sp != b)
        eval_masks = {'fa': sp == a, 'fb': sp == b}
        res = fit_predict_fold(
            xo_base, xa_base, xb_base, tr_m, eval_masks, y, y4, cats, num_c,
            seed=20261300 + 10 * a + b, fold_tag=f'in_{a}_{b}',
        )
        sd = {}
        for m in ('cat', 'et', 'lgb', 'l4'):
            for ek in ('fa', 'fb'):
                for v in ('o', 'a', 'b'):
                    sd[f'{m}_{ek}_{v}'] = res[m][f'{ek}_{v}']
        np.savez_compressed(pfile, **sd)
        print(f'Pair ({a},{b}) done ({time.time()-t0:.1f}s)', flush=True)

    # Assemble per-outer-fold inner OOF matrices
    for k in range(5):
        out_f = in_dir / f'outer_fold_{k}_inner_oof.npz'
        arrs = {}
        for m in ('cat', 'et', 'lgb', 'l4'):
            kdim = 4 if m == 'l4' else 18
            for v in ('o', 'a', 'b'):
                arrs[f'{m}_{v}'] = np.zeros((n, kdim), np.float32)
        for j in range(5):
            if j == k:
                continue
            a, b = min(k, j), max(k, j)
            ek = 'fb' if j > k else 'fa'
            z = np.load(pairs_dir / f'pair_{a}_{b}.npz')
            jm = sp == j
            for m in ('cat', 'et', 'lgb', 'l4'):
                for v in ('o', 'a', 'b'):
                    arrs[f'{m}_{v}'][jm] = z[f'{m}_{ek}_{v}']
        np.savez_compressed(out_f, ids=ids, **arrs)
    print(f'ALL M5 Stage-1 outer + nested inner OOF complete in {time.time()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
