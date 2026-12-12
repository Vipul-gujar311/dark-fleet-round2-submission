"""Expand M5_seastd Stage-1 with two stronger, deeper models (5 outer + 10 inner):
- CatD6_M5: CatBoost depth 6, 550 iter, lr=0.065, l2=10
- LGB_D63_M5: LightGBM num_leaves=63, min_data=70, 550 rounds, max_bin=255, ff=0.55

Saves outer OOF/test/unlabelled probabilities and strict 5x4 outer_fold_{k}_inner_oof_ext.npz.
"""
import gc
import itertools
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

from evaluate_team_blends import f1
from run_domain_shift_ablation import BUNDLE, DATA, WORK
from run_m5_stage1_and_nested import save_probs
from run_stage1_diverse import EG_DIR, load_rich_matrix
from test_m5_seastd_fold0 import apply_m5_source, apply_m5_target
from train_catboost_extension import CATS

OUT = WORK / 'stage1_m5_ext'
OUT.mkdir(parents=True, exist_ok=True)


def fit_ext_fold(
    xo_base, xa_base, xb_base, tr_m, eval_masks, y, cats,
    te_mix_m5=None, te_raw_m5=None, un_mix_m5=None, un_raw_m5=None,
    seed=20261800, fold_tag='0',
):
    xo, xa, xb = apply_m5_source(xo_base, xa_base, xb_base, tr_m)
    xo, xa, xb = xo.copy(), xa.copy(), xb.copy()

    yy = np.tile(y[tr_m], 3)
    cnt = np.bincount(y[tr_m], minlength=18)
    cw = (cnt.max() / np.maximum(1, cnt)) ** 0.5
    w18 = (cw[yy] / 3.0).astype(np.float32)

    has_target = te_mix_m5 is not None
    res = {'cat6': {}, 'lgb63': {}}

    # 1. CatD6_M5
    t1 = time.time()
    xo_s, xa_s, xb_s = xo.copy(), xa.copy(), xb.copy()
    for c in cats:
        xo_s[c] = xo_s[c].astype(str)
        xa_s[c] = xa_s[c].astype(str)
        xb_s[c] = xb_s[c].astype(str)
    m_cat = CatBoostClassifier(
        iterations=550, depth=6, learning_rate=0.065, l2_leaf_reg=10,
        loss_function='MultiClass', random_seed=seed, thread_count=8,
        verbose=0, allow_writing_files=False, random_strength=1,
        bootstrap_type='Bayesian', bagging_temperature=1,
        one_hot_max_size=255, border_count=64,
    )
    m_cat.fit(Pool(pd.concat([xo_s.loc[tr_m], xa_s.loc[tr_m], xb_s.loc[tr_m]], axis=0), yy, cat_features=cats, weight=w18))
    for ek, em in eval_masks.items():
        res['cat6'][f'{ek}_o'] = m_cat.predict_proba(Pool(xo_s.loc[em], cat_features=cats)).astype(np.float32)
        res['cat6'][f'{ek}_a'] = m_cat.predict_proba(Pool(xa_s.loc[em], cat_features=cats)).astype(np.float32)
        res['cat6'][f'{ek}_b'] = m_cat.predict_proba(Pool(xb_s.loc[em], cat_features=cats)).astype(np.float32)
    if has_target:
        for tname, df_t in [('tm', te_mix_m5), ('tr', te_raw_m5), ('um', un_mix_m5), ('ur', un_raw_m5)]:
            dt_s = df_t.copy()
            for c in cats:
                dt_s[c] = dt_s[c].astype(str)
            res['cat6'][tname] = m_cat.predict_proba(Pool(dt_s, cat_features=cats)).astype(np.float32)
            del dt_s
    dt_cat = time.time() - t1
    del xo_s, xa_s, xb_s, m_cat
    gc.collect()

    # 2. LGB_D63_M5
    t2 = time.time()
    tr_levels = {c: sorted(set(xo.loc[tr_m, c].astype(str))) for c in cats}
    for c in cats:
        lv = tr_levels[c]
        for d in (xo, xa, xb):
            d[c] = pd.Categorical(d[c].astype(str), categories=lv)
    xx_tr = pd.concat([xo.loc[tr_m], xa.loc[tr_m], xb.loc[tr_m]], axis=0)
    m_lgb = lgb.train(
        {
            'objective': 'multiclass', 'num_class': 18, 'learning_rate': 0.035, 'num_leaves': 63,
            'min_data_in_leaf': 70, 'lambda_l2': 8, 'feature_fraction': 0.55,
            'bagging_fraction': 0.85, 'bagging_freq': 1, 'max_bin': 255,
            'verbosity': -1, 'num_threads': 8, 'seed': seed,
        },
        lgb.Dataset(xx_tr, label=yy, weight=w18),
        num_boost_round=550,
    )
    for ek, em in eval_masks.items():
        res['lgb63'][f'{ek}_o'] = m_lgb.predict(xo.loc[em]).astype(np.float32)
        res['lgb63'][f'{ek}_a'] = m_lgb.predict(xa.loc[em]).astype(np.float32)
        res['lgb63'][f'{ek}_b'] = m_lgb.predict(xb.loc[em]).astype(np.float32)
    if has_target:
        for tname, df_t in [('tm', te_mix_m5), ('tr', te_raw_m5), ('um', un_mix_m5), ('ur', un_raw_m5)]:
            dt_l = df_t.copy()
            for c in cats:
                dt_l[c] = pd.Categorical(dt_l[c].astype(str), categories=tr_levels[c])
            res['lgb63'][tname] = m_lgb.predict(dt_l).astype(np.float32)
            del dt_l
    dt_lgb = time.time() - t2
    print(f'  [{fold_tag}] timings: cat6={dt_cat:.1f}s lgb63={dt_lgb:.1f}s', flush=True)
    del xo, xa, xb, xx_tr, m_lgb
    gc.collect()
    return res


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')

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
    cats = [c for c in CATS if c in te_mix_m5.columns]

    outer_cache = OUT / 'outer_folds'
    outer_cache.mkdir(parents=True, exist_ok=True)
    n, nt, nu = len(ids), len(tids), len(uids)
    buf = {
        m: {
            'o': np.zeros((n, 18), np.float32), 'a': np.zeros((n, 18), np.float32), 'b': np.zeros((n, 18), np.float32),
            'tm': np.zeros((nt, 18), np.float32), 'tr': np.zeros((nt, 18), np.float32),
            'um': np.zeros((nu, 18), np.float32), 'ur': np.zeros((nu, 18), np.float32),
        }
        for m in ('cat6', 'lgb63')
    }

    print('1. Training 5 outer folds (CatD6_M5, LGB_D63_M5)...', flush=True)
    for k in range(5):
        fc = outer_cache / f'fold_{k}.npz'
        tr_m, va_m = sp != k, sp == k
        if fc.exists():
            z = np.load(fc)
            for m in ('cat6', 'lgb63'):
                for v in ('o', 'a', 'b'):
                    buf[m][v][va_m] = z[f'{m}_{v}']
                for tv in ('tm', 'tr', 'um', 'ur'):
                    buf[m][tv] += z[f'{m}_{tv}'] / 5.0
            print(f'Cached outer fold {k}', flush=True)
            continue
        res = fit_ext_fold(
            xo_base, xa_base, xb_base, tr_m, {'val': va_m}, y, cats,
            te_mix_m5=te_mix_m5, te_raw_m5=te_raw_m5, un_mix_m5=un_mix_m5, un_raw_m5=un_raw_m5,
            seed=20261800 + k, fold_tag=str(k),
        )
        sd = {}
        for m in ('cat6', 'lgb63'):
            for v in ('o', 'a', 'b'):
                buf[m][v][va_m] = res[m][f'val_{v}']
                sd[f'{m}_{v}'] = res[m][f'val_{v}']
            for tv in ('tm', 'tr', 'um', 'ur'):
                buf[m][tv] += res[m][tv] / 5.0
                sd[f'{m}_{tv}'] = res[m][tv]
        np.savez_compressed(fc, **sd)
        print(f'Outer {k} ({time.time()-t0:.1f}s) | Cat6={f1(y[va_m], res["cat6"]["val_o"].argmax(1), 18):.4f} LGB63={f1(y[va_m], res["lgb63"]["val_o"].argmax(1), 18):.4f}', flush=True)

    del te_mix_m5, te_raw_m5, un_mix_m5, un_raw_m5
    gc.collect()
    save_probs(OUT / 'cat_d6_m5', ids, tids, uids, classes, po=buf['cat6']['o'], pa=buf['cat6']['a'], pb=buf['cat6']['b'], ptm=buf['cat6']['tm'], ptr=buf['cat6']['tr'], pum=buf['cat6']['um'], pur=buf['cat6']['ur'])
    save_probs(OUT / 'lgb_d63_m5', ids, tids, uids, classes, po=buf['lgb63']['o'], pa=buf['lgb63']['a'], pb=buf['lgb63']['b'], ptm=buf['lgb63']['tm'], ptr=buf['lgb63']['tr'], pum=buf['lgb63']['um'], pur=buf['lgb63']['ur'])
    print(f'Outer OOF argmax: CatD6_M5={f1(y, buf["cat6"]["o"].argmax(1), 18):.4f}/{f1(y, buf["cat6"]["b"].argmax(1), 18):.4f}, LGB_D63_M5={f1(y, buf["lgb63"]["o"].argmax(1), 18):.4f}/{f1(y, buf["lgb63"]["b"].argmax(1), 18):.4f}', flush=True)

    # 2. 10 leave-two-out inner pairs
    in_dir = OUT / 'nested_inner_oof_ext'
    pairs_dir = in_dir / 'pairs'
    pairs_dir.mkdir(parents=True, exist_ok=True)
    for a, b in itertools.combinations(range(5), 2):
        pf = pairs_dir / f'pair_{a}_{b}.npz'
        if pf.exists():
            print(f'Cached pair ({a},{b})', flush=True)
            continue
        res = fit_ext_fold(xo_base, xa_base, xb_base, (sp != a) & (sp != b), {'fa': sp == a, 'fb': sp == b}, y, cats, seed=20261900 + 10 * a + b, fold_tag=f'in_{a}_{b}')
        sd = {f'{m}_{ek}_{v}': res[m][f'{ek}_{v}'] for m in ('cat6', 'lgb63') for ek in ('fa', 'fb') for v in ('o', 'a', 'b')}
        np.savez_compressed(pf, **sd)
        print(f'Pair ({a},{b}) done ({time.time()-t0:.1f}s)', flush=True)

    for k in range(5):
        arrs = {f'{m}_{v}': np.zeros((n, 18), np.float32) for m in ('cat6', 'lgb63') for v in ('o', 'a', 'b')}
        for j in range(5):
            if j == k:
                continue
            a, b = min(k, j), max(k, j)
            ek = 'fb' if j > k else 'fa'
            z = np.load(pairs_dir / f'pair_{a}_{b}.npz')
            jm = sp == j
            for m in ('cat6', 'lgb63'):
                for v in ('o', 'a', 'b'):
                    arrs[f'{m}_{v}'][jm] = z[f'{m}_{ek}_{v}']
        np.savez_compressed(in_dir / f'outer_fold_{k}_inner_oof.npz', ids=ids, **arrs)
    print(f'ALL M5 Stage-1 expansion complete in {time.time()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
