"""Train 5-fold spatial CatBoost with M3_drop_sea_plus_rank domain-shift treatment.

Preserves exact ship-group spatial folds (original + A + B copies together).
Fits source rank transforms strictly inside each outer training fold (view-matched).
Target test_mix / test_raw use label-free unlabelled_mix / unlabelled_raw quantiles.
Saves OOF (orig, a, b) and test (mix, raw) probabilities with explicit IDs and class order.
"""
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / '.deps'))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from catboost import CatBoostClassifier, Pool
from evaluate_team_blends import f1, fit_weights, predict, rule_vector
from run_domain_shift_ablation import (
    BUNDLE, DATA, OBS, RANK_CADENCE, RANK_ENC, RANK_ENV, SEA_COORD_DROP, WORK,
    load_v3_float32, rank_transform_col,
)
from train_catboost_extension import CATS, RAW_CLASSES

OUT = WORK / 'm3_catboost_5fold'
OUT.mkdir(parents=True, exist_ok=True)
RANK_COLS = RANK_ENV + RANK_CADENCE + RANK_ENC


def prepare_cat_df(df):
    df = df.copy()
    for c in CATS:
        if c in df.columns:
            df[c] = df[c].astype(str)
    return df


def apply_m3_source(xo, xa, xb, tr_mask):
    drops = [c for c in SEA_COORD_DROP if c in xo.columns]
    xo = xo.drop(columns=drops)
    xa = xa.drop(columns=drops)
    xb = xb.drop(columns=drops)
    for c in RANK_COLS:
        if c in xo.columns:
            xo[c] = rank_transform_col(xo[c].to_numpy()[tr_mask], xo[c].to_numpy())
            xa[c] = rank_transform_col(xa[c].to_numpy()[tr_mask], xa[c].to_numpy())
            xb[c] = rank_transform_col(xb[c].to_numpy()[tr_mask], xb[c].to_numpy())
    return prepare_cat_df(xo), prepare_cat_df(xa), prepare_cat_df(xb)


def apply_m3_target(df_target, df_unlab):
    df_t = df_target.copy()
    df_u = df_unlab.copy()
    if 'enc_best_plen' in df_t:
        df_t['enc_best_plen'] = (df_t['enc_best_plen'] / 0.80).astype(np.float32)
        df_u['enc_best_plen'] = (df_u['enc_best_plen'] / 0.80).astype(np.float32)
    drops = [c for c in SEA_COORD_DROP if c in df_t.columns]
    df_t = df_t.drop(columns=drops)
    df_u = df_u.drop(columns=drops)
    for c in RANK_COLS:
        if c in df_t.columns:
            df_t[c] = rank_transform_col(df_u[c].to_numpy(), df_t[c].to_numpy())
    return prepare_cat_df(df_t)


def get_rules_from_obs(obs_df, vt, lab2idx):
    dim = obs_df['n_dim_changes'].fillna(0).to_numpy() > 0
    jump = obs_df['n_jumps'].fillna(0).to_numpy() > 0
    dr = obs_df['n_draught_changes'].fillna(0).to_numpy() > 0
    out = np.full(len(obs_df), -1, dtype=int)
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
    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())

    print('Loading source and target matrices...', flush=True)
    xo_base = load_v3_float32('train', obs_view=None)
    xa_base = load_v3_float32('train', obs_view='a').loc[xo_base.index]
    xb_base = load_v3_float32('train', obs_view='b').loc[xo_base.index]

    te_mix_raw = load_v3_float32('test', variant='_mix')
    te_raw_raw = load_v3_float32('test', variant='_raw').loc[te_mix_raw.index, xo_base.columns]
    un_mix_raw = load_v3_float32('unlabelled', variant='_mix')[xo_base.columns]
    un_raw_raw = load_v3_float32('unlabelled', variant='_raw')[xo_base.columns]

    te_mix = apply_m3_target(te_mix_raw[xo_base.columns], un_mix_raw)
    te_raw = apply_m3_target(te_raw_raw[xo_base.columns], un_raw_raw)
    del te_mix_raw, te_raw_raw, un_mix_raw, un_raw_raw
    gc.collect()

    reg = labels.join(folds, validate='one_to_one').loc[xo_base.index]
    y = reg['label'].map(lab2idx).to_numpy(dtype=int)
    sp = reg['spatial'].to_numpy(dtype=int)

    params = {
        'iterations': 400, 'depth': 5, 'learning_rate': 0.075, 'l2_leaf_reg': 8,
        'loss_function': 'MultiClass', 'random_seed': 20261211, 'thread_count': 8,
        'verbose': 100, 'allow_writing_files': False, 'random_strength': 1,
        'bootstrap_type': 'Bayesian', 'bagging_temperature': 1,
        'one_hot_max_size': 255, 'border_count': 64,
    }

    cats = [c for c in CATS if c in te_mix.columns]
    assert list(te_mix.columns) == list(te_raw.columns)

    oof_o = np.zeros((len(y), 18), dtype=np.float32)
    oof_a = np.zeros((len(y), 18), dtype=np.float32)
    oof_b = np.zeros((len(y), 18), dtype=np.float32)
    ptm = np.zeros((len(te_mix), 18), dtype=np.float32)
    ptr = np.zeros((len(te_raw), 18), dtype=np.float32)

    mix_pool = Pool(te_mix, cat_features=cats)
    raw_pool = Pool(te_raw, cat_features=cats)

    for k in range(5):
        tr_m, va_m = sp != k, sp == k
        fold_dir = OUT / f'fold_{k}'
        fold_dir.mkdir(exist_ok=True)
        cache = fold_dir / 'predictions.npz'
        if cache.exists():
            z = np.load(cache)
            assert np.array_equal(z['validation_ids'], xo_base.index.to_numpy(dtype=str)[va_m])
            po, pa, pb, pm, pr = z['original'], z['observation_a'], z['observation_b'], z['test_mix'], z['test_raw']
            print(f'Loaded cached M3 CatBoost fold {k}', flush=True)
        else:
            ft0 = time.time()
            xo, xa, xb = apply_m3_source(xo_base, xa_base, xb_base, tr_m)
            assert list(xo.columns) == list(te_mix.columns)
            xx = pd.concat([xo.loc[tr_m], xa.loc[tr_m], xb.loc[tr_m]], axis=0)
            yy = np.tile(y[tr_m], 3)
            cnt = np.bincount(y[tr_m], minlength=18)
            cw = (cnt.max() / np.maximum(1, cnt)) ** 0.5
            model = CatBoostClassifier(**params)
            model.fit(Pool(xx, yy, cat_features=cats, weight=cw[yy] / 3.0))
            assert np.array_equal(model.classes_, np.arange(18))
            model.save_model(str(fold_dir / 'model.cbm'))
            po = model.predict_proba(Pool(xo.loc[va_m], cat_features=cats)).astype(np.float32)
            pa = model.predict_proba(Pool(xa.loc[va_m], cat_features=cats)).astype(np.float32)
            pb = model.predict_proba(Pool(xb.loc[va_m], cat_features=cats)).astype(np.float32)
            pm = model.predict_proba(mix_pool).astype(np.float32)
            pr = model.predict_proba(raw_pool).astype(np.float32)
            np.savez_compressed(
                cache,
                validation_ids=xo_base.index.to_numpy(dtype=str)[va_m],
                test_ids=te_mix.index.to_numpy(dtype=str),
                original=po, observation_a=pa, observation_b=pb, test_mix=pm, test_raw=pr,
            )
            print(f'Trained M3 CatBoost fold {k} in {time.time() - ft0:.1f}s', flush=True)
            del xo, xa, xb, xx, model
            gc.collect()
        oof_o[va_m] = po
        oof_a[va_m] = pa
        oof_b[va_m] = pb
        ptm += pm / 5.0
        ptr += pr / 5.0

    # Save probabilities
    for name, p in [('oof', oof_o), ('oof_observation_a', oof_a), ('oof_observation_b', oof_b)]:
        pd.DataFrame(p, index=xo_base.index, columns=classes).rename_axis('ship_id').to_csv(OUT / f'{name}_probabilities.csv')
    for name, p in [('test_mix', ptm), ('test_raw', ptr)]:
        pd.DataFrame(p, index=te_mix.index, columns=classes).rename_axis('ship_id').to_csv(OUT / f'{name}_probabilities.csv')

    # Strict 5-fold spatial nested calibration evaluation (fit weights on outer_train orig+a, eval outer_val orig & b)
    ef = pd.read_csv(BUNDLE / 'evidence_flags_train.csv').set_index('ship_id').loc[xo_base.index]
    ro = rule_vector(ef, classes, cfg['rule_order_last_wins'])
    side = pd.read_parquet(BUNDLE / 'features' / 'side_v1.parquet', columns=['ship_id', 'vessel_type']).set_index('ship_id').loc[xo_base.index]
    vt = side['vessel_type'].astype(str).to_numpy()
    ra = get_rules_from_obs(pd.read_parquet(OBS / 'train_observation_a.parquet', columns=['ship_id', 'n_dim_changes', 'n_jumps', 'n_draught_changes']).set_index('ship_id').loc[xo_base.index], vt, lab2idx)
    rb = get_rules_from_obs(pd.read_parquet(OBS / 'train_observation_b.parquet', columns=['ship_id', 'n_dim_changes', 'n_jumps', 'n_draught_changes']).set_index('ship_id').loc[xo_base.index], vt, lab2idx)

    summary = {
        'columns': list(te_mix.columns),
        'n_features': len(te_mix.columns),
        'orig_argmax_f1': f1(y, oof_o.argmax(1), 18),
        'stress_argmax_f1': f1(y, oof_b.argmax(1), 18),
        'orig_unit_rules_f1': f1(y, predict(oof_o, np.ones(18), ro), 18),
        'stress_unit_rules_f1': f1(y, predict(oof_b, np.ones(18), rb), 18),
        'strict_spatial_nested': {},
        'elapsed_seconds': round(time.time() - t0, 1),
    }
    for shrink_name, power in [('sqrt', 0.5), ('full', 1.0)]:
        pred_o = np.zeros(len(y), dtype=int)
        pred_b = np.zeros(len(y), dtype=int)
        for k in range(5):
            tr_m, va_m = sp != k, sp == k
            w_fit, _ = fit_weights(np.tile(y[tr_m], 2), np.vstack([oof_o[tr_m], oof_a[tr_m]]), np.r_[ro[tr_m], ra[tr_m]])
            w = w_fit ** power
            pred_o[va_m] = predict(oof_o[va_m], w, ro[va_m])
            pred_b[va_m] = predict(oof_b[va_m], w, rb[va_m])
        fo = f1(y, pred_o, 18)
        fb = f1(y, pred_b, 18)
        summary['strict_spatial_nested'][shrink_name] = {
            'orig_f1': fo, 'stress_b_f1': fb, 'mean_f1': 0.5 * (fo + fb),
        }

    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('M3 CATBOOST SUMMARY:', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
