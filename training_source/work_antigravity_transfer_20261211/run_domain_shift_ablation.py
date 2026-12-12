"""Prespecified domain-shift feature treatment ablation under 5-fold spatial CV.

Compares:
- M0_retain: all 293 V3 features as-is
- M1_fix_enc_drop_sea: drop pure sea/coord/env features + scale enc_best_plen in BB
- M2_rank_env_cadence: fold-fit rank transform on env/cadence/enc_density continuous cols
- M3_drop_sea_plus_rank: drop pure sea coords/own_n_regions + fix enc_best_plen + rank transform env/cadence/enc_density

Evaluates argmax macro-F1, unit+rules macro-F1, and multi-class log-loss on both
original AS and BB-observation-B stress views across 5 spatial folds.
Also checks adversarial AUC (AS_B vs BB_mix) after each treatment!
"""
import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluate_team_blends import f1, per_class_f1, predict, rule_vector
from train_catboost_extension import CATS, DROP, DIST, FACTOR

WORK = Path(__file__).resolve().parent
DATA = WORK / 'ref_cache' / 'data'
BUNDLE = WORK / 'ref_cache' / 'bundle'
OBS = ROOT / 'artifacts' / 'domain_v3_features'
TEMP = ROOT / 'artifacts' / 'temporal_v3_features'

SEA_COORD_DROP = ['own_n_regions', 'lat_mean', 'x_mean', 'x_min', 'x_max']
ENV_DROP = ['depth_mean', 'depth_med', 'depth_min', 'wind_mean', 'wave_mean', 'cur_speed_mean']
RANK_ENV = ['depth_mean', 'depth_med', 'depth_min', 'wind_mean', 'wave_mean', 'cur_speed_mean']
RANK_CADENCE = [
    'dt_med', 'dt_mean', 'msgs_per_h', 'rssi_T_mean', 'rssi_S_mean',
    'spdmis_abs_mean', 'spdmis_abs_p90', 'impl_max', 'impl_p95',
]
RANK_ENC = [
    'enc_n_partners3', 'enc_n_partners1', 'enc_sum_slots1',
    'enc_max_slots1', 'enc_max_slots05', 'enc_max_slots02', 'enc_best_plen',
]


def load_v3_float32(split, variant='', obs_view=None):
    feat_dir = BUNDLE / 'features'
    x = pd.read_parquet(feat_dir / f'track_v1_{split}{variant}.parquet').set_index('ship_id')
    side = pd.read_parquet(feat_dir / 'side_v1.parquet').set_index('ship_id').drop(columns=['split', 'region'])
    x = x.join(side).join(pd.read_parquet(feat_dir / 'enc_v1.parquet').set_index('ship_id'))
    ports = pd.read_csv(DATA / 'ports.csv').set_index('port_id').kind
    x['dest_kind'] = x.destination.map(ports)
    x['flag_c'] = x.flag.where(x.flag_common.fillna(False), 'FOC')
    if split != 'train' and variant != '_raw':
        factor = x.vessel_type.map(FACTOR).fillna(0.82).astype(float)
        for c in DIST:
            if c in x:
                x[c] = x[c] / factor
    if split == 'train' and obs_view in ('a', 'b'):
        extra = pd.read_parquet(OBS / f'train_observation_{obs_view}.parquet').set_index('ship_id').loc[x.index]
        for c in extra:
            if c in x:
                x[c] = extra[c]
        x['dest_kind'] = extra.destination.map(ports)
    cols = [c for c in x if c not in DROP]
    x = x[cols]
    stem = f'train_observation_{obs_view}_features' if (split == 'train' and obs_view in ('a', 'b')) else f'{split}_features'
    tdf = pd.read_parquet(TEMP / f'{stem}.parquet')
    if 'ship_id' in tdf:
        tdf = tdf.set_index('ship_id')
    x = x.join(tdf.loc[x.index])
    for c in x.columns:
        if c in CATS:
            x[c] = x[c].astype('string').fillna('__missing__').astype('category')
        else:
            v = pd.to_numeric(x[c], errors='coerce').astype(np.float32)
            v = v.replace([np.inf, -np.inf], np.nan)
            x[c] = v
    return x


def rank_transform_col(ref_vals, query_vals):
    """Map query_vals into [0, 1] empirical quantiles defined by finite ref_vals."""
    ref = ref_vals[np.isfinite(ref_vals)]
    if len(ref) < 10:
        return query_vals
    ref_sorted = np.sort(ref)
    out = np.full(len(query_vals), np.nan, dtype=np.float32)
    ok = np.isfinite(query_vals)
    if ok.any():
        ranks = np.searchsorted(ref_sorted, query_vals[ok], side='right') - 0.5
        out[ok] = np.clip(ranks / len(ref_sorted), 0.0, 1.0).astype(np.float32)
    return out


def apply_treatment(xo, xa, xb, xu, variant, tr_mask):
    xo, xa, xb = xo.copy(), xa.copy(), xb.copy()
    xu = xu.copy() if xu is not None else None
    if variant == 'M0_retain':
        return xo, xa, xb, xu
    if variant in ('M1_fix_enc_drop_sea', 'M3_drop_sea_plus_rank'):
        if xu is not None and 'enc_best_plen' in xu:
            xu['enc_best_plen'] = (xu['enc_best_plen'] / 0.80).astype(np.float32)
        drops = SEA_COORD_DROP + (ENV_DROP if variant == 'M1_fix_enc_drop_sea' else [])
        drops = [c for c in drops if c in xo.columns]
        xo = xo.drop(columns=drops)
        xa = xa.drop(columns=drops)
        xb = xb.drop(columns=drops)
        if xu is not None:
            xu = xu.drop(columns=drops)
    if variant in ('M2_rank_env_cadence', 'M3_drop_sea_plus_rank'):
        rank_cols = RANK_ENV + RANK_CADENCE + RANK_ENC
        for c in rank_cols:
            if c not in xo.columns:
                continue
            # View-matched fold-fit quantile transform on source folds
            xo[c] = rank_transform_col(xo[c].to_numpy()[tr_mask], xo[c].to_numpy())
            xa[c] = rank_transform_col(xa[c].to_numpy()[tr_mask], xa[c].to_numpy())
            xb[c] = rank_transform_col(xb[c].to_numpy()[tr_mask], xb[c].to_numpy())
            if xu is not None:
                # Label-free target-sea rank transform against unlabelled BB
                xu[c] = rank_transform_col(xu[c].to_numpy(), xu[c].to_numpy())
    return xo, xa, xb, xu


def align_cats(frames):
    for c in CATS:
        if c not in frames[0].columns:
            continue
        cats = sorted(set().union(*[set(f[c].astype(str).unique()) for f in frames]))
        for f in frames:
            f[c] = pd.Categorical(f[c].astype(str), categories=cats)


def adversarial_auc(xb_df, xu_df):
    cols = list(xb_df.columns)
    df = pd.concat([xb_df[cols].assign(__d=0), xu_df[cols].assign(__d=1)], axis=0)
    y_dom = df.pop('__d').to_numpy()
    align_cats([df])
    groups = df.index.to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    oof = np.zeros(len(df))
    params = {
        'objective': 'binary', 'metric': 'auc', 'learning_rate': 0.06, 'num_leaves': 31,
        'min_data_in_leaf': 50, 'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1,
        'verbosity': -1, 'num_threads': 8, 'seed': 42,
    }
    for tr, va in sgkf.split(df, y_dom, groups):
        dtr = lgb.Dataset(df.iloc[tr], label=y_dom[tr])
        dva = lgb.Dataset(df.iloc[va], label=y_dom[va], reference=dtr)
        m = lgb.train(params, dtr, num_boost_round=100, valid_sets=[dva], callbacks=[lgb.early_stopping(15, verbose=False)])
        oof[va] = m.predict(df.iloc[va])
    return float(roc_auc_score(y_dom, oof))


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())

    print('Loading float32 views...', flush=True)
    xo_base = load_v3_float32('train', obs_view=None)
    xa_base = load_v3_float32('train', obs_view='a').loc[xo_base.index]
    xb_base = load_v3_float32('train', obs_view='b').loc[xo_base.index]
    xu_base = load_v3_float32('unlabelled', variant='_mix')

    reg = labels.join(folds, validate='one_to_one').loc[xo_base.index]
    y = reg['label'].map(lab2idx).to_numpy(dtype=int)
    sp = reg['spatial'].to_numpy(dtype=int)

    ef = pd.read_csv(BUNDLE / 'evidence_flags_train.csv').set_index('ship_id').loc[xo_base.index]
    ro = rule_vector(ef, classes, cfg['rule_order_last_wins'])
    side = pd.read_parquet(BUNDLE / 'features' / 'side_v1.parquet', columns=['ship_id', 'vessel_type']).set_index('ship_id').loc[xo_base.index]
    vt = side['vessel_type'].astype(str).to_numpy()
    obs_b_raw = pd.read_parquet(OBS / 'train_observation_b.parquet', columns=['ship_id', 'n_dim_changes', 'n_jumps', 'n_draught_changes']).set_index('ship_id').loc[xo_base.index]
    dim = obs_b_raw['n_dim_changes'].fillna(0).to_numpy() > 0
    jump = obs_b_raw['n_jumps'].fillna(0).to_numpy() > 0
    dr = obs_b_raw['n_draught_changes'].fillna(0).to_numpy() > 0
    rb = np.full(len(obs_b_raw), -1, dtype=int)
    for c, m in [('fuel_transfer', dr & ~dim & np.isin(vt, ['cargo', 'tanker', 'bunker'])),
                 ('catch_transshipment', dr & ~dim & np.isin(vt, ['fishing', 'reefer'])),
                 ('gps_spoofing', jump & ~dim), ('identity_swap', dim)]:
        rb[m] = lab2idx[c]

    params = {
        'objective': 'multiclass', 'num_class': 18, 'learning_rate': 0.05, 'num_leaves': 31,
        'min_data_in_leaf': 105, 'lambda_l2': 5, 'feature_fraction': 0.8,
        'bagging_fraction': 0.85, 'bagging_freq': 1, 'verbosity': -1, 'num_threads': 8,
        'seed': 20261211,
    }

    variants = ['M0_retain', 'M1_fix_enc_drop_sea', 'M2_rank_env_cadence', 'M3_drop_sea_plus_rank']
    results = []
    for variant in variants:
        vt0 = time.time()
        oof_o = np.zeros((len(y), 18), dtype=np.float32)
        oof_b = np.zeros((len(y), 18), dtype=np.float32)
        # Adversarial AUC checked once using fold-0 train quantiles (label-free)
        _, _, xb_adv, xu_adv = apply_treatment(xo_base, xa_base, xb_base, xu_base, variant, sp != 0)
        adv_auc = adversarial_auc(xb_adv, xu_adv)
        del xb_adv, xu_adv
        gc.collect()

        for k in range(5):
            tr_m, va_m = sp != k, sp == k
            xo, xa, xb, _ = apply_treatment(xo_base, xa_base, xb_base, None, variant, tr_m)
            align_cats([xo, xa, xb])
            xx = pd.concat([xo.loc[tr_m], xa.loc[tr_m], xb.loc[tr_m]], axis=0)
            yy = np.tile(y[tr_m], 3)
            cnt = np.bincount(y[tr_m], minlength=18)
            cw = (cnt.max() / np.maximum(1, cnt)) ** 0.5
            sw = cw[yy] / 3.0
            dtrain = lgb.Dataset(xx, label=yy, weight=sw)
            model = lgb.train(params, dtrain, num_boost_round=350)
            oof_o[va_m] = model.predict(xo.loc[va_m])
            oof_b[va_m] = model.predict(xb.loc[va_m])
            del xx, dtrain, model, xo, xa, xb
            gc.collect()

        f1_o_arg = f1(y, oof_o.argmax(1), 18)
        f1_b_arg = f1(y, oof_b.argmax(1), 18)
        f1_o_rule = f1(y, predict(oof_o, np.ones(18), ro), 18)
        f1_b_rule = f1(y, predict(oof_b, np.ones(18), rb), 18)
        ll_o = float(log_loss(y, oof_o, labels=list(range(18))))
        ll_b = float(log_loss(y, oof_b, labels=list(range(18))))
        row = {
            'variant': variant,
            'adv_auc_as_b_vs_bb': round(adv_auc, 5),
            'orig_argmax_f1': round(f1_o_arg, 6),
            'stress_argmax_f1': round(f1_b_arg, 6),
            'orig_unit_rule_f1': round(f1_o_rule, 6),
            'stress_unit_rule_f1': round(f1_b_rule, 6),
            'mean_unit_rule_f1': round(0.5 * (f1_o_rule + f1_b_rule), 6),
            'orig_logloss': round(ll_o, 5),
            'stress_logloss': round(ll_b, 5),
            'seconds': round(time.time() - vt0, 1),
        }
        results.append(row)
        print('RESULT', json.dumps(row), flush=True)
        np.savez_compressed(WORK / f'ablation_{variant}_lgb_oof.npz', oof_o=oof_o, oof_b=oof_b, y=y, sp=sp)

    (WORK / 'domain_shift_ablation_results.json').write_text(json.dumps(results, indent=2))
    print('DONE ALL in', round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
