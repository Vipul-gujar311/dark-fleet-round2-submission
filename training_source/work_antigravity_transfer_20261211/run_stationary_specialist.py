"""4-way Stationary-Family Specialist {at_anchor, rendezvous_wait, drifting_breakdown, other}.

Trained on ALL outer-training ships (original + A + B) across 5 spatial folds,
using M3 domain-treated features + physical_v4 + stationary_features (st_*).
Tests both CatBoost and LightGBM 4-way specialists and evaluates mass-preserving
conditional family blending with V3_CatBoost / M3_CatBoost across original & BB-stress B.
"""
import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / '.deps'))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from catboost import CatBoostClassifier, Pool
from evaluate_team_blends import f1, per_class_f1, predict, probabilities, rule_vector
from run_domain_shift_ablation import (
    BUNDLE, DATA, OBS, RANK_CADENCE, RANK_ENC, RANK_ENV, SEA_COORD_DROP, WORK,
    load_v3_float32, rank_transform_col,
)
from train_catboost_extension import CATS

OUT = WORK / 'stationary_specialist_5fold'
OUT.mkdir(parents=True, exist_ok=True)
P4_DIR = ROOT / 'artifacts' / 'physical_v4_features'
ST_DIR = WORK / 'stationary_features'
FAM = ['at_anchor', 'rendezvous_wait', 'drifting_breakdown']
RANK_COLS = RANK_ENV + RANK_CADENCE + RANK_ENC


def fast_fit_weights_reg(y_tr, p_tr, fixed_tr, reg=0.001, rounds=3, bounds=(0.35, 3.0)):
    """Vectorized coordinate ascent with L2 regularization on log(w)."""
    grid = np.exp(np.linspace(np.log(bounds[0]), np.log(bounds[1]), 25))
    k = p_tr.shape[1]
    n_rows = len(y_tr)
    row_idx = np.arange(n_rows)
    locked = fixed_tr >= 0
    w = np.ones(k, dtype=np.float64)

    def eval_f1(pred):
        true = np.bincount(y_tr, minlength=k)
        cnt = np.bincount(pred, minlength=k)
        corr = np.bincount(y_tr[y_tr == pred], minlength=k)
        return float(np.mean(2.0 * corr / np.maximum(1, true + cnt)))

    pred0 = (p_tr * w).argmax(1)
    pred0[locked] = fixed_tr[locked]
    best = eval_f1(pred0) - reg * float(np.sum(np.log(w) ** 2))

    # Precompute base counts for locked rows
    y_free = y_tr[~locked]
    p_free = p_tr[~locked]
    y_lock = y_tr[locked]
    f_lock = fixed_tr[locked]
    true_all = np.bincount(y_tr, minlength=k)
    cnt_lock = np.bincount(f_lock, minlength=k)
    corr_lock = np.bincount(y_lock[y_lock == f_lock], minlength=k)

    for _ in range(rounds):
        improved = False
        for c in range(k):
            weighted = p_free * w
            weighted[:, c] = -np.inf
            other = weighted.argmax(1)
            other_score = weighted[np.arange(len(p_free)), other]
            cur = w[c]
            other_log_sq = float(np.sum(np.log(w) ** 2)) - float(np.log(cur) ** 2)
            # Precompute counts when c is NOT chosen
            for g in grid:
                wins = (p_free[:, c] * g > other_score) | ((p_free[:, c] * g == other_score) & (c < other))
                pred_f = np.where(wins, c, other)
                cnt = cnt_lock + np.bincount(pred_f, minlength=k)
                corr = corr_lock + np.bincount(y_free[y_free == pred_f], minlength=k)
                macro = float(np.mean(2.0 * corr / np.maximum(1, true_all + cnt)))
                val = macro - reg * (other_log_sq + float(np.log(g) ** 2))
                if val > best + 1e-6:
                    best, cur, improved = val, g, True
            w[c] = cur
        if not improved:
            break
    return w / np.exp(np.log(w).mean())


def load_full_view(split, variant='', obs_view=None):
    x = load_v3_float32(split, variant=variant, obs_view=obs_view)
    stem = f'train_observation_{obs_view}_features' if (split == 'train' and obs_view in ('a', 'b')) else f'{split}_features'
    p4 = pd.read_parquet(P4_DIR / f'{stem}.parquet')
    if 'ship_id' in p4.columns:
        p4 = p4.set_index('ship_id')
    st = pd.read_parquet(ST_DIR / f'{stem}.parquet')
    if 'ship_id' in st.columns:
        st = st.set_index('ship_id')
    x = x.join(p4.loc[x.index]).join(st.loc[x.index])
    for c in p4.columns.tolist() + st.columns.tolist():
        x[c] = pd.to_numeric(x[c], errors='coerce').astype(np.float32).replace([np.inf, -np.inf], np.nan)
    return x


def prep_m3_source(xo, xa, xb, tr_mask):
    drops = [c for c in SEA_COORD_DROP if c in xo.columns]
    xo, xa, xb = xo.drop(columns=drops), xa.drop(columns=drops), xb.drop(columns=drops)
    for c in RANK_COLS:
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
    for c in RANK_COLS:
        if c in df_t.columns:
            df_t[c] = rank_transform_col(df_u[c].to_numpy(), df_t[c].to_numpy())
    return df_t


def cond_family_blend(p18, q4, fam_idx, beta):
    """Preserve exact total mass on fam_idx, blending conditional family probs geometrically."""
    if beta == 0.0:
        return p18.copy()
    out = p18.copy()
    pf = np.clip(p18[:, fam_idx], 1e-9, 1.0)
    mass = pf.sum(1, keepdims=True)
    p_cond = pf / np.maximum(mass, 1e-12)
    qf = np.clip(q4[:, :3], 1e-9, 1.0)
    q_cond = qf / np.maximum(qf.sum(1, keepdims=True), 1e-12)
    r_cond = np.exp((1.0 - beta) * np.log(p_cond) + beta * np.log(q_cond))
    r_cond /= r_cond.sum(1, keepdims=True)
    out[:, fam_idx] = mass * r_cond
    out /= out.sum(1, keepdims=True)
    return out


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    fam_idx = [lab2idx[c] for c in FAM]

    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())

    print('Loading M3 + p4 + st matrices...', flush=True)
    xo_base = load_full_view('train', obs_view=None)
    xa_base = load_full_view('train', obs_view='a').loc[xo_base.index]
    xb_base = load_full_view('train', obs_view='b').loc[xo_base.index]

    te_raw0 = load_full_view('test', variant='_raw')[xo_base.columns]
    un_raw0 = load_full_view('unlabelled', variant='_raw')[xo_base.columns]
    te_raw = prep_m3_target(te_raw0, un_raw0)
    del te_raw0, un_raw0
    gc.collect()

    reg = labels.join(folds, validate='one_to_one').loc[xo_base.index]
    y18 = reg['label'].map(lab2idx).to_numpy(dtype=int)
    sp = reg['spatial'].to_numpy(dtype=int)
    y4 = np.where(y18 == fam_idx[0], 0, np.where(y18 == fam_idx[1], 1, np.where(y18 == fam_idx[2], 2, 3)))

    cats = [c for c in CATS if c in te_raw.columns]
    for c in cats:
        te_raw[c] = te_raw[c].astype(str)

    oof_cat_o = np.zeros((len(y4), 4), dtype=np.float32)
    oof_cat_a = np.zeros((len(y4), 4), dtype=np.float32)
    oof_cat_b = np.zeros((len(y4), 4), dtype=np.float32)
    te_cat_raw = np.zeros((len(te_raw), 4), dtype=np.float32)

    oof_lgb_o = np.zeros((len(y4), 4), dtype=np.float32)
    oof_lgb_a = np.zeros((len(y4), 4), dtype=np.float32)
    oof_lgb_b = np.zeros((len(y4), 4), dtype=np.float32)
    te_lgb_raw = np.zeros((len(te_raw), 4), dtype=np.float32)

    cat_params = {
        'iterations': 450, 'depth': 5, 'learning_rate': 0.06, 'l2_leaf_reg': 8,
        'loss_function': 'MultiClass', 'random_seed': 20261211, 'thread_count': 8,
        'verbose': 0, 'allow_writing_files': False, 'random_strength': 1,
        'bootstrap_type': 'Bayesian', 'bagging_temperature': 1,
        'one_hot_max_size': 255, 'border_count': 64,
    }
    lgb_params = {
        'objective': 'multiclass', 'num_class': 4, 'learning_rate': 0.04, 'num_leaves': 31,
        'min_data_in_leaf': 105, 'lambda_l2': 6, 'feature_fraction': 0.75,
        'bagging_fraction': 0.85, 'bagging_freq': 1, 'verbosity': -1,
        'num_threads': 8, 'seed': 20261211,
    }

    te_cat_pool = Pool(te_raw, cat_features=cats)

    for k in range(5):
        ft0 = time.time()
        tr_m, va_m = sp != k, sp == k
        fold_cache = OUT / f'fold_{k}_specialist.npz'
        if fold_cache.exists():
            z = np.load(fold_cache)
            oof_cat_o[va_m], oof_cat_a[va_m], oof_cat_b[va_m] = z['cat_o'], z['cat_a'], z['cat_b']
            te_cat_raw += z['te_cat_raw'] / 5.0
            oof_lgb_o[va_m], oof_lgb_a[va_m], oof_lgb_b[va_m] = z['lgb_o'], z['lgb_a'], z['lgb_b']
            te_lgb_raw += z['te_lgb_raw'] / 5.0
            print(f'Loaded cached specialist fold {k}', flush=True)
            continue
        xo, xa, xb = prep_m3_source(xo_base, xa_base, xb_base, tr_m)

        # CatBoost view (str cats)
        xo_s, xa_s, xb_s = xo.copy(), xa.copy(), xb.copy()
        for c in cats:
            xo_s[c], xa_s[c], xb_s[c] = xo_s[c].astype(str), xa_s[c].astype(str), xb_s[c].astype(str)
        xx_s = pd.concat([xo_s.loc[tr_m], xa_s.loc[tr_m], xb_s.loc[tr_m]], axis=0)
        yy = np.tile(y4[tr_m], 3)
        cnt = np.bincount(y4[tr_m], minlength=4)
        cw = (cnt.max() / np.maximum(1, cnt)) ** 0.5
        m_cat = CatBoostClassifier(**cat_params)
        m_cat.fit(Pool(xx_s, yy, cat_features=cats, weight=cw[yy] / 3.0))
        c_o = m_cat.predict_proba(Pool(xo_s.loc[va_m], cat_features=cats)).astype(np.float32)
        c_a = m_cat.predict_proba(Pool(xa_s.loc[va_m], cat_features=cats)).astype(np.float32)
        c_b = m_cat.predict_proba(Pool(xb_s.loc[va_m], cat_features=cats)).astype(np.float32)
        c_te = m_cat.predict_proba(te_cat_pool).astype(np.float32)
        oof_cat_o[va_m], oof_cat_a[va_m], oof_cat_b[va_m] = c_o, c_a, c_b
        te_cat_raw += c_te / 5.0
        del xx_s, xo_s, xa_s, xb_s, m_cat
        gc.collect()

        # LightGBM view (aligned categoricals)
        te_l = te_raw.copy()
        for c in cats:
            levels = sorted(set(xo[c].astype(str)) | set(xa[c].astype(str)) | set(xb[c].astype(str)) | set(te_l[c].astype(str)))
            for df_c in [xo, xa, xb, te_l]:
                df_c[c] = pd.Categorical(df_c[c].astype(str), categories=levels)
        xx_l = pd.concat([xo.loc[tr_m], xa.loc[tr_m], xb.loc[tr_m]], axis=0)
        m_lgb = lgb.train(lgb_params, lgb.Dataset(xx_l, label=yy, weight=cw[yy] / 3.0), num_boost_round=400)
        l_o = m_lgb.predict(xo.loc[va_m]).astype(np.float32)
        l_a = m_lgb.predict(xa.loc[va_m]).astype(np.float32)
        l_b = m_lgb.predict(xb.loc[va_m]).astype(np.float32)
        l_te = m_lgb.predict(te_l).astype(np.float32)
        oof_lgb_o[va_m], oof_lgb_a[va_m], oof_lgb_b[va_m] = l_o, l_a, l_b
        te_lgb_raw += l_te / 5.0
        np.savez_compressed(
            fold_cache,
            cat_o=c_o, cat_a=c_a, cat_b=c_b, te_cat_raw=c_te,
            lgb_o=l_o, lgb_a=l_a, lgb_b=l_b, te_lgb_raw=l_te,
        )
        del xx_l, xo, xa, xb, te_l, m_lgb
        gc.collect()
        print(f'Specialist fold {k} done in {time.time() - ft0:.1f}s', flush=True)

    # Save specialist probabilities
    ids = xo_base.index.to_numpy(dtype=str)
    tids = te_raw.index.to_numpy(dtype=str)
    oof_blend_o = 0.5 * oof_cat_o + 0.5 * oof_lgb_o
    oof_blend_a = 0.5 * oof_cat_a + 0.5 * oof_lgb_a
    oof_blend_b = 0.5 * oof_cat_b + 0.5 * oof_lgb_b
    te_blend_raw = 0.5 * te_cat_raw + 0.5 * te_lgb_raw
    np.savez_compressed(
        OUT / 'specialist_predictions.npz',
        ids=ids, test_ids=tids, y4=y4, y18=y18, sp=sp,
        cat_o=oof_cat_o, cat_a=oof_cat_a, cat_b=oof_cat_b, te_cat_raw=te_cat_raw,
        lgb_o=oof_lgb_o, lgb_a=oof_lgb_a, lgb_b=oof_lgb_b, te_lgb_raw=te_lgb_raw,
        blend_o=oof_blend_o, blend_a=oof_blend_a, blend_b=oof_blend_b, te_blend_raw=te_blend_raw,
    )

    # Standalone 4-way metrics (within stationary family & overall 4-way)
    for mname, qo, qb in [('Cat4', oof_cat_o, oof_cat_b), ('LGB4', oof_lgb_o, oof_lgb_b), ('Blend4', oof_blend_o, oof_blend_b)]:
        aucs_o = {FAM[i]: float(roc_auc_score((y4 == i).astype(int), qo[:, i])) for i in range(3)}
        aucs_b = {FAM[i]: float(roc_auc_score((y4 == i).astype(int), qb[:, i])) for i in range(3)}
        # Conditional among true stationary ships
        m_stat = y4 < 3
        cf1_o = per_class_f1(y4[m_stat], qo[m_stat, :3].argmax(1), 3)
        cf1_b = per_class_f1(y4[m_stat], qb[m_stat, :3].argmax(1), 3)
        print(f'{mname} 4-way AUCs orig={aucs_o} | stress={aucs_b}', flush=True)
        print(f'{mname} within-stationary F1 orig={cf1_o.round(4).tolist()} stress={cf1_b.round(4).tolist()}', flush=True)

    # Now evaluate mass-preserving conditional blend onto V3_CatBoost (18-class)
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

    results = []
    for beta in [0.0, 0.15, 0.30, 0.50, 0.70]:
        po_m = cond_family_blend(po_v3, oof_blend_o, fam_idx, beta)
        pa_m = cond_family_blend(pa_v3, oof_blend_a, fam_idx, beta)
        pb_m = cond_family_blend(pb_v3, oof_blend_b, fam_idx, beta)
        pred_o = np.zeros(len(y18), dtype=int)
        pred_b = np.zeros(len(y18), dtype=int)
        for k in range(5):
            tr, va = sp != k, sp == k
            w = fast_fit_weights_reg(np.tile(y18[tr], 2), np.vstack([po_m[tr], pa_m[tr]]), np.r_[ro[tr], ra[tr]], reg=0.001)
            pred_o[va] = predict(po_m[va], w, ro[va])
            pred_b[va] = predict(pb_m[va], w, rb[va])
        fo = f1(y18, pred_o, 18)
        fb = f1(y18, pred_b, 18)
        fco = per_class_f1(y18, pred_o, 18)
        fcb = per_class_f1(y18, pred_b, 18)
        row = {
            'beta': beta,
            'orig_f1': round(fo, 6),
            'stress_f1': round(fb, 6),
            'mean_f1': round(0.5 * (fo + fb), 6),
            'stat_orig': {FAM[j]: round(float(fco[fam_idx[j]]), 4) for j in range(3)},
            'stat_stress': {FAM[j]: round(float(fcb[fam_idx[j]]), 4) for j in range(3)},
        }
        results.append(row)
        print('COND_BLEND', json.dumps(row), flush=True)

    (OUT / 'results.json').write_text(json.dumps(results, indent=2))
    print(f'DONE stationary specialist in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
