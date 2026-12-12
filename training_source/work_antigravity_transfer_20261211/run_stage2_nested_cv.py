"""Strict 5x4 Nested Spatial CV for Stage-2 Encounter Graph + Constrained Calibration.

Zero outer-validation leakage:
- Inside outer fold k, all Stage-1 (and stationary specialist) features for sp != k
  come from outer_fold_{k}_inner_oof.npz (models trained on sp != k and != j).
- For sp == k, Stage-1 features come from outer models M_{-k} (trained on sp != k).
- Stage-2 is trained inside sp != k, and its 4-fold inner OOF is used to select
  the Stage-1/Stage-2 blend weight gamma and regularized log-multipliers w_k.
- Evaluates ONCE on outer_val sp == k across both original and BB-stress B views,
  computing paired spatial-block bootstrap uncertainty.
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

from evaluate_team_blends import f1, per_class_f1, predict, probabilities, rule_vector
from run_domain_shift_ablation import BUNDLE, DATA, OBS, WORK
from run_stage1_diverse import EG_DIR, ST_DIR, TM_DIR, load_rich_matrix
from run_stationary_specialist import FAM, cond_family_blend, fast_fit_weights_reg
from train_catboost_extension import RAW_CLASSES

OUT = WORK / 'stage2_nested_cv'
OUT.mkdir(parents=True, exist_ok=True)


def geo(ps, ws):
    out = np.zeros_like(ps[0], dtype=np.float64)
    for p, w in zip(ps, ws):
        out += w * np.log(np.clip(p, 1e-9, 1.0))
    out = np.exp(out)
    return (out / out.sum(1, keepdims=True)).astype(np.float32)


def build_edge_index(edges_path, ship_ids):
    id_map = {s: i for i, s in enumerate(ship_ids)}
    edges = pd.read_parquet(edges_path)
    u = edges['ship_a'].map(id_map).to_numpy()
    v = edges['ship_b'].map(id_map).to_numpy()
    keep = np.isfinite(u) & np.isfinite(v)
    edges = edges.loc[keep].copy()
    u = u[keep].astype(np.int32)
    v = v[keep].astype(np.int32)
    w = edges['weight'].to_numpy(dtype=np.float32)

    # Sort by (u, -weight) for top-1 partner lookup
    order = np.lexsort((-w, u))
    u, v, w = u[order], v[order], w[order]
    n = len(ship_ids)
    top1 = np.full(n, -1, dtype=np.int32)
    first_mask = np.r_[True, u[1:] != u[:-1]]
    top1[u[first_mask]] = v[first_mask]
    w_sum = np.zeros(n, dtype=np.float32)
    np.add.at(w_sum, u, w)
    return u, v, w, top1, w_sum


def make_stage2_matrix(p_s1, q_l4, rules_vec, ship_ctx_df, edge_idx, classes):
    n = len(ship_ctx_df)
    u, v, w, top1, w_sum = edge_idx
    has_p = (top1 >= 0).astype(np.float32)
    safe_top1 = np.maximum(top1, 0)

    # Top-1 partner Stage-1 probs (NaN where no partner)
    p1 = np.where(has_p[:, None] > 0, p_s1[safe_top1], np.nan).astype(np.float32)
    # Edge-weighted mean partner probs
    p_acc = np.zeros((n, 18), dtype=np.float64)
    np.add.at(p_acc, u, w[:, None].astype(np.float64) * p_s1[v])
    pw = np.where(w_sum[:, None] > 0, p_acc / np.maximum(w_sum[:, None], 1e-9), np.nan).astype(np.float32)

    # Max across partners for encounter classes
    pair_cls = [classes.index(c) for c in ['fuel_transfer', 'catch_transshipment', 'rescue_assist', 'identity_swap', 'rendezvous_wait']]
    pmax = np.full((n, len(pair_cls)), np.nan, dtype=np.float32)
    sub_p = p_s1[v][:, pair_cls]
    for j in range(len(pair_cls)):
        tmp = np.zeros(n, dtype=np.float32)
        np.maximum.at(tmp, u, sub_p[:, j])
        pmax[:, j] = np.where(has_p > 0, tmp, np.nan)

    # Partner rule flags (label-free!)
    rule_classes = ['fuel_transfer', 'catch_transshipment', 'gps_spoofing', 'identity_swap']
    rule_ids = [classes.index(c) for c in rule_classes]
    p1_rules = np.column_stack([((rules_vec[safe_top1] == rid) & (has_p > 0)).astype(np.float32) for rid in rule_ids])
    any_rules = []
    for rid in rule_ids:
        tmp = np.zeros(n, dtype=np.float32)
        np.maximum.at(tmp, u, (rules_vec[v] == rid).astype(np.float32))
        any_rules.append(tmp)
    any_rules = np.column_stack(any_rules)

    # Own log-probs + probs + specialist + context
    own_log = np.log(np.clip(p_s1, 1e-6, 1.0)).astype(np.float32)
    p1_log = np.log(np.clip(p1, 1e-6, 1.0)).astype(np.float32)

    cols = (
        [f's1_p_{c}' for c in classes]
        + [f's1_log_{c}' for c in classes]
        + ['l4_anchor', 'l4_rend', 'l4_drift', 'l4_other']
        + [f'p1_p_{c}' for c in classes]
        + [f'p1_log_{c}' for c in classes]
        + [f'pw_p_{c}' for c in classes]
        + [f'pmax_{classes[j]}' for j in pair_cls]
        + [f'p1_rule_{c}' for c in rule_classes]
        + [f'any_p_rule_{c}' for c in rule_classes]
        + ['has_partner']
    )
    arr = np.hstack([p_s1, own_log, q_l4, p1, p1_log, pw, pmax, p1_rules, any_rules, has_p[:, None]])
    df = pd.DataFrame(arr, index=ship_ctx_df.index, columns=cols)
    df = pd.concat([df, ship_ctx_df], axis=1)
    return df


def extract_ctx(df):
    ctx_cols = [
        'vessel_type', 'length_n', 'sog_med', 'dshore_med',
        'f_nav1', 'f_nav2', 'f_nav7', 'f_lic', 'f_mpa',
        'mpa_signed_dist_min_km', 'st_max_drop_1h', 'st_slow_speed_geom_kn',
        'gd_pregap_rssi_res_min', 'gd_gap_dist_excess_km',
        'eg_n_edges2', 'eg_top1_n_slots_2km', 'eg_top1_min_dist_km',
        'eg_top1_span_h', 'eg_top1_both_slow_share', 'eg_top1_asym_share', 'eg_top1_mean_dsog',
    ]
    sub = df[[c for c in ctx_cols if c in df.columns]].copy()
    if 'vessel_type' in sub.columns:
        sub['vessel_type'] = sub['vessel_type'].astype('category')
    return sub


def r_obs(path_obs, vt, ids, lab2idx):
    df = pd.read_parquet(path_obs, columns=['ship_id', 'n_dim_changes', 'n_jumps', 'n_draught_changes']).set_index('ship_id').loc[ids]
    dim = df['n_dim_changes'].fillna(0).to_numpy() > 0
    jump = df['n_jumps'].fillna(0).to_numpy() > 0
    dr = df['n_draught_changes'].fillna(0).to_numpy() > 0
    out = np.full(len(df), -1, dtype=int)
    for c, m in [
        ('fuel_transfer', dr & ~dim & np.isin(vt, ['cargo', 'tanker', 'bunker'])),
        ('catch_transshipment', dr & ~dim & np.isin(vt, ['fishing', 'reefer'])),
        ('gps_spoofing', jump & ~dim),
        ('identity_swap', dim),
    ]:
        out[m] = lab2idx[c]
    return out


def block_bootstrap_ci(y, pred_ref, pred_cand, blocks, reps=1000, seed=20261211):
    cluster, groups = pd.factorize(blocks, sort=True)
    k = 18
    def suff(pr):
        cm = np.zeros((len(groups), k, k), dtype=np.int64)
        np.add.at(cm, (cluster, y, pr), 1)
        return cm
    cm_r, cm_c = suff(pred_ref), suff(pred_cand)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(reps, len(groups)))
    deltas = np.empty(reps, dtype=np.float64)
    for i, d in enumerate(draws):
        cr = cm_r[d].sum(0)
        cc = cm_c[d].sum(0)
        fr = 2.0 * np.diag(cr) / np.maximum(1, cr.sum(0) + cr.sum(1))
        fc = 2.0 * np.diag(cc) / np.maximum(1, cc.sum(0) + cc.sum(1))
        deltas[i] = fc.mean() - fr.mean()
    return np.quantile(deltas, [0.025, 0.975]).tolist(), float((deltas > 0).mean())


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    fam_idx = [lab2idx[c] for c in FAM]
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())

    # Canonical train ship order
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

    ctx_o = extract_ctx(xo_rich)
    ctx_a = extract_ctx(xa_rich)
    ctx_b = extract_ctx(xb_rich)
    del xo_rich, xa_rich, xb_rich
    gc.collect()

    ef = pd.read_csv(BUNDLE / 'evidence_flags_train.csv').set_index('ship_id').loc[ids]
    ro = rule_vector(ef, classes, cfg['rule_order_last_wins'])
    vt = pd.read_parquet(BUNDLE / 'features' / 'side_v1.parquet', columns=['ship_id', 'vessel_type']).set_index('ship_id').loc[ids, 'vessel_type'].astype(str).to_numpy()
    ra = r_obs(OBS / 'train_observation_a.parquet', vt, ids, lab2idx)
    rb = r_obs(OBS / 'train_observation_b.parquet', vt, ids, lab2idx)

    # Outer Stage-1 OOF probabilities (M_{-k} evaluated on fold k!)
    v3dir = ROOT / 'artifacts' / 'domain_v3_final' / 'cat_temporal_20261211'
    s1dir = WORK / 'stage1_diverse_5fold'
    z_sp = np.load(WORK / 'stationary_specialist_5fold' / 'specialist_predictions.npz')
    sp_ord = pd.Index(z_sp['ids']).get_indexer(ids)

    outer_s1 = {}
    for view, stem in [('o', 'oof'), ('a', 'oof_observation_a'), ('b', 'oof_observation_b')]:
        _, pv3 = probabilities(v3dir / f'{stem}_probabilities.csv', classes, ids)
        _, pet = probabilities(s1dir / 'et_v5' / f'{stem}_probabilities.csv', classes, ids)
        _, plgb = probabilities(s1dir / 'lgb_v5' / f'{stem}_probabilities.csv', classes, ids)
        outer_s1[view] = geo([pv3, pet, plgb], [0.40, 0.45, 0.15])
    outer_l4 = {'o': z_sp['lgb_o'][sp_ord], 'a': z_sp['lgb_a'][sp_ord], 'b': z_sp['lgb_b'][sp_ord]}

    edge_as = build_edge_index(EG_DIR / 'as_edges.parquet', ids)

    # Strict Nested 5x4 CV arrays
    nest_s1_o = np.zeros(len(y), dtype=int)
    nest_s1_b = np.zeros(len(y), dtype=int)
    nest_s1spec_o = np.zeros(len(y), dtype=int)
    nest_s1spec_b = np.zeros(len(y), dtype=int)
    nest_s2_o = np.zeros(len(y), dtype=int)
    nest_s2_b = np.zeros(len(y), dtype=int)

    oof_s2_prob_o = np.zeros((len(y), 18), dtype=np.float32)
    oof_s2_prob_b = np.zeros((len(y), 18), dtype=np.float32)
    chosen_gammas = []
    chosen_betas = []

    s2_params = {
        'objective': 'multiclass', 'num_class': 18, 'learning_rate': 0.04, 'num_leaves': 15,
        'min_data_in_leaf': 140, 'lambda_l2': 20.0, 'feature_fraction': 0.70,
        'bagging_fraction': 0.85, 'bagging_freq': 1, 'verbosity': -1,
        'num_threads': 8, 'seed': 20261211,
    }

    inner_dir = WORK / 'nested_inner_oof'
    for k in range(5):
        ft0 = time.time()
        in_m = sp != k
        va_m = sp == k
        zin = np.load(inner_dir / f'outer_fold_{k}_inner_oof.npz')
        assert np.array_equal(zin['ids'], ids)

        # Construct leak-free Stage-1 probability array for fold k:
        # For sp != k: use M_{-{k,j}} (from zin). For sp == k: use M_{-k} (from outer_s1).
        s1_k = {}
        l4_k = {}
        for v in ['o', 'a', 'b']:
            s1_in = geo([zin[f'v3_{v}'], zin[f'et_{v}'], zin[f'lgb_{v}']], [0.40, 0.45, 0.15])
            p_full = np.where(in_m[:, None], s1_in, outer_s1[v])
            s1_k[v] = p_full
            l4_k[v] = np.where(in_m[:, None], zin[f'l4_{v}'], outer_l4[v])

        # 1) Strict Baseline: Stage-1 alone (weights fit on genuine inner OOF!)
        w_s1 = fast_fit_weights_reg(
            np.tile(y[in_m], 2), np.vstack([s1_k['o'][in_m], s1_k['a'][in_m]]),
            np.r_[ro[in_m], ra[in_m]], reg=0.001,
        )
        nest_s1_o[va_m] = predict(s1_k['o'][va_m], w_s1, ro[va_m])
        nest_s1_b[va_m] = predict(s1_k['b'][va_m], w_s1, rb[va_m])

        # 2) Strict Stage-1 + Stationary Specialist (beta selected strictly on inner OOF!)
        best_beta, best_b_score = 0.0, -1.0
        for beta in [0.0, 0.10, 0.15, 0.20]:
            po_in = cond_family_blend(s1_k['o'][in_m], l4_k['o'][in_m], fam_idx, beta)
            pa_in = cond_family_blend(s1_k['a'][in_m], l4_k['a'][in_m], fam_idx, beta)
            # Inner 4-fold check for beta inside sp != k
            inner_folds = sp[in_m]
            p_chk = np.zeros(in_m.sum(), dtype=int)
            for j in np.unique(inner_folds):
                itr, iva = inner_folds != j, inner_folds == j
                wj = fast_fit_weights_reg(np.tile(y[in_m][itr], 2), np.vstack([po_in[itr], pa_in[itr]]), np.r_[ro[in_m][itr], ra[in_m][itr]], reg=0.001)
                p_chk[iva] = predict(po_in[iva], wj, ro[in_m][iva])
            sc = f1(y[in_m], p_chk, 18)
            if sc > best_b_score:
                best_b_score, best_beta = sc, beta
        chosen_betas.append(best_beta)
        po_spec = cond_family_blend(s1_k['o'], l4_k['o'], fam_idx, best_beta)
        pa_spec = cond_family_blend(s1_k['a'], l4_k['a'], fam_idx, best_beta)
        pb_spec = cond_family_blend(s1_k['b'], l4_k['b'], fam_idx, best_beta)
        w_spec = fast_fit_weights_reg(
            np.tile(y[in_m], 2), np.vstack([po_spec[in_m], pa_spec[in_m]]),
            np.r_[ro[in_m], ra[in_m]], reg=0.001,
        )
        nest_s1spec_o[va_m] = predict(po_spec[va_m], w_spec, ro[va_m])
        nest_s1spec_b[va_m] = predict(pb_spec[va_m], w_spec, rb[va_m])

        # 3) Build Stage-2 Encounter Graph matrices (zero outer_val leakage!)
        X2_o = make_stage2_matrix(po_spec, l4_k['o'], ro, ctx_o, edge_as, classes)
        X2_a = make_stage2_matrix(pa_spec, l4_k['a'], ra, ctx_a, edge_as, classes)
        X2_b = make_stage2_matrix(pb_spec, l4_k['b'], rb, ctx_b, edge_as, classes)

        # Get 4-fold inner OOF of Stage-2 inside sp != k so gamma & w_s2 fit cleanly
        s2_in_o = np.zeros((in_m.sum(), 18), dtype=np.float32)
        s2_in_a = np.zeros((in_m.sum(), 18), dtype=np.float32)
        inner_idx = np.flatnonzero(in_m)
        inner_sp = sp[in_m]
        for j in np.unique(inner_sp):
            itr_loc = inner_sp != j
            iva_loc = inner_sp == j
            itr_abs = inner_idx[itr_loc]
            iva_abs = inner_idx[iva_loc]
            xx_in = pd.concat([X2_o.iloc[itr_abs], X2_a.iloc[itr_abs], X2_b.iloc[itr_abs]], axis=0)
            yy_in = np.tile(y[itr_abs], 3)
            cnt_in = np.bincount(y[itr_abs], minlength=18)
            cw_in = (cnt_in.max() / np.maximum(1, cnt_in)) ** 0.5
            m_in = lgb.train(s2_params, lgb.Dataset(xx_in, label=yy_in, weight=cw_in[yy_in] / 3.0), num_boost_round=180)
            s2_in_o[iva_loc] = m_in.predict(X2_o.iloc[iva_abs]).astype(np.float32)
            s2_in_a[iva_loc] = m_in.predict(X2_a.iloc[iva_abs]).astype(np.float32)
            del xx_in, m_in

        # Select gamma in predefined small grid {0.0, 0.15, 0.25, 0.35} on genuine inner OOF!
        best_gamma, best_g_score, best_w2 = 0.0, -1.0, None
        for gamma in [0.0, 0.15, 0.25, 0.35]:
            po_g = geo([po_spec[in_m], s2_in_o], [1.0 - gamma, gamma]) if gamma > 0 else po_spec[in_m]
            pa_g = geo([pa_spec[in_m], s2_in_a], [1.0 - gamma, gamma]) if gamma > 0 else pa_spec[in_m]
            wg = fast_fit_weights_reg(np.tile(y[in_m], 2), np.vstack([po_g, pa_g]), np.r_[ro[in_m], ra[in_m]], reg=0.001)
            # Check inner 4-fold score of blend
            p_chk = np.zeros(in_m.sum(), dtype=int)
            for j in np.unique(inner_sp):
                itr, iva = inner_sp != j, inner_sp == j
                wj = fast_fit_weights_reg(np.tile(y[in_m][itr], 2), np.vstack([po_g[itr], pa_g[itr]]), np.r_[ro[in_m][itr], ra[in_m][itr]], reg=0.001)
                p_chk[iva] = predict(po_g[iva], wj, ro[in_m][iva])
            sc = f1(y[in_m], p_chk, 18)
            if sc > best_g_score:
                best_g_score, best_gamma, best_w2 = sc, gamma, wg
        chosen_gammas.append(best_gamma)

        # Fit final Stage-2 model on ALL sp != k (using inner OOF X2) and evaluate ONCE on sp == k
        xx_full = pd.concat([X2_o.iloc[in_m], X2_a.iloc[in_m], X2_b.iloc[in_m]], axis=0)
        yy_full = np.tile(y[in_m], 3)
        cnt_f = np.bincount(y[in_m], minlength=18)
        cw_f = (cnt_f.max() / np.maximum(1, cnt_f)) ** 0.5
        m_s2 = lgb.train(s2_params, lgb.Dataset(xx_full, label=yy_full, weight=cw_f[yy_full] / 3.0), num_boost_round=180)
        m_s2.save_model(str(OUT / f's2_fold_{k}.txt'))

        s2_val_o = m_s2.predict(X2_o.iloc[va_m]).astype(np.float32)
        s2_val_b = m_s2.predict(X2_b.iloc[va_m]).astype(np.float32)
        oof_s2_prob_o[va_m] = s2_val_o
        oof_s2_prob_b[va_m] = s2_val_b

        blend_val_o = geo([po_spec[va_m], s2_val_o], [1.0 - best_gamma, best_gamma]) if best_gamma > 0 else po_spec[va_m]
        blend_val_b = geo([pb_spec[va_m], s2_val_b], [1.0 - best_gamma, best_gamma]) if best_gamma > 0 else pb_spec[va_m]
        nest_s2_o[va_m] = predict(blend_val_o, best_w2, ro[va_m])
        nest_s2_b[va_m] = predict(blend_val_b, best_w2, rb[va_m])

        print(
            f'Outer fold {k} ({time.time()-ft0:.1f}s) | beta={best_beta} gamma={best_gamma} | '
            f'S1={f1(y[va_m], nest_s1_o[va_m], 18):.4f}/{f1(y[va_m], nest_s1_b[va_m], 18):.4f} -> '
            f'S1+Spec={f1(y[va_m], nest_s1spec_o[va_m], 18):.4f}/{f1(y[va_m], nest_s1spec_b[va_m], 18):.4f} -> '
            f'S1+Spec+S2={f1(y[va_m], nest_s2_o[va_m], 18):.4f}/{f1(y[va_m], nest_s2_b[va_m], 18):.4f}',
            flush=True,
        )
        del X2_o, X2_a, X2_b, xx_full, m_s2
        gc.collect()

    # Paired spatial-block bootstrap vs V3_CatD5 (strict spatial nested reg=0.001)
    _, pv3_o = probabilities(v3dir / 'oof_probabilities.csv', classes, ids)
    _, pv3_a = probabilities(v3dir / 'oof_observation_a_probabilities.csv', classes, ids)
    _, pv3_b = probabilities(v3dir / 'oof_observation_b_probabilities.csv', classes, ids)
    v3_o_pred = np.zeros(len(y), dtype=int)
    v3_b_pred = np.zeros(len(y), dtype=int)
    for k in range(5):
        tr, va = sp != k, sp == k
        wv3 = fast_fit_weights_reg(np.tile(y[tr], 2), np.vstack([pv3_o[tr], pv3_a[tr]]), np.r_[ro[tr], ra[tr]], reg=0.001)
        v3_o_pred[va] = predict(pv3_o[va], wv3, ro[va])
        v3_b_pred[va] = predict(pv3_b[va], wv3, rb[va])

    summary = {
        'chosen_betas': chosen_betas,
        'chosen_gammas': chosen_gammas,
        'models': {},
    }
    for name, po_p, pb_p in [
        ('V3_CatD5_ref', v3_o_pred, v3_b_pred),
        ('Stage1_Trio_Strict', nest_s1_o, nest_s1_b),
        ('Stage1_Plus_Spec_Strict', nest_s1spec_o, nest_s1spec_b),
        ('Stage1_Spec_Stage2Graph_Strict', nest_s2_o, nest_s2_b),
    ]:
        fo, fb = f1(y, po_p, 18), f1(y, pb_p, 18)
        ci_o, pos_o = block_bootstrap_ci(y, v3_o_pred, po_p, blocks)
        ci_b, pos_b = block_bootstrap_ci(y, v3_b_pred, pb_p, blocks)
        summary['models'][name] = {
            'orig_f1': round(fo, 6), 'stress_f1': round(fb, 6), 'mean_f1': round(0.5 * (fo + fb), 6),
            'delta_orig_vs_v3': round(fo - f1(y, v3_o_pred, 18), 6),
            'delta_stress_vs_v3': round(fb - f1(y, v3_b_pred, 18), 6),
            'block_boot95_orig': ci_o, 'p_pos_orig': pos_o,
            'block_boot95_stress': ci_b, 'p_pos_stress': pos_b,
            'per_class_orig': dict(zip(classes, per_class_f1(y, po_p, 18).round(4).tolist())),
        }

    np.savez_compressed(
        OUT / 'strict_nested_predictions.npz',
        ids=ids, y=y, sp=sp, blocks=blocks,
        v3_o=v3_o_pred, v3_b=v3_b_pred,
        s1_o=nest_s1_o, s1_b=nest_s1_b,
        s1spec_o=nest_s1spec_o, s1spec_b=nest_s1spec_b,
        s2_o=nest_s2_o, s2_b=nest_s2_b,
        oof_s2_prob_o=oof_s2_prob_o, oof_s2_prob_b=oof_s2_prob_b,
    )
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('\n=== STRICT NESTED 5x4 SPATIAL CV SUMMARY ===', flush=True)
    for k_name, m_val in summary['models'].items():
        print(f"{k_name:32s}: orig={m_val['orig_f1']:.6f} stress={m_val['stress_f1']:.6f} mean={m_val['mean_f1']:.6f} | d_orig={m_val['delta_orig_vs_v3']:+.6f} {m_val['block_boot95_orig']} | d_stress={m_val['delta_stress_vs_v3']:+.6f} {m_val['block_boot95_stress']}", flush=True)
    print(f'DONE Stage-2 strict nested CV in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
