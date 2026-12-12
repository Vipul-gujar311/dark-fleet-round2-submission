"""Ablation of Stage-2 Encounter Graph under strict 5x4 nested spatial CV.

Compares:
1. S1_Trio (without forcing cond_family_blend) + regular Stage-2 (no init_score)
2. S1_Trio + Residual Stage-2 (LightGBM init_score = log(S1_Trio), learning pure
   partner-graph + specialist + key-context log-odds residuals!)
3. Check S1 weights [0.45 V3, 0.40 ET, 0.15 LGB] vs [0.40 V3, 0.45 ET, 0.15 LGB].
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
from run_stage1_diverse import EG_DIR, load_rich_matrix
from run_stage2_nested_cv import block_bootstrap_ci, build_edge_index, extract_ctx, geo, r_obs
from run_stationary_specialist import fast_fit_weights_reg

OUT = WORK / 'stage2_residual_ablation'
OUT.mkdir(parents=True, exist_ok=True)


def make_partner_residual_matrix(p_s1, q_l4, rules_vec, ship_ctx_df, edge_idx, classes):
    """Compact matrix focused on partner signals, specialist, and own context."""
    n = len(ship_ctx_df)
    u, v, w, top1, w_sum = edge_idx
    has_p = (top1 >= 0).astype(np.float32)
    safe_top1 = np.maximum(top1, 0)

    p1 = np.where(has_p[:, None] > 0, p_s1[safe_top1], np.nan).astype(np.float32)
    p_acc = np.zeros((n, 18), dtype=np.float64)
    np.add.at(p_acc, u, w[:, None].astype(np.float64) * p_s1[v])
    pw = np.where(w_sum[:, None] > 0, p_acc / np.maximum(w_sum[:, None], 1e-9), np.nan).astype(np.float32)

    pair_cls = [classes.index(c) for c in ['fuel_transfer', 'catch_transshipment', 'rescue_assist', 'identity_swap', 'rendezvous_wait']]
    pmax = np.full((n, len(pair_cls)), np.nan, dtype=np.float32)
    sub_p = p_s1[v][:, pair_cls]
    for j in range(len(pair_cls)):
        tmp = np.zeros(n, dtype=np.float32)
        np.maximum.at(tmp, u, sub_p[:, j])
        pmax[:, j] = np.where(has_p > 0, tmp, np.nan)

    rule_classes = ['fuel_transfer', 'catch_transshipment', 'gps_spoofing', 'identity_swap']
    rule_ids = [classes.index(c) for c in rule_classes]
    p1_rules = np.column_stack([((rules_vec[safe_top1] == rid) & (has_p > 0)).astype(np.float32) for rid in rule_ids])
    any_rules = []
    for rid in rule_ids:
        tmp = np.zeros(n, dtype=np.float32)
        np.maximum.at(tmp, u, (rules_vec[v] == rid).astype(np.float32))
        any_rules.append(tmp)
    any_rules = np.column_stack(any_rules)

    # Compact own-prob summary (entropy, top prob) + stationary specialist + partner features
    ent = (-np.sum(np.clip(p_s1, 1e-9, 1.0) * np.log(np.clip(p_s1, 1e-9, 1.0)), axis=1, keepdims=True)).astype(np.float32)
    p1_log = np.log(np.clip(p1, 1e-6, 1.0)).astype(np.float32)
    own_log = np.log(np.clip(p_s1, 1e-6, 1.0)).astype(np.float32)

    cols = (
        [f's1_log_{c}' for c in classes]
        + ['s1_entropy']
        + ['l4_anchor', 'l4_rend', 'l4_drift', 'l4_other']
        + [f'p1_p_{c}' for c in classes]
        + [f'p1_log_{c}' for c in classes]
        + [f'pw_p_{c}' for c in classes]
        + [f'pmax_{classes[j]}' for j in pair_cls]
        + [f'p1_rule_{c}' for c in rule_classes]
        + [f'any_p_rule_{c}' for c in rule_classes]
        + ['has_partner']
    )
    arr = np.hstack([own_log, ent, q_l4, p1, p1_log, pw, pmax, p1_rules, any_rules, has_p[:, None]])
    df = pd.DataFrame(arr, index=ship_ctx_df.index, columns=cols)
    return pd.concat([df, ship_ctx_df], axis=1)


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())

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

    ctx_o, ctx_a, ctx_b = extract_ctx(xo_rich), extract_ctx(xa_rich), extract_ctx(xb_rich)
    del xo_rich, xa_rich, xb_rich
    gc.collect()

    ef = pd.read_csv(BUNDLE / 'evidence_flags_train.csv').set_index('ship_id').loc[ids]
    ro = rule_vector(ef, classes, cfg['rule_order_last_wins'])
    vt = pd.read_parquet(BUNDLE / 'features' / 'side_v1.parquet', columns=['ship_id', 'vessel_type']).set_index('ship_id').loc[ids, 'vessel_type'].astype(str).to_numpy()
    ra = r_obs(OBS / 'train_observation_a.parquet', vt, ids, lab2idx)
    rb = r_obs(OBS / 'train_observation_b.parquet', vt, ids, lab2idx)

    v3dir = ROOT / 'artifacts' / 'domain_v3_final' / 'cat_temporal_20261211'
    s1dir = WORK / 'stage1_diverse_5fold'
    z_sp = np.load(WORK / 'stationary_specialist_5fold' / 'specialist_predictions.npz')
    sp_ord = pd.Index(z_sp['ids']).get_indexer(ids)

    outer_models = {}
    for mname, path_dir in [('v3', v3dir), ('et', s1dir / 'et_v5'), ('lgb', s1dir / 'lgb_v5')]:
        outer_models[mname] = {}
        for view, stem in [('o', 'oof'), ('a', 'oof_observation_a'), ('b', 'oof_observation_b')]:
            _, p = probabilities(path_dir / f'{stem}_probabilities.csv', classes, ids)
            outer_models[mname][view] = p
    outer_l4 = {'o': z_sp['lgb_o'][sp_ord], 'a': z_sp['lgb_a'][sp_ord], 'b': z_sp['lgb_b'][sp_ord]}
    edge_as = build_edge_index(EG_DIR / 'as_edges.parquet', ids)
    inner_dir = WORK / 'nested_inner_oof'

    res_params = {
        'objective': 'multiclass', 'num_class': 18, 'learning_rate': 0.03, 'num_leaves': 15,
        'min_data_in_leaf': 150, 'lambda_l2': 30.0, 'feature_fraction': 0.70,
        'bagging_fraction': 0.85, 'bagging_freq': 1, 'verbosity': -1,
        'num_threads': 8, 'seed': 20261211,
    }

    # Test two S1 weights: [0.45, 0.40, 0.15] and [0.40, 0.45, 0.15] with residual S2
    for tag, s1_ws in [('45V3_40ET_15LGB', [0.45, 0.40, 0.15]), ('40V3_45ET_15LGB', [0.40, 0.45, 0.15])]:
        pred_s1_o = np.zeros(len(y), dtype=int); pred_s1_b = np.zeros(len(y), dtype=int)
        pred_res_o = np.zeros(len(y), dtype=int); pred_res_b = np.zeros(len(y), dtype=int)
        pred_mix_o = np.zeros(len(y), dtype=int); pred_mix_b = np.zeros(len(y), dtype=int)
        res_prob_o = np.zeros((len(y), 18), dtype=np.float32)
        res_prob_b = np.zeros((len(y), 18), dtype=np.float32)
        chosen_alphas = []

        for k in range(5):
            in_m, va_m = sp != k, sp == k
            zin = np.load(inner_dir / f'outer_fold_{k}_inner_oof.npz')
            s1_k, l4_k = {}, {}
            for v in ['o', 'a', 'b']:
                s1_in = geo([zin[f'v3_{v}'], zin[f'et_{v}'], zin[f'lgb_{v}']], s1_ws)
                s1_out = geo([outer_models['v3'][v], outer_models['et'][v], outer_models['lgb'][v]], s1_ws)
                s1_k[v] = np.where(in_m[:, None], s1_in, s1_out)
                l4_k[v] = np.where(in_m[:, None], zin[f'l4_{v}'], outer_l4[v])

            # Pure S1 strict nested
            w_s1 = fast_fit_weights_reg(np.tile(y[in_m], 2), np.vstack([s1_k['o'][in_m], s1_k['a'][in_m]]), np.r_[ro[in_m], ra[in_m]], reg=0.001)
            pred_s1_o[va_m] = predict(s1_k['o'][va_m], w_s1, ro[va_m])
            pred_s1_b[va_m] = predict(s1_k['b'][va_m], w_s1, rb[va_m])

            # Residual Stage-2 (init_score = log(S1))
            X2_o = make_partner_residual_matrix(s1_k['o'], l4_k['o'], ro, ctx_o, edge_as, classes)
            X2_a = make_partner_residual_matrix(s1_k['a'], l4_k['a'], ra, ctx_a, edge_as, classes)
            X2_b = make_partner_residual_matrix(s1_k['b'], l4_k['b'], rb, ctx_b, edge_as, classes)

            init_o = np.log(np.clip(s1_k['o'], 1e-6, 1.0))
            init_a = np.log(np.clip(s1_k['a'], 1e-6, 1.0))
            init_b = np.log(np.clip(s1_k['b'], 1e-6, 1.0))

            # 4-fold inner OOF of residual Stage-2 inside sp != k
            res_in_o = np.zeros((in_m.sum(), 18), dtype=np.float32)
            res_in_a = np.zeros((in_m.sum(), 18), dtype=np.float32)
            inner_idx = np.flatnonzero(in_m)
            inner_sp = sp[in_m]
            for j in np.unique(inner_sp):
                itr_l, iva_l = inner_sp != j, inner_sp == j
                itr_abs, iva_abs = inner_idx[itr_l], inner_idx[iva_l]
                xx_in = pd.concat([X2_o.iloc[itr_abs], X2_a.iloc[itr_abs], X2_b.iloc[itr_abs]], axis=0)
                yy_in = np.tile(y[itr_abs], 3)
                # Note: LightGBM multiclass init_score expects flattened (N*K,) or (N, K) -> flatten(order='F') in python?
                # Safer: pass 1D array of shape (N * 18,) in Fortran order? Actually LightGBM Python API accepts 1D C-order or F-order?
                # Wait: LightGBM init_score for multiclass is 1D column-major (class0 all rows, class1 all rows) OR row-major! Let's verify!
                init_in = np.vstack([init_o[itr_abs], init_a[itr_abs], init_b[itr_abs]])
                cnt_in = np.bincount(y[itr_abs], minlength=18)
                cw_in = (cnt_in.max() / np.maximum(1, cnt_in)) ** 0.5
                ds_in = lgb.Dataset(xx_in, label=yy_in, weight=cw_in[yy_in] / 3.0, init_score=init_in.ravel(order='F'))
                m_in = lgb.train(res_params, ds_in, num_boost_round=120)
                # Predict raw margins + init_score -> softmax!
                raw_o = m_in.predict(X2_o.iloc[iva_abs], raw_score=True) + init_o[iva_abs]
                raw_a = m_in.predict(X2_a.iloc[iva_abs], raw_score=True) + init_a[iva_abs]
                raw_o -= raw_o.max(1, keepdims=True); eo = np.exp(raw_o); res_in_o[iva_l] = (eo / eo.sum(1, keepdims=True)).astype(np.float32)
                raw_a -= raw_a.max(1, keepdims=True); ea = np.exp(raw_a); res_in_a[iva_l] = (ea / ea.sum(1, keepdims=True)).astype(np.float32)
                del xx_in, ds_in, m_in

            # Fit weights directly on residual Stage-2 (alpha=1.0) AND inner-selected blend alpha in {0.3, 0.5, 0.7, 1.0}
            w_res = fast_fit_weights_reg(np.tile(y[in_m], 2), np.vstack([res_in_o, res_in_a]), np.r_[ro[in_m], ra[in_m]], reg=0.001)
            best_a, best_sc, best_wm = 1.0, -1.0, w_res
            for a_w in [0.3, 0.5, 0.7, 1.0]:
                po_a = geo([s1_k['o'][in_m], res_in_o], [1.0 - a_w, a_w]) if a_w < 1.0 else res_in_o
                pa_a = geo([s1_k['a'][in_m], res_in_a], [1.0 - a_w, a_w]) if a_w < 1.0 else res_in_a
                wm = fast_fit_weights_reg(np.tile(y[in_m], 2), np.vstack([po_a, pa_a]), np.r_[ro[in_m], ra[in_m]], reg=0.001)
                p_chk = np.zeros(in_m.sum(), dtype=int)
                for j in np.unique(inner_sp):
                    itr, iva = inner_sp != j, inner_sp == j
                    wj = fast_fit_weights_reg(np.tile(y[in_m][itr], 2), np.vstack([po_a[itr], pa_a[itr]]), np.r_[ro[in_m][itr], ra[in_m][itr]], reg=0.001)
                    p_chk[iva] = predict(po_a[iva], wj, ro[in_m][iva])
                sc = f1(y[in_m], p_chk, 18)
                if sc > best_sc:
                    best_sc, best_a, best_wm = sc, a_w, wm
            chosen_alphas.append(best_a)

            # Full outer-train residual Stage-2 model
            xx_f = pd.concat([X2_o.iloc[in_m], X2_a.iloc[in_m], X2_b.iloc[in_m]], axis=0)
            yy_f = np.tile(y[in_m], 3)
            init_f = np.vstack([init_o[in_m], init_a[in_m], init_b[in_m]])
            cnt_f = np.bincount(y[in_m], minlength=18)
            cw_f = (cnt_f.max() / np.maximum(1, cnt_f)) ** 0.5
            ds_f = lgb.Dataset(xx_f, label=yy_f, weight=cw_f[yy_f] / 3.0, init_score=init_f.ravel(order='F'))
            m_f = lgb.train(res_params, ds_f, num_boost_round=120)
            m_f.save_model(str(OUT / f'{tag}_res_s2_fold_{k}.txt'))

            rv_o = m_f.predict(X2_o.iloc[va_m], raw_score=True) + init_o[va_m]
            rv_b = m_f.predict(X2_b.iloc[va_m], raw_score=True) + init_b[va_m]
            rv_o -= rv_o.max(1, keepdims=True); evo = np.exp(rv_o); res_vo = (evo / evo.sum(1, keepdims=True)).astype(np.float32)
            rv_b -= rv_b.max(1, keepdims=True); evb = np.exp(rv_b); res_vb = (evb / evb.sum(1, keepdims=True)).astype(np.float32)
            res_prob_o[va_m], res_prob_b[va_m] = res_vo, res_vb

            pred_res_o[va_m] = predict(res_vo, w_res, ro[va_m])
            pred_res_b[va_m] = predict(res_vb, w_res, rb[va_m])
            mix_vo = geo([s1_k['o'][va_m], res_vo], [1.0 - best_a, best_a]) if best_a < 1.0 else res_vo
            mix_vb = geo([s1_k['b'][va_m], res_vb], [1.0 - best_a, best_a]) if best_a < 1.0 else res_vb
            pred_mix_o[va_m] = predict(mix_vo, best_wm, ro[va_m])
            pred_mix_b[va_m] = predict(mix_vb, best_wm, rb[va_m])
            del X2_o, X2_a, X2_b, xx_f, ds_f, m_f
            gc.collect()

        fo1, fb1 = f1(y, pred_s1_o, 18), f1(y, pred_s1_b, 18)
        for_r, fb_r = f1(y, pred_res_o, 18), f1(y, pred_res_b, 18)
        fo_m, fb_m = f1(y, pred_mix_o, 18), f1(y, pred_mix_b, 18)
        print(f'[{tag}] alphas={chosen_alphas}', flush=True)
        print(f'  S1_only    : orig={fo1:.6f} stress={fb1:.6f} mean={.5*(fo1+fb1):.6f}', flush=True)
        print(f'  ResS2_only : orig={for_r:.6f} stress={fb_r:.6f} mean={.5*(for_r+fb_r):.6f}', flush=True)
        print(f'  ResS2_blend: orig={fo_m:.6f} stress={fb_m:.6f} mean={.5*(fo_m+fb_m):.6f}', flush=True)

        # Print top feature importances on fold 0 residual S2
        m0 = lgb.Booster(model_file=str(OUT / f'{tag}_res_s2_fold_0.txt'))
        imp = pd.Series(m0.feature_importance('gain'), index=m0.feature_name()).sort_values(ascending=False).head(20)
        print(f'  Top 20 Residual S2 importances ({tag}):\n{imp.round(1).to_string()}', flush=True)

        # Per-class F1 on ResS2_blend
        pc = per_class_f1(y, pred_mix_o, 18)
        print(f'  Per-class ({tag} ResS2_blend):', {c: round(float(pc[i]), 4) for i, c in enumerate(classes)}, flush=True)
        np.savez_compressed(OUT / f'{tag}_preds.npz', pred_s1_o=pred_s1_o, pred_s1_b=pred_s1_b, pred_mix_o=pred_mix_o, pred_mix_b=pred_mix_b, res_prob_o=res_prob_o, res_prob_b=res_prob_b)

    print(f'DONE residual S2 ablation in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
