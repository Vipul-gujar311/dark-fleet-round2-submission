"""Strict 5x4 Nested Spatial CV Stage-2 Residual Encounter Graph on M5_seastd
+ Verified Candidate Packaging (Candidate A: Pure Strict Nested ResS2_M5;
Candidate B: Decision-Layer Team Meta-Blend ResS2_M5 + Ours_03933 + Vishwajeet).
"""
import gc
import hashlib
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

from evaluate_team_blends import f1, fit_weights as fit_weights_unreg, per_class_f1, predict, probabilities, rule_vector
from finalize_candidate_20261211 import rules_from_track, sha256_file
from run_domain_shift_ablation import BUNDLE, DATA, OBS, WORK
from run_stage1_diverse import EG_DIR, load_rich_matrix
from run_stage2_nested_cv import block_bootstrap_ci, build_edge_index, extract_ctx, geo, r_obs
from run_stage2_residual_ablation import make_partner_residual_matrix
from run_stationary_specialist import fast_fit_weights_reg
from test_m5_seastd_fold0 import apply_m5_source, apply_m5_target
from train_catboost_extension import RAW_CLASSES

S1M5 = WORK / 'stage1_m5_5fold'
OUT = WORK / 'final_m5_candidates_20261211'
OUT.mkdir(parents=True, exist_ok=True)


def verify_and_write_sub(sub_path, prob_path, policy_path, p_te_hyb, w_final, r_te, tids, sample, classes, flags_chk, policy_dict):
    pd.DataFrame(p_te_hyb, index=tids, columns=classes).rename_axis('ship_id').to_csv(prob_path)
    policy_path.write_text(json.dumps(policy_dict, indent=2))

    pred_idx = predict(p_te_hyb, w_final, r_te)
    sub = pd.DataFrame({'id': tids, 'label': np.array(classes)[pred_idx]}).set_index('id').loc[sample.id].reset_index()
    sub.to_csv(sub_path, index=False)

    assert list(sub.columns) == ['id', 'label'] and sub.shape == (15000, 2)
    assert sub['id'].is_unique and (sub['id'].to_numpy() == sample['id'].to_numpy()).all()
    assert sub['label'].notna().all() and set(sub['label']) <= set(classes)
    saved_p = pd.read_csv(prob_path).set_index('ship_id').loc[sub.id, classes]
    assert np.isfinite(saved_p.to_numpy()).all() and np.allclose(saved_p.sum(1), 1.0)
    wp = json.loads(policy_path.read_text())
    recon = saved_p.mul(pd.Series(wp['decision_weights'])).idxmax(axis=1)
    for lab in wp['rule_order_last_wins']:
        recon.loc[flags_chk['rule_' + lab] == 1] = lab
    assert np.array_equal(recon.to_numpy(), sub['label'].to_numpy()), f'Independent reconstruction failed for {sub_path.name}!'
    return sub, sha256_file(sub_path)


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())
    sample = pd.read_csv(DATA / 'sample_submission.csv')

    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')
    eg_as = pd.read_parquet(EG_DIR / 'as_static_eg.parquet')

    xo_rich = load_rich_matrix('train', obs_view=None, eg_df=eg_as).copy()
    xa_rich = load_rich_matrix('train', obs_view='a', eg_df=eg_as).loc[xo_rich.index].copy()
    xb_rich = load_rich_matrix('train', obs_view='b', eg_df=eg_as).loc[xo_rich.index].copy()
    ids = xo_rich.index.to_numpy(dtype=str)

    reg = labels.join(folds, validate='one_to_one').loc[ids]
    y = reg['label'].map(lab2idx).to_numpy(dtype=int)
    sp = reg['spatial'].to_numpy(dtype=int)
    st = reg['strat'].to_numpy(dtype=int)
    blocks = reg['block'].to_numpy(dtype=str)

    ef_tr = pd.read_csv(BUNDLE / 'evidence_flags_train.csv').set_index('ship_id').loc[ids]
    ro = rule_vector(ef_tr, classes, cfg['rule_order_last_wins'])
    vt_all = pd.read_parquet(BUNDLE / 'features' / 'side_v1.parquet', columns=['ship_id', 'vessel_type']).set_index('ship_id')['vessel_type']
    vt_tr = vt_all.loc[ids].astype(str).to_numpy()
    ra = r_obs(OBS / 'train_observation_a.parquet', vt_tr, ids, lab2idx)
    rb = r_obs(OBS / 'train_observation_b.parquet', vt_tr, ids, lab2idx)

    # Load outer Stage-1 M5 + V3_CatD5 + LGB4_M5
    v3dir = ROOT / 'artifacts' / 'domain_v3_final' / 'cat_temporal_20261211'
    outer = {}
    for mname, pdir in [('v3', v3dir), ('cat', S1M5 / 'cat_d5_m5'), ('lgb', S1M5 / 'lgb_m5'), ('et', S1M5 / 'et_m5')]:
        outer[mname] = {}
        for v, stem in [('o', 'oof'), ('a', 'oof_observation_a'), ('b', 'oof_observation_b')]:
            _, outer[mname][v] = probabilities(pdir / f'{stem}_probabilities.csv', classes, ids)

    z_l4 = np.load(S1M5 / 'lgb4_m5_specialist.npz')
    l4_ord = pd.Index(z_l4['ids'].astype(str)).get_indexer(ids)
    outer_l4 = {'o': z_l4['l4_o'][l4_ord], 'a': z_l4['l4_a'][l4_ord], 'b': z_l4['l4_b'][l4_ord]}

    edge_as = build_edge_index(EG_DIR / 'as_edges.parquet', ids)
    in_v3_dir = WORK / 'nested_inner_oof'
    in_m5_dir = S1M5 / 'nested_inner_oof_m5'

    res_params = {
        'objective': 'multiclass', 'num_class': 18, 'learning_rate': 0.03, 'num_leaves': 15,
        'min_data_in_leaf': 150, 'lambda_l2': 30.0, 'feature_fraction': 0.70,
        'bagging_fraction': 0.85, 'bagging_freq': 1, 'verbosity': -1,
        'num_threads': 8, 'seed': 20261211,
    }

    # Pre-fit M5-normalized Stage-2 contexts per outer fold so Stage-2 sees zero unnormalized shifts!
    ctx_by_fold = {}
    for k in range(5):
        in_m = sp != k
        xo_k, xa_k, xb_k = apply_m5_source(xo_rich, xa_rich, xb_rich, in_m)
        ctx_by_fold[k] = (extract_ctx(xo_k), extract_ctx(xa_k), extract_ctx(xb_k))
        del xo_k, xa_k, xb_k
    del xo_rich, xa_rich, xb_rich
    gc.collect()

    # Portfolio config selected by task-493 (Quad=0.3747, C45L40=0.3774, C50L35=0.3792)
    configs = [
        ('Trio_M5_C50L35E15', ['cat', 'lgb', 'et'], [0.50, 0.35, 0.15]),
    ]

    results = {}
    for tag, mlist, mws in configs:
        print(f'\n=== Running Strict 5x4 Nested Spatial CV: {tag} ===', flush=True)
        oof_s1_o = np.zeros((len(y), 18), np.float32)
        oof_s1_a = np.zeros((len(y), 18), np.float32)
        oof_s1_b = np.zeros((len(y), 18), np.float32)
        oof_res_o = np.zeros((len(y), 18), np.float32)
        oof_res_a = np.zeros((len(y), 18), np.float32)
        oof_res_b = np.zeros((len(y), 18), np.float32)
        pred_s1_o = np.zeros(len(y), int); pred_s1_b = np.zeros(len(y), int)
        pred_oab_o = np.zeros(len(y), int); pred_oab_b = np.zeros(len(y), int)
        pred_oa_o = np.zeros(len(y), int); pred_oa_b = np.zeros(len(y), int)
        pred_mix_o = np.zeros(len(y), int); pred_mix_b = np.zeros(len(y), int)
        chosen_alphas = []

        for k in range(5):
            in_m, va_m = sp != k, sp == k
            z_v3 = np.load(in_v3_dir / f'outer_fold_{k}_inner_oof.npz')
            z_m5 = np.load(in_m5_dir / f'outer_fold_{k}_inner_oof.npz')
            zin = {'v3_o': z_v3['v3_o'], 'v3_a': z_v3['v3_a'], 'v3_b': z_v3['v3_b']}
            for mname in ('cat', 'lgb', 'et', 'l4'):
                for v in ('o', 'a', 'b'):
                    zin[f'{mname}_{v}'] = z_m5[f'{mname}_{v}']

            s1_k, l4_k = {}, {}
            for v in ('o', 'a', 'b'):
                s1_in = geo([zin[f'{m}_{v}'] for m in mlist], mws)
                s1_out = geo([outer[m][v] for m in mlist], mws)
                s1_k[v] = np.where(in_m[:, None], s1_in, s1_out)
                l4_k[v] = np.where(in_m[:, None], zin[f'l4_{v}'], outer_l4[v])

            oof_s1_o[va_m], oof_s1_a[va_m], oof_s1_b[va_m] = s1_k['o'][va_m], s1_k['a'][va_m], s1_k['b'][va_m]
            w_s1 = fast_fit_weights_reg(
                np.tile(y[in_m], 3),
                np.vstack([s1_k['o'][in_m], s1_k['a'][in_m], s1_k['b'][in_m]]),
                np.r_[ro[in_m], ra[in_m], rb[in_m]],
                reg=0.0005,
            )
            pred_s1_o[va_m] = predict(s1_k['o'][va_m], w_s1, ro[va_m])
            pred_s1_b[va_m] = predict(s1_k['b'][va_m], w_s1, rb[va_m])

            ctx_o, ctx_a, ctx_b = ctx_by_fold[k]
            X2_o = make_partner_residual_matrix(s1_k['o'], l4_k['o'], ro, ctx_o, edge_as, classes)
            X2_a = make_partner_residual_matrix(s1_k['a'], l4_k['a'], ra, ctx_a, edge_as, classes)
            X2_b = make_partner_residual_matrix(s1_k['b'], l4_k['b'], rb, ctx_b, edge_as, classes)

            init_o = np.log(np.clip(s1_k['o'], 1e-6, 1.0))
            init_a = np.log(np.clip(s1_k['a'], 1e-6, 1.0))
            init_b = np.log(np.clip(s1_k['b'], 1e-6, 1.0))

            res_in_o = np.zeros((in_m.sum(), 18), np.float32)
            res_in_a = np.zeros((in_m.sum(), 18), np.float32)
            res_in_b = np.zeros((in_m.sum(), 18), np.float32)
            inner_idx = np.flatnonzero(in_m)
            inner_sp = sp[in_m]
            for j in np.unique(inner_sp):
                itr_l, iva_l = inner_sp != j, inner_sp == j
                itr_abs, iva_abs = inner_idx[itr_l], inner_idx[iva_l]
                xx_in = pd.concat([X2_o.iloc[itr_abs], X2_a.iloc[itr_abs], X2_b.iloc[itr_abs]], axis=0)
                yy_in = np.tile(y[itr_abs], 3)
                init_in = np.vstack([init_o[itr_abs], init_a[itr_abs], init_b[itr_abs]])
                cnt_in = np.bincount(y[itr_abs], minlength=18)
                cw_in = (cnt_in.max() / np.maximum(1, cnt_in)) ** 0.5
                ds_in = lgb.Dataset(xx_in, label=yy_in, weight=cw_in[yy_in] / 3.0, init_score=init_in.ravel(order='F'))
                m_in = lgb.train(res_params, ds_in, num_boost_round=120)
                for res_in, X2_v, init_v in [(res_in_o, X2_o, init_o), (res_in_a, X2_a, init_a), (res_in_b, X2_b, init_b)]:
                    rv = m_in.predict(X2_v.iloc[iva_abs], raw_score=True) + init_v[iva_abs]
                    rv -= rv.max(1, keepdims=True); ev = np.exp(rv)
                    res_in[iva_l] = (ev / ev.sum(1, keepdims=True)).astype(np.float32)
                del xx_in, ds_in, m_in

            # Compare OA vs OAB calibration fit on inner OOF + inner blend alpha selection
            w_oa = fast_fit_weights_reg(np.tile(y[in_m], 2), np.vstack([res_in_o, res_in_a]), np.r_[ro[in_m], ra[in_m]], reg=0.0005)
            w_oab = fast_fit_weights_reg(np.tile(y[in_m], 3), np.vstack([res_in_o, res_in_a, res_in_b]), np.r_[ro[in_m], ra[in_m], rb[in_m]], reg=0.0005)

            best_a, best_sc, best_wm = 1.0, -1.0, w_oab
            for a_w in [0.6, 0.8, 1.0]:
                po_a = geo([s1_k['o'][in_m], res_in_o], [1.0 - a_w, a_w]) if a_w < 1.0 else res_in_o
                pa_a = geo([s1_k['a'][in_m], res_in_a], [1.0 - a_w, a_w]) if a_w < 1.0 else res_in_a
                pb_a = geo([s1_k['b'][in_m], res_in_b], [1.0 - a_w, a_w]) if a_w < 1.0 else res_in_b
                wm = fast_fit_weights_reg(np.tile(y[in_m], 3), np.vstack([po_a, pa_a, pb_a]), np.r_[ro[in_m], ra[in_m], rb[in_m]], reg=0.0005)
                p_chk_o = np.zeros(in_m.sum(), int); p_chk_b = np.zeros(in_m.sum(), int)
                for j in np.unique(inner_sp):
                    itr, iva = inner_sp != j, inner_sp == j
                    wj = fast_fit_weights_reg(np.tile(y[in_m][itr], 3), np.vstack([po_a[itr], pa_a[itr], pb_a[itr]]), np.r_[ro[in_m][itr], ra[in_m][itr], rb[in_m][itr]], reg=0.0005)
                    p_chk_o[iva] = predict(po_a[iva], wj, ro[in_m][iva])
                    p_chk_b[iva] = predict(pb_a[iva], wj, rb[in_m][iva])
                sc = 0.5 * (f1(y[in_m], p_chk_o, 18) + f1(y[in_m], p_chk_b, 18))
                if sc > best_sc:
                    best_sc, best_a, best_wm = sc, a_w, wm
            chosen_alphas.append(best_a)

            # Full outer-train Stage-2 model
            xx_f = pd.concat([X2_o.iloc[in_m], X2_a.iloc[in_m], X2_b.iloc[in_m]], axis=0)
            yy_f = np.tile(y[in_m], 3)
            init_f = np.vstack([init_o[in_m], init_a[in_m], init_b[in_m]])
            cnt_f = np.bincount(y[in_m], minlength=18)
            cw_f = (cnt_f.max() / np.maximum(1, cnt_f)) ** 0.5
            ds_f = lgb.Dataset(xx_f, label=yy_f, weight=cw_f[yy_f] / 3.0, init_score=init_f.ravel(order='F'))
            m_f = lgb.train(res_params, ds_f, num_boost_round=120)
            m_f.save_model(str(OUT / f'{tag}_res_s2_fold_{k}.txt'))

            for arr_out, X2_v, init_v in [(oof_res_o, X2_o, init_o), (oof_res_a, X2_a, init_a), (oof_res_b, X2_b, init_b)]:
                rv = m_f.predict(X2_v.iloc[va_m], raw_score=True) + init_v[va_m]
                rv -= rv.max(1, keepdims=True); ev = np.exp(rv)
                arr_out[va_m] = (ev / ev.sum(1, keepdims=True)).astype(np.float32)

            pred_oa_o[va_m] = predict(oof_res_o[va_m], w_oa, ro[va_m])
            pred_oa_b[va_m] = predict(oof_res_b[va_m], w_oa, rb[va_m])
            pred_oab_o[va_m] = predict(oof_res_o[va_m], w_oab, ro[va_m])
            pred_oab_b[va_m] = predict(oof_res_b[va_m], w_oab, rb[va_m])

            mix_vo = geo([s1_k['o'][va_m], oof_res_o[va_m]], [1.0 - best_a, best_a]) if best_a < 1.0 else oof_res_o[va_m]
            mix_vb = geo([s1_k['b'][va_m], oof_res_b[va_m]], [1.0 - best_a, best_a]) if best_a < 1.0 else oof_res_b[va_m]
            pred_mix_o[va_m] = predict(mix_vo, best_wm, ro[va_m])
            pred_mix_b[va_m] = predict(mix_vb, best_wm, rb[va_m])
            del X2_o, X2_a, X2_b, xx_f, ds_f, m_f
            gc.collect()

        s1_fo, s1_fb = f1(y, pred_s1_o, 18), f1(y, pred_s1_b, 18)
        oa_fo, oa_fb = f1(y, pred_oa_o, 18), f1(y, pred_oa_b, 18)
        oab_fo, oab_fb = f1(y, pred_oab_o, 18), f1(y, pred_oab_b, 18)
        mix_fo, mix_fb = f1(y, pred_mix_o, 18), f1(y, pred_mix_b, 18)
        print(f'[{tag}] alphas={chosen_alphas}', flush=True)
        print(f'  S1_M5      : orig={s1_fo:.6f} stress={s1_fb:.6f} mean={0.5*(s1_fo+s1_fb):.6f}', flush=True)
        print(f'  ResS2_OA   : orig={oa_fo:.6f} stress={oa_fb:.6f} mean={0.5*(oa_fo+oa_fb):.6f}', flush=True)
        print(f'  ResS2_OAB  : orig={oab_fo:.6f} stress={oab_fb:.6f} mean={0.5*(oab_fo+oab_fb):.6f}', flush=True)
        print(f'  ResS2_mix  : orig={mix_fo:.6f} stress={mix_fb:.6f} mean={0.5*(mix_fo+mix_fb):.6f}', flush=True)

        results[tag] = {
            'mlist': mlist, 'mws': mws, 'chosen_alphas': chosen_alphas,
            's1_mean': 0.5 * (s1_fo + s1_fb),
            'oab_orig': oab_fo, 'oab_stress': oab_fb, 'oab_mean': 0.5 * (oab_fo + oab_fb),
            'mix_orig': mix_fo, 'mix_stress': mix_fb, 'mix_mean': 0.5 * (mix_fo + mix_fb),
            'oof_s1_o': oof_s1_o, 'oof_s1_a': oof_s1_a, 'oof_s1_b': oof_s1_b,
            'oof_res_o': oof_res_o, 'oof_res_a': oof_res_a, 'oof_res_b': oof_res_b,
            'pred_oab_o': pred_oab_o, 'pred_oab_b': pred_oab_b,
        }

    # Select winning strict-nested M5 configuration by paired mean(orig, stress) OAB score
    best_tag = max(results.keys(), key=lambda t: results[t]['oab_mean'])
    best_res = results[best_tag]
    print(f'\nSelected strict M5 Stage-2 config: {best_tag} (mean={best_res["oab_mean"]:.6f})', flush=True)
    np.savez_compressed(
        OUT / f'{best_tag}_nested_cache.npz',
        oof_s1_o=best_res['oof_s1_o'], oof_s1_a=best_res['oof_s1_a'], oof_s1_b=best_res['oof_s1_b'],
        oof_res_o=best_res['oof_res_o'], oof_res_a=best_res['oof_res_a'], oof_res_b=best_res['oof_res_b'],
        pred_oab_o=best_res['pred_oab_o'], pred_oab_b=best_res['pred_oab_b'],
    )

    # Compare vs old ResS2 (0.3870) with block bootstrap CIs
    old_preds = np.load(WORK / 'stage2_residual_ablation/40V3_45ET_15LGB_preds.npz')
    pred_old_o, pred_old_b = old_preds['pred_mix_o'], old_preds['pred_mix_b']
    d_o = float(f1(y, best_res['pred_oab_o'], 18) - f1(y, pred_old_o, 18))
    d_b = float(f1(y, best_res['pred_oab_b'], 18) - f1(y, pred_old_b, 18))
    ci_o, p_o = block_bootstrap_ci(y, pred_old_o, best_res['pred_oab_o'], blocks)
    ci_b, p_b = block_bootstrap_ci(y, pred_old_b, best_res['pred_oab_b'], blocks)
    print(f'Bootstrap vs old ResS2 (0.3870): orig_delta={d_o:+.6f} {ci_o} p={p_o:.3f}, stress_delta={d_b:+.6f} {ci_b} p={p_b:.3f}', flush=True)

    # ---- Target BB Inference for best_tag ----
    print(f'\nRunning Bay of Bengal Stage-2 inference for {best_tag}...', flush=True)
    eg_bb = pd.read_parquet(EG_DIR / 'bb_static_eg.parquet')
    te_mix_v3 = load_rich_matrix('test', variant='_mix', eg_df=eg_bb).copy()
    un_mix_v3 = load_rich_matrix('unlabelled', variant='_mix', eg_df=eg_bb)[te_mix_v3.columns].copy()
    te_raw_v3 = load_rich_matrix('test', variant='_raw', eg_df=eg_bb).loc[te_mix_v3.index, te_mix_v3.columns].copy()
    un_raw_v3 = load_rich_matrix('unlabelled', variant='_raw', eg_df=eg_bb).loc[un_mix_v3.index, te_mix_v3.columns].copy()

    tids = te_mix_v3.index.to_numpy(dtype=str)
    uids = un_mix_v3.index.to_numpy(dtype=str)
    bb_ids = np.concatenate([tids, uids])

    te_mix_m5 = apply_m5_target(te_mix_v3, un_mix_v3)
    un_mix_m5 = apply_m5_target(un_mix_v3, un_mix_v3)
    te_raw_m5 = apply_m5_target(te_raw_v3, un_raw_v3)
    un_raw_m5 = apply_m5_target(un_raw_v3, un_raw_v3)
    ctx_bb_mix = pd.concat([extract_ctx(te_mix_m5), extract_ctx(un_mix_m5)], axis=0).loc[bb_ids]
    ctx_bb_raw = pd.concat([extract_ctx(te_raw_m5), extract_ctx(un_raw_m5)], axis=0).loc[bb_ids]
    del te_mix_v3, te_raw_v3, un_mix_v3, un_raw_v3, te_mix_m5, un_mix_m5, te_raw_m5, un_raw_m5
    gc.collect()

    un_old_dir = WORK / 'unlabelled_stage1'
    s1_dirs = {'v3': v3dir, 'cat': S1M5 / 'cat_d5_m5', 'lgb': S1M5 / 'lgb_m5', 'et': S1M5 / 'et_m5'}
    mlist, mws = best_res['mlist'], best_res['mws']

    def load_bb_m5(variant):
        tp_list, up_list = [], []
        for m in mlist:
            _, pt = probabilities(s1_dirs[m] / f'test_{variant}_probabilities.csv', classes, tids)
            tp_list.append(pt)
            if m == 'v3':
                _, pu = probabilities(un_old_dir / 'v3_catd5' / f'unlabelled_{variant}_probabilities.csv', classes, uids)
            else:
                _, pu = probabilities(s1_dirs[m] / f'unlabelled_{variant}_probabilities.csv', classes, uids)
            up_list.append(pu)
        s1_bb = np.vstack([geo(tp_list, mws), geo(up_list, mws)])
        tkey, ukey = ('tm', 'um') if variant == 'mix' else ('tr', 'ur')
        l4_t = z_l4[f'l4_{tkey}'][pd.Index(z_l4['tids'].astype(str)).get_indexer(tids)]
        l4_u = z_l4[f'l4_{ukey}'][pd.Index(z_l4['uids'].astype(str)).get_indexer(uids)]
        return s1_bb, np.vstack([l4_t, l4_u])

    s1_bb_mix, l4_bb_mix = load_bb_m5('mix')
    s1_bb_raw, l4_bb_raw = load_bb_m5('raw')

    ef_te = pd.read_csv(BUNDLE / 'evidence_flags_test.csv').set_index('ship_id').loc[tids]
    r_te = rule_vector(ef_te, classes, cfg['rule_order_last_wins'])
    trk_un_m = pd.read_parquet(BUNDLE / 'features' / 'track_v1_unlabelled_mix.parquet', columns=['ship_id', 'n_dim_changes', 'n_jumps', 'n_draught_changes']).set_index('ship_id').loc[uids]
    trk_un_r = pd.read_parquet(BUNDLE / 'features' / 'track_v1_unlabelled_raw.parquet', columns=['ship_id', 'n_dim_changes', 'n_jumps', 'n_draught_changes']).set_index('ship_id').loc[uids]
    r_bb_mix = np.r_[r_te, rules_from_track(trk_un_m, vt_all, lab2idx)]
    r_bb_raw = np.r_[r_te, rules_from_track(trk_un_r, vt_all, lab2idx)]

    edge_bb = build_edge_index(EG_DIR / 'bb_edges.parquet', bb_ids)
    X2_bb_mix = make_partner_residual_matrix(s1_bb_mix, l4_bb_mix, r_bb_mix, ctx_bb_mix, edge_bb, classes).iloc[:len(tids)]
    X2_bb_raw = make_partner_residual_matrix(s1_bb_raw, l4_bb_raw, r_bb_raw, ctx_bb_raw, edge_bb, classes).iloc[:len(tids)]
    init_bb_mix = np.log(np.clip(s1_bb_mix[:len(tids)], 1e-6, 1.0))
    init_bb_raw = np.log(np.clip(s1_bb_raw[:len(tids)], 1e-6, 1.0))

    p_te_mix = np.zeros((len(tids), 18), dtype=np.float64)
    p_te_raw = np.zeros((len(tids), 18), dtype=np.float64)
    for k in range(5):
        m_f = lgb.Booster(model_file=str(OUT / f'{best_tag}_res_s2_fold_{k}.txt'))
        rm = m_f.predict(X2_bb_mix, raw_score=True) + init_bb_mix
        rr = m_f.predict(X2_bb_raw, raw_score=True) + init_bb_raw
        rm -= rm.max(1, keepdims=True); em = np.exp(rm); p_te_mix += (em / em.sum(1, keepdims=True)) / 5.0
        rr -= rr.max(1, keepdims=True); er = np.exp(rr); p_te_raw += (er / er.sum(1, keepdims=True)) / 5.0

    raw_idx = [classes.index(c) for c in RAW_CLASSES]
    p_te_hyb = p_te_mix.copy()
    p_te_hyb[:, raw_idx] = p_te_raw[:, raw_idx]
    p_te_hyb /= p_te_hyb.sum(1, keepdims=True)

    # Save genuine OOF & raw/mix target probs for ResS2_M5
    oof_o, oof_a, oof_b = best_res['oof_res_o'], best_res['oof_res_a'], best_res['oof_res_b']
    pd.DataFrame(oof_o, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'm5_res_oof_original_probabilities.csv')
    pd.DataFrame(oof_a, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'm5_res_oof_obs_a_probabilities.csv')
    pd.DataFrame(oof_b, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'm5_res_oof_stress_b_probabilities.csv')
    pd.DataFrame(p_te_mix, index=tids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'm5_res_test_mix_probabilities.csv')
    pd.DataFrame(p_te_raw, index=tids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'm5_res_test_raw_probabilities.csv')

    # ---- Candidate A: Pure Strict-Nested ResS2_M5 (OAB reg=0.0005) ----
    w_cand_a = fast_fit_weights_reg(
        np.tile(y, 3), np.vstack([oof_o, oof_a, oof_b]), np.r_[ro, ra, rb], reg=0.0005,
    )
    flags_chk = pd.read_csv(BUNDLE / 'evidence_flags_test.csv').set_index('ship_id').loc[sample.id]
    sub_a, sha_a = verify_and_write_sub(
        OUT / 'submission_m5_resgraph_strict_20261211.csv',
        OUT / 'm5_candA_pre_rules_probabilities.csv',
        OUT / 'm5_candA_decision_policy.json',
        p_te_hyb, w_cand_a, r_te, tids, sample, classes, flags_chk,
        {
            'track': 'Candidate A: Pure Regenerable Strict 5x4 Nested Spatial CV',
            'config': best_tag, 'mlist': mlist, 'mws': mws,
            'class_order': classes,
            'decision_weights': dict(zip(classes, w_cand_a.tolist())),
            'raw_classes': RAW_CLASSES, 'rule_order_last_wins': cfg['rule_order_last_wins'],
        },
    )

    # ---- Candidate B: Decision-Layer Team Meta-Blends (ResS2_M5 + Ours_03933 + Vishwajeet) ----
    _, po_ours = probabilities(BUNDLE / 'probabilities/ours_blend_oof.csv', classes, ids)
    _, pt_ours = probabilities(BUNDLE / 'probabilities/ours_blend_test_hyb.csv', classes, tids)
    _, po_vish = probabilities(BUNDLE / 'probabilities/vishwajeet_oof.csv', classes, ids)
    _, pt_vish = probabilities(BUNDLE / 'probabilities/vishwajeet_test_raw.csv', classes, tids)
    sub_v2 = pd.read_csv(ROOT / 'reference/teammate_v2_20261211/sub_v2_final.csv').set_index('id').loc[sample.id, 'label'].to_numpy()
    sub_3933 = pd.read_csv(BUNDLE / 'sub_011_team_blend_a040_hybunits_dw_override.csv').set_index('id').loc[sample.id, 'label'].to_numpy()

    meta_specs = [
        ('65M5_05O_30V', [oof_o, po_ours, po_vish], [p_te_hyb, pt_ours, pt_vish], [0.65, 0.05, 0.30]),
        ('60M5_10O_30V', [oof_o, po_ours, po_vish], [p_te_hyb, pt_ours, pt_vish], [0.60, 0.10, 0.30]),
        ('55M5_15O_30V', [oof_o, po_ours, po_vish], [p_te_hyb, pt_ours, pt_vish], [0.55, 0.15, 0.30]),
        ('70M5_30V',     [oof_o, po_vish],           [p_te_hyb, pt_vish],           [0.70, 0.30]),
    ]
    meta_rows = []
    best_meta = None
    for mname, o_ps, t_ps, m_ws in meta_specs:
        po_m = geo(o_ps, m_ws)
        pt_m = geo(t_ps, m_ws)
        p_sp = np.zeros(len(y), int)
        for k in range(5):
            tr, va = sp != k, sp == k
            wk = fast_fit_weights_reg(y[tr], po_m[tr], ro[tr], reg=0.0005)
            p_sp[va] = predict(po_m[va], wk, ro[va])
        p_st = np.zeros(len(y), int)
        for k in range(5):
            tr, va = st != k, st == k
            wk = fast_fit_weights_reg(y[tr], po_m[tr], ro[tr], reg=0.0005)
            p_st[va] = predict(po_m[va], wk, ro[va])
        f_sp, f_st = f1(y, p_sp, 18), f1(y, p_st, 18)
        wm_full = fast_fit_weights_reg(y, po_m, ro, reg=0.0005)
        t_lbl = np.array(classes)[predict(pt_m, wm_full, r_te)]
        t_df = pd.DataFrame({'id': tids, 'label': t_lbl}).set_index('id').loc[sample.id, 'label'].to_numpy()
        agr4010 = float(np.mean(t_df == sub_v2))
        vc = pd.Series(t_df).value_counts().reindex(classes).fillna(0).astype(int)
        row = {
            'name': mname, 'spatial_meta_f1': round(f_sp, 6), 'strat_meta_f1': round(f_st, 6),
            'agr_04010': round(agr4010, 4),
            'counts': {c: int(vc[c]) for c in classes},
        }
        meta_rows.append(row)
        print(f'Meta {mname:15s}: spatial={f_sp:.6f} strat={f_st:.6f} | agr4010={agr4010:.4f} | rend={vc["rendezvous_wait"]} drift={vc["drifting_breakdown"]} catch={vc["catch_transshipment"]} resc={vc["rescue_assist"]} dark={vc["going_dark"]} mpa={vc["mpa_fishing"]}', flush=True)
        if best_meta is None or f_sp > best_meta[0]:
            best_meta = (f_sp, mname, po_m, pt_m, wm_full, m_ws)

    _, bname, _, pt_b, w_cand_b, b_ws = best_meta
    sub_b, sha_b = verify_and_write_sub(
        OUT / f'submission_m5_team_blend_{bname}_20261211.csv',
        OUT / f'm5_candB_{bname}_pre_rules_probabilities.csv',
        OUT / f'm5_candB_{bname}_decision_policy.json',
        pt_b, w_cand_b, r_te, tids, sample, classes, flags_chk,
        {
            'track': 'Candidate B: Decision-Layer Team Meta-Blend (NOT strict nested CV due to reused bundle OOFs)',
            'meta_blend': bname, 'base_m5_config': best_tag,
            'class_order': classes, 'decision_weights': dict(zip(classes, w_cand_b.tolist())),
            'raw_classes': RAW_CLASSES, 'rule_order_last_wins': cfg['rule_order_last_wins'],
        },
    )

    # Print comparison summary
    vc_a = pd.Series(sub_a['label']).value_counts().reindex(classes).fillna(0).astype(int)
    vc_b = pd.Series(sub_b['label']).value_counts().reindex(classes).fillna(0).astype(int)
    vc_v2 = pd.Series(sub_v2).value_counts().reindex(classes).fillna(0).astype(int)
    vc_39 = pd.Series(sub_3933).value_counts().reindex(classes).fillna(0).astype(int)
    print('\n=== FINAL BB TEST CLASS COUNTS ===')
    print(pd.DataFrame({'0.4010': vc_v2, '0.3933': vc_39, 'CandA_M5Strict': vc_a, f'CandB_{bname}': vc_b}).to_string())

    summary = {
        'elapsed_s': round(time.time() - t0, 1),
        'strict_nested_configs': {
            t: {k: v for k, v in d.items() if isinstance(v, (str, float, int, list))}
            for t, d in results.items()
        },
        'selected_strict_config': best_tag,
        'bootstrap_vs_03870': {
            'orig': {'delta': round(d_o, 6), 'ci95': ci_o, 'p_gt_0': p_o},
            'stress': {'delta': round(d_b, 6), 'ci95': ci_b, 'p_gt_0': p_b},
        },
        'candidate_a': {
            'csv': str(OUT / 'submission_m5_resgraph_strict_20261211.csv'),
            'sha256': sha_a,
            'agr_04010': round(float(np.mean(sub_a['label'].to_numpy() == sub_v2)), 4),
            'counts': {c: int(vc_a[c]) for c in classes},
        },
        'candidate_b': {
            'csv': str(OUT / f'submission_m5_team_blend_{bname}_20261211.csv'),
            'sha256': sha_b,
            'agr_04010': round(float(np.mean(sub_b['label'].to_numpy() == sub_v2)), 4),
            'meta_ablations': meta_rows,
        },
    }
    (OUT / 'verification_summary.json').write_text(json.dumps(summary, indent=2))
    print(f'\nDONE! CandA sha256={sha_a}\nCandB sha256={sha_b}', flush=True)


if __name__ == '__main__':
    main()
