"""Train Stage-2 LightGBM Residual + Stage-2 CatBoost Residual on the expanded
5-model pure M5 Stage-1 (30% CatD5_M5 + 25% CatD6_M5 + 20% LGB_M5 + 15% LGB_D63_M5 + 10% ET_M5)
+ LGB4_M5 under strict 5x4 nested spatial CV, then evaluate & package verified
Pure and Team Meta-Blend candidates against 0.4085 (65M5c35_10O_25V).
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

from evaluate_team_blends import f1, predict, probabilities, rule_vector
from finalize_candidate_20261211 import rules_from_track
from run_domain_shift_ablation import BUNDLE, DATA, OBS, WORK
from run_m5_stage2_and_candidates import verify_and_write_sub
from run_m5_stage2_diverse import softmax_rows
from run_stage1_diverse import EG_DIR, load_rich_matrix
from run_stage2_nested_cv import build_edge_index, extract_ctx, geo, r_obs
from run_stage2_residual_ablation import make_partner_residual_matrix
from run_stationary_specialist import fast_fit_weights_reg
from test_m5_seastd_fold0 import apply_m5_source, apply_m5_target
from train_catboost_extension import RAW_CLASSES

S1M5 = WORK / 'stage1_m5_5fold'
S1EXT = WORK / 'stage1_m5_ext'
S2M5 = WORK / 'final_m5_candidates_20261211'
OUT = WORK / 'final_m5_5model_20261212'
OUT.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())
    sample = pd.read_csv(DATA / 'sample_submission.csv')
    flags_chk = pd.read_csv(BUNDLE / 'evidence_flags_test.csv').set_index('ship_id').loc[sample.id]

    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')
    vt_all = pd.read_parquet(BUNDLE / 'features' / 'side_v1.parquet', columns=['ship_id', 'vessel_type']).set_index('ship_id')['vessel_type']

    eg_as = pd.read_parquet(EG_DIR / 'as_static_eg.parquet')
    xo_rich = load_rich_matrix('train', obs_view=None, eg_df=eg_as).copy()
    xa_rich = load_rich_matrix('train', obs_view='a', eg_df=eg_as).loc[xo_rich.index].copy()
    xb_rich = load_rich_matrix('train', obs_view='b', eg_df=eg_as).loc[xo_rich.index].copy()
    ids = xo_rich.index.to_numpy(dtype=str)

    reg = labels.join(folds, validate='one_to_one').loc[ids]
    y = reg['label'].map(lab2idx).to_numpy(dtype=int)
    sp = reg['spatial'].to_numpy(dtype=int)
    st = reg['strat'].to_numpy(dtype=int)

    ef_tr = pd.read_csv(BUNDLE / 'evidence_flags_train.csv').set_index('ship_id').loc[ids]
    ro = rule_vector(ef_tr, classes, cfg['rule_order_last_wins'])
    vt_tr = vt_all.loc[ids].astype(str).to_numpy()
    ra = r_obs(OBS / 'train_observation_a.parquet', vt_tr, ids, lab2idx)
    rb = r_obs(OBS / 'train_observation_b.parquet', vt_tr, ids, lab2idx)

    ctx_by_fold = {}
    for k in range(5):
        in_m = sp != k
        xo_k, xa_k, xb_k = apply_m5_source(xo_rich, xa_rich, xb_rich, in_m)
        ctx_by_fold[k] = (extract_ctx(xo_k), extract_ctx(xa_k), extract_ctx(xb_k))
        del xo_k, xa_k, xb_k
    del xo_rich, xa_rich, xb_rich
    gc.collect()

    s1_dirs = {
        'cat': S1M5 / 'cat_d5_m5',
        'cat6': S1EXT / 'cat_d6_m5',
        'lgb': S1M5 / 'lgb_m5',
        'lgb63': S1EXT / 'lgb_d63_m5',
        'et': S1M5 / 'et_m5',
    }
    mlist = ['cat', 'cat6', 'lgb', 'lgb63', 'et']
    mws = [0.30, 0.25, 0.20, 0.15, 0.10]

    outer = {}
    for m in mlist:
        outer[m] = {}
        for v, stem in [('o', 'oof'), ('a', 'oof_observation_a'), ('b', 'oof_observation_b')]:
            _, outer[m][v] = probabilities(s1_dirs[m] / f'{stem}_probabilities.csv', classes, ids)

    z_l4 = np.load(S1M5 / 'lgb4_m5_specialist.npz')
    l4_ord = pd.Index(z_l4['ids'].astype(str)).get_indexer(ids)
    outer_l4 = {'o': z_l4['l4_o'][l4_ord], 'a': z_l4['l4_a'][l4_ord], 'b': z_l4['l4_b'][l4_ord]}
    edge_as = build_edge_index(EG_DIR / 'as_edges.parquet', ids)
    in_m5_dir = S1M5 / 'nested_inner_oof_m5'
    in_ext_dir = S1EXT / 'nested_inner_oof_ext'

    lgb_params = {
        'objective': 'multiclass', 'num_class': 18, 'learning_rate': 0.03, 'num_leaves': 15,
        'min_data_in_leaf': 150, 'lambda_l2': 30.0, 'feature_fraction': 0.70,
        'bagging_fraction': 0.85, 'bagging_freq': 1, 'verbosity': -1,
        'num_threads': 8, 'seed': 20262000,
    }
    cat_params = {
        'iterations': 240, 'depth': 5, 'learning_rate': 0.055, 'l2_leaf_reg': 14,
        'loss_function': 'MultiClass', 'random_seed': 20262000, 'thread_count': 8,
        'verbose': 0, 'allow_writing_files': False, 'random_strength': 1,
        'border_count': 64,
    }

    oof_lgb_o = np.zeros((len(y), 18), np.float32); oof_lgb_b = np.zeros_like(oof_lgb_o)
    oof_cat_o = np.zeros((len(y), 18), np.float32); oof_cat_b = np.zeros_like(oof_cat_o)
    oof_s1_o = np.zeros((len(y), 18), np.float32); oof_s1_b = np.zeros_like(oof_s1_o)

    for k in range(5):
        ft0 = time.time()
        in_m, va_m = sp != k, sp == k
        z_m5 = np.load(in_m5_dir / f'outer_fold_{k}_inner_oof.npz')
        z_ex = np.load(in_ext_dir / f'outer_fold_{k}_inner_oof.npz')
        s1_k, l4_k = {}, {}
        for v in ('o', 'a', 'b'):
            in_ps = [z_m5[f'{m}_{v}'] if m in ('cat', 'lgb', 'et') else z_ex[f'{m}_{v}'] for m in mlist]
            s1_in = geo(in_ps, mws)
            s1_out = geo([outer[m][v] for m in mlist], mws)
            s1_k[v] = np.where(in_m[:, None], s1_in, s1_out)
            l4_k[v] = np.where(in_m[:, None], z_m5[f'l4_{v}'], outer_l4[v])
        oof_s1_o[va_m], oof_s1_b[va_m] = s1_k['o'][va_m], s1_k['b'][va_m]

        ctx_o, ctx_a, ctx_b = ctx_by_fold[k]
        X2_o = make_partner_residual_matrix(s1_k['o'], l4_k['o'], ro, ctx_o, edge_as, classes)
        X2_a = make_partner_residual_matrix(s1_k['a'], l4_k['a'], ra, ctx_a, edge_as, classes)
        X2_b = make_partner_residual_matrix(s1_k['b'], l4_k['b'], rb, ctx_b, edge_as, classes)

        init_o = np.log(np.clip(s1_k['o'], 1e-6, 1.0))
        init_a = np.log(np.clip(s1_k['a'], 1e-6, 1.0))
        init_b = np.log(np.clip(s1_k['b'], 1e-6, 1.0))

        xx_f = pd.concat([X2_o.iloc[in_m], X2_a.iloc[in_m], X2_b.iloc[in_m]], axis=0)
        yy_f = np.tile(y[in_m], 3)
        init_f = np.vstack([init_o[in_m], init_a[in_m], init_b[in_m]])
        cnt_f = np.bincount(y[in_m], minlength=18)
        cw_f = (cnt_f.max() / np.maximum(1, cnt_f)) ** 0.5
        w_f = (cw_f[yy_f] / 3.0).astype(np.float32)

        m_lgb = lgb.train(lgb_params, lgb.Dataset(xx_f, label=yy_f, weight=w_f, init_score=init_f.ravel(order='F')), num_boost_round=120)
        m_lgb.save_model(str(OUT / f'lgb_s2_5m_fold_{k}.txt'))
        oof_lgb_o[va_m] = softmax_rows(m_lgb.predict(X2_o.iloc[va_m], raw_score=True) + init_o[va_m])
        oof_lgb_b[va_m] = softmax_rows(m_lgb.predict(X2_b.iloc[va_m], raw_score=True) + init_b[va_m])
        del m_lgb

        xx_c = xx_f.copy(); xx_c['vessel_type'] = xx_c['vessel_type'].astype(str)
        m_cat = CatBoostClassifier(**cat_params)
        m_cat.fit(Pool(xx_c, yy_f, cat_features=['vessel_type'], weight=w_f, baseline=init_f))
        m_cat.save_model(str(OUT / f'cat_s2_5m_fold_{k}.cbm'))
        for arr_out, X2_v, init_v in [(oof_cat_o, X2_o, init_o), (oof_cat_b, X2_b, init_b)]:
            xv = X2_v.iloc[va_m].copy(); xv['vessel_type'] = xv['vessel_type'].astype(str)
            arr_out[va_m] = softmax_rows(m_cat.predict(Pool(xv, cat_features=['vessel_type'], baseline=init_v[va_m]), prediction_type='RawFormulaVal'))
        del xx_f, xx_c, X2_o, X2_a, X2_b, m_cat
        gc.collect()
        print(f'5M Stage-2 fold {k} ({time.time()-ft0:.1f}s) | LGB={f1(y[va_m], oof_lgb_o[va_m].argmax(1), 18):.4f} Cat={f1(y[va_m], oof_cat_o[va_m].argmax(1), 18):.4f}', flush=True)

    # BB test inference
    eg_bb = pd.read_parquet(EG_DIR / 'bb_static_eg.parquet')
    te_mix_v3 = load_rich_matrix('test', variant='_mix', eg_df=eg_bb).copy()
    un_mix_v3 = load_rich_matrix('unlabelled', variant='_mix', eg_df=eg_bb)[te_mix_v3.columns].copy()
    te_raw_v3 = load_rich_matrix('test', variant='_raw', eg_df=eg_bb).loc[te_mix_v3.index, te_mix_v3.columns].copy()
    un_raw_v3 = load_rich_matrix('unlabelled', variant='_raw', eg_df=eg_bb).loc[un_mix_v3.index, te_mix_v3.columns].copy()

    tids = te_mix_v3.index.to_numpy(dtype=str)
    uids = un_mix_v3.index.to_numpy(dtype=str)
    bb_ids = np.concatenate([tids, uids])

    ctx_bb_mix = pd.concat([extract_ctx(apply_m5_target(te_mix_v3, un_mix_v3)), extract_ctx(apply_m5_target(un_mix_v3, un_mix_v3))], axis=0).loc[bb_ids]
    ctx_bb_raw = pd.concat([extract_ctx(apply_m5_target(te_raw_v3, un_raw_v3)), extract_ctx(apply_m5_target(un_raw_v3, un_raw_v3))], axis=0).loc[bb_ids]
    del te_mix_v3, un_mix_v3, te_raw_v3, un_raw_v3
    gc.collect()

    def load_bb(variant):
        tp, up = [], []
        for m in mlist:
            _, pt = probabilities(s1_dirs[m] / f'test_{variant}_probabilities.csv', classes, tids)
            _, pu = probabilities(s1_dirs[m] / f'unlabelled_{variant}_probabilities.csv', classes, uids)
            tp.append(pt); up.append(pu)
        tkey, ukey = ('tm', 'um') if variant == 'mix' else ('tr', 'ur')
        l4_t = z_l4[f'l4_{tkey}'][pd.Index(z_l4['tids'].astype(str)).get_indexer(tids)]
        l4_u = z_l4[f'l4_{ukey}'][pd.Index(z_l4['uids'].astype(str)).get_indexer(uids)]
        return np.vstack([geo(tp, mws), geo(up, mws)]), np.vstack([l4_t, l4_u])

    s1_bb_mix, l4_bb_mix = load_bb('mix')
    s1_bb_raw, l4_bb_raw = load_bb('raw')
    ef_te = pd.read_csv(BUNDLE / 'evidence_flags_test.csv').set_index('ship_id').loc[tids]
    r_te = rule_vector(ef_te, classes, cfg['rule_order_last_wins'])
    trk_un_m = pd.read_parquet(BUNDLE / 'features' / 'track_v1_unlabelled_mix.parquet', columns=['ship_id', 'n_dim_changes', 'n_jumps', 'n_draught_changes']).set_index('ship_id').loc[uids]
    trk_un_r = pd.read_parquet(BUNDLE / 'features' / 'track_v1_unlabelled_raw.parquet', columns=['ship_id', 'n_dim_changes', 'n_jumps', 'n_draught_changes']).set_index('ship_id').loc[uids]
    edge_bb = build_edge_index(EG_DIR / 'bb_edges.parquet', bb_ids)

    X2_bb_mix = make_partner_residual_matrix(s1_bb_mix, l4_bb_mix, np.r_[r_te, rules_from_track(trk_un_m, vt_all, lab2idx)], ctx_bb_mix, edge_bb, classes).iloc[:len(tids)]
    X2_bb_raw = make_partner_residual_matrix(s1_bb_raw, l4_bb_raw, np.r_[r_te, rules_from_track(trk_un_r, vt_all, lab2idx)], ctx_bb_raw, edge_bb, classes).iloc[:len(tids)]
    init_bb_mix = np.log(np.clip(s1_bb_mix[:len(tids)], 1e-6, 1.0))
    init_bb_raw = np.log(np.clip(s1_bb_raw[:len(tids)], 1e-6, 1.0))

    lgb_tm, lgb_tr = np.zeros((len(tids), 18), np.float64), np.zeros((len(tids), 18), np.float64)
    cat_tm, cat_tr = np.zeros((len(tids), 18), np.float64), np.zeros((len(tids), 18), np.float64)
    X2_cm = X2_bb_mix.copy(); X2_cm['vessel_type'] = X2_cm['vessel_type'].astype(str)
    X2_cr = X2_bb_raw.copy(); X2_cr['vessel_type'] = X2_cr['vessel_type'].astype(str)
    pm = Pool(X2_cm, cat_features=['vessel_type'], baseline=init_bb_mix)
    pr = Pool(X2_cr, cat_features=['vessel_type'], baseline=init_bb_raw)
    for k in range(5):
        ml = lgb.Booster(model_file=str(OUT / f'lgb_s2_5m_fold_{k}.txt'))
        lgb_tm += softmax_rows(ml.predict(X2_bb_mix, raw_score=True) + init_bb_mix) / 5.0
        lgb_tr += softmax_rows(ml.predict(X2_bb_raw, raw_score=True) + init_bb_raw) / 5.0
        mc = CatBoostClassifier(); mc.load_model(str(OUT / f'cat_s2_5m_fold_{k}.cbm'))
        cat_tm += softmax_rows(mc.predict(pm, prediction_type='RawFormulaVal')) / 5.0
        cat_tr += softmax_rows(mc.predict(pr, prediction_type='RawFormulaVal')) / 5.0

    raw_idx = [classes.index(c) for c in RAW_CLASSES]
    lgb_hyb = lgb_tm.copy(); lgb_hyb[:, raw_idx] = lgb_tr[:, raw_idx]; lgb_hyb /= lgb_hyb.sum(1, keepdims=True)
    cat_hyb = cat_tm.copy(); cat_hyb[:, raw_idx] = cat_tr[:, raw_idx]; cat_hyb /= cat_hyb.sum(1, keepdims=True)

    pd.DataFrame(oof_lgb_o, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'lgb_s2_5m_oof.csv')
    pd.DataFrame(oof_lgb_b, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'lgb_s2_5m_oof_b.csv')
    pd.DataFrame(lgb_hyb, index=tids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'lgb_s2_5m_test_hyb.csv')
    pd.DataFrame(oof_cat_o, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'cat_s2_5m_oof.csv')
    pd.DataFrame(oof_cat_b, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'cat_s2_5m_oof_b.csv')
    pd.DataFrame(cat_hyb, index=tids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'cat_s2_5m_test_hyb.csv')

    _, po_ours = probabilities(BUNDLE / 'probabilities/ours_blend_oof.csv', classes, ids)
    _, pt_ours = probabilities(BUNDLE / 'probabilities/ours_blend_test_hyb.csv', classes, tids)
    _, po_vish = probabilities(BUNDLE / 'probabilities/vishwajeet_oof.csv', classes, ids)
    _, pt_vish = probabilities(BUNDLE / 'probabilities/vishwajeet_test_raw.csv', classes, tids)
    sub_4085 = pd.read_csv(WORK / 'stage2_m5_pure_cat/submission_65M5c35_10O_25V_20261212.csv').set_index('id').loc[sample.id, 'label'].to_numpy()

    for w_cat in [0.0, 0.35, 0.50]:
        po = geo([oof_lgb_o, oof_cat_o], [1.0 - w_cat, w_cat]) if w_cat > 0 else oof_lgb_o
        pb = geo([oof_lgb_b, oof_cat_b], [1.0 - w_cat, w_cat]) if w_cat > 0 else oof_lgb_b
        pt = geo([lgb_hyb, cat_hyb], [1.0 - w_cat, w_cat]) if w_cat > 0 else lgb_hyb
        p_o, p_b = np.zeros(len(y), int), np.zeros(len(y), int)
        for k in range(5):
            tr, va = sp != k, sp == k
            wk = fast_fit_weights_reg(np.tile(y[tr], 2), np.vstack([po[tr], pb[tr]]), np.r_[ro[tr], rb[tr]], reg=0.0005)
            p_o[va] = predict(po[va], wk, ro[va]); p_b[va] = predict(pb[va], wk, rb[va])
        fo, fb = f1(y, p_o, 18), f1(y, p_b, 18)
        print(f'5M PureS2 w_cat={w_cat:.2f} | orig={fo:.6f} stress={fb:.6f} mean={0.5*(fo+fb):.6f}', flush=True)

        for tag, ws_m in [(f'65M5x_c{int(w_cat*100)}_10O_25V', [0.65, 0.10, 0.25]), (f'60M5x_c{int(w_cat*100)}_10O_30V', [0.60, 0.10, 0.30])]:
            pom = geo([po, po_ours, po_vish], ws_m)
            ptm = geo([pt, pt_ours, pt_vish], ws_m)
            p_sp, p_st = np.zeros(len(y), int), np.zeros(len(y), int)
            for k in range(5):
                tr, va = sp != k, sp == k
                p_sp[va] = predict(pom[va], fast_fit_weights_reg(y[tr], pom[tr], ro[tr], reg=0.0005), ro[va])
                tr2, va2 = st != k, st == k
                p_st[va2] = predict(pom[va2], fast_fit_weights_reg(y[tr2], pom[tr2], ro[tr2], reg=0.0005), ro[va2])
            wm = fast_fit_weights_reg(y, pom, ro, reg=0.0005)
            sub_m, sha_m = verify_and_write_sub(
                OUT / f'submission_{tag}_20261212.csv',
                OUT / f'{tag}_pre_rules_probabilities.csv',
                OUT / f'{tag}_decision_policy.json',
                ptm, wm, r_te, tids, sample, classes, flags_chk,
                {'track': tag, 'class_order': classes, 'decision_weights': dict(zip(classes, wm.tolist())), 'raw_classes': RAW_CLASSES, 'rule_order_last_wins': cfg['rule_order_last_wins']},
            )
            vc = pd.Series(sub_m['label']).value_counts().reindex(classes).fillna(0).astype(int)
            ag = float(np.mean(sub_m['label'].to_numpy() == sub_4085))
            print(f'  Meta {tag:24s} | sp={f1(y,p_sp,18):.6f} st={f1(y,p_st,18):.6f} | agr4085={ag:.4f} | sha={sha_m[:12]} | rend={vc["rendezvous_wait"]} drift={vc["drifting_breakdown"]} catch={vc["catch_transshipment"]} resc={vc["rescue_assist"]} dark={vc["going_dark"]} mpa={vc["mpa_fishing"]}', flush=True)

    print(f'DONE 5-model M5 Stage-2 in {time.time()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
