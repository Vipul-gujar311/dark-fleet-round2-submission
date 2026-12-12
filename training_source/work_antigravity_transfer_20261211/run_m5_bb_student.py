"""Bay of Bengal Target-Adapted Self-Training (M5_BB_Student).

1. Scores all 25,000 BB unlabelled ships (mix & raw, spliced on RAW_CLASSES)
   using the 5-fold M5_ResS2 teacher + physical evidence rules.
2. Selects confidence-filtered, class-balanced BB pseudo-labels (excluding
   uncertain predictions; preserving rare classes).
3. Trains 5-fold spatial CatD5_M5_BB + LGB_M5_BB on AS (orig+a+b) + BB_pseudo
   (weight 0.5 per pseudo row), evaluating on held-out AS spatial folds (orig & stress_b)
   and testing ensemble gain with ResS2_M5 and Team Meta-Blend.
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
from run_stage1_diverse import EG_DIR, load_rich_matrix
from run_stage2_nested_cv import build_edge_index, extract_ctx, geo, r_obs
from run_stage2_residual_ablation import make_partner_residual_matrix
from run_stationary_specialist import fast_fit_weights_reg
from test_m5_seastd_fold0 import apply_m5_source, apply_m5_target
from train_catboost_extension import CATS, RAW_CLASSES

S1M5 = WORK / 'stage1_m5_5fold'
S2M5 = WORK / 'final_m5_candidates_20261211'
OUT = WORK / 'm5_bb_student'
OUT.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())

    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')
    vt_all = pd.read_parquet(BUNDLE / 'features' / 'side_v1.parquet', columns=['ship_id', 'vessel_type']).set_index('ship_id')['vessel_type']

    print('1. Loading M5 feature matrices and computing 25k BB unlabelled teacher probs...', flush=True)
    eg_as = pd.read_parquet(EG_DIR / 'as_static_eg.parquet')
    eg_bb = pd.read_parquet(EG_DIR / 'bb_static_eg.parquet')
    xo_base = load_rich_matrix('train', obs_view=None, eg_df=eg_as).copy()
    xa_base = load_rich_matrix('train', obs_view='a', eg_df=eg_as).loc[xo_base.index].copy()
    xb_base = load_rich_matrix('train', obs_view='b', eg_df=eg_as).loc[xo_base.index].copy()

    te_mix_v3 = load_rich_matrix('test', variant='_mix', eg_df=eg_bb)[xo_base.columns].copy()
    un_mix_v3 = load_rich_matrix('unlabelled', variant='_mix', eg_df=eg_bb)[xo_base.columns].copy()
    te_raw_v3 = load_rich_matrix('test', variant='_raw', eg_df=eg_bb).loc[te_mix_v3.index, xo_base.columns].copy()
    un_raw_v3 = load_rich_matrix('unlabelled', variant='_raw', eg_df=eg_bb).loc[un_mix_v3.index, xo_base.columns].copy()

    ids = xo_base.index.to_numpy(dtype=str)
    tids = te_mix_v3.index.to_numpy(dtype=str)
    uids = un_mix_v3.index.to_numpy(dtype=str)
    bb_ids = np.concatenate([tids, uids])

    te_mix_m5 = apply_m5_target(te_mix_v3, un_mix_v3)
    un_mix_m5 = apply_m5_target(un_mix_v3, un_mix_v3)
    te_raw_m5 = apply_m5_target(te_raw_v3, un_raw_v3)
    un_raw_m5 = apply_m5_target(un_raw_v3, un_raw_v3)
    del te_mix_v3, un_mix_v3, te_raw_v3, un_raw_v3
    gc.collect()

    ctx_bb_mix = pd.concat([extract_ctx(te_mix_m5), extract_ctx(un_mix_m5)], axis=0).loc[bb_ids]
    ctx_bb_raw = pd.concat([extract_ctx(te_raw_m5), extract_ctx(un_raw_m5)], axis=0).loc[bb_ids]

    z_l4 = np.load(S1M5 / 'lgb4_m5_specialist.npz')
    mlist, mws = ['cat', 'lgb', 'et'], [0.50, 0.35, 0.15]
    s1_dirs = {'cat': S1M5 / 'cat_d5_m5', 'lgb': S1M5 / 'lgb_m5', 'et': S1M5 / 'et_m5'}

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
    r_un_m = rules_from_track(trk_un_m, vt_all, lab2idx)
    r_un_r = rules_from_track(trk_un_r, vt_all, lab2idx)

    edge_bb = build_edge_index(EG_DIR / 'bb_edges.parquet', bb_ids)
    X2_un_mix = make_partner_residual_matrix(s1_bb_mix, l4_bb_mix, np.r_[r_te, r_un_m], ctx_bb_mix, edge_bb, classes).iloc[len(tids):]
    X2_un_raw = make_partner_residual_matrix(s1_bb_raw, l4_bb_raw, np.r_[r_te, r_un_r], ctx_bb_raw, edge_bb, classes).iloc[len(tids):]
    init_un_mix = np.log(np.clip(s1_bb_mix[len(tids):], 1e-6, 1.0))
    init_un_raw = np.log(np.clip(s1_bb_raw[len(tids):], 1e-6, 1.0))

    p_un_mix = np.zeros((len(uids), 18), dtype=np.float64)
    p_un_raw = np.zeros((len(uids), 18), dtype=np.float64)
    for k in range(5):
        m_f = lgb.Booster(model_file=str(S2M5 / f'Trio_M5_C50L35E15_res_s2_fold_{k}.txt'))
        rm = m_f.predict(X2_un_mix, raw_score=True) + init_un_mix
        rr = m_f.predict(X2_un_raw, raw_score=True) + init_un_raw
        rm -= rm.max(1, keepdims=True); em = np.exp(rm); p_un_mix += (em / em.sum(1, keepdims=True)) / 5.0
        rr -= rr.max(1, keepdims=True); er = np.exp(rr); p_un_raw += (er / er.sum(1, keepdims=True)) / 5.0

    raw_idx = [classes.index(c) for c in RAW_CLASSES]
    p_un_hyb = p_un_mix.copy()
    p_un_hyb[:, raw_idx] = p_un_raw[:, raw_idx]
    p_un_hyb /= p_un_hyb.sum(1, keepdims=True)
    del X2_un_mix, X2_un_raw, ctx_bb_mix, ctx_bb_raw
    gc.collect()

    # Select high-confidence BB pseudo-labels: top-40% within each predicted class (subject to p >= 0.40) + rule overrides
    pol = json.loads((S2M5 / 'm5_candA_decision_policy.json').read_text())
    w_pol = np.array([pol['decision_weights'][c] for c in classes], dtype=np.float64)
    pred_un = predict(p_un_hyb, w_pol, r_un_m)
    conf_un = p_un_hyb[np.arange(len(uids)), pred_un]
    is_rule = r_un_m >= 0

    keep_mask = np.zeros(len(uids), dtype=bool)
    for c_idx in range(18):
        cm = (pred_un == c_idx)
        if not cm.any():
            continue
        thr = max(0.40, float(np.quantile(conf_un[cm], 0.55)))
        sel = cm & ((conf_un >= thr) | is_rule)
        # Cap any single class at 1200 pseudo-labels to avoid majority dominance
        if sel.sum() > 1200:
            top_idx = np.flatnonzero(sel)[np.argsort(-conf_un[sel])[:1200]]
            sel = np.zeros(len(uids), dtype=bool)
            sel[top_idx] = True
        keep_mask |= sel

    pseudo_idx = np.flatnonzero(keep_mask)
    y_pseudo = pred_un[pseudo_idx]
    w_pseudo = np.where(is_rule[pseudo_idx], 0.8, 0.5).astype(np.float32)
    vc_p = pd.Series(np.array(classes)[y_pseudo]).value_counts().reindex(classes).fillna(0).astype(int)
    print(f'Selected {len(pseudo_idx)} / {len(uids)} BB pseudo-labels ({time.time()-t0:.1f}s):', dict(vc_p), flush=True)

    un_pseudo_mix = un_mix_m5.iloc[pseudo_idx].copy()
    del un_mix_m5, un_raw_m5
    gc.collect()

    # 2. Train 5-fold CatD5_M5_BB & LGB_M5_BB on AS(orig+a+b) + BB_pseudo
    reg = labels.join(folds, validate='one_to_one').loc[ids]
    y = reg['label'].map(lab2idx).to_numpy(dtype=int)
    sp = reg['spatial'].to_numpy(dtype=int)
    cats = [c for c in CATS if c in te_mix_m5.columns]

    oof_cat_o = np.zeros((len(y), 18), np.float32); oof_cat_b = np.zeros((len(y), 18), np.float32)
    tm_cat = np.zeros((len(tids), 18), np.float32); tr_cat = np.zeros((len(tids), 18), np.float32)
    oof_lgb_o = np.zeros((len(y), 18), np.float32); oof_lgb_b = np.zeros((len(y), 18), np.float32)
    tm_lgb = np.zeros((len(tids), 18), np.float32); tr_lgb = np.zeros((len(tids), 18), np.float32)

    for k in range(5):
        fc = OUT / f'fold_{k}_bb_student.npz'
        tr_m, va_m = sp != k, sp == k
        if fc.exists():
            z = np.load(fc)
            oof_cat_o[va_m], oof_cat_b[va_m] = z['cat_o'], z['cat_b']
            oof_lgb_o[va_m], oof_lgb_b[va_m] = z['lgb_o'], z['lgb_b']
            tm_cat += z['cat_tm'] / 5.0; tr_cat += z['cat_tr'] / 5.0
            tm_lgb += z['lgb_tm'] / 5.0; tr_lgb += z['lgb_tr'] / 5.0
            print(f'Cached BB student fold {k}', flush=True)
            continue

        ft0 = time.time()
        xo, xa, xb = apply_m5_source(xo_base, xa_base, xb_base, tr_m)
        xo, xa, xb = xo.copy(), xa.copy(), xb.copy()

        yy_as = np.tile(y[tr_m], 3)
        cnt = np.bincount(y[tr_m], minlength=18)
        cw = (cnt.max() / np.maximum(1, cnt)) ** 0.5
        w_as = (cw[yy_as] / 3.0).astype(np.float32)
        w_bb = (cw[y_pseudo] * w_pseudo).astype(np.float32)
        yy_all = np.concatenate([yy_as, y_pseudo])
        w_all = np.concatenate([w_as, w_bb])

        # CatBoost BB Student
        xo_s, xa_s, xb_s, bb_s = xo.copy(), xa.copy(), xb.copy(), un_pseudo_mix.copy()
        tm_s, tr_s = te_mix_m5.copy(), te_raw_m5.copy()
        for c in cats:
            for d in (xo_s, xa_s, xb_s, bb_s, tm_s, tr_s):
                d[c] = d[c].astype(str)
        m_cat = CatBoostClassifier(
            iterations=450, depth=5, learning_rate=0.075, l2_leaf_reg=8,
            loss_function='MultiClass', random_seed=20261500 + k, thread_count=8,
            verbose=0, allow_writing_files=False, random_strength=1,
            bootstrap_type='Bayesian', bagging_temperature=1,
            one_hot_max_size=255, border_count=64,
        )
        m_cat.fit(Pool(pd.concat([xo_s.loc[tr_m], xa_s.loc[tr_m], xb_s.loc[tr_m], bb_s], axis=0), yy_all, cat_features=cats, weight=w_all))
        co = m_cat.predict_proba(Pool(xo_s.loc[va_m], cat_features=cats)).astype(np.float32)
        cb = m_cat.predict_proba(Pool(xb_s.loc[va_m], cat_features=cats)).astype(np.float32)
        ctm = m_cat.predict_proba(Pool(tm_s, cat_features=cats)).astype(np.float32)
        ctr = m_cat.predict_proba(Pool(tr_s, cat_features=cats)).astype(np.float32)
        del xo_s, xa_s, xb_s, bb_s, tm_s, tr_s, m_cat
        gc.collect()

        # LightGBM BB Student
        tr_levels = {c: sorted(set(xo.loc[tr_m, c].astype(str))) for c in cats}
        bb_l, tm_l, tr_l = un_pseudo_mix.copy(), te_mix_m5.copy(), te_raw_m5.copy()
        for c in cats:
            lv = tr_levels[c]
            for d in (xo, xa, xb, bb_l, tm_l, tr_l):
                d[c] = pd.Categorical(d[c].astype(str), categories=lv)
        m_lgb = lgb.train(
            {'objective': 'multiclass', 'num_class': 18, 'learning_rate': 0.04, 'num_leaves': 47,
             'min_data_in_leaf': 90, 'lambda_l2': 6, 'feature_fraction': 0.60,
             'bagging_fraction': 0.85, 'bagging_freq': 1, 'max_bin': 127,
             'verbosity': -1, 'num_threads': 8, 'seed': 20261500 + k},
            lgb.Dataset(pd.concat([xo.loc[tr_m], xa.loc[tr_m], xb.loc[tr_m], bb_l], axis=0), label=yy_all, weight=w_all),
            num_boost_round=450,
        )
        lo = m_lgb.predict(xo.loc[va_m]).astype(np.float32)
        lb = m_lgb.predict(xb.loc[va_m]).astype(np.float32)
        ltm = m_lgb.predict(tm_l).astype(np.float32)
        ltr = m_lgb.predict(tr_l).astype(np.float32)
        del xo, xa, xb, bb_l, tm_l, tr_l, m_lgb
        gc.collect()

        np.savez_compressed(fc, cat_o=co, cat_b=cb, cat_tm=ctm, cat_tr=ctr, lgb_o=lo, lgb_b=lb, lgb_tm=ltm, lgb_tr=ltr)
        oof_cat_o[va_m], oof_cat_b[va_m] = co, cb
        oof_lgb_o[va_m], oof_lgb_b[va_m] = lo, lb
        tm_cat += ctm / 5.0; tr_cat += ctr / 5.0
        tm_lgb += ltm / 5.0; tr_lgb += ltr / 5.0
        print(f'BB student fold {k} ({time.time()-ft0:.1f}s) | Cat={f1(y[va_m], co.argmax(1), 18):.4f}/{f1(y[va_m], cb.argmax(1), 18):.4f} LGB={f1(y[va_m], lo.argmax(1), 18):.4f}/{f1(y[va_m], lb.argmax(1), 18):.4f}', flush=True)

    # Save & evaluate blend with ResS2_M5
    pd.DataFrame(oof_cat_o, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'cat_bb_oof.csv')
    pd.DataFrame(oof_cat_b, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'cat_bb_oof_b.csv')
    pd.DataFrame(tm_cat, index=tids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'cat_bb_test_mix.csv')
    pd.DataFrame(tr_cat, index=tids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'cat_bb_test_raw.csv')
    pd.DataFrame(oof_lgb_o, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'lgb_bb_oof.csv')
    pd.DataFrame(oof_lgb_b, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'lgb_bb_oof_b.csv')
    pd.DataFrame(tm_lgb, index=tids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'lgb_bb_test_mix.csv')
    pd.DataFrame(tr_lgb, index=tids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'lgb_bb_test_raw.csv')

    ef = pd.read_csv(BUNDLE / 'evidence_flags_train.csv').set_index('ship_id').loc[ids]
    ro = rule_vector(ef, classes, cfg['rule_order_last_wins'])
    vt = vt_all.loc[ids].astype(str).to_numpy()
    rb = r_obs(OBS / 'train_observation_b.parquet', vt, ids, lab2idx)

    _, res_o = probabilities(S2M5 / 'm5_res_oof_original_probabilities.csv', classes, ids)
    _, res_b = probabilities(S2M5 / 'm5_res_oof_stress_b_probabilities.csv', classes, ids)
    bb_o = geo([oof_cat_o, oof_lgb_o], [0.60, 0.40])
    bb_b = geo([oof_cat_b, oof_lgb_b], [0.60, 0.40])

    for w_bb in [0.0, 0.15, 0.25, 0.35, 1.0]:
        po = bb_o if w_bb == 1.0 else geo([res_o, bb_o], [1.0 - w_bb, w_bb])
        pb = bb_b if w_bb == 1.0 else geo([res_b, bb_b], [1.0 - w_bb, w_bb])
        p_o, p_b = np.zeros(len(y), int), np.zeros(len(y), int)
        for k in range(5):
            tr, va = sp != k, sp == k
            wk = fast_fit_weights_reg(np.tile(y[tr], 2), np.vstack([po[tr], pb[tr]]), np.r_[ro[tr], rb[tr]], reg=0.0005)
            p_o[va] = predict(po[va], wk, ro[va])
            p_b[va] = predict(pb[va], wk, rb[va])
        fo, fb = f1(y, p_o, 18), f1(y, p_b, 18)
        print(f'BB_STUDENT_EVAL w_bb={w_bb:.2f} | orig={fo:.6f} stress={fb:.6f} mean={0.5*(fo+fb):.6f}', flush=True)

    print(f'DONE M5 BB Student in {time.time()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
