"""Combine M5_ResS2 + Cat_S2 (Stage-2 CatBoost with recovery features) + BB_Student
and package verified Candidate A_v2 (pure regenerable) & Candidate B_v2 (team meta-blend).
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

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from evaluate_team_blends import f1, predict, probabilities, rule_vector
from finalize_candidate_20261211 import rules_from_track, sha256_file
from run_domain_shift_ablation import BUNDLE, DATA, OBS, WORK
from run_m5_stage2_and_candidates import verify_and_write_sub
from run_m5_stage2_diverse import extract_recovery_feats, softmax_rows
from run_stage1_diverse import EG_DIR, load_rich_matrix
from run_stage2_nested_cv import block_bootstrap_ci, build_edge_index, extract_ctx, geo, r_obs
from run_stage2_residual_ablation import make_partner_residual_matrix
from run_stationary_specialist import fast_fit_weights_reg
from test_m5_seastd_fold0 import apply_m5_target
from train_catboost_extension import RAW_CLASSES

S1M5 = WORK / 'stage1_m5_5fold'
S2M5 = WORK / 'final_m5_candidates_20261211'
DIV2 = WORK / 'stage2_m5_diverse'
BBST = WORK / 'm5_bb_student'
OUT = WORK / 'final_m5_v2_candidates_20261211'
OUT.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())
    sample = pd.read_csv(DATA / 'sample_submission.csv')
    flags_chk = pd.read_csv(BUNDLE / 'evidence_flags_test.csv').set_index('ship_id').loc[sample.id]

    side_full = pd.read_parquet(BUNDLE / 'features' / 'side_v1.parquet').set_index('ship_id')
    vt_all = side_full['vessel_type']

    # 1. Compute Cat_S2 BB test predictions (mix & raw, spliced on RAW_CLASSES)
    print('1. Running Cat_S2 Bay of Bengal test inference...', flush=True)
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

    ctx_bb_mix = pd.concat([
        pd.concat([extract_ctx(te_mix_m5), extract_recovery_feats(te_mix_v3, side_full)], axis=1),
        pd.concat([extract_ctx(un_mix_m5), extract_recovery_feats(un_mix_v3, side_full)], axis=1),
    ], axis=0).loc[bb_ids]
    ctx_bb_raw = pd.concat([
        pd.concat([extract_ctx(te_raw_m5), extract_recovery_feats(te_raw_v3, side_full)], axis=1),
        pd.concat([extract_ctx(un_raw_m5), extract_recovery_feats(un_raw_v3, side_full)], axis=1),
    ], axis=0).loc[bb_ids]
    del te_mix_v3, un_mix_v3, te_raw_v3, un_raw_v3, te_mix_m5, un_mix_m5, te_raw_m5, un_raw_m5
    gc.collect()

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
    r_bb_mix = np.r_[r_te, rules_from_track(trk_un_m, vt_all, lab2idx)]
    r_bb_raw = np.r_[r_te, rules_from_track(trk_un_r, vt_all, lab2idx)]

    edge_bb = build_edge_index(EG_DIR / 'bb_edges.parquet', bb_ids)
    X2_bb_mix = make_partner_residual_matrix(s1_bb_mix, l4_bb_mix, r_bb_mix, ctx_bb_mix, edge_bb, classes).iloc[:len(tids)]
    X2_bb_raw = make_partner_residual_matrix(s1_bb_raw, l4_bb_raw, r_bb_raw, ctx_bb_raw, edge_bb, classes).iloc[:len(tids)]
    X2_bb_mix['vessel_type'] = X2_bb_mix['vessel_type'].astype(str)
    X2_bb_raw['vessel_type'] = X2_bb_raw['vessel_type'].astype(str)
    init_bb_mix = np.log(np.clip(s1_bb_mix[:len(tids)], 1e-6, 1.0))
    init_bb_raw = np.log(np.clip(s1_bb_raw[:len(tids)], 1e-6, 1.0))

    cat_tm = np.zeros((len(tids), 18), dtype=np.float64)
    cat_tr = np.zeros((len(tids), 18), dtype=np.float64)
    pm = Pool(X2_bb_mix, cat_features=['vessel_type'], baseline=init_bb_mix)
    pr = Pool(X2_bb_raw, cat_features=['vessel_type'], baseline=init_bb_raw)
    for k in range(5):
        m_cat = CatBoostClassifier()
        m_cat.load_model(str(DIV2 / f'cat_s2_fold_{k}.cbm'))
        cat_tm += softmax_rows(m_cat.predict(pm, prediction_type='RawFormulaVal')) / 5.0
        cat_tr += softmax_rows(m_cat.predict(pr, prediction_type='RawFormulaVal')) / 5.0
    del X2_bb_mix, X2_bb_raw, ctx_bb_mix, ctx_bb_raw, pm, pr
    gc.collect()

    raw_idx = [classes.index(c) for c in RAW_CLASSES]
    cat_te_hyb = cat_tm.copy()
    cat_te_hyb[:, raw_idx] = cat_tr[:, raw_idx]
    cat_te_hyb /= cat_te_hyb.sum(1, keepdims=True)
    pd.DataFrame(cat_te_hyb, index=tids, columns=classes).rename_axis('ship_id').to_csv(OUT / 'cat_s2_test_hyb.csv')

    # 2. Load all OOF + Test components
    res_o_df = pd.read_csv(S2M5 / 'm5_res_oof_original_probabilities.csv')
    ids = res_o_df['ship_id'].astype(str).to_numpy()
    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id').loc[ids]
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id').loc[ids]
    y = labels['label'].map(lab2idx).to_numpy(int)
    sp = folds['spatial'].to_numpy(int)
    st = folds['strat'].to_numpy(int)
    blocks = folds['block'].to_numpy(str)

    ef_tr = pd.read_csv(BUNDLE / 'evidence_flags_train.csv').set_index('ship_id').loc[ids]
    ro = rule_vector(ef_tr, classes, cfg['rule_order_last_wins'])
    vt_tr = vt_all.loc[ids].astype(str).to_numpy()
    ra = r_obs(OBS / 'train_observation_a.parquet', vt_tr, ids, lab2idx)
    rb = r_obs(OBS / 'train_observation_b.parquet', vt_tr, ids, lab2idx)

    _, res_o = probabilities(S2M5 / 'm5_res_oof_original_probabilities.csv', classes, ids)
    _, res_b = probabilities(S2M5 / 'm5_res_oof_stress_b_probabilities.csv', classes, ids)
    _, res_te = probabilities(S2M5 / 'm5_candA_pre_rules_probabilities.csv', classes, tids)

    _, cats2_o = probabilities(DIV2 / 'cat_s2_oof.csv', classes, ids)
    _, cats2_b = probabilities(DIV2 / 'cat_s2_oof_b.csv', classes, ids)

    _, bbc_o = probabilities(BBST / 'cat_bb_oof.csv', classes, ids)
    _, bbc_b = probabilities(BBST / 'cat_bb_oof_b.csv', classes, ids)
    _, bbc_tm = probabilities(BBST / 'cat_bb_test_mix.csv', classes, tids)
    _, bbc_tr = probabilities(BBST / 'cat_bb_test_raw.csv', classes, tids)
    _, bbl_o = probabilities(BBST / 'lgb_bb_oof.csv', classes, ids)
    _, bbl_b = probabilities(BBST / 'lgb_bb_oof_b.csv', classes, ids)
    _, bbl_tm = probabilities(BBST / 'lgb_bb_test_mix.csv', classes, tids)
    _, bbl_tr = probabilities(BBST / 'lgb_bb_test_raw.csv', classes, tids)
    bb_o = geo([bbc_o, bbl_o], [0.60, 0.40])
    bb_b = geo([bbc_b, bbl_b], [0.60, 0.40])
    bb_tm = geo([bbc_tm, bbl_tm], [0.60, 0.40])
    bb_tr = geo([bbc_tr, bbl_tr], [0.60, 0.40])
    bb_te = bb_tm.copy(); bb_te[:, raw_idx] = bb_tr[:, raw_idx]; bb_te /= bb_te.sum(1, keepdims=True)

    # 3. Evaluate Pure Regenerable Ensembles (ResS2_M5 + Cat_S2 + BB_Student)
    pure_specs = [
        ('ResS2_M5_ref',      [res_o],                  [res_b],                  [res_te],                  [1.0]),
        ('50Res_50CatS2',     [res_o, cats2_o],         [res_b, cats2_b],         [res_te, cat_te_hyb],      [0.50, 0.50]),
        ('40Res_30CatS2_30BB',[res_o, cats2_o, bb_o],   [res_b, cats2_b, bb_b],   [res_te, cat_te_hyb, bb_te],[0.40, 0.30, 0.30]),
        ('45Res_25CatS2_30BB',[res_o, cats2_o, bb_o],   [res_b, cats2_b, bb_b],   [res_te, cat_te_hyb, bb_te],[0.45, 0.25, 0.30]),
        ('65Res_35BB',        [res_o, bb_o],            [res_b, bb_b],            [res_te, bb_te],           [0.65, 0.35]),
    ]
    print('\n=== PURE REGENERABLE M5_v2 ABLATIONS ===', flush=True)
    best_pure = None
    for pname, ps_o, ps_b, ps_te, ws in pure_specs:
        po = geo(ps_o, ws); pb = geo(ps_b, ws); pt = geo(ps_te, ws)
        pred_o, pred_b = np.zeros(len(y), int), np.zeros(len(y), int)
        for k in range(5):
            tr, va = sp != k, sp == k
            wk = fast_fit_weights_reg(np.tile(y[tr], 2), np.vstack([po[tr], pb[tr]]), np.r_[ro[tr], rb[tr]], reg=0.0005)
            pred_o[va] = predict(po[va], wk, ro[va])
            pred_b[va] = predict(pb[va], wk, rb[va])
        fo, fb = f1(y, pred_o, 18), f1(y, pred_b, 18)
        mn = 0.5 * (fo + fb)
        print(f'{pname:22s} | orig={fo:.6f} stress={fb:.6f} mean={mn:.6f}', flush=True)
        if best_pure is None or mn > best_pure[0]:
            best_pure = (mn, pname, po, pb, pt, pred_o, pred_b)

    _, bp_name, bp_o, bp_b, bp_te, bp_po, bp_pb = best_pure
    w_pure = fast_fit_weights_reg(np.tile(y, 2), np.vstack([bp_o, bp_b]), np.r_[ro, rb], reg=0.0005)
    sub_a2, sha_a2 = verify_and_write_sub(
        OUT / f'submission_m5v2_strict_{bp_name}_20261211.csv',
        OUT / 'm5v2_candA_pre_rules_probabilities.csv',
        OUT / 'm5v2_candA_decision_policy.json',
        bp_te, w_pure, r_te, tids, sample, classes, flags_chk,
        {
            'track': f'M5_v2 Pure Regenerable ({bp_name})',
            'class_order': classes, 'decision_weights': dict(zip(classes, w_pure.tolist())),
            'raw_classes': RAW_CLASSES, 'rule_order_last_wins': cfg['rule_order_last_wins'],
        },
    )

    # 4. Evaluate Team Meta-Blends vs 0.4060 (60M5_10O_30V)
    _, po_ours = probabilities(BUNDLE / 'probabilities/ours_blend_oof.csv', classes, ids)
    _, pt_ours = probabilities(BUNDLE / 'probabilities/ours_blend_test_hyb.csv', classes, tids)
    _, po_vish = probabilities(BUNDLE / 'probabilities/vishwajeet_oof.csv', classes, ids)
    _, pt_vish = probabilities(BUNDLE / 'probabilities/vishwajeet_test_raw.csv', classes, tids)
    sub_4060 = pd.read_csv(S2M5 / 'submission_m5_team_blend_60M5_10O_30V_20261211.csv').set_index('id').loc[sample.id, 'label'].to_numpy()
    sub_4010 = pd.read_csv(ROOT / 'reference/teammate_v2_20261211/sub_v2_final.csv').set_index('id').loc[sample.id, 'label'].to_numpy()

    print(f'\n=== TEAM META-BLENDS WITH {bp_name} ===', flush=True)
    meta_specs = [
        ('60M5v2_10O_30V', [bp_o, po_ours, po_vish], [bp_te, pt_ours, pt_vish], [0.60, 0.10, 0.30]),
        ('65M5v2_05O_30V', [bp_o, po_ours, po_vish], [bp_te, pt_ours, pt_vish], [0.65, 0.05, 0.30]),
        ('55M5v2_15O_30V', [bp_o, po_ours, po_vish], [bp_te, pt_ours, pt_vish], [0.55, 0.15, 0.30]),
        ('70M5v2_30V',     [bp_o, po_vish],          [bp_te, pt_vish],          [0.70, 0.30]),
    ]
    for mname, o_ps, t_ps, m_ws in meta_specs:
        po_m = geo(o_ps, m_ws); pt_m = geo(t_ps, m_ws)
        p_sp = np.zeros(len(y), int); p_st = np.zeros(len(y), int)
        for k in range(5):
            tr, va = sp != k, sp == k
            p_sp[va] = predict(po_m[va], fast_fit_weights_reg(y[tr], po_m[tr], ro[tr], reg=0.0005), ro[va])
            tr2, va2 = st != k, st == k
            p_st[va2] = predict(po_m[va2], fast_fit_weights_reg(y[tr2], po_m[tr2], ro[tr2], reg=0.0005), ro[va2])
        f_sp, f_st = f1(y, p_sp, 18), f1(y, p_st, 18)
        wm = fast_fit_weights_reg(y, po_m, ro, reg=0.0005)
        sub_m, sha_m = verify_and_write_sub(
            OUT / f'submission_m5v2_team_{mname}_20261211.csv',
            OUT / f'm5v2_{mname}_pre_rules_probabilities.csv',
            OUT / f'm5v2_{mname}_decision_policy.json',
            pt_m, wm, r_te, tids, sample, classes, flags_chk,
            {
                'track': f'M5_v2 Team Meta-Blend ({mname}, base={bp_name})',
                'class_order': classes, 'decision_weights': dict(zip(classes, wm.tolist())),
                'raw_classes': RAW_CLASSES, 'rule_order_last_wins': cfg['rule_order_last_wins'],
            },
        )
        lbls = sub_m['label'].to_numpy()
        vc = pd.Series(lbls).value_counts().reindex(classes).fillna(0).astype(int)
        ag4060 = float(np.mean(lbls == sub_4060))
        ag4010 = float(np.mean(lbls == sub_4010))
        print(f'{mname:16s} | sp={f_sp:.6f} st={f_st:.6f} | agr4060={ag4060:.4f} agr4010={ag4010:.4f} | sha={sha_m[:12]} | rend={vc["rendezvous_wait"]} drift={vc["drifting_breakdown"]} catch={vc["catch_transshipment"]} resc={vc["rescue_assist"]} dark={vc["going_dark"]} mpa={vc["mpa_fishing"]}', flush=True)

    print(f'\nPure A2 ({bp_name}) sha256={sha_a2}', flush=True)
    print(f'DONE finalize_m5_v2 in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
