"""Domain-shift, entity-overlap, and per-class baseline diagnostic audit."""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluate_team_blends import f1, per_class_f1, fit_weights, predict, probabilities
from train_catboost_extension import CATS, DROP, DIST, FACTOR

WORK = Path(__file__).resolve().parent
DATA = WORK / 'ref_cache' / 'data'
BUNDLE = WORK / 'ref_cache' / 'bundle'
OBS = ROOT / 'artifacts' / 'domain_v3_features'
TEMP = ROOT / 'artifacts' / 'temporal_v3_features'


def load_v3_matrix(split, variant='', obs_view=None, include_temporal=True):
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
    for c in cols:
        if c in CATS:
            x[c] = x[c].astype('string').fillna('__missing__').astype(str)
        else:
            x[c] = pd.to_numeric(x[c], errors='coerce').astype(float)
    if include_temporal:
        stem = f'train_observation_{obs_view}_features' if (split == 'train' and obs_view in ('a', 'b')) else f'{split}_features'
        tdf = pd.read_parquet(TEMP / f'{stem}.parquet')
        if 'ship_id' in tdf:
            tdf = tdf.set_index('ship_id')
        x = x.join(tdf.loc[x.index])
    return x.replace([np.inf, -np.inf], np.nan)


def entity_overlap_audit():
    vessels = pd.read_csv(DATA / 'vessels.csv')
    side = pd.read_parquet(BUNDLE / 'features' / 'side_v1.parquet', columns=['ship_id', 'split', 'owner_id', 'flag', 'flag_common'])
    tr_t = pd.read_parquet(BUNDLE / 'features' / 'track_v1_train.parquet', columns=['ship_id', 'destination', 'firmware', 'ts_start'])
    un_t = pd.read_parquet(BUNDLE / 'features' / 'track_v1_unlabelled.parquet', columns=['ship_id', 'destination', 'firmware', 'ts_start'])
    te_t = pd.read_parquet(BUNDLE / 'features' / 'track_v1_test.parquet', columns=['ship_id', 'destination', 'firmware', 'ts_start'])
    tr_t['split'] = 'train'
    un_t['split'] = 'unlabelled'
    te_t['split'] = 'test'
    tracks = pd.concat([tr_t, un_t, te_t], ignore_index=True)
    m = side.merge(tracks, on=['ship_id', 'split'], how='left')

    overlap = {}
    for col in ['owner_id', 'flag', 'destination', 'firmware']:
        tr_vals = set(m.loc[m.split == 'train', col].dropna().astype(str))
        un_vals = set(m.loc[m.split == 'unlabelled', col].dropna().astype(str))
        te_vals = set(m.loc[m.split == 'test', col].dropna().astype(str))
        un_rows = m.loc[m.split == 'unlabelled', col].dropna().astype(str)
        te_rows = m.loc[m.split == 'test', col].dropna().astype(str)
        overlap[col] = {
            'train_card': len(tr_vals),
            'unlabelled_card': len(un_vals),
            'test_card': len(te_vals),
            'train_unlabelled_jaccard': len(tr_vals & un_vals) / max(1, len(tr_vals | un_vals)),
            'unlabelled_unseen_row_frac': float((~un_rows.isin(tr_vals)).mean()) if len(un_rows) else 0.0,
            'test_unseen_row_frac': float((~te_rows.isin(tr_vals)).mean()) if len(te_rows) else 0.0,
            'test_unseen_vs_unlabelled_frac': float((~te_rows.isin(un_vals)).mean()) if len(te_rows) else 0.0,
        }

    # Port calls overlap & temporal check
    pc = pd.read_csv(DATA / 'port_calls.csv')
    pc['arrival_dt'] = pd.to_datetime(pc['arrival'], format='ISO8601')
    pc = pc.merge(tracks[['ship_id', 'split', 'ts_start']], on='ship_id', how='left')
    pc['t0'] = pd.to_datetime(pc['ts_start'], unit='s')
    pc_before = pc[pc['arrival_dt'] <= pc['t0']]
    tr_ports = set(pc_before.loc[pc_before.split == 'train', 'port_id'].dropna().astype(str))
    un_ports = set(pc_before.loc[pc_before.split == 'unlabelled', 'port_id'].dropna().astype(str))
    te_ports = set(pc_before.loc[pc_before.split == 'test', 'port_id'].dropna().astype(str))
    overlap['port_id_le_t0'] = {
        'train_card': len(tr_ports),
        'unlabelled_card': len(un_ports),
        'test_card': len(te_ports),
        'train_unlabelled_overlap': len(tr_ports & un_ports),
        'unlabelled_unseen_row_frac': float((~pc_before.loc[pc_before.split == 'unlabelled', 'port_id'].isin(tr_ports)).mean()),
        'test_unseen_row_frac': float((~pc_before.loc[pc_before.split == 'test', 'port_id'].isin(tr_ports)).mean()),
        'total_pc_rows': int(len(pc)),
        'pc_le_t0_rows': int(len(pc_before)),
        'pc_after_t0_frac_by_split': pc.assign(after=pc['arrival_dt'] > pc['t0']).groupby('split')['after'].mean().to_dict(),
    }

    rh = pd.read_csv(DATA / 'registry_history.csv')
    rh['date_dt'] = pd.to_datetime(rh['date'])
    rh = rh.merge(tracks[['ship_id', 'split', 'ts_start']], on='ship_id', how='left')
    rh['t0'] = pd.to_datetime(rh['ts_start'], unit='s')
    overlap['registry_history_temporal'] = {
        'total_rows': int(len(rh)),
        'le_t0_rows': int((rh['date_dt'] <= rh['t0']).sum()),
        'after_t0_frac_by_split': rh.assign(after=rh['date_dt'] > rh['t0']).groupby('split')['after'].mean().to_dict(),
    }
    return overlap


def adversarial_audit(x_as_b, x_bb_mix):
    common_cols = [c for c in x_as_b.columns if c in x_bb_mix.columns]
    df = pd.concat([
        x_as_b[common_cols].assign(__domain=0),
        x_bb_mix[common_cols].assign(__domain=1),
    ], axis=0)
    # Use ship_id as group, though each ship appears once here
    y_dom = df.pop('__domain').to_numpy()
    for c in CATS:
        if c in df.columns:
            df[c] = df[c].astype('category')

    # Grouped 5-fold CV (by spatial/random block or ship_id)
    groups = df.index.to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(df))
    imps = np.zeros(len(common_cols))
    params = {
        'objective': 'binary', 'metric': 'auc', 'learning_rate': 0.05, 'num_leaves': 31,
        'min_data_in_leaf': 50, 'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1,
        'verbosity': -1, 'num_threads': 4, 'seed': 42,
    }
    for tr, va in sgkf.split(df, y_dom, groups):
        dtr = lgb.Dataset(df.iloc[tr], label=y_dom[tr])
        dva = lgb.Dataset(df.iloc[va], label=y_dom[va], reference=dtr)
        m = lgb.train(params, dtr, num_boost_round=150, valid_sets=[dva], callbacks=[lgb.early_stopping(20, verbose=False)])
        oof[va] = m.predict(df.iloc[va])
        imps += m.feature_importance('gain') / 5.0

    overall_auc = float(roc_auc_score(y_dom, oof))
    vt_auc = {}
    vt_col = df['vessel_type'].astype(str).to_numpy()
    for vt in sorted(set(vt_col)):
        mask = vt_col == vt
        if mask.sum() >= 50 and len(np.unique(y_dom[mask])) == 2:
            vt_auc[vt] = {'n': int(mask.sum()), 'auc': float(roc_auc_score(y_dom[mask], oof[mask]))}

    top_imp = pd.Series(imps, index=common_cols).sort_values(ascending=False).head(30).to_dict()

    # Also test WITHOUT obvious geo/weather/time-proxy columns
    geo_weather = {'lat_mean', 'x_mean', 'x_min', 'x_max', 'depth_mean', 'depth_med', 'depth_min',
                   'wind_mean', 'wave_mean', 'cur_speed_mean', 'dshore_mean', 'dshore_med', 'dshore_max', 'dshore_std',
                   'd_port_min', 'd_port_mean', 'd_portcom_min', 'd_portfish_min', 'd_anch_min', 'd_mpa_min',
                   'f_port5', 'f_port20', 'f_anch10', 'f_mpa', 'f_mpa_near10', 'f_inland', 'f_inland20',
                   'rssi_T_mean', 'rssi_S_mean', 'own_n_regions', 'n_sectors', 'f_sector_none'}
    cols_nogeo = [c for c in common_cols if c not in geo_weather]
    oof_ng = np.zeros(len(df))
    imps_ng = np.zeros(len(cols_nogeo))
    df_ng = df[cols_nogeo]
    for tr, va in sgkf.split(df_ng, y_dom, groups):
        dtr = lgb.Dataset(df_ng.iloc[tr], label=y_dom[tr])
        dva = lgb.Dataset(df_ng.iloc[va], label=y_dom[va], reference=dtr)
        m = lgb.train(params, dtr, num_boost_round=150, valid_sets=[dva], callbacks=[lgb.early_stopping(20, verbose=False)])
        oof_ng[va] = m.predict(df_ng.iloc[va])
        imps_ng += m.feature_importance('gain') / 5.0
    nogeo_auc = float(roc_auc_score(y_dom, oof_ng))
    top_imp_ng = pd.Series(imps_ng, index=cols_nogeo).sort_values(ascending=False).head(30).to_dict()

    return {
        'overall_auc_all293': overall_auc,
        'vessel_type_auc_all293': vt_auc,
        'top30_gain_all293': top_imp,
        'overall_auc_no_geo_weather': nogeo_auc,
        'top30_gain_no_geo_weather': top_imp_ng,
    }


def v3_per_class_report():
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')
    reg = labels.join(folds, validate='one_to_one')

    v3dir = ROOT / 'artifacts' / 'domain_v3_final' / 'cat_temporal_20261211'
    ids, po = probabilities(v3dir / 'oof_probabilities.csv', classes)
    _, pa = probabilities(v3dir / 'oof_observation_a_probabilities.csv', classes, ids)
    _, pb = probabilities(v3dir / 'oof_observation_b_probabilities.csv', classes, ids)

    ef = pd.read_csv(BUNDLE / 'evidence_flags_train.csv').set_index('ship_id').loc[ids]
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())
    from evaluate_team_blends import rule_vector
    ro = rule_vector(ef, classes, cfg['rule_order_last_wins'])

    side = pd.read_parquet(BUNDLE / 'features' / 'side_v1.parquet', columns=['ship_id', 'vessel_type']).set_index('ship_id').loc[ids]
    vt = side['vessel_type'].astype(str).to_numpy()
    def rules_obs(obs):
        df = pd.read_parquet(OBS / f'train_observation_{obs}.parquet', columns=['ship_id', 'n_dim_changes', 'n_jumps', 'n_draught_changes']).set_index('ship_id').loc[ids]
        dim = df['n_dim_changes'].fillna(0).to_numpy() > 0
        jump = df['n_jumps'].fillna(0).to_numpy() > 0
        dr = df['n_draught_changes'].fillna(0).to_numpy() > 0
        out = np.full(len(df), -1, dtype=int)
        for c, m in [('fuel_transfer', dr & ~dim & np.isin(vt, ['cargo', 'tanker', 'bunker'])),
                     ('catch_transshipment', dr & ~dim & np.isin(vt, ['fishing', 'reefer'])),
                     ('gps_spoofing', jump & ~dim), ('identity_swap', dim)]:
            out[m] = lab2idx[c]
        return out
    ra, rb = rules_obs('a'), rules_obs('b')

    y = reg.loc[ids, 'label'].map(lab2idx).to_numpy()
    sp = reg.loc[ids, 'spatial'].to_numpy()

    pred_o_sqrt = np.zeros(len(y), dtype=int)
    pred_b_sqrt = np.zeros(len(y), dtype=int)
    fold_rows = []
    for k in range(5):
        tr, va = sp != k, sp == k
        w_fit, _ = fit_weights(np.tile(y[tr], 2), np.vstack([po[tr], pa[tr]]), np.r_[ro[tr], ra[tr]])
        w = np.sqrt(w_fit)
        pred_o_sqrt[va] = predict(po[va], w, ro[va])
        pred_b_sqrt[va] = predict(pb[va], w, rb[va])
        fold_rows.append({
            'fold': int(k),
            'orig_f1': f1(y[va], pred_o_sqrt[va], 18),
            'stress_b_f1': f1(y[va], pred_b_sqrt[va], 18),
            'orig_argmax_f1': f1(y[va], po[va].argmax(1), 18),
        })

    fo_arg = per_class_f1(y, po.argmax(1), 18)
    fo_sqrt = per_class_f1(y, pred_o_sqrt, 18)
    fb_sqrt = per_class_f1(y, pred_b_sqrt, 18)
    rows = []
    for i, c in enumerate(classes):
        rows.append({
            'class': c,
            'support': int((y == i).sum()),
            'argmax_f1': float(fo_arg[i]),
            'sqrt_orig_f1': float(fo_sqrt[i]),
            'sqrt_stress_f1': float(fb_sqrt[i]),
            'pred_orig_n': int((pred_o_sqrt == i).sum()),
        })
    return {'folds': fold_rows, 'per_class': rows}


def main():
    print('1. Entity overlap audit...', flush=True)
    overlap = entity_overlap_audit()
    print(json.dumps(overlap, indent=2), flush=True)

    print('\n2. Loading AS_B vs BB_mix for adversarial validation...', flush=True)
    x_as_b = load_v3_matrix('train', obs_view='b', include_temporal=True)
    x_bb_mix = load_v3_matrix('unlabelled', variant='_mix', include_temporal=True)
    adv = adversarial_audit(x_as_b, x_bb_mix)
    print(json.dumps(adv, indent=2), flush=True)

    print('\n3. V3 CatBoost strict spatial per-class report...', flush=True)
    rep = v3_per_class_report()
    print('Folds:', json.dumps(rep['folds'], indent=2), flush=True)
    df_pc = pd.DataFrame(rep['per_class'])
    print(df_pc.to_string(index=False), flush=True)

    out = {
        'entity_overlap': overlap,
        'adversarial_validation': adv,
        'v3_catboost_spatial_nested': rep,
    }
    (WORK / 'domain_shift_audit.json').write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
