"""Compute Stage-1 probabilities on unlabelled_mix and unlabelled_raw (25k BB ships)
using the 5 outer spatial fold models so Stage-2 BB encounter graph has complete
partner probabilities for all 40,000 BB ships (test + unlabelled).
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
from sklearn.ensemble import ExtraTreesClassifier

from run_domain_shift_ablation import BUNDLE, DATA, SEA_COORD_DROP, WORK, load_v3_float32
from run_stage1_diverse import EG_DIR, P4_DIR, ST_DIR, load_rich_matrix, prep_m3, prep_m3_target
from train_catboost_extension import CATS


def main():
    t0 = time.time()
    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')

    s1dir = WORK / 'stage1_diverse_5fold'
    eg_as = pd.read_parquet(EG_DIR / 'as_static_eg.parquet')
    eg_bb = pd.read_parquet(EG_DIR / 'bb_static_eg.parquet')

    # 1. V3_CatD5 on unlabelled_mix & unlabelled_raw (from saved fold_*.cbm)
    v3_un_dir = WORK / 'unlabelled_stage1' / 'v3_catd5'
    v3_un_dir.mkdir(parents=True, exist_ok=True)
    if not (v3_un_dir / 'unlabelled_mix_probabilities.csv').exists():
        print('Predicting V3_CatD5 on unlabelled_mix / unlabelled_raw...', flush=True)
        un_mix_v3 = load_v3_float32('unlabelled', variant='_mix')
        un_raw_v3 = load_v3_float32('unlabelled', variant='_raw').loc[un_mix_v3.index, un_mix_v3.columns]
        cats = [c for c in CATS if c in un_mix_v3.columns]
        for c in cats:
            un_mix_v3[c] = un_mix_v3[c].astype(str)
            un_raw_v3[c] = un_raw_v3[c].astype(str)
        pm = np.zeros((len(un_mix_v3), 18), dtype=np.float32)
        pr = np.zeros((len(un_raw_v3), 18), dtype=np.float32)
        mp = Pool(un_mix_v3, cat_features=cats)
        rp = Pool(un_raw_v3, cat_features=cats)
        for k in range(5):
            m = CatBoostClassifier()
            m.load_model(str(ROOT / f'artifacts/domain_v3_final/cat_temporal_20261211/fold_{k}/model.cbm'))
            pm += m.predict_proba(mp).astype(np.float32) / 5.0
            pr += m.predict_proba(rp).astype(np.float32) / 5.0
        pd.DataFrame(pm, index=un_mix_v3.index, columns=classes).rename_axis('ship_id').to_csv(v3_un_dir / 'unlabelled_mix_probabilities.csv')
        pd.DataFrame(pr, index=un_raw_v3.index, columns=classes).rename_axis('ship_id').to_csv(v3_un_dir / 'unlabelled_raw_probabilities.csv')
        del un_mix_v3, un_raw_v3, mp, rp
        gc.collect()
        print(f'Done V3_CatD5 unlabelled in {time.time()-t0:.1f}s', flush=True)

    # Load rich matrices for LGB_v5 and ET_v5
    xo_base = load_rich_matrix('train', obs_view=None, eg_df=eg_as)
    xa_base = load_rich_matrix('train', obs_view='a', eg_df=eg_as).loc[xo_base.index]
    xb_base = load_rich_matrix('train', obs_view='b', eg_df=eg_as).loc[xo_base.index]
    un_mix_raw = load_rich_matrix('unlabelled', variant='_mix', eg_df=eg_bb)[xo_base.columns]
    un_raw_raw = load_rich_matrix('unlabelled', variant='_raw', eg_df=eg_bb).loc[un_mix_raw.index, xo_base.columns]
    un_mix_m3 = prep_m3_target(un_mix_raw, un_mix_raw)
    un_raw_m3 = prep_m3_target(un_raw_raw, un_raw_raw)
    uids = un_mix_m3.index.to_numpy(dtype=str)
    cats = [c for c in CATS if c in xo_base.columns]

    # 2. LGB_v5 on unlabelled_mix & unlabelled_raw (from saved fold_*.txt)
    lgb_un_dir = WORK / 'unlabelled_stage1' / 'lgb_v5'
    lgb_un_dir.mkdir(parents=True, exist_ok=True)
    if not (lgb_un_dir / 'unlabelled_mix_probabilities.csv').exists():
        print('Predicting LGB_v5 on unlabelled_mix / unlabelled_raw...', flush=True)
        pm = np.zeros((len(uids), 18), dtype=np.float32)
        pr = np.zeros((len(uids), 18), dtype=np.float32)
        reg = labels.join(folds, validate='one_to_one').loc[xo_base.index]
        sp = reg['spatial'].to_numpy(dtype=int)
        for k in range(5):
            m = lgb.Booster(model_file=str(s1dir / f'lgb_v5/fold_{k}.txt'))
            xo, xa, xb = prep_m3(xo_base, xa_base, xb_base, sp != k)
            um, ur = un_mix_m3.copy(), un_raw_m3.copy()
            # Align categoricals identically to run_stage1_diverse.py (incl. test cats via train+test+unlab)
            for c in cats:
                levels = m.pandas_categorical[cats.index(c)]
                um[c] = pd.Categorical(um[c].astype(str), categories=levels)
                ur[c] = pd.Categorical(ur[c].astype(str), categories=levels)
            pm += m.predict(um).astype(np.float32) / 5.0
            pr += m.predict(ur).astype(np.float32) / 5.0
            del xo, xa, xb, um, ur, m
            gc.collect()
        pd.DataFrame(pm, index=uids, columns=classes).rename_axis('ship_id').to_csv(lgb_un_dir / 'unlabelled_mix_probabilities.csv')
        pd.DataFrame(pr, index=uids, columns=classes).rename_axis('ship_id').to_csv(lgb_un_dir / 'unlabelled_raw_probabilities.csv')
        print(f'Done LGB_v5 unlabelled in {time.time()-t0:.1f}s', flush=True)

    # 3. ET_v5 on unlabelled_mix & unlabelled_raw (refit 5 outer folds with identical seed/preprocessing)
    et_un_dir = WORK / 'unlabelled_stage1' / 'et_v5'
    et_un_dir.mkdir(parents=True, exist_ok=True)
    if not (et_un_dir / 'unlabelled_mix_probabilities.csv').exists():
        print('Fitting ET_v5 5 folds to predict unlabelled_mix / unlabelled_raw...', flush=True)
        reg = labels.join(folds, validate='one_to_one').loc[xo_base.index]
        y = reg['label'].map(lab2idx).to_numpy(dtype=int)
        sp = reg['spatial'].to_numpy(dtype=int)
        pm = np.zeros((len(uids), 18), dtype=np.float32)
        pr = np.zeros((len(uids), 18), dtype=np.float32)
        for k in range(5):
            tr_m = sp != k
            xo, xa, xb = prep_m3(xo_base, xa_base, xb_base, tr_m)
            num_c = [c for c in xo.columns if c not in cats]
            meds = xo.loc[tr_m, num_c].median().fillna(0.0)
            vocabs = {c: {v: i for i, v in enumerate(sorted(set(xo.loc[tr_m, c].astype(str))))} for c in cats}
            def to_np(df):
                a = df[num_c].fillna(meds).to_numpy(dtype=np.float32)
                cc = np.column_stack([df[c].astype(str).map(vocabs[c]).fillna(-1).to_numpy(dtype=np.float32) for c in cats])
                return np.hstack([a, cc])
            Xtr = np.vstack([to_np(xo.loc[tr_m]), to_np(xa.loc[tr_m]), to_np(xb.loc[tr_m])])
            yy = np.tile(y[tr_m], 3)
            cnt = np.bincount(y[tr_m], minlength=18)
            cw = (cnt.max() / np.maximum(1, cnt)) ** 0.5
            clf = ExtraTreesClassifier(
                n_estimators=400, max_features=0.15, min_samples_leaf=4,
                n_jobs=8, random_state=20261211 + k,
            )
            clf.fit(Xtr, yy, sample_weight=cw[yy] / 3.0)
            pm += clf.predict_proba(to_np(un_mix_m3)).astype(np.float32) / 5.0
            pr += clf.predict_proba(to_np(un_raw_m3)).astype(np.float32) / 5.0
            del xo, xa, xb, Xtr, clf
            gc.collect()
            print(f'ET unlabelled fold {k} done ({time.time()-t0:.1f}s)', flush=True)
        pd.DataFrame(pm, index=uids, columns=classes).rename_axis('ship_id').to_csv(et_un_dir / 'unlabelled_mix_probabilities.csv')
        pd.DataFrame(pr, index=uids, columns=classes).rename_axis('ship_id').to_csv(et_un_dir / 'unlabelled_raw_probabilities.csv')

    # 4. LGB4 stationary specialist on test_mix, test_raw, unlabelled_mix, unlabelled_raw
    l4_dir = WORK / 'unlabelled_stage1' / 'lgb4_spec'
    l4_dir.mkdir(parents=True, exist_ok=True)
    if not (l4_dir / 'unlabelled_mix_probabilities.csv').exists():
        print('Fitting LGB4 stationary specialist 5 folds for test_mix/unlabelled...', flush=True)
        p4_cols = list(pd.read_parquet(P4_DIR / 'train_features.parquet').columns)
        st_cols = list(pd.read_parquet(ST_DIR / 'train_features.parquet').columns)
        v3_cols = list(load_v3_float32('train', obs_view=None).columns)
        spec_cols = [c for c in v3_cols if c not in SEA_COORD_DROP] + p4_cols + st_cols
        te_mix_raw = load_rich_matrix('test', variant='_mix', eg_df=eg_bb)[xo_base.columns]
        te_raw_raw = load_rich_matrix('test', variant='_raw', eg_df=eg_bb).loc[te_mix_raw.index, xo_base.columns]
        te_mix_m3 = prep_m3_target(te_mix_raw, un_mix_raw)[spec_cols]
        te_raw_m3 = prep_m3_target(te_raw_raw, un_raw_raw)[spec_cols]
        um_s, ur_s = un_mix_m3[spec_cols].copy(), un_raw_m3[spec_cols].copy()
        tids = te_mix_m3.index.to_numpy(dtype=str)

        reg = labels.join(folds, validate='one_to_one').loc[xo_base.index]
        y18 = reg['label'].map(lab2idx).to_numpy(dtype=int)
        sp = reg['spatial'].to_numpy(dtype=int)
        fam_idx = [lab2idx[c] for c in ['at_anchor', 'rendezvous_wait', 'drifting_breakdown']]
        y4 = np.where(y18 == fam_idx[0], 0, np.where(y18 == fam_idx[1], 1, np.where(y18 == fam_idx[2], 2, 3)))
        l4_params = {
            'objective': 'multiclass', 'num_class': 4, 'learning_rate': 0.04, 'num_leaves': 31,
            'min_data_in_leaf': 105, 'lambda_l2': 6, 'feature_fraction': 0.75,
            'bagging_fraction': 0.85, 'bagging_freq': 1, 'verbosity': -1,
            'num_threads': 8, 'seed': 20261211,
        }
        p_um = np.zeros((len(uids), 4), dtype=np.float32)
        p_ur = np.zeros((len(uids), 4), dtype=np.float32)
        p_tm = np.zeros((len(tids), 4), dtype=np.float32)
        p_tr = np.zeros((len(tids), 4), dtype=np.float32)
        l4_cats = [c for c in CATS if c in spec_cols]
        for k in range(5):
            tr_m = sp != k
            xo, xa, xb = prep_m3(xo_base, xa_base, xb_base, tr_m)
            xo_s, xa_s, xb_s = xo[spec_cols].copy(), xa[spec_cols].copy(), xb[spec_cols].copy()
            tm_c, tr_c, um_c, ur_c = te_mix_m3.copy(), te_raw_m3.copy(), um_s.copy(), ur_s.copy()
            for c in l4_cats:
                levels = sorted(set(xo_s[c].astype(str)) | set(xa_s[c].astype(str)) | set(xb_s[c].astype(str)) | set(tm_c[c].astype(str)) | set(um_c[c].astype(str)))
                for d in (xo_s, xa_s, xb_s, tm_c, tr_c, um_c, ur_c):
                    d[c] = pd.Categorical(d[c].astype(str), categories=levels)
            xx = pd.concat([xo_s.loc[tr_m], xa_s.loc[tr_m], xb_s.loc[tr_m]], axis=0)
            yy = np.tile(y4[tr_m], 3)
            cnt = np.bincount(y4[tr_m], minlength=4)
            cw = (cnt.max() / np.maximum(1, cnt)) ** 0.5
            m = lgb.train(l4_params, lgb.Dataset(xx, label=yy, weight=cw[yy] / 3.0), num_boost_round=400)
            p_um += m.predict(um_c).astype(np.float32) / 5.0
            p_ur += m.predict(ur_c).astype(np.float32) / 5.0
            p_tm += m.predict(tm_c).astype(np.float32) / 5.0
            p_tr += m.predict(tr_c).astype(np.float32) / 5.0
            del xo, xa, xb, xo_s, xa_s, xb_s, xx, m
            gc.collect()
        l4_cols = ['at_anchor', 'rendezvous_wait', 'drifting_breakdown', 'other']
        pd.DataFrame(p_um, index=uids, columns=l4_cols).rename_axis('ship_id').to_csv(l4_dir / 'unlabelled_mix_probabilities.csv')
        pd.DataFrame(p_ur, index=uids, columns=l4_cols).rename_axis('ship_id').to_csv(l4_dir / 'unlabelled_raw_probabilities.csv')
        pd.DataFrame(p_tm, index=tids, columns=l4_cols).rename_axis('ship_id').to_csv(l4_dir / 'test_mix_probabilities.csv')
        pd.DataFrame(p_tr, index=tids, columns=l4_cols).rename_axis('ship_id').to_csv(l4_dir / 'test_raw_probabilities.csv')

    print(f'DONE predict_unlabelled_stage1 in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
