"""Compact Tabular ResNet-MLP under 5-fold spatial CV on M5_seastd features.

Reuses TabularResNet + QuantileTransformer(normal) + <UNK> vocabs fit strictly
within each training fold, testing whether M5_seastd domain alignment allows the
compact MLP to add paired orig+stress ensemble diversity to Trio_M5 / ResS2_M5.
"""
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / '.deps_torch'))
sys.path.insert(0, str(ROOT / '.deps'))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from evaluate_team_blends import f1, predict, probabilities, rule_vector
from run_domain_shift_ablation import BUNDLE, DATA, OBS, WORK
from run_stage1_diverse import EG_DIR, load_rich_matrix
from run_stage2_nested_cv import geo, r_obs
from run_stationary_specialist import fast_fit_weights_reg
from run_tabular_mlp import TabularResNet, fit_preprocessor, predict_proba, set_seed, transform_df
from test_m5_seastd_fold0 import apply_m5_source, apply_m5_target
from train_catboost_extension import CATS

OUT = WORK / 'tabular_mlp_m5_5fold'
OUT.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    set_seed(20261211)

    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())

    print('Loading M5 rich matrices for TabularResNet...', flush=True)
    eg_as = pd.read_parquet(EG_DIR / 'as_static_eg.parquet')
    eg_bb = pd.read_parquet(EG_DIR / 'bb_static_eg.parquet')
    xo_base = load_rich_matrix('train', obs_view=None, eg_df=eg_as).copy()
    xa_base = load_rich_matrix('train', obs_view='a', eg_df=eg_as).loc[xo_base.index].copy()
    xb_base = load_rich_matrix('train', obs_view='b', eg_df=eg_as).loc[xo_base.index].copy()

    te_mix0 = load_rich_matrix('test', variant='_mix', eg_df=eg_bb)[xo_base.columns].copy()
    un_mix0 = load_rich_matrix('unlabelled', variant='_mix', eg_df=eg_bb)[xo_base.columns].copy()
    te_mix = apply_m5_target(te_mix0, un_mix0)
    del te_mix0, un_mix0

    te_raw0 = load_rich_matrix('test', variant='_raw', eg_df=eg_bb).loc[te_mix.index, xo_base.columns].copy()
    un_raw0 = load_rich_matrix('unlabelled', variant='_raw', eg_df=eg_bb)[xo_base.columns].copy()
    te_raw = apply_m5_target(te_raw0, un_raw0)
    del te_raw0, un_raw0
    gc.collect()

    ids = xo_base.index.to_numpy(dtype=str)
    tids = te_mix.index.to_numpy(dtype=str)
    reg = labels.join(folds, validate='one_to_one').loc[ids]
    y = reg['label'].map(lab2idx).to_numpy(dtype=int)
    sp = reg['spatial'].to_numpy(dtype=int)

    cat_cols = [c for c in CATS if c in te_mix.columns]
    num_cols = [c for c in te_mix.columns if c not in cat_cols]

    oof_o = np.zeros((len(y), 18), dtype=np.float32)
    oof_a = np.zeros((len(y), 18), dtype=np.float32)
    oof_b = np.zeros((len(y), 18), dtype=np.float32)
    ptm = np.zeros((len(tids), 18), dtype=np.float32)
    ptr = np.zeros((len(tids), 18), dtype=np.float32)

    epochs, batch_size = 16, 256
    for k in range(5):
        ft0 = time.time()
        tr_m, va_m = sp != k, sp == k
        fc = OUT / f'fold_{k}_mlp_m5.npz'
        if fc.exists():
            z = np.load(fc)
            oof_o[va_m], oof_a[va_m], oof_b[va_m] = z['original'], z['observation_a'], z['observation_b']
            ptm += z['test_mix'] / 5.0; ptr += z['test_raw'] / 5.0
            print(f'Cached M5 MLP fold {k}', flush=True)
            continue

        set_seed(20261211 + k)
        xo, xa, xb = apply_m5_source(xo_base, xa_base, xb_base, tr_m)
        df_tr = pd.concat([xo.loc[tr_m], xa.loc[tr_m], xb.loc[tr_m]], axis=0)
        yy = np.tile(y[tr_m], 3)

        qt, miss_cols, vocabs = fit_preprocessor(df_tr, num_cols, cat_cols)
        xn_tr, xc_tr = transform_df(df_tr, num_cols, cat_cols, qt, miss_cols, vocabs)
        xn_vo, xc_vo = transform_df(xo.loc[va_m], num_cols, cat_cols, qt, miss_cols, vocabs)
        xn_va, xc_va = transform_df(xa.loc[va_m], num_cols, cat_cols, qt, miss_cols, vocabs)
        xn_vb, xc_vb = transform_df(xb.loc[va_m], num_cols, cat_cols, qt, miss_cols, vocabs)
        xn_tm, xc_tm = transform_df(te_mix, num_cols, cat_cols, qt, miss_cols, vocabs)
        xn_traw, xc_traw = transform_df(te_raw, num_cols, cat_cols, qt, miss_cols, vocabs)

        card_dims = [(len(vocabs[c]) + 1, min(8, max(2, (len(vocabs[c]) + 2) // 2))) for c in cat_cols]
        model = TabularResNet(xn_tr.shape[1], card_dims, hidden=256, dropout=0.25, n_classes=18)
        n_params = sum(p.numel() for p in model.parameters())

        cnt = np.bincount(y[tr_m], minlength=18)
        cw = torch.tensor((cnt.max() / np.maximum(1, cnt)) ** 0.5, dtype=torch.float32)
        criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.03)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        ds = TensorDataset(torch.from_numpy(xn_tr), torch.from_numpy(xc_tr), torch.from_numpy(yy.astype(np.int64)))
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

        po_acc = np.zeros((va_m.sum(), 18), dtype=np.float32)
        pa_acc = np.zeros_like(po_acc)
        pb_acc = np.zeros_like(po_acc)
        pm_acc = np.zeros((len(tids), 18), dtype=np.float32)
        pr_acc = np.zeros_like(pm_acc)

        for ep in range(1, epochs + 1):
            model.train()
            for bx_n, bx_c, by in dl:
                opt.zero_grad()
                loss = criterion(model(bx_n, bx_c), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep >= epochs - 2:
                po_acc += predict_proba(model, xn_vo, xc_vo) / 3.0
                pa_acc += predict_proba(model, xn_va, xc_va) / 3.0
                pb_acc += predict_proba(model, xn_vb, xc_vb) / 3.0
                pm_acc += predict_proba(model, xn_tm, xc_tm) / 3.0
                pr_acc += predict_proba(model, xn_traw, xc_traw) / 3.0

        torch.save(model.state_dict(), OUT / f'fold_{k}_model.pt')
        np.savez_compressed(
            fc, original=po_acc, observation_a=pa_acc, observation_b=pb_acc,
            test_mix=pm_acc, test_raw=pr_acc, n_params=n_params,
        )
        oof_o[va_m], oof_a[va_m], oof_b[va_m] = po_acc, pa_acc, pb_acc
        ptm += pm_acc / 5.0; ptr += pr_acc / 5.0
        print(f'M5 MLP fold {k} ({n_params} params) done in {time.time()-ft0:.1f}s | orig_arg={f1(y[va_m], po_acc.argmax(1), 18):.4f} stress_arg={f1(y[va_m], pb_acc.argmax(1), 18):.4f}', flush=True)
        del df_tr, xo, xa, xb, xn_tr, xc_tr, ds, dl, model
        gc.collect()

    for name, p in [('oof', oof_o), ('oof_observation_a', oof_a), ('oof_observation_b', oof_b)]:
        pd.DataFrame(p, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / f'{name}_probabilities.csv')
    for name, p in [('test_mix', ptm), ('test_raw', ptr)]:
        pd.DataFrame(p, index=tids, columns=classes).rename_axis('ship_id').to_csv(OUT / f'{name}_probabilities.csv')

    # Matched ensemble evaluation against ResS2_M5 (CandA)
    ef = pd.read_csv(BUNDLE / 'evidence_flags_train.csv').set_index('ship_id').loc[ids]
    ro = rule_vector(ef, classes, cfg['rule_order_last_wins'])
    vt = pd.read_parquet(BUNDLE / 'features/side_v1.parquet', columns=['ship_id', 'vessel_type']).set_index('ship_id').loc[ids, 'vessel_type'].astype(str).to_numpy()
    ra = r_obs(OBS / 'train_observation_a.parquet', vt, ids, lab2idx)
    rb = r_obs(OBS / 'train_observation_b.parquet', vt, ids, lab2idx)

    cdir = WORK / 'final_m5_candidates_20261211'
    _, res_o = probabilities(cdir / 'm5_res_oof_original_probabilities.csv', classes, ids)
    _, res_a = probabilities(cdir / 'm5_res_oof_obs_a_probabilities.csv', classes, ids)
    _, res_b = probabilities(cdir / 'm5_res_oof_stress_b_probabilities.csv', classes, ids)

    rows = []
    for w_mlp in [1.0, 0.0, 0.05, 0.10, 0.15]:
        po_m = oof_o if w_mlp == 1.0 else geo([res_o, oof_o], [1.0 - w_mlp, w_mlp])
        pa_m = oof_a if w_mlp == 1.0 else geo([res_a, oof_a], [1.0 - w_mlp, w_mlp])
        pb_m = oof_b if w_mlp == 1.0 else geo([res_b, oof_b], [1.0 - w_mlp, w_mlp])
        pred_o = np.zeros(len(y), dtype=int)
        pred_b = np.zeros(len(y), dtype=int)
        for k in range(5):
            tr, va = sp != k, sp == k
            wk = fast_fit_weights_reg(np.tile(y[tr], 3), np.vstack([po_m[tr], pa_m[tr], pb_m[tr]]), np.r_[ro[tr], ra[tr], rb[tr]], reg=0.0005)
            pred_o[va] = predict(po_m[va], wk, ro[va])
            pred_b[va] = predict(pb_m[va], wk, rb[va])
        fo, fb = f1(y, pred_o, 18), f1(y, pred_b, 18)
        row = {
            'w_mlp': w_mlp,
            'orig_arg': round(f1(y, po_m.argmax(1), 18), 6),
            'stress_arg': round(f1(y, pb_m.argmax(1), 18), 6),
            'orig_reg': round(fo, 6), 'stress_reg': round(fb, 6), 'mean_reg': round(0.5 * (fo + fb), 6),
        }
        rows.append(row)
        print('MLP_M5_EVAL', json.dumps(row), flush=True)

    (OUT / 'summary.json').write_text(json.dumps({'elapsed_seconds': round(time.time() - t0, 1), 'results': rows}, indent=2))
    print(f'DONE M5 Tabular MLP in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
