"""Compact Tabular ResNet-MLP under 5-fold spatial CV (CPU PyTorch 2.7.1).

Uses M3 domain-treated features + physical_v4 + stationary_features.
Strictly fits QuantileTransformer(normal), missingness masks, and categorical
vocabularies (with index 0 = <UNK>) inside each outer training fold only.
Evaluates standalone MLP + ensemble contributions with V3_Cat, M3_Cat, and
the stationary specialist across original and BB-observation-B stress views.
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
from sklearn.preprocessing import QuantileTransformer
from torch.utils.data import DataLoader, TensorDataset

from evaluate_team_blends import f1, per_class_f1, predict, probabilities, rule_vector
from run_domain_shift_ablation import BUNDLE, DATA, OBS, WORK
from run_stationary_specialist import (
    fast_fit_weights_reg, load_full_view, prep_m3_source, prep_m3_target,
)
from train_catboost_extension import CATS

OUT = WORK / 'tabular_mlp_5fold'
OUT.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


class TabularResNet(nn.Module):
    def __init__(self, n_num, cat_card_dims, hidden=256, dropout=0.25, n_classes=18):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(card, dim) for card, dim in cat_card_dims])
        d_in = n_num + sum(dim for _, dim in cat_card_dims)
        self.in_proj = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.block1 = nn.Sequential(
            nn.BatchNorm1d(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.BatchNorm1d(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x_num, x_cat):
        parts = [x_num]
        for i, emb in enumerate(self.embs):
            parts.append(emb(x_cat[:, i]))
        h = self.in_proj(torch.cat(parts, dim=1))
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.head(h)


def fit_preprocessor(df_tr, num_cols, cat_cols):
    # Missingness flags for columns with non-trivial missingness
    na_rates = df_tr[num_cols].isna().mean()
    miss_cols = [c for c in num_cols if 0.005 < na_rates[c] < 0.99]

    arr = df_tr[num_cols].to_numpy(dtype=np.float32)
    qt = QuantileTransformer(
        n_quantiles=min(1000, len(df_tr)),
        output_distribution='normal',
        subsample=min(60000, len(df_tr)),
        random_state=20261211,
    )
    qt.fit(arr)

    vocabs = {}
    for c in cat_cols:
        uniq = sorted(set(df_tr[c].astype(str).unique()))
        # index 0 reserved for <UNK>
        vocabs[c] = {v: i + 1 for i, v in enumerate(uniq)}
    return qt, miss_cols, vocabs


def transform_df(df, num_cols, cat_cols, qt, miss_cols, vocabs):
    arr = df[num_cols].to_numpy(dtype=np.float32)
    miss = df[miss_cols].isna().to_numpy(dtype=np.float32)
    x_q = qt.transform(arr).astype(np.float32)
    x_q = np.nan_to_num(x_q, nan=0.0, posinf=5.0, neginf=-5.0)
    x_q = np.clip(x_q, -5.0, 5.0)
    x_num = np.hstack([x_q, miss]).astype(np.float32)

    x_cat = np.zeros((len(df), len(cat_cols)), dtype=np.int64)
    for j, c in enumerate(cat_cols):
        mp = vocabs[c]
        x_cat[:, j] = df[c].astype(str).map(mp).fillna(0).astype(np.int64).to_numpy()
    return x_num, x_cat


@torch.no_grad()
def predict_proba(model, x_num, x_cat, batch_size=1024):
    model.eval()
    out = np.empty((len(x_num), 18), dtype=np.float32)
    for s in range(0, len(x_num), batch_size):
        e = min(len(x_num), s + batch_size)
        logits = model(torch.from_numpy(x_num[s:e]), torch.from_numpy(x_cat[s:e]))
        out[s:e] = torch.softmax(logits, dim=1).numpy()
    return out


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    set_seed(20261211)

    classes = (BUNDLE / 'class_order.txt').read_text().splitlines()
    lab2idx = {c: i for i, c in enumerate(classes)}
    labels = pd.read_csv(DATA / 'train_labels.csv').set_index('ship_id')
    folds = pd.read_csv(BUNDLE / 'folds.csv').set_index('ship_id')
    cfg = json.loads((BUNDLE / 'decision_weights.json').read_text())

    print('Loading M3 + p4 + st matrices for MLP...', flush=True)
    xo_base = load_full_view('train', obs_view=None)
    xa_base = load_full_view('train', obs_view='a').loc[xo_base.index]
    xb_base = load_full_view('train', obs_view='b').loc[xo_base.index]

    te_mix0 = load_full_view('test', variant='_mix')[xo_base.columns]
    un_mix0 = load_full_view('unlabelled', variant='_mix')[xo_base.columns]
    te_mix = prep_m3_target(te_mix0, un_mix0)
    del te_mix0, un_mix0

    te_raw0 = load_full_view('test', variant='_raw')[xo_base.columns]
    un_raw0 = load_full_view('unlabelled', variant='_raw')[xo_base.columns]
    te_raw = prep_m3_target(te_raw0, un_raw0)
    del te_raw0, un_raw0
    gc.collect()

    reg = labels.join(folds, validate='one_to_one').loc[xo_base.index]
    y = reg['label'].map(lab2idx).to_numpy(dtype=int)
    sp = reg['spatial'].to_numpy(dtype=int)

    cat_cols = [c for c in CATS if c in te_mix.columns]
    num_cols = [c for c in te_mix.columns if c not in cat_cols]

    oof_o = np.zeros((len(y), 18), dtype=np.float32)
    oof_a = np.zeros((len(y), 18), dtype=np.float32)
    oof_b = np.zeros((len(y), 18), dtype=np.float32)
    ptm = np.zeros((len(te_mix), 18), dtype=np.float32)
    ptr = np.zeros((len(te_raw), 18), dtype=np.float32)

    epochs = 16
    batch_size = 256

    for k in range(5):
        ft0 = time.time()
        tr_m, va_m = sp != k, sp == k
        fold_cache = OUT / f'fold_{k}_mlp.npz'
        if fold_cache.exists():
            z = np.load(fold_cache)
            oof_o[va_m], oof_a[va_m], oof_b[va_m] = z['original'], z['observation_a'], z['observation_b']
            ptm += z['test_mix'] / 5.0
            ptr += z['test_raw'] / 5.0
            print(f'Loaded cached MLP fold {k}', flush=True)
            continue

        set_seed(20261211 + k)
        xo, xa, xb = prep_m3_source(xo_base, xa_base, xb_base, tr_m)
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

        # Average last 3 epochs (14, 15, 16) for variance reduction without touching val
        po_acc = np.zeros((va_m.sum(), 18), dtype=np.float32)
        pa_acc = np.zeros_like(po_acc)
        pb_acc = np.zeros_like(po_acc)
        pm_acc = np.zeros((len(te_mix), 18), dtype=np.float32)
        pr_acc = np.zeros_like(pm_acc)

        for ep in range(1, epochs + 1):
            model.train()
            tot_loss = 0.0
            for bx_n, bx_c, by in dl:
                opt.zero_grad()
                logits = model(bx_n, bx_c)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot_loss += float(loss.item()) * len(by)
            sched.step()
            if ep >= epochs - 2:
                po_acc += predict_proba(model, xn_vo, xc_vo) / 3.0
                pa_acc += predict_proba(model, xn_va, xc_va) / 3.0
                pb_acc += predict_proba(model, xn_vb, xc_vb) / 3.0
                pm_acc += predict_proba(model, xn_tm, xc_tm) / 3.0
                pr_acc += predict_proba(model, xn_traw, xc_traw) / 3.0

        torch.save(model.state_dict(), OUT / f'fold_{k}_model.pt')
        np.savez_compressed(
            fold_cache,
            validation_ids=xo_base.index.to_numpy(dtype=str)[va_m],
            test_ids=te_mix.index.to_numpy(dtype=str),
            original=po_acc, observation_a=pa_acc, observation_b=pb_acc,
            test_mix=pm_acc, test_raw=pr_acc,
            n_params=n_params,
        )
        oof_o[va_m], oof_a[va_m], oof_b[va_m] = po_acc, pa_acc, pb_acc
        ptm += pm_acc / 5.0
        ptr += pr_acc / 5.0
        print(
            f'MLP fold {k} ({n_params} params) done in {time.time()-ft0:.1f}s | '
            f'orig_arg={f1(y[va_m], po_acc.argmax(1), 18):.4f} stress_arg={f1(y[va_m], pb_acc.argmax(1), 18):.4f}',
            flush=True,
        )
        del df_tr, xo, xa, xb, xn_tr, xc_tr, ds, dl, model
        gc.collect()

    ids = xo_base.index.to_numpy(dtype=str)
    tids = te_mix.index.to_numpy(dtype=str)
    for name, p in [('oof', oof_o), ('oof_observation_a', oof_a), ('oof_observation_b', oof_b)]:
        pd.DataFrame(p, index=ids, columns=classes).rename_axis('ship_id').to_csv(OUT / f'{name}_probabilities.csv')
    for name, p in [('test_mix', ptm), ('test_raw', ptr)]:
        pd.DataFrame(p, index=tids, columns=classes).rename_axis('ship_id').to_csv(OUT / f'{name}_probabilities.csv')

    # Evaluate standalone MLP + blends with V3_Cat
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

    v3dir = ROOT / 'artifacts' / 'domain_v3_final' / 'cat_temporal_20261211'
    _, po_v3 = probabilities(v3dir / 'oof_probabilities.csv', classes, ids)
    _, pa_v3 = probabilities(v3dir / 'oof_observation_a_probabilities.csv', classes, ids)
    _, pb_v3 = probabilities(v3dir / 'oof_observation_b_probabilities.csv', classes, ids)

    def geo2(a, b, w_b):
        out = np.exp((1.0 - w_b) * np.log(np.clip(a, 1e-9, 1.0)) + w_b * np.log(np.clip(b, 1e-9, 1.0)))
        return out / out.sum(1, keepdims=True)

    summary = {'standalone': {}, 'blends': []}
    for w_mlp in [1.0, 0.0, 0.10, 0.20, 0.30]:
        po_m = oof_o if w_mlp == 1.0 else geo2(po_v3, oof_o, w_mlp)
        pa_m = oof_a if w_mlp == 1.0 else geo2(pa_v3, oof_a, w_mlp)
        pb_m = oof_b if w_mlp == 1.0 else geo2(pb_v3, oof_b, w_mlp)
        pred_o = np.zeros(len(y), dtype=int)
        pred_b = np.zeros(len(y), dtype=int)
        for k in range(5):
            tr, va = sp != k, sp == k
            w = fast_fit_weights_reg(np.tile(y[tr], 2), np.vstack([po_m[tr], pa_m[tr]]), np.r_[ro[tr], ra[tr]], reg=0.001)
            pred_o[va] = predict(po_m[va], w, ro[va])
            pred_b[va] = predict(pb_m[va], w, rb[va])
        fo, fb = f1(y, pred_o, 18), f1(y, pred_b, 18)
        row = {
            'w_mlp': w_mlp,
            'orig_argmax': round(f1(y, po_m.argmax(1), 18), 6),
            'stress_argmax': round(f1(y, pb_m.argmax(1), 18), 6),
            'orig_reg': round(fo, 6),
            'stress_reg': round(fb, 6),
            'mean_reg': round(0.5 * (fo + fb), 6),
        }
        summary['blends'].append(row)
        print('MLP_EVAL', json.dumps(row), flush=True)

    summary['elapsed_seconds'] = round(time.time() - t0, 1)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'DONE Tabular MLP in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
