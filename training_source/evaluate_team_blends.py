"""Reproduce sub_011, then compare extra-model blends using OOF meta-validation.

Requires numpy and pandas only. Does not execute the supplied bundle's code or
modify it. Precomputed base-model OOF predictions are reused, so the validation
here is NOT strict end-to-end nested cross-validation of all model training.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'artifacts' / 'team_blend_comparison'
DEST.mkdir(parents=True, exist_ok=True)
GRID = np.exp(np.linspace(np.log(.25), np.log(6), 25))


def say(*args):
    print(*args, flush=True)


def read_table(path, index, ids=None):
    df = pd.read_csv(path).set_index(index)
    assert df.index.is_unique, f'Duplicate IDs: {path}'
    if ids is not None:
        assert set(df.index) == set(ids), f'ID mismatch: {path}'
        df = df.loc[ids]
    return df


def probabilities(path, classes, ids=None):
    df = read_table(path, 'ship_id', ids)
    assert set(classes).issubset(df.columns), f'Missing classes: {path}'
    p = df[classes].to_numpy(dtype=float)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    assert np.allclose(p.sum(1), 1, atol=3e-5), f'Not probabilities: {path}'
    return df.index, p / p.sum(1, keepdims=True)


def rule_vector(df, classes, order):
    fixed = np.full(len(df), -1, dtype=np.int32)
    for label in order:
        column = df['rule_' + label].to_numpy()
        assert np.isin(column, [0, 1]).all()
        fixed[column == 1] = classes.index(label)
    return fixed


def predict(p, w, fixed):
    out = (p * w).argmax(1)
    out[fixed >= 0] = fixed[fixed >= 0]
    return out


def per_class_f1(y, pred, k):
    true = np.bincount(y, minlength=k)
    count = np.bincount(pred, minlength=k)
    correct = np.bincount(y[y == pred], minlength=k)
    return 2 * correct / np.maximum(1, true + count)


def f1(y, pred, k):
    return float(per_class_f1(y, pred, k).mean())


def fit_weights(y, p, fixed, rounds=3):
    """Equivalent grid/order to Arindam's fitter, with O(N) coordinate scoring."""
    k = p.shape[1]
    w = np.ones(k)
    best = f1(y, predict(p, w, fixed), k)
    for _ in range(rounds):
        improved = False
        for c in range(k):
            weighted = p * w
            weighted[:, c] = -np.inf
            other = weighted.argmax(1)
            other_score = weighted[np.arange(len(p)), other]
            cur = w[c]
            for g in GRID:
                this_score = p[:, c] * g
                wins = (this_score > other_score) | ((this_score == other_score) & (c < other))
                pred = np.where(wins, c, other)
                pred[fixed >= 0] = fixed[fixed >= 0]
                s = f1(y, pred, k)
                if s > best + 1e-6:
                    best, cur, improved = s, g, True
            w[c] = cur
        if not improved:
            break
    return w / np.exp(np.log(w).mean()), best


def meta_validate(y, p, fixed, folds):
    out = np.full(len(y), -1, dtype=np.int32)
    scores = []
    weights = []
    for fold in np.unique(folds):
        tr, va = folds != fold, folds == fold
        w, _ = fit_weights(y[tr], p[tr], fixed[tr])
        out[va] = predict(p[va], w, fixed[va])
        scores.append({'fold': int(fold), 'f1': f1(y[va], out[va], p.shape[1]), 'n': int(va.sum())})
        weights.append(w.tolist())
    assert (out >= 0).all()
    return out, scores, weights


def blend(a, b, alpha, method):
    if alpha == 0:
        return a.copy()
    if method == 'arithmetic':
        out = (1-alpha)*a + alpha*b
    else:
        out = np.exp((1-alpha)*np.log(np.clip(a, 1e-9, 1)) + alpha*np.log(np.clip(b, 1e-9, 1)))
    return out/out.sum(1, keepdims=True)


def write_submission(path, ids, pred, classes, sample_ids):
    df = pd.DataFrame({'id': ids, 'label': np.array(classes)[pred]}).set_index('id').loc[sample_ids].reset_index()
    assert df.shape == (15000, 2) and df.id.is_unique and df.label.notna().all()
    assert set(df.label) <= set(classes)
    df.to_csv(path, index=False)
    return df


def main(bundle, data):
    started = time.time()
    classes = (bundle/'class_order.txt').read_text().splitlines()
    cfg = json.loads((bundle/'decision_weights.json').read_text())
    assert classes == cfg['class_order'] and len(classes) == 18 and len(set(classes)) == 18
    inputs = [Path(__file__).resolve(), bundle/'class_order.txt', bundle/'decision_weights.json', bundle/'folds.csv']
    oid, base = probabilities(bundle/'probabilities/team_blend_oof_pre_rules.csv', classes)
    tid, base_test = probabilities(bundle/'probabilities/team_blend_test_pre_rules.csv', classes)
    assert len(oid) == 25000 and len(tid) == 15000 and not set(oid).intersection(tid)
    labels = read_table(data/'train_labels.csv', 'ship_id', oid).label
    mapping = dict(zip(classes, range(len(classes))))
    y = labels.map(mapping).to_numpy()
    assert np.isfinite(y).all()
    y = y.astype(int)
    folds = read_table(bundle/'folds.csv', 'ship_id', oid)
    flags_tr = read_table(bundle/'evidence_flags_train.csv', 'ship_id', oid)
    flags_te = read_table(bundle/'evidence_flags_test.csv', 'ship_id', tid)
    rule_tr = rule_vector(flags_tr, classes, cfg['rule_order_last_wins'])
    rule_te = rule_vector(flags_te, classes, cfg['rule_order_last_wins'])
    supplied_w = np.array([cfg['weights'][c] for c in classes])
    sample_ids = pd.read_csv(data/'sample_submission.csv').id.to_numpy()
    best_path = bundle/'sub_011_team_blend_a040_hybunits_dw_override.csv'
    saved = read_table(best_path, 'id', tid)
    pred_test = predict(base_test, supplied_w, rule_te)
    differences = int((np.array(classes)[pred_test] != saved.label.to_numpy()).sum())
    say('Reproduced supplied best submission: differing labels =', differences)
    assert differences == 0, 'Cannot reproduce supplied submission; stop before blend testing.'
    write_submission(DEST/'submission_0p3933_reproduced.csv', tid, pred_test, classes, sample_ids)
    report = {'reproduction': {'rows': len(tid), 'differing_labels': differences,
        'provided_weights_oof_f1': f1(y, predict(base, supplied_w, rule_tr), len(classes)),
        'supplied_oof_fit_f1': cfg['in_sample_macro_f1']},
        'validation_limit': 'Meta-validation reuses precomputed base-model OOF predictions and is not strict end-to-end nested validation. Different base models used different folds. Candidate selection uses these same scores; target-sea leaderboard gain remains unmeasured.',
        'candidates': []}
    assert abs(report['reproduction']['provided_weights_oof_f1'] - cfg['in_sample_macro_f1']) < 1e-5
    # Feature checks are unnecessary: evaluate the frozen prediction files only.
    components = {}
    for variant in ['equal_blend']:
        folder = ROOT/'artifacts/team_extension'/variant
        our_oof = read_table(folder/'oof_predictions.csv', 'ship_id', oid)
        assert np.array_equal(our_oof.true_label.to_numpy(), labels.to_numpy())
        _, pp = probabilities(folder/'oof_predictions.csv', classes, oid)
        _, tt = probabilities(folder/'test_probabilities.csv', classes, tid)
        components[variant] = (pp, tt)
        inputs.extend([folder/'oof_predictions.csv', folder/'test_probabilities.csv'])
    # Pre-specify a small scalar grid; avoid class-specific blend searches.
    specs = [('reference', None, 0.0, 'arithmetic')]
    specs += [(f'equal_{method}_{alpha:.2f}', 'equal_blend', alpha, method)
        for method in ['arithmetic', 'geometric'] for alpha in [.05, .1, .2, .3]]
    reference_pred = None
    candidate_arrays = {}
    for name, variant, alpha, method in specs:
        p = blend(base, components[variant][0], alpha, method) if variant else base
        out, fold_scores, fold_w = meta_validate(y, p, rule_tr, folds.strat.to_numpy())
        macro = f1(y, out, len(classes))
        if reference_pred is None:
            reference_pred = out
        row = {'name': name, 'component': variant, 'alpha': alpha, 'method': method,
            'meta_oof_f1': macro, 'folds': fold_scores,
            'class_f1': dict(zip(classes, per_class_f1(y, out, len(classes)).tolist())),
            'fold_weights': fold_w}
        report['candidates'].append(row)
        candidate_arrays[name] = (p, out)
        np.savez_compressed(DEST/f'{name}_meta_predictions.npz', ids=oid.to_numpy(dtype=str), classes=np.array(classes), pred=out, y=y, folds=folds.strat.to_numpy())
        (DEST/'comparison.json').write_text(json.dumps(report, indent=2))
        say(name, 'meta F1', round(macro, 6), 'fold F1', [round(z['f1'], 5) for z in fold_scores])
    ref = report['candidates'][0]
    for row in report['candidates']:
        row['delta_vs_reference'] = row['meta_oof_f1'] - ref['meta_oof_f1']
        row['fold_deltas'] = [a['f1']-b['f1'] for a,b in zip(row['folds'], ref['folds'])]
    ranked = sorted(report['candidates'], key=lambda r: r['meta_oof_f1'], reverse=True)
    winner = ranked[0]
    report['selected'] = winner['name']
    report['duration_seconds'] = time.time()-started
    if winner['name'] != 'reference':
        p, out = candidate_arrays[winner['name']]
        pt = blend(base_test, components[winner['component']][1], winner['alpha'], winner['method'])
        w, fitted_score = fit_weights(y, p, rule_tr)
        pred = predict(pt, w, rule_te)
        submission = write_submission(DEST/'submission_blend_candidate.csv', tid, pred, classes, sample_ids)
        wj = {'classes': classes, 'weights': dict(zip(classes, w.tolist())),
              'in_sample_f1': fitted_score, 'rule_order': cfg['rule_order_last_wins'], 'blend': {c: winner[c] for c in ['name','component','alpha','method']}}
        (DEST/'candidate_weights.json').write_text(json.dumps(wj, indent=2))
        pd.DataFrame(pt, index=tid, columns=classes).rename_axis('ship_id').to_csv(DEST/'candidate_test_pre_rules.csv')
        report['candidate_changes_from_best'] = int((submission.set_index('id').label.loc[tid].to_numpy() != saved.label.to_numpy()).sum())
        report['candidate_test_counts'] = submission.label.value_counts().to_dict()
        # Paired bootstrap quantifies row-sampling uncertainty conditional on fitted
        # OOF outputs; it does not include model selection or domain-shift uncertainty.
        rng = np.random.default_rng(20261210)
        delta = []
        for _ in range(500):
            ix = rng.integers(0, len(y), size=len(y))
            delta.append(f1(y[ix], out[ix], len(classes))-f1(y[ix], reference_pred[ix], len(classes)))
        report['selected_conditional_bootstrap_95pct'] = np.quantile(delta, [.025,.975]).tolist()
    inputs += [bundle/'probabilities/team_blend_oof_pre_rules.csv', bundle/'probabilities/team_blend_test_pre_rules.csv', bundle/'evidence_flags_train.csv', bundle/'evidence_flags_test.csv', best_path, data/'train_labels.csv']
    report['input_sha256'] = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}
    (DEST/'comparison.json').write_text(json.dumps(report, indent=2))
    say('Selected:', winner['name'], winner['meta_oof_f1'], 'delta', winner['delta_vs_reference'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    main(args.bundle, args.data)
