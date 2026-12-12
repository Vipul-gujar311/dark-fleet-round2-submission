"""Audit frozen-model target alignment with unchanged genuine OOF predictions.

No training, test labels, hand labels, or leaderboard feedback are used here.
Static BB fleet sizes and mirrored bearing frame are aligned to our AS training
frame. Raw speed levels/noise are deliberately retained for this experiment.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from dark_fleet import ROOT, OUT, load_xy, log

DEST = OUT/'domain_alignment'
DEST.mkdir(exist_ok=True)


def align_sizes(frame):
    frame = frame.copy()
    changed = []
    frame['length_m'] = frame.length_m/.80
    frame['gross_tonnage'] = frame.gross_tonnage/.575
    changed += ['length_m','gross_tonnage']
    # Registry and ping dimensions agree within rounding in both domains;
    # dimensional values therefore use the same physical fleet-size factor.
    for c in frame:
        if c.startswith(('dim_bow_','dim_stern_','bow_change_','stern_change_')) and not c.endswith('_nunique'):
            frame[c] = frame[c]/.80
            changed.append(c)
    frame['dimension_length'] = frame.dim_bow_median+frame.dim_stern_median
    frame['dimension_registry_error'] = abs(frame.dimension_length-frame.length_m)/(frame.length_m+1)
    frame['tonnage_length_ratio'] = frame.gross_tonnage/(frame.length_m**3+1)
    changed += ['dimension_length','dimension_registry_error','tonnage_length_ratio']
    return frame,changed


def align_mirror(frame):
    frame = frame.copy()
    source = frame.copy()
    changed = []
    # Frozen models trained on raw AS course, whose offshore direction is west.
    # BB offshore is east. Reflect BB to AS: cog'=360-cog, sin'=-sin, cos'=cos.
    for s in ['mean','median']:
        c = 'cog_sin_'+s
        frame[c] = -source[c]
        changed.append(c)
    for a,b in [('min','max'),('q10','q90')]:
        ca,cb = 'cog_sin_'+a,'cog_sin_'+b
        frame[ca],frame[cb] = -source[cb],-source[ca]
        changed += [ca,cb]
    return frame,changed


def export_probabilities(path,ids,p,classes,sample_ids):
    df = pd.DataFrame(p,index=ids,columns=classes).loc[sample_ids]
    df.index.name='ship_id'
    assert df.shape==(15000,18) and df.index.is_unique and np.isfinite(df.to_numpy()).all()
    assert np.allclose(df.sum(axis=1).to_numpy(),1,atol=1e-10)
    df.to_csv(path)


def main(data):
    x,t,y = load_xy(data)
    x = x.join(pd.read_parquet(OUT/'train_counterparts.parquet')).join(pd.read_parquet(OUT/'train_weak_features.parquet'))
    t = t.join(pd.read_parquet(OUT/'target_counterparts.parquet')).join(pd.read_parquet(OUT/'test_weak_features.parquet'))
    classes = np.array(sorted(y.unique()))
    sample_ids = pd.read_csv(data/'sample_submission.csv').id.to_numpy()
    # Verify observed ping-dimension / registry ratios before correcting them.
    dim_diag = {}
    for name,frame in [('train',x),('test',t)]:
        ratio = frame.dimension_length/frame.length_m
        dim_diag[name] = {'dimension_registry_ratio_quantiles':ratio.quantile([.1,.5,.9]).to_dict(),
            'median_lengths_by_type':frame.groupby('vessel_type',observed=True)[['length_m','dimension_length','dim_bow_median','dim_stern_median']].median().to_dict()}
        assert abs(ratio.median()-1)<.01 and ratio.quantile(.1)>.90 and ratio.quantile(.9)<1.10
    size_t,size_cols = align_sizes(t)
    mirror_t,mirror_cols = align_mirror(t)
    both_t,_ = align_mirror(size_t)
    views = {'raw':t,'size_only':size_t,'mirror_only':mirror_t,'size_mirror':both_t}
    report = {'source':'Frozen 3-fold baseline + weak-extension LightGBM models from our standalone extension.',
        'classes':classes.tolist(),'dimension_audit':dim_diag,
        'size_factors':{'length_and_ping_dimensions':.80,'gross_tonnage':.575},
        'adjusted_size_columns':size_cols,'adjusted_mirror_columns':mirror_cols,
        'speed_units':'Raw throughout; no speed level/noise, geometry extent, fishing thresholds or reception features transformed.',
        'validation_scope':'OOF probabilities are unchanged. This is a target-only alignment hypothesis, not a newly measured validation improvement. Static fleet factors and coast reflection are estimated from supplied tables, not test labels.',
        'raw_reproduction':{},'view_diagnostics':{},'model_sha256':{}}
    model_view_probs = {}
    for name in ['baseline','weak_extension']:
        cols = json.loads((OUT/f'team_extension/{name}_feature_columns.json').read_text())
        all_probs = {key:np.zeros((len(t),len(classes))) for key in views}
        for fold in range(3):
            path = OUT/f'team_extension/{name}_fold_{fold}.txt'
            model = lgb.Booster(model_file=str(path))
            assert model.feature_name()==cols
            for key,frame in views.items():
                all_probs[key] += model.predict(frame[cols],num_threads=4)/3
            report['model_sha256'][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        original = pd.read_csv(OUT/f'team_extension/{name}/test_probabilities.csv').set_index('ship_id').loc[t.index,classes].to_numpy()
        max_abs = float(abs(all_probs['raw']-original).max())
        log('Raw frozen-model reproduction',name,'max absolute error',max_abs)
        assert np.allclose(all_probs['raw'],original,atol=1e-10,rtol=1e-8)
        report['raw_reproduction'][name] = {'maximum_absolute_probability_error':max_abs,
            'differing_argmax_labels':int((all_probs['raw'].argmax(1)!=original.argmax(1)).sum())}
        model_view_probs[name] = all_probs
        for key,p in all_probs.items():
            export_probabilities(DEST/f'{name}_test_{key}.csv',t.index,p,classes,sample_ids)
    equal_view_probs = {key:.5*model_view_probs['baseline'][key]+.5*model_view_probs['weak_extension'][key] for key in views}
    raw = equal_view_probs['raw']
    original = pd.read_csv(OUT/'team_extension/equal_blend/test_probabilities.csv').set_index('ship_id').loc[t.index,classes].to_numpy()
    assert np.allclose(raw,original,atol=1e-10,rtol=1e-8)
    for key,p in equal_view_probs.items():
        export_probabilities(DEST/f'equal_blend_test_{key}.csv',t.index,p,classes,sample_ids)
        changed = int((raw.argmax(1)!=p.argmax(1)).sum())
        report['view_diagnostics'][key] = {'argmax_changes_vs_raw':changed,
            'median_absolute_probability_change':float(np.median(abs(p-raw))),
            'mean_absolute_probability_change':float(np.mean(abs(p-raw))),
            'argmax_counts':pd.Series(classes[p.argmax(1)]).value_counts().to_dict()}
        log('View',key,'argmax changes',changed)
    shutil.copyfile(OUT/'team_extension/equal_blend/oof_predictions.csv',DEST/'equal_blend_oof_unchanged.csv')
    report['input_oof_sha256'] = hashlib.sha256((DEST/'equal_blend_oof_unchanged.csv').read_bytes()).hexdigest()
    (DEST/'alignment_audit.json').write_text(json.dumps(report,indent=2))
    log('Saved alignment probabilities',DEST)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    main(parser.parse_args().data)
