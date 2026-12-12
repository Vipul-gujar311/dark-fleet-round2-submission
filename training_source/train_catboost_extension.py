"""A new learner on the team's audited source features and hybrid target units."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.deps'))
from catboost import CatBoostClassifier, Pool
from evaluate_team_blends import probabilities, rule_vector, meta_validate, f1, predict, fit_weights, blend, write_submission

OUT = ROOT/'artifacts/catboost_extension'
OUT.mkdir(parents=True,exist_ok=True)
CATS = ['vessel_type','flag_c','firmware','dest_kind','enc_best_ptype']
DROP = {'ship_id','split','region','ts_start','owner_id','flag','destination','pc_n_after','reg_n_during','label','y'}
DIST = ['path_km','rgyr','net_km','x_std','y_std','path_per_h','net_dx','net_dy']
FACTOR = {'cargo':.84,'tanker':.84,'fishing':.8,'research':.8,'reefer':.82,'bunker':.82,'tug':.82}
RAW_CLASSES = ['purse_seining','at_anchor','rendezvous_wait','drifting_breakdown','fuel_transfer']


def matrix(bundle,data,split,variant=''):
    features = bundle/'features'
    x = pd.read_parquet(features/f'track_v1_{split}{variant}.parquet').set_index('ship_id')
    side = pd.read_parquet(features/'side_v1.parquet').set_index('ship_id').drop(columns=['split','region'])
    x = x.join(side).join(pd.read_parquet(features/'enc_v1.parquet').set_index('ship_id'))
    ports = pd.read_csv(data/'ports.csv').set_index('port_id').kind
    x['dest_kind'] = x.destination.map(ports)
    x['flag_c'] = x.flag.where(x.flag_common.fillna(False),'FOC')
    if split!='train' and variant!='_raw':
        factor = x.vessel_type.map(FACTOR).fillna(.82).astype(float)
        for c in DIST:
            if c in x:
                x[c] /= factor
    columns = [c for c in x if c not in DROP]
    x = x[columns]
    for c in columns:
        if c in CATS:
            x[c] = x[c].astype('string').fillna('__missing__').astype(str)
        else:
            x[c] = pd.to_numeric(x[c],errors='coerce').astype(float).replace([np.inf,-np.inf],np.nan)
    return x


def main(bundle,data):
    classes = (bundle/'class_order.txt').read_text().splitlines()
    labels = pd.read_csv(data/'train_labels.csv').set_index('ship_id').label
    x = matrix(bundle,data,'train')
    mix = matrix(bundle,data,'test','_mix')
    raw = matrix(bundle,data,'test','_raw').loc[mix.index,x.columns]
    mix = mix[x.columns]
    yi = labels.loc[x.index].map(dict(zip(classes,range(18)))).to_numpy().astype(int)
    fold = pd.read_csv(bundle/'folds.csv').set_index('ship_id').loc[x.index,'strat'].to_numpy()
    cfg = json.loads((bundle/'decision_weights.json').read_text())
    fixed = rule_vector(pd.read_csv(bundle/'evidence_flags_train.csv').set_index('ship_id').loc[x.index],classes,cfg['rule_order_last_wins'])
    fixed_test = rule_vector(pd.read_csv(bundle/'evidence_flags_test.csv').set_index('ship_id').loc[mix.index],classes,cfg['rule_order_last_wins'])
    cats = [c for c in CATS if c in x]
    (OUT/'feature_columns.json').write_text(json.dumps(list(x),indent=2))
    oof = np.zeros((len(x),18))
    test_mix = np.zeros((len(mix),18))
    test_raw = np.zeros_like(test_mix)
    rows = []
    for k in np.unique(fold):
        mask = fold==k
        cache = OUT/f'fold_{k}_predictions.npz'
        if cache.exists():
            saved = np.load(cache)
            assert np.array_equal(saved['validation_ids'],x.index.to_numpy(dtype=str)[mask])
            assert np.array_equal(saved['test_ids'],mix.index.to_numpy(dtype=str))
            oof[mask] = saved['validation']
            test_mix += saved['test_mix']/5
            test_raw += saved['test_raw']/5
            print('Cached CatBoost fold',k,flush=True)
            rows.append({'fold':int(k),'f1':f1(yi[mask],oof[mask].argmax(1),18)})
            continue
        start = time.time()
        print('Training CatBoost fold',k,'features',x.shape[1],flush=True)
        cnt = np.bincount(yi[~mask],minlength=18)
        weights = (cnt.max()/np.maximum(1,cnt))**.5
        model = CatBoostClassifier(iterations=300,depth=5,learning_rate=.09,l2_leaf_reg=8,
            loss_function='MultiClass',random_seed=7251+int(k),thread_count=4,
            verbose=100,allow_writing_files=False,random_strength=1,bootstrap_type='Bayesian',bagging_temperature=1,
            one_hot_max_size=255,border_count=64)
        train_pool = Pool(x.loc[~mask],yi[~mask],cat_features=cats,weight=weights[yi[~mask]])
        model.fit(train_pool)
        pv = model.predict_proba(Pool(x.loc[mask],cat_features=cats))
        pm = model.predict_proba(Pool(mix,cat_features=cats))
        pr = model.predict_proba(Pool(raw,cat_features=cats))
        assert np.array_equal(model.classes_,np.arange(18))
        oof[mask] = pv
        test_mix += pm/5
        test_raw += pr/5
        np.savez_compressed(cache,validation_ids=x.index.to_numpy(dtype=str)[mask],test_ids=mix.index.to_numpy(dtype=str),validation=pv,test_mix=pm,test_raw=pr)
        model.save_model(str(OUT/f'fold_{k}.cbm'))
        row = {'fold':int(k),'f1':f1(yi[mask],pv.argmax(1),18),'seconds':time.time()-start}
        rows.append(row)
        print(row,flush=True)
    hybrid = test_mix.copy()
    raw_cols = [classes.index(c) for c in RAW_CLASSES]
    hybrid[:,raw_cols] = test_raw[:,raw_cols]
    hybrid /= hybrid.sum(1,keepdims=True)
    assert np.allclose(oof.sum(1),1) and np.allclose(hybrid.sum(1),1)
    oo = pd.DataFrame(oof,index=x.index,columns=classes).rename_axis('ship_id')
    oo.to_csv(OUT/'oof_probabilities.csv')
    for name,p in [('test_mix',test_mix),('test_raw',test_raw),('test_hybrid',hybrid)]:
        pd.DataFrame(p,index=mix.index,columns=classes).rename_axis('ship_id').to_csv(OUT/f'{name}_probabilities.csv')
    _,base = probabilities(bundle/'probabilities/team_blend_oof_pre_rules.csv',classes,x.index)
    _,base_test = probabilities(bundle/'probabilities/team_blend_test_pre_rules.csv',classes,mix.index)
    report = {'learner':'CatBoost 1.2.10, 300 iterations, depth5, 64 borders, one-hot categories<=255, 5-fold; hybrid target units',
        'oof_argmax_f1':f1(yi,oof.argmax(1),18),'training_folds':rows,'candidates':[],
        'validation_scope':'Decision-layer meta-CV on reused base-model OOF; not strict end-to-end nesting. Blend selected on these comparisons. Public/private target scores unmeasured.'}
    specs = [('reference',0),('catboost_10pct',.1),('catboost_25pct',.25),('catboost_50pct',.5)]
    for name,alpha in specs:
        p = blend(base,oof,alpha,'arithmetic')
        pred,score_rows,weights = meta_validate(yi,p,fixed,fold)
        row = {'name':name,'alpha':alpha,'meta_f1':f1(yi,pred,18),'folds':score_rows}
        report['candidates'].append(row)
        np.savez_compressed(OUT/f'{name}_meta_predictions.npz',ids=x.index.to_numpy(dtype=str),classes=np.array(classes),y=yi,pred=pred,fold=fold)
        print('CatBoost blend evaluation',row,flush=True)
    best = max(report['candidates'],key=lambda r:r['meta_f1'])
    report['selected'] = best['name']
    if best['alpha']>0:
        p = blend(base,oof,best['alpha'],'arithmetic')
        pt = blend(base_test,hybrid,best['alpha'],'arithmetic')
        w,ins = fit_weights(yi,p,fixed)
        sample = pd.read_csv(data/'sample_submission.csv').id.to_numpy()
        sub = write_submission(OUT/'submission_catboost_candidate.csv',mix.index,predict(pt,w,fixed_test),classes,sample)
        old = pd.read_csv(bundle/'sub_011_team_blend_a040_hybunits_dw_override.csv').set_index('id').label
        report['test_changes'] = int(sub.set_index('id').label.ne(old.reindex(sub.id).to_numpy()).sum())
        (OUT/'decision_weights.json').write_text(json.dumps({'class_order':classes,'weights':dict(zip(classes,w.tolist())),'in_sample_meta_f1':ins,'alpha':best['alpha'],'rule_order':cfg['rule_order_last_wins']},indent=2))
    report['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2))
    print('Completed CatBoost experiment',best,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    args = parser.parse_args()
    main(args.bundle,args.data)
