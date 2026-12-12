"""CatBoost counterpart to the fixed v3 augmentation/temporal experiment."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from run_domain_v3 import ROOT,BASE,CATS,load_view,rules,log,score_view
from evaluate_team_blends import fit_weights,predict
from catboost import CatBoostClassifier,Pool


def main(bundle,data,phase,temporal):
    tag='aug_temporal' if temporal else 'augmentation'
    out=BASE/f'{phase}_cat_{tag}_20261211'
    out.mkdir(exist_ok=True)
    classes=(bundle/'class_order.txt').read_text().splitlines()
    frames=[load_view(bundle,data,view=v,temporal=temporal) for v in ['original','a','b']]
    x,a,b=frames
    a,b=a.loc[x.index],b.loc[x.index]
    registry=pd.read_csv(ROOT/'artifacts/validation_v3/split_registry.csv').set_index('ship_id').loc[x.index]
    y=registry.label.map(dict(zip(classes,range(18)))).to_numpy().astype(int)
    role=registry[f'{phase}_role'].to_numpy()
    train,cal,val=role=='train',role=='calibration',role=='validation'
    xs=pd.concat([z.loc[train] for z in [x,a,b]])
    yy=np.tile(y[train],3)
    categories=[c for c in CATS if c in xs]
    params={'iterations':400,'depth':5,'learning_rate':.075,'l2_leaf_reg':8,
        'loss_function':'MultiClass','random_seed':20261211,'thread_count':4,'verbose':100,
        'allow_writing_files':False,'random_strength':1,'bootstrap_type':'Bayesian',
        'bagging_temperature':1,'one_hot_max_size':255,'border_count':64}
    fingerprint=hashlib.sha256(pd.util.hash_pandas_object(xs,index=True).to_numpy().tobytes()+yy.tobytes()+json.dumps(params,sort_keys=True).encode()).hexdigest()
    counts=np.bincount(y[train],minlength=18)
    weights=(counts.max()/np.maximum(1,counts))**.5
    model=CatBoostClassifier(**params)
    if (out/'model.cbm').exists():
        saved=json.loads((out/'model_config.json').read_text())
        assert saved['training_fingerprint']==fingerprint,'Use a fresh version for changed input.'
        model.load_model(str(out/'model.cbm'))
        log('Verified CatBoost cache',out.name)
    else:
        start=time.time()
        model.fit(Pool(xs,yy,cat_features=categories,weight=weights[yy]/3))
        assert np.array_equal(model.classes_,np.arange(18))
        model.save_model(str(out/'model.cbm'))
        (out/'model_config.json').write_text(json.dumps({'params':params,'columns':list(xs),'training_fingerprint':fingerprint,'seconds':time.time()-start},indent=2))
    po=model.predict_proba(Pool(x,cat_features=categories))
    pa=model.predict_proba(Pool(a,cat_features=categories))
    pb=model.predict_proba(Pool(b,cat_features=categories))
    ro,ra,rb=rules(x,classes),rules(a,classes),rules(b,classes)
    w,fit_score=fit_weights(np.tile(y[cal],2),np.row_stack([po[cal],pa[cal]]),np.r_[ro[cal],ra[cal]])
    np.savez_compressed(out/'calibration_predictions.npz',ids=x.index.to_numpy(dtype=str)[cal],classes=np.array(classes),y=y[cal],
        original_probs=po[cal],observation_a_probs=pa[cal],original_rules=ro[cal],observation_a_rules=ra[cal])
    report={'phase':phase,'variant':'cat_'+tag,'training_views':['original','a','b'],
        'train_n':int(train.sum()),'calibration_n':int(cal.sum()),'validation_n':int(val.sum()),
        'calibration_policy':'F1 weights fitted only on separate calibration-role original+A observations.',
        'weights':dict(zip(classes,w.tolist())),'calibration_fit_f1':fit_score,
        'scope':'Fresh base model and separate decision calibration. BB-stress is track-only observation thinning with side/encounter context unchanged; source features/rules existed historically.'}
    report['original'],op=score_view(y[val],po[val],w,ro[val],classes)
    report['bb_observation_b'],bp=score_view(y[val],pb[val],w,rb[val],classes)
    report['selection_score']=.5*(report['original']['weighted_rules_macro_f1']+report['bb_observation_b']['weighted_rules_macro_f1'])
    np.savez_compressed(out/'validation_predictions.npz',ids=x.index.to_numpy(dtype=str)[val],classes=np.array(classes),y=y[val],
        original_probs=po[val],bb_probs=pb[val],original_pred=op,bb_pred=bp,original_rules=ro[val],bb_rules=rb[val],
        block=registry.block.to_numpy(dtype=str)[val],calibration_ids=x.index.to_numpy(dtype=str)[cal])
    mix=load_view(bundle,data,split='test',view='mix',temporal=temporal)[x.columns]
    raw=load_view(bundle,data,split='test',view='raw',temporal=temporal).loc[mix.index,x.columns]
    pm=model.predict_proba(Pool(mix,cat_features=categories))
    pr=model.predict_proba(Pool(raw,cat_features=categories))
    pt=pm.copy()
    rc=[classes.index(c) for c in ['purse_seining','at_anchor','rendezvous_wait','drifting_breakdown','fuel_transfer']]
    pt[:,rc]=pr[:,rc]
    pt/=pt.sum(1,keepdims=True)
    for name,p in [('raw',pr),('mix',pm),('hybrid',pt)]:
        pd.DataFrame(p,index=mix.index,columns=classes).rename_axis('ship_id').to_csv(out/f'test_{name}_probabilities.csv')
    pred=np.array(classes)[predict(pt,w,rules(mix,classes))]
    sample=pd.read_csv(data/'sample_submission.csv')
    sub=pd.DataFrame({'id':mix.index,'label':pred}).set_index('id').loc[sample.id].reset_index()
    assert sub.shape==(15000,2) and sub.id.is_unique and sub.label.notna().all()
    sub.to_csv(out/'submission_candidate.csv',index=False)
    report['test_counts']=sub.label.value_counts().to_dict()
    report['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    log('RESULT',phase,'cat_'+tag,'original',report['original']['weighted_rules_macro_f1'],'stress',report['bb_observation_b']['weighted_rules_macro_f1'],'selection',report['selection_score'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--phase',choices=['development','confirmation'],default='development')
    p.add_argument('--without-temporal',action='store_true')
    a=p.parse_args()
    main(a.bundle,a.data,a.phase,not a.without_temporal)
