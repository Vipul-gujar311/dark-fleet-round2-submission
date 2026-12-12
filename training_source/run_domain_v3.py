"""Fresh v3 models: disjoint base fitting, decision calibration and validation.

Observation augmentation is fitted without labels to provided unlabelled BB.
Existing source features/rules were developed historically, so reserved v3
confirmation is not a claim of historically untouched competition data.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from train_catboost_extension import matrix,CATS,DROP
from evaluate_team_blends import fit_weights,predict,f1,per_class_f1

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'artifacts/domain_v3_models'
BASE.mkdir(parents=True,exist_ok=True)
OBS=ROOT/'artifacts/domain_v3_features'
TEMP=ROOT/'artifacts/temporal_v3_features'


def log(*x):
    print(*x,flush=True)


def load_view(bundle,data,split='train',view='original',temporal=False):
    variant=('_mix' if view=='mix' else '_raw') if split=='test' else ''
    x=matrix(bundle,data,split,variant)
    if split=='train' and view!='original':
        extra=pd.read_parquet(OBS/f'train_observation_{view}.parquet').set_index('ship_id')
        assert extra.index.is_unique and set(extra.index)==set(x.index)
        extra=extra.loc[x.index]
        for c in extra:
            if c in x:
                x[c]=extra[c]
        ports=pd.read_csv(data/'ports.csv').set_index('port_id').kind
        x['dest_kind']=extra.destination.map(ports).astype('string').fillna('__missing__').astype(str)
        for c in x:
            if c in CATS:
                x[c]=x[c].astype('string').fillna('__missing__').astype(str)
            else:
                x[c]=pd.to_numeric(x[c],errors='coerce').astype(float)
    if temporal:
        stem=(f'train_observation_{view}_features' if split=='train' and view!='original' else f'{split}_features')
        extra=pd.read_parquet(TEMP/f'{stem}.parquet')
        if 'ship_id' in extra:
            extra=extra.set_index('ship_id')
        assert extra.index.is_unique and set(extra.index)==set(x.index)
        x=x.join(extra.loc[x.index])
    return x.replace([np.inf,-np.inf],np.nan)


def rules(x,classes):
    dim=x.n_dim_changes.fillna(0).to_numpy()>0
    jump=x.n_jumps.fillna(0).to_numpy()>0
    draught=x.n_draught_changes.fillna(0).to_numpy()>0
    vt=x.vessel_type.astype(str).to_numpy()
    out=np.full(len(x),-1,dtype=int)
    for c,mask in [('fuel_transfer',draught&~dim&np.isin(vt,['cargo','tanker','bunker'])),
        ('catch_transshipment',draught&~dim&np.isin(vt,['fishing','reefer'])),
        ('gps_spoofing',jump&~dim),('identity_swap',dim)]:
        out[mask]=classes.index(c)
    return out


def encode(x,levels):
    x=x.copy()
    for c,cats in levels.items():
        x[c]=pd.Categorical(x[c].fillna('__missing__'),categories=cats)
    return x


def get_model(xs,y,params,out):
    levels={c:sorted(xs[c].dropna().astype(str).unique().tolist()) for c in CATS if c in xs}
    digest=hashlib.sha256(pd.util.hash_pandas_object(xs,index=True).to_numpy().tobytes()+y.tobytes()+json.dumps(params,sort_keys=True).encode()).hexdigest()
    model_path=out/'model.txt'
    if model_path.exists():
        config=json.loads((out/'model_config.json').read_text())
        assert config['training_fingerprint']==digest,'Changed training input/parameters; choose a fresh run version.'
        assert config['categorical_levels']==levels
        log('Verified training cache',out.name)
        return lgb.Booster(model_file=str(model_path)),levels
    encoded=encode(xs,levels)
    counts=np.bincount(y,minlength=18)
    weights=(counts.max()/np.maximum(1,counts))**.5
    copies=params.pop('copies')
    sw=weights[y]/copies
    rounds=params.pop('num_boost_round')
    config_params=dict(params,copies=copies,num_boost_round=rounds)
    start=time.time()
    model=lgb.train(params,lgb.Dataset(encoded,label=y,weight=sw),num_boost_round=rounds)
    model.save_model(str(model_path))
    (out/'model_config.json').write_text(json.dumps({'training_fingerprint':digest,'categorical_levels':levels,'columns':list(xs),'params':config_params,'seconds':time.time()-start},indent=2))
    log('Trained',out.name,'seconds',round(time.time()-start,1))
    return model,levels


def score_view(y,p,w,fixed,classes):
    pred=predict(p,w,fixed)
    return {'argmax_macro_f1':f1(y,p.argmax(1),18),'weighted_rules_macro_f1':f1(y,pred,18),
        'class_f1':dict(zip(classes,per_class_f1(y,pred,18).tolist()))},pred


def main(bundle,data,variant,phase,fit_only):
    temporal=variant=='aug_temporal'
    views=['original'] if variant=='control' else ['original','a','b']
    out=BASE/f'{phase}_{variant}_20261211'
    out.mkdir(exist_ok=True)
    classes=(bundle/'class_order.txt').read_text().splitlines()
    x=load_view(bundle,data,temporal=temporal)
    registry=pd.read_csv(ROOT/'artifacts/validation_v3/split_registry.csv').set_index('ship_id').loc[x.index]
    y=registry.label.map(dict(zip(classes,range(18)))).to_numpy().astype(int)
    role=registry[f'{phase}_role'].to_numpy()
    train=role=='train'
    cal=role=='calibration'
    val=role=='validation'
    assert not (train&cal).any() and not (train&val).any() and not (cal&val).any()
    frames=[x]
    for view in views[1:]:
        frames.append(load_view(bundle,data,view=view,temporal=temporal).loc[x.index])
    xs=pd.concat([d.loc[train] for d in frames])
    yy=np.tile(y[train],len(frames))
    params={'objective':'multiclass','num_class':18,'learning_rate':.04,'num_leaves':31,
        'min_data_in_leaf':35*len(frames),'lambda_l2':5,'feature_fraction':.8,
        'bagging_fraction':.85,'bagging_freq':1,'verbosity':-1,'num_threads':4,'seed':20261211,
        'num_boost_round':450,'copies':len(frames)}
    log('Fitting',phase,variant,'ships',int(train.sum()),'copies',len(frames),'features',x.shape[1])
    model,levels=get_model(xs,yy,params.copy(),out)
    if fit_only:
        return
    # Fixed policy for both controls and challengers: calibrate on original + A;
    # evaluate on original and a separate B observation seed.
    if variant=='control':
        a=load_view(bundle,data,view='a',temporal=False).loc[x.index]
        b=load_view(bundle,data,view='b',temporal=False).loc[x.index]
    else:
        a,b=frames[1:]
    po=model.predict(encode(x,levels))
    pa=model.predict(encode(a,levels))
    pb=model.predict(encode(b,levels))
    rc,ra,rb=rules(x,classes),rules(a,classes),rules(b,classes)
    cp=np.row_stack([po[cal],pa[cal]])
    cy=np.tile(y[cal],2)
    cr=np.r_[rc[cal],ra[cal]]
    w,ins=fit_weights(cy,cp,cr)
    np.savez_compressed(out/'calibration_predictions.npz',ids=x.index.to_numpy(dtype=str)[cal],classes=np.array(classes),y=y[cal],
        original_probs=po[cal],observation_a_probs=pa[cal],original_rules=rc[cal],observation_a_rules=ra[cal])
    report={'phase':phase,'variant':variant,'train_n':int(train.sum()),'calibration_n':int(cal.sum()),'validation_n':int(val.sum()),
        'calibration_policy':'Weights fitted on disjoint calibration-role original+A observations; validation original+B.',
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'training_views':views,
        'weights':dict(zip(classes,w.tolist())),'calibration_fit_f1':ins,
        'scope':'New base fitting and decision weights use disjoint ship partitions. Existing engineered features/rules and source data were used historically; event grouping is incomplete. Track-only BB observation stress is not labelled target validation; side and encounter context is unchanged.'}
    preds={}
    for name,p,fixed in [('original',po,rc),('bb_observation_b',pb,rb)]:
        report[name],preds[name]=score_view(y[val],p[val],w,fixed[val],classes)
    report['selection_score']=.5*(report['original']['weighted_rules_macro_f1']+report['bb_observation_b']['weighted_rules_macro_f1'])
    np.savez_compressed(out/'validation_predictions.npz',ids=x.index.to_numpy(dtype=str)[val],classes=np.array(classes),y=y[val],
        original_probs=po[val],bb_probs=pb[val],original_pred=preds['original'],bb_pred=preds['bb_observation_b'],
        original_rules=rc[val],bb_rules=rb[val],block=registry.block.to_numpy(dtype=str)[val],calibration_ids=x.index.to_numpy(dtype=str)[cal])
    # Generate properly scaled target views; no validation labels enter inference.
    mix=load_view(bundle,data,split='test',view='mix',temporal=temporal)[x.columns]
    raw=load_view(bundle,data,split='test',view='raw',temporal=temporal).loc[mix.index,x.columns]
    pm=model.predict(encode(mix,levels))
    pr=model.predict(encode(raw,levels))
    pt=pm.copy()
    raw_cols=[classes.index(c) for c in ['purse_seining','at_anchor','rendezvous_wait','drifting_breakdown','fuel_transfer']]
    pt[:,raw_cols]=pr[:,raw_cols]
    pt/=pt.sum(1,keepdims=True)
    for tag,p in [('raw',pr),('mix',pm),('hybrid',pt)]:
        pd.DataFrame(p,index=mix.index,columns=classes).rename_axis('ship_id').to_csv(out/f'test_{tag}_probabilities.csv')
    fixed=rules(mix,classes)
    pred=np.array(classes)[predict(pt,w,fixed)]
    sample=pd.read_csv(data/'sample_submission.csv')
    sub=pd.DataFrame({'id':mix.index,'label':pred}).set_index('id').loc[sample.id].reset_index()
    assert sub.shape==(15000,2) and sub.id.is_unique and sub.label.notna().all()
    sub.to_csv(out/'submission_candidate.csv',index=False)
    report['test_counts']=sub.label.value_counts().to_dict()
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    log('RESULT',phase,variant,'original',report['original']['weighted_rules_macro_f1'],'stress',report['bb_observation_b']['weighted_rules_macro_f1'],'selection',report['selection_score'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--variant',choices=['control','augmentation','aug_temporal'],required=True)
    parser.add_argument('--phase',choices=['development','confirmation'],default='development')
    parser.add_argument('--fit-only',action='store_true')
    args=parser.parse_args()
    main(args.bundle,args.data,args.variant,args.phase,args.fit_only)
