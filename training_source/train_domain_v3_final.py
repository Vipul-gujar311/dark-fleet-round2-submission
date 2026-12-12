"""Versioned five-fold spatial fits for a frozen v3 learner/treatment policy.

This stage uses all source ships after development/confirmation. Its OOF scores
are descriptive final-fit diagnostics, not another independent confirmation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from run_domain_v3 import ROOT,CATS,load_view,encode,get_model,rules,log
from catboost import CatBoostClassifier,Pool


def main(bundle,data,out,algo,temporal,only_fold=None):
    out.mkdir(parents=True,exist_ok=True)
    classes=(bundle/'class_order.txt').read_text().splitlines()
    frames=[load_view(bundle,data,view=v,temporal=temporal) for v in ['original','a','b']]
    x,a,b=frames
    a,b=a.loc[x.index],b.loc[x.index]
    registry=pd.read_csv(ROOT/'artifacts/validation_v3/split_registry.csv').set_index('ship_id').loc[x.index]
    folds=registry.spatial.to_numpy()
    y=registry.label.map(dict(zip(classes,range(18)))).to_numpy().astype(int)
    mix=load_view(bundle,data,split='test',view='mix',temporal=temporal)[x.columns]
    raw=load_view(bundle,data,split='test',view='raw',temporal=temporal).loc[mix.index,x.columns]
    params_lgb={'objective':'multiclass','num_class':18,'learning_rate':.04,'num_leaves':31,
        'min_data_in_leaf':105,'lambda_l2':5,'feature_fraction':.8,'bagging_fraction':.85,
        'bagging_freq':1,'verbosity':-1,'num_threads':4,'seed':20261211,'num_boost_round':450,'copies':3}
    params_cat={'iterations':400,'depth':5,'learning_rate':.075,'l2_leaf_reg':8,
        'loss_function':'MultiClass','random_seed':20261211,'thread_count':4,'verbose':100,
        'allow_writing_files':False,'random_strength':1,'bootstrap_type':'Bayesian',
        'bagging_temperature':1,'one_hot_max_size':255,'border_count':64}
    config={'algo':algo,'temporal':temporal,'seed':20261211,'fold_scheme':'existing spatial0..4',
        'params':params_lgb if algo=='lgb' else params_cat,'columns':list(x),
        'training_views':['original','a','b'],'training_weight':'inverse class frequency power0.5, divided by3copies',
        'temporal_manifest_sha256':hashlib.sha256((ROOT/'artifacts/temporal_v3_features/manifest.json').read_bytes()).hexdigest() if temporal else None,
        'observation_manifest_sha256':hashlib.sha256((ROOT/'artifacts/domain_v3_features/observation_audit.json').read_bytes()).hexdigest()}
    config_path=out/'run_config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text())==config,'Changed frozen policy; choose a fresh output directory.'
    else:
        config_path.write_text(json.dumps(config,indent=2))
    oof=np.zeros((len(x),18));oof_a=oof.copy();oof_b=oof.copy()
    ptm=np.zeros((len(mix),18));ptr=ptm.copy()
    cats=[c for c in CATS if c in x]
    for k in np.unique(folds):
        if only_fold is not None and int(k)!=only_fold:
            continue
        tr,va=folds!=k,folds==k
        fold_dir=out/f'fold_{k}'
        fold_dir.mkdir(exist_ok=True)
        cache=fold_dir/'predictions.npz'
        if cache.exists():
            z=np.load(cache)
            assert np.array_equal(z['validation_ids'],x.index.to_numpy(dtype=str)[va])
            assert np.array_equal(z['test_ids'],mix.index.to_numpy(dtype=str))
            po,pa,pb,pm,pr=[z[n] for n in ['original','observation_a','observation_b','test_mix','test_raw']]
            log('Verified final-fold prediction cache',algo,k)
        else:
            xx=pd.concat([d.loc[tr] for d in [x,a,b]])
            yy=np.tile(y[tr],3)
            log('Final fit',algo,'fold',k,'ships',int(tr.sum()),'rows',len(xx),'features',xx.shape[1])
            if algo=='lgb':
                model,levels=get_model(xx,yy,params_lgb.copy(),fold_dir)
                po,pa,pb,pm,pr=[model.predict(encode(z,levels)) for z in [x.loc[va],a.loc[va],b.loc[va],mix,raw]]
            else:
                model=CatBoostClassifier(**params_cat)
                fingerprint=hashlib.sha256(pd.util.hash_pandas_object(xx,index=True).to_numpy().tobytes()+yy.tobytes()).hexdigest()
                if (fold_dir/'model.cbm').exists():
                    metadata=json.loads((fold_dir/'model_config.json').read_text())
                    assert metadata['training_fingerprint']==fingerprint
                    model.load_model(str(fold_dir/'model.cbm'))
                else:
                    cnt=np.bincount(y[tr],minlength=18)
                    cw=(cnt.max()/np.maximum(1,cnt))**.5
                    model.fit(Pool(xx,yy,cat_features=cats,weight=cw[yy]/3))
                    model.save_model(str(fold_dir/'model.cbm'))
                    (fold_dir/'model_config.json').write_text(json.dumps({'training_fingerprint':fingerprint,'params':params_cat},indent=2))
                assert np.array_equal(model.classes_,np.arange(18))
                po,pa,pb,pm,pr=[model.predict_proba(Pool(z,cat_features=cats)) for z in [x.loc[va],a.loc[va],b.loc[va],mix,raw]]
            np.savez_compressed(cache,validation_ids=x.index.to_numpy(dtype=str)[va],test_ids=mix.index.to_numpy(dtype=str),
                original=po,observation_a=pa,observation_b=pb,test_mix=pm,test_raw=pr)
        oof[va]=po;oof_a[va]=pa;oof_b[va]=pb
        ptm+=pm/len(np.unique(folds));ptr+=pr/len(np.unique(folds))
        log('Completed final fold',algo,int(k))
    if only_fold is not None:
        log('Completed independent fold worker',only_fold)
        return
    for name,p in [('oof',oof),('oof_observation_a',oof_a),('oof_observation_b',oof_b)]:
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
        pd.DataFrame(p,index=x.index,columns=classes).rename_axis('ship_id').to_csv(out/f'{name}_probabilities.csv')
    for name,p in [('test_mix',ptm),('test_raw',ptr)]:
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
        pd.DataFrame(p,index=mix.index,columns=classes).rename_axis('ship_id').to_csv(out/f'{name}_probabilities.csv')
    (out/'complete.json').write_text(json.dumps({'rows':len(x),'test_rows':len(mix),'folds':5,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'calibration_not_yet_fitted':True},indent=2))
    log('Final learner complete',algo,out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--algo',choices=['lgb','cat'],required=True)
    p.add_argument('--without-temporal',action='store_true')
    p.add_argument('--only-fold',type=int,choices=range(5),help='Independent cached fold worker; final aggregation remains with the main run.')
    a=p.parse_args()
    main(a.bundle,a.data,a.out,a.algo,not a.without_temporal,a.only_fold)
