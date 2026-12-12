"""Reproduce public0.4085 from saved probabilities; requires numpy,pandas.

--rebuild-blend reconstructs the hierarchical geometric blend before frozen
class weights/rules. This does not retrain the base/graph models.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd


def read_probs(path,ids,classes):
    d=pd.read_csv(path).set_index('ship_id')
    assert d.index.is_unique and set(d.index)==set(ids),f'ID mismatch: {path}'
    p=d.loc[ids,classes].to_numpy(float)
    assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
    assert np.allclose(p.sum(1),1,atol=3e-5)
    return p/p.sum(1,keepdims=True)


def geo(ps,ws):
    out=np.zeros_like(ps[0],dtype=np.float64)
    for p,w in zip(ps,ws):out+=w*np.log(np.clip(p,1e-9,1))
    out=np.exp(out)
    return (out/out.sum(1,keepdims=True)).astype(np.float32)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent/'inputs')
    ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'regenerated_submission_04085.csv')
    ap.add_argument('--rebuild-blend',action='store_true')
    a=ap.parse_args();d=a.data_dir
    policy=json.loads((d/'decision_policy.json').read_text());classes=policy['class_order']
    ids=pd.read_csv(d/'sample_submission.csv').id.to_numpy()
    assert len(ids)==len(set(ids))==15000
    p=read_probs(d/'test_probabilities.csv',ids,classes)
    if a.rebuild_blend:
        res=read_probs(d/'res_m5_test_probabilities.csv',ids,classes)
        cat=read_probs(d/'cat_m5_test_probabilities.csv',ids,classes)
        ours=read_probs(d/'ours_test_probabilities.csv',ids,classes)
        vish=read_probs(d/'vishwajeet_test_probabilities.csv',ids,classes)
        rebuilt=geo([geo([res,cat],[.65,.35]),ours,vish],[.65,.10,.25])
        assert np.allclose(rebuilt,p,atol=3e-7,rtol=2e-5),'Blend does not match frozen export.'
        p=rebuilt
    weights=np.array([policy['decision_weights'][c] for c in classes])
    pred=np.array(classes)[(p*weights).argmax(1)]
    flags=pd.read_csv(d/'evidence_flags_test.csv').set_index('ship_id').loc[ids]
    for c in policy['rule_order_last_wins']:
        assert flags['rule_'+c].isin([0,1]).all()
        pred[flags['rule_'+c].to_numpy()==1]=c
    sub=pd.DataFrame({'id':ids,'label':pred})
    winning=pd.read_csv(d/'winning_submission_04085.csv').set_index('id').loc[ids,'label']
    assert sub.label.tolist()==winning.tolist(),'Winning prediction reconstruction failed.'
    assert sub.label.isin(classes).all()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    sub.to_csv(a.out,index=False,lineterminator='\r\n')
    print(json.dumps({'output':str(a.out),'exact_labels_reproduced':15000,
        'sha256':hashlib.sha256(a.out.read_bytes()).hexdigest(),'public_score_user_report':.4085,
        'mode':'rebuilt_hierarchical_blend' if a.rebuild_blend else 'frozen_probabilities'},indent=2))


if __name__=='__main__':main()
