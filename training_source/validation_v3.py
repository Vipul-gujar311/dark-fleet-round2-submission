"""Freeze strict ship-level development and geographic confirmation partitions.

No models or scores are computed. The spatial-0 confirmation ships are excluded
from every development partition. Base learners fit only train IDs, and all
decision/calibration fitting uses only calibration IDs. Source inputs are read
unchanged. See artifacts/validation_v3/SPLIT_README.md after running.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / 'artifacts' / 'validation_v3'
SEED = 20261211
VERSION = 'strict_spatial0_reserved_v3'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def role_hash(registry, column):
    payload = '\n'.join(registry.sort_values('ship_id').apply(
        lambda r: f'{r.ship_id},{r[column]}', axis=1))+'\n'
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def count_table(registry):
    out = []
    for protocol, column in [('development','development_role'), ('confirmation','confirmation_role')]:
        for (role,label), n in registry.groupby([column,'label']).size().items():
            out.append({'protocol':protocol,'role':role,'label':label,'n':int(n)})
    return pd.DataFrame(out)


def assert_partition(registry):
    assert len(registry)==25000 and registry.ship_id.is_unique
    assert registry.label.nunique()==18
    reserved = registry.spatial.eq(0)
    assert (registry.loc[reserved,'development_role']=='reserved_confirmation').all()
    assert not (registry.loc[~reserved,'development_role']=='reserved_confirmation').any()
    assert (registry.loc[reserved,'confirmation_role']=='validation').all()
    assert (registry.loc[registry.spatial.eq(1),'confirmation_role']=='calibration').all()
    assert (registry.loc[registry.spatial.isin([2,3,4]),'confirmation_role']=='train').all()
    for col in ['development_role','confirmation_role']:
        groups = {r:set(registry.loc[registry[col].eq(r),'ship_id']) for r in ['train','calibration','validation']}
        assert not groups['train'] & groups['calibration']
        assert not groups['train'] & groups['validation']
        assert not groups['calibration'] & groups['validation']
        for role,ids in groups.items():
            counts=registry.loc[registry.ship_id.isin(ids)].label.value_counts()
            assert len(counts)==18 and counts.min()>=10, (col,role,counts.to_dict())
    # True geographical outer holdout: every source spatial block remains in
    # one supplied spatial fold, so the confirmation blocks never enter train/cal.
    assert registry.groupby('block').spatial.nunique().max()==1
    held_blocks=set(registry.loc[reserved,'block'])
    other_blocks=set(registry.loc[~reserved,'block'])
    assert not held_blocks & other_blocks


def main(bundle,data,out=DEFAULT_OUT):
    out.mkdir(parents=True,exist_ok=True)
    labels_path=data/'train_labels.csv'
    folds_path=bundle/'folds.csv'
    track_path=bundle/'features'/'track_v1_train.parquet'
    enc_path=bundle/'features'/'enc_v1.parquet'
    classes_path=bundle/'class_order.txt'
    inputs={str(p.resolve()):digest(p) for p in [labels_path,folds_path,track_path,enc_path,classes_path]}
    if (out/'protocol.json').exists():
        saved=json.loads((out/'protocol.json').read_text())
        assert saved['input_sha256']==inputs, 'Inputs changed; use a fresh split output directory.'
        registry=pd.read_csv(out/'split_registry.csv')
        assert_partition(registry)
        assert saved['split_role_sha256']=={c:role_hash(registry,c) for c in ['development_role','confirmation_role']}
        print('Existing frozen registry verified:',out/'split_registry.csv')
        print(json.dumps(saved['partition_counts'],indent=2))
        return
    labels=pd.read_csv(labels_path)
    folds=pd.read_csv(folds_path)
    assert labels.ship_id.is_unique and folds.ship_id.is_unique
    assert set(labels.ship_id)==set(folds.ship_id)
    registry=labels.merge(folds,on='ship_id',validate='one_to_one').sort_values('ship_id').reset_index(drop=True)
    classes=classes_path.read_text().splitlines()
    assert set(classes)==set(registry.label) and len(classes)==18
    reserved=registry.spatial.eq(0)
    available=np.flatnonzero(~reserved)
    development_train_cal,development_val=train_test_split(available,test_size=.2,
        stratify=registry.loc[available,'label'],random_state=SEED)
    development_train,development_cal=train_test_split(development_train_cal,test_size=.25,
        stratify=registry.loc[development_train_cal,'label'],random_state=SEED+1)
    registry['development_role']='reserved_confirmation'
    registry.loc[development_train,'development_role']='train'
    registry.loc[development_cal,'development_role']='calibration'
    registry.loc[development_val,'development_role']='validation'
    registry['confirmation_role']=np.where(registry.spatial.eq(0),'validation',
        np.where(registry.spatial.eq(1),'calibration','train'))
    assert_partition(registry)
    track=pd.read_parquet(track_path,columns=['ship_id','lat_mean','x_mean','ts_start'])
    registry=registry.merge(track,on='ship_id',validate='one_to_one')
    assert registry[['lat_mean','x_mean','ts_start']].notna().all().all()
    enc_columns=pd.read_parquet(enc_path).columns.tolist()
    partner_id_columns=[c for c in enc_columns if ('partner' in c or 'ship_b' in c) and
        c not in ['enc_n_partners3','enc_n_partners1','enc_best_sog_partner','enc_best_nav2_partner']]
    pair_files=sorted([str(p) for p in (bundle/'features').glob('enc_pairs*')])
    pair_files+=sorted([str(p) for p in (bundle/'features').glob('swap_cands*')])
    partition_counts={c:registry[c].value_counts().sort_index().astype(int).to_dict()
        for c in ['development_role','confirmation_role']}
    protocol={
        'protocol_version':VERSION,'date_ist':'2026-12-11','seed':SEED,
        'class_order':classes,'input_sha256':inputs,
        'split_role_sha256':{c:role_hash(registry,c) for c in ['development_role','confirmation_role']},
        'partition_counts':partition_counts,
        'development_definition':'Exclude ALL existing spatial0 ships; stratify remaining ships into60%train/20%calibration/20%validation. Seeds20261211 and20261212.',
        'confirmation_definition':'Train on existing spatial2/3/4; calibrate on spatial1; evaluate once on spatial0 after model/feature/decision policy selection is frozen.',
        'spatial_blocks':'Supplied blocks:floor(lat_mean/2) by floor(clipped coast-relative x_mean/100km); each block wholly in one spatial fold.',
        'validation_status':'No model scores computed here. Spatial0 confirmation reserved; do not use its labels/features for development model fitting, label-dependent preprocessing, calibration or selection.',
        'strict_training':'Fit base models only on role=train; predict role=calibration and role=validation without refitting. Fit calibration/decision weights only on role=calibration; evaluate role=validation once. Hold all augmented copies of each ship in its original role.',
        'event_group_audit':{'encounter_table_columns':enc_columns,'candidate_partner_columns':partner_id_columns,
            'raw_pair_files_in_bundle':pair_files,
            'limitation':'Bundle contains aggregate encounter features, no explicit partner/event IDs or pair tables. No event components inferred here; event dependence can remain across roles. Spatial block bootstrap is available; it does not guarantee event independence.'},
        'uncertainty_cluster_column':'block',
        'safe_columns':'ship_id identifies rows; label supplies stratification/metrics only. The role/fold/block/lat_mean/x_mean/ts_start registry metadata are not automatically model features.',
        'scope':'A fresh strict outer-model protocol; existing base-model OOF artifacts must not be used as predictions for these validation ships.',
        'source_code_sha256':digest(Path(__file__)),
    }
    registry.to_csv(out/'split_registry.csv',index=False)
    count_table(registry).to_csv(out/'class_support.csv',index=False)
    for name,col in [('development','development_role'),('confirmation','confirmation_role')]:
        for role in ['train','calibration','validation']:
            registry.loc[registry[col].eq(role),['ship_id']].to_csv(out/f'{name}_{role}_ids.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    lines=[
        '# Frozen validation protocol v3','',
        'No model has been trained or scored by this script. The split registry was frozen before new model runs.', '',
        '## Authoritative files','',
        '- split_registry.csv: all25,000ships with labels, supplied sourcefold/block metadata and both role assignments.',
        '- protocol.json: definitions, input hashes, role-assignment hashes, seed, class order and limitations.',
        '- class_support.csv: class counts per role for both protocols; all train/calibration/validation roles contain all18classes and at least10examples per class.',
        '- development_*_ids.csv and confirmation_*_ids.csv: plain ship-ID lists for model code.', '',
        '## Development split','',
        'Existing spatial0 is excluded from ALL development training, calibration and selection. Of the remaining ships, split60%train/20%calibration/20%validation, stratified by noisy source label, with seeds20261211/20261212. Development validation can screen a small predeclared set of models, but repeated choices overfit it.', '',
        '## Reserved geographic confirmation','',
        'After selecting the model/feature/decision policy without spatial0, train a FRESH model on spatial2/3/4; calibrate on spatial1; evaluate spatial0 once. Every geographic block belongs to only one supplied spatialfold. Do not open confirmation model scores until selection is frozen. Inspecting the saved class-support table is allowed and does not evaluate model performance.', '',
        '## Honest decision fitting','',
        'For each protocol, join model features by ship_id and check exact IDsets. Fit all supervised preprocessing, feature selection and base models ONLY on train IDs. Predict calibration and validation IDs from that frozen base model. Fit class decision weights on calibration predictions/labels only; then evaluate frozen weights/rules on validation predictions. If fitting a cross-class calibrator AND weights, either divide calibration IDs into separate stratified calibrator-fit/weight-fit subsets, or obtain calibration cross-fitted probabilities inside that partition before fitting weights. The final outer validation remains untouched in either case. Simpler weights-only is preferred for the first paired model test.', '',
        'Every original/BB-like augmented copy of a ship inherits the same role; fit transformations using only train ships or the provided unlabelled target ships as appropriate, never held-out behaviour labels. Compare original and predefined BB-like validation observations on the identical validation IDs/labels. Do not concatenate saved old OOF predictions and call them strict outer validation.', '',
        '## Remaining dependence','',
        'enc_v1.parquet supplies encounter aggregates/types but no best-partner IDs or event IDs. Raw encounter pair/swapcandidate tables are absent from the supplied bundle. No event inference or model scoring was performed to make this registry. Related ships can remain across roles; geometric blocks reduce some dependence but do not prove event independence. Use paired block-cluster bootstrap over the block column for uncertainty where feasible and disclose that encounter dependence may remain. Block metadata and role labels are not model features.', '',
        '## Partition counts','',
        '```json',json.dumps(partition_counts,indent=2),'```','',
        'Run validation_v3.py again with the same inputs to verify the existing frozen registry. If inputs/protocol change, create a new output directory rather than overwriting this one. Source data and the Arindam bundle were not modified.',
    ]
    (out/'SPLIT_README.md').write_text('\n'.join(lines)+'\n')
    print('Frozen registry:',out/'split_registry.csv')
    print(json.dumps(partition_counts,indent=2))
    print('Minimum perclass support:',count_table(registry).query("role != 'reserved_confirmation'").n.min())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    args=p.parse_args()
    main(args.bundle,args.data,args.out)
