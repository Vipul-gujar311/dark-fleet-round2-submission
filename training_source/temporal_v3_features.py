"""Sampling-aware, label-free temporal trajectory features.

Uses only ship_id, ts, sog, cog, nav_status, dist_shore_km and is_night.
No absolute position, direction, calendar time, identifier or label enters the
feature values. Builds each split independently, without fitting on labels.

python temporal_v3_features.py --data PATH
python temporal_v3_features.py --input PINGS.parquet --name train_observation_a
"""
import os
os.environ.setdefault('POLARS_MAX_THREADS','3')
os.environ.setdefault('OMP_NUM_THREADS','3')
os.environ.setdefault('OPENBLAS_NUM_THREADS','3')
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

VERSION='temporal_v3_2'
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/temporal_v3_features'
READ_COLS=['ship_id','ts','sog','cog','nav_status','dist_shore_km','is_night']
CAP_SECONDS=1800.
GRID_SECONDS=1800.
MAX_INTERP_SECONDS=2700.
LOW=.25
HIGH=.70
TURN_BURST_DEG_H=90.
STRAIGHT_DEG_H=15.
NAMES=[
 'time_observed_share','grid_observed_share','contiguous_grid_max_fraction',
 'tw_rel_q10','tw_rel_q25','tw_rel_q50','tw_rel_q75','tw_rel_iqr',
 'tw_low_share','tw_work_share','tw_cruise_share','tw_fast_tail_share','tw_speed_entropy',
 'tw_rel_accel_mean_per_h','tw_rel_accel_q90_per_h','tw_turn_mean_deg_per_h','tw_turn_q90_deg_per_h',
 'tw_turn_low_phase_share','tw_turn_cruise_phase_share','tw_speed_turn_corr',
 'tw_low_offshore_share','tw_work_offshore_share','tw_low_fishing_status_share','tw_night_work_bias',
 'grid_low_run_median_h','grid_low_run_max_share','grid_work_run_median_h','grid_work_run_max_share',
 'grid_cruise_run_median_h','grid_cruise_run_max_share','grid_low_run_cv','grid_work_run_cv',
 'grid_switches_per_h','grid_transition_entropy','grid_stop_to_cruise_per_h','grid_cruise_to_stop_per_h',
 'grid_work_cycle_per_h','grid_stop_go_cycle_per_h','grid_stage_ramp_per_h','grid_stage_alternation_share',
 'grid_speed_acf_1h','grid_speed_acf_3h','grid_speed_acf_6h','grid_low_return_2h','grid_cruise_return_3h',
 'grid_speed_cv_2h_median','grid_speed_cv_2h_q90',
 'grid_straight_time_share','grid_straight_leg_median_h','grid_straight_leg_q90_h',
 'grid_straight_leg_max_h','grid_long_leg_rate_per_h','grid_opposite_leg_pair_share',
 'grid_opposite_leg_duration_similarity','grid_cross_leg_pair_share',
 'grid_low_turnrate_mean_deg_per_h','grid_cruise_turnrate_mean_deg_per_h','grid_turnburst_share',
 'grid_speed_drop_before_turn','grid_accel_after_turn','grid_turn_reversal_share']
COLUMNS=['t3_'+n for n in NAMES]
assert len(COLUMNS)==61 and len(set(COLUMNS))==61


def wmean(v,w):
    ok=np.isfinite(v)&np.isfinite(w)&(w>0)
    return float(np.sum(v[ok]*w[ok])/np.sum(w[ok])) if ok.any() else np.nan


def wquantile(v,w,qs):
    ok=np.isfinite(v)&np.isfinite(w)&(w>0)
    if not ok.any():
        return np.full(len(qs),np.nan)
    v,w=v[ok],w[ok]
    ix=np.argsort(v,kind='stable')
    v,w=v[ix],w[ix]
    centered=np.cumsum(w)-.5*w
    return np.interp(np.asarray(qs)*w.sum(),centered,v,left=v[0],right=v[-1])


def wcorr(a,b,w):
    ok=np.isfinite(a)&np.isfinite(b)&np.isfinite(w)&(w>0)
    if ok.sum()<4:
        return np.nan
    a,b,w=a[ok],b[ok],w[ok]
    a=a-np.average(a,weights=w); b=b-np.average(b,weights=w)
    if np.average(a*a,weights=w)<1e-12 or np.average(b*b,weights=w)<1e-12:
        return np.nan
    den=np.sqrt(np.sum(w*a*a)*np.sum(w*b*b))
    return float(np.sum(w*a*b)/den) if den>1e-10 else np.nan


def runs(mask):
    edges=np.diff(np.r_[False,mask,False].astype(np.int8))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))


def short_angle(a,b):
    return np.round((a-b+180.)%360.-180.,8)


def common_grid(t,speed,course):
    """Relative-start grid, bracket interpolation only across <=45-minute gaps."""
    g=np.arange(0,float(t[-1]-t[0])+1e-6,GRID_SECONDS)
    tt=t-t[0]
    right=np.searchsorted(tt,g,side='left')
    right=np.minimum(right,len(tt)-1)
    exact=tt[right]==g
    left=np.maximum(0,right-1)
    span=tt[right]-tt[left]
    allowed=exact|((right>0)&(span>0)&(span<=MAX_INTERP_SECONDS))
    frac=np.divide(g-tt[left],span,out=np.zeros(len(g)),where=span>0)
    sv=speed[left]+frac*(speed[right]-speed[left])
    course_delta=short_angle(course[right],course[left])
    cv=(course[left]+frac*course_delta)%360.
    sv[exact]=speed[right[exact]]
    cv[exact]=course[right[exact]]
    # Opposite endpoint bearings do not identify a rotation direction. A chosen
    # shortest-arc tie would break reflection invariance for intermediate cells.
    cv[(~exact)&(np.abs(course_delta)>=180.-1e-6)]=np.nan
    sv[~allowed]=np.nan; cv[~allowed]=np.nan
    return g,sv,cv


def finite_windows(valid,lag):
    if len(valid)<=lag:
        return np.zeros(0,dtype=bool)
    bad=np.r_[0,np.cumsum(~valid)]
    return (bad[lag+1:]-bad[:-(lag+1)])==0


def plain_corr(a,b):
    if len(a)<5 or np.std(a)<1e-8 or np.std(b)<1e-8:
        return np.nan
    return float(np.corrcoef(a,b)[0,1])


def ship_features(t,sog,cog,nav,shore,night):
    f={n:np.nan for n in NAMES}
    t=np.asarray(t,dtype=np.float64)
    speed=np.asarray(sog,dtype=np.float64).copy()
    course=np.asarray(cog,dtype=np.float64).copy()
    speed[(speed<0)|~np.isfinite(speed)]=np.nan
    course[(course<0)|(course>=360)|~np.isfinite(course)]=np.nan
    if not len(t):
        return np.full(len(NAMES),np.nan,dtype=np.float32)
    dt=np.diff(t)
    weight=np.zeros(len(t),dtype=float)
    if len(t)>1:
        half=.5*np.minimum(dt,CAP_SECONDS)
        weight[:-1]+=half; weight[1:]+=half
    else:
        weight[:]=1
    duration=t[-1]-t[0]
    f['time_observed_share']=min(1.,float(weight.sum()/duration)) if duration>0 else 0.
    cruise=wquantile(speed,weight,[.90])[0]
    if not np.isfinite(cruise):
        return np.array([f[n] for n in NAMES],dtype=np.float32)
    relative=np.divide(speed,cruise,out=np.zeros(len(speed)),where=cruise>1e-6)
    relative[~np.isfinite(speed)]=np.nan
    q=wquantile(relative,weight,[.10,.25,.50,.75])
    for n,v in zip(['tw_rel_q10','tw_rel_q25','tw_rel_q50','tw_rel_q75'],q):
        f[n]=float(v)
    f['tw_rel_iqr']=float(q[3]-q[1])
    good_speed=np.isfinite(relative)
    bins=[relative<LOW,(relative>=LOW)&(relative<HIGH),(relative>=HIGH)&(relative<1.10),relative>=1.10]
    shares=np.array([wmean(m[good_speed].astype(float),weight[good_speed]) for m in bins])
    for n,v in zip(['tw_low_share','tw_work_share','tw_cruise_share','tw_fast_tail_share'],shares):
        f[n]=float(v)
    positive=shares[np.isfinite(shares)&(shares>0)]
    f['tw_speed_entropy']=float(-np.sum(positive*np.log(positive))/np.log(4))
    valid_context=good_speed&np.isfinite(shore)
    f['tw_low_offshore_share']=wmean(((relative<LOW)&(shore>40))[valid_context].astype(float),weight[valid_context])
    f['tw_work_offshore_share']=wmean(((relative>=LOW)&(relative<HIGH)&(shore>40))[valid_context].astype(float),weight[valid_context])
    valid_nav=good_speed&np.isfinite(nav)
    f['tw_low_fishing_status_share']=wmean(((relative<HIGH)&(nav==7))[valid_nav].astype(float),weight[valid_nav])
    work=(relative>=LOW)&(relative<HIGH)
    day=good_speed&(night==0); dark=good_speed&(night==1)
    f['tw_night_work_bias']=wmean(work[dark].astype(float),weight[dark])-wmean(work[day].astype(float),weight[day])
    if len(t)>1:
        continuous=(dt>0)&(dt<=MAX_INTERP_SECONDS)
        pair_speed=np.isfinite(relative[:-1])&np.isfinite(relative[1:])&continuous
        accel=np.abs(np.diff(relative))/np.maximum(dt/3600,1e-9)
        f['tw_rel_accel_mean_per_h']=wmean(accel[pair_speed],dt[pair_speed])
        f['tw_rel_accel_q90_per_h']=wquantile(accel[pair_speed],dt[pair_speed],[.9])[0]
        midpoint=.5*(relative[:-1]+relative[1:])
        valid_turn=pair_speed&np.isfinite(course[:-1])&np.isfinite(course[1:])&(midpoint>=.35)
        turnrate=np.abs(short_angle(course[1:],course[:-1]))/np.maximum(dt/3600,1e-9)
        f['tw_turn_mean_deg_per_h']=wmean(turnrate[valid_turn],dt[valid_turn])
        f['tw_turn_q90_deg_per_h']=wquantile(turnrate[valid_turn],dt[valid_turn],[.9])[0]
        f['tw_turn_low_phase_share']=wmean(((turnrate>TURN_BURST_DEG_H)&(midpoint<HIGH))[valid_turn].astype(float),dt[valid_turn])
        f['tw_turn_cruise_phase_share']=wmean(((turnrate>TURN_BURST_DEG_H)&(midpoint>=HIGH))[valid_turn].astype(float),dt[valid_turn])
        f['tw_speed_turn_corr']=wcorr(midpoint[valid_turn],turnrate[valid_turn],dt[valid_turn])
    _,r,c=common_grid(t,relative,course)
    valid=np.isfinite(r)
    observed_h=valid.sum()*GRID_SECONDS/3600
    f['grid_observed_share']=float(valid.mean())
    vruns=runs(valid)
    f['contiguous_grid_max_fraction']=float(max((b-a for a,b in vruns),default=0)/max(1,valid.sum()))
    stage=np.full(len(r),-1,dtype=np.int8)
    stage[valid]=np.where(r[valid]<LOW,0,np.where(r[valid]<HIGH,1,2))
    phase_runs={k:runs(stage==k) for k in [0,1,2]}
    for k,n in enumerate(['low','work','cruise']):
        lengths=np.array([b-a for a,b in phase_runs[k]],dtype=float)*GRID_SECONDS/3600
        f[f'grid_{n}_run_median_h']=float(np.median(lengths)) if len(lengths) else 0.
        f[f'grid_{n}_run_max_share']=float(lengths.max()/observed_h) if len(lengths) and observed_h>0 else 0.
        if k<2:
            f[f'grid_{n}_run_cv']=float(lengths.std()/lengths.mean()) if len(lengths)>1 else np.nan
    pair=valid[:-1]&valid[1:]
    pair_h=pair.sum()*GRID_SECONDS/3600
    transitions=np.zeros((3,3),dtype=int)
    if pair.any():
        transitions=np.bincount(stage[:-1][pair]*3+stage[1:][pair],minlength=9).reshape(3,3)
    off=transitions.copy(); np.fill_diagonal(off,0)
    switch=off.sum()
    f['grid_switches_per_h']=float(switch/pair_h) if pair_h>0 else np.nan
    z=off[off>0]/switch if switch else np.empty(0)
    f['grid_transition_entropy']=float(-np.sum(z*np.log(z))/np.log(6)) if switch else 0.
    f['grid_stop_to_cruise_per_h']=float(off[0,2]/pair_h) if pair_h>0 else np.nan
    f['grid_cruise_to_stop_per_h']=float(off[2,0]/pair_h) if pair_h>0 else np.nan
    work_cycle=stop_go=ramp=alternation=triples=0
    for a,b in vruns:
        seq=stage[a:b]
        seq=seq[np.r_[True,seq[1:]!=seq[:-1]]]
        for j in range(len(seq)-2):
            triple=tuple(seq[j:j+3])
            stop_go+=triple in [(0,2,0),(2,0,2)]
            ramp+=triple in [(0,1,2),(2,1,0)]
            alternation+=triple[0]==triple[2]
            triples+=1
        for j in range(len(seq)-4):
            work_cycle+=tuple(seq[j:j+5]) in [(0,1,2,1,0),(2,1,0,1,2)]
    for n,v in [('grid_work_cycle_per_h',work_cycle),('grid_stop_go_cycle_per_h',stop_go),('grid_stage_ramp_per_h',ramp)]:
        f[n]=float(v/observed_h) if observed_h>0 else np.nan
    f['grid_stage_alternation_share']=float(alternation/triples) if triples else np.nan
    for lag,name in [(2,'1h'),(6,'3h'),(12,'6h')]:
        allowed=finite_windows(valid,lag)
        if len(allowed):
            f['grid_speed_acf_'+name]=plain_corr(r[:-lag][allowed],r[lag:][allowed])
    for lag,phase,name in [(4,0,'grid_low_return_2h'),(6,2,'grid_cruise_return_3h')]:
        allowed=finite_windows(valid,lag)
        if len(allowed):
            sel=allowed&(stage[:-lag]==phase)
            f[name]=float((stage[lag:][sel]==phase).mean()) if sel.any() else np.nan
    cvs=np.empty(0)
    if len(r)>=5:
        windows=np.lib.stride_tricks.sliding_window_view(r,5)[finite_windows(valid,4)]
        if len(windows):
            means=windows.mean(1)
            usable=means>1e-6
            cvs=windows[usable].std(1)/means[usable]
    if len(cvs):
        f['grid_speed_cv_2h_median']=float(np.median(cvs))
        f['grid_speed_cv_2h_q90']=float(np.quantile(cvs,.9))
    if len(r)>1:
        mid=.5*(r[:-1]+r[1:])
        angles=short_angle(c[1:],c[:-1])
        rate=np.abs(angles)/(GRID_SECONDS/3600)
        moving=pair&np.isfinite(c[:-1])&np.isfinite(c[1:])&(mid>=.35)
        straight=moving&(rate<=STRAIGHT_DEG_H)&(mid>=.5)
        moving_h=moving.sum()*GRID_SECONDS/3600
        legs=runs(straight)
        lengths=np.array([b-a for a,b in legs],dtype=float)*GRID_SECONDS/3600
        f['grid_straight_time_share']=float(straight.sum()/moving.sum()) if moving.any() else np.nan
        f['grid_straight_leg_median_h']=float(np.median(lengths)) if len(lengths) else 0.
        f['grid_straight_leg_q90_h']=float(np.quantile(lengths,.9)) if len(lengths) else 0.
        f['grid_straight_leg_max_h']=float(lengths.max()) if len(lengths) else 0.
        f['grid_long_leg_rate_per_h']=float((lengths>=2).sum()/moving_h) if moving_h>0 else np.nan
        long=[(a,b) for a,b in legs if b-a>=2]
        opposite=cross=eligible=0
        similarity=[]
        for (a,b),(aa,bb) in zip(long[:-1],long[1:]):
            if aa-b>4 or not (np.isfinite(c[b:aa+1]).all() and valid[b:aa+1].all()):
                continue
            def bearing(start,end):
                theta=np.deg2rad(c[start:end+1])
                ss,cc=np.sin(theta).mean(),np.cos(theta).mean()
                return np.rad2deg(np.arctan2(ss,cc)) if np.hypot(ss,cc)>1e-6 else np.nan
            difference=abs(short_angle(bearing(a,b),bearing(aa,bb)))
            if not np.isfinite(difference):
                continue
            eligible+=1
            if difference>=150:
                opposite+=1
                similarity.append(min(b-a,bb-aa)/max(b-a,bb-aa))
            cross+=60<=difference<=120
        f['grid_opposite_leg_pair_share']=float(opposite/eligible) if eligible else np.nan
        f['grid_cross_leg_pair_share']=float(cross/eligible) if eligible else np.nan
        f['grid_opposite_leg_duration_similarity']=float(np.mean(similarity)) if similarity else np.nan
        f['grid_low_turnrate_mean_deg_per_h']=float(rate[moving&(mid<HIGH)].mean()) if (moving&(mid<HIGH)).any() else np.nan
        f['grid_cruise_turnrate_mean_deg_per_h']=float(rate[moving&(mid>=HIGH)].mean()) if (moving&(mid>=HIGH)).any() else np.nan
        burst=moving&(rate>=TURN_BURST_DEG_H)
        f['grid_turnburst_share']=float(burst[moving].mean()) if moving.any() else np.nan
        before=[]; after=[]
        for i in np.flatnonzero(burst):
            if i>0 and valid[i-1]:
                before.append(max(0.,r[i-1]-r[i]))
            if i+2<len(r) and valid[i+2]:
                after.append(max(0.,r[i+2]-r[i+1]))
        f['grid_speed_drop_before_turn']=float(np.mean(before)) if before else np.nan
        f['grid_accel_after_turn']=float(np.mean(after)) if after else np.nan
        if len(angles)>1:
            active=moving[:-1]&moving[1:]&(abs(angles[:-1])>10)&(abs(angles[1:])>10)&(abs(angles[:-1])<180.-1e-6)&(abs(angles[1:])<180.-1e-6)
            f['grid_turn_reversal_share']=float((angles[:-1][active]*angles[1:][active]<0).mean()) if active.any() else np.nan
    result=np.array([f[n] for n in NAMES],dtype=np.float32)
    assert not np.isinf(result).any()
    return result


def build_from_frame(pings):
    """Public API: Polars ping frame -> pandas frame indexed by ship_id.

    Frame may contain extra columns. Labels/side tables are never inspected.
    Deduplication uses the first occurrence of each (ship_id,ts), then sorts.
    """
    p=pings.select(READ_COLS).with_columns(pl.col(pl.Float64).cast(pl.Float32))
    p=p.unique(['ship_id','ts'],keep='first',maintain_order=True).sort(['ship_id','ts'])
    codes=p['ship_id'].cast(pl.Categorical).to_physical().to_numpy()
    boundaries=np.flatnonzero(np.r_[True,codes[1:]!=codes[:-1],True])
    names=p['ship_id'].gather(boundaries[:-1]).to_list()
    arrays=[p[c].to_numpy() for c in ['ts','sog','cog','nav_status','dist_shore_km','is_night']]
    values=np.empty((len(names),len(COLUMNS)),dtype=np.float32)
    for i,(a,b) in enumerate(zip(boundaries[:-1],boundaries[1:])):
        values[i]=ship_features(*(v[a:b] for v in arrays))
    result=pd.DataFrame(values,index=pd.Index(names,name='ship_id'),columns=COLUMNS)
    assert result.index.is_unique and not np.isinf(result.to_numpy()).any()
    return result


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def build_file(path,name,output=OUT,force=False):
    output.mkdir(parents=True,exist_ok=True)
    destination=output/f'{name}_features.parquet'
    manifest_path=output/'manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {'version':VERSION,'datasets':{}}
    spec={'input':str(path.resolve()),'input_sha256':digest(path),'source_sha256':digest(Path(__file__)),
          'version':VERSION,'cap_seconds':CAP_SECONDS,'grid_seconds':GRID_SECONDS,'max_interp_seconds':MAX_INTERP_SECONDS}
    if destination.exists() and not force:
        old=manifest.get('datasets',{}).get(name,{})
        if all(old.get(k)==v for k,v in spec.items()):
            print('Cached temporal features',name,flush=True)
            return
        raise RuntimeError(f'{destination} exists with different or missing provenance; use a fresh output or --force.')
    t0=time.time()
    print('Building temporal features',name,flush=True)
    p=pl.read_parquet(path,columns=READ_COLS)
    result=build_from_frame(p)
    del p
    gc.collect()
    temp=destination.with_suffix('.tmp.parquet')
    result.to_parquet(temp)
    os.replace(temp,destination)
    spec.update({'output':str(destination.resolve()),'output_sha256':digest(destination),'rows':len(result),
        'columns':len(COLUMNS),'elapsed_seconds':time.time()-t0,'null_fraction':result.isna().mean().to_dict()})
    manifest['datasets'][name]=spec
    manifest['parameters']={'read_columns':READ_COLS,'prefix':'t3_','phase_thresholds_relative_cruise':[LOW,HIGH],
        'cruise':'capped-time-weighted ship speed p90; not exported as a raw speed feature',
        'cap_seconds':CAP_SECONDS,'grid_seconds':GRID_SECONDS,'max_interp_seconds':MAX_INTERP_SECONDS,
        'turn_burst_deg_h':TURN_BURST_DEG_H,'straight_deg_h':STRAIGHT_DEG_H,
        'missing':'NaN means insufficient contiguous observations or undefined conditional statistic; do not fill with a global mean by sea.',
        'invariance':'No absolute coordinates/direction/calendar fields. Relative-speed, circular-turn and phase features are invariant to uniform positive speed scaling and course rotation/reflection, apart from zero-speed numerical guard.',
        'caveat':'Observation coverage and temporal resolution still differ by receiver. No features can recover unobserved sub-cadence behaviour. Exact uniform speed scaling is not the same as changed signal-to-noise ratio.'}
    (output/'columns.json').write_text(json.dumps(COLUMNS,indent=2))
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Saved temporal features',name,result.shape,'seconds',round(time.time()-t0,1),flush=True)


def self_check():
    t=np.arange(0,12*3600+1,600,dtype=float)
    speed=4+2*np.sin(t/3600)+.5*np.cos(t/1200)
    course=(t/3600*25+30)%360
    nav=np.full(len(t),7); shore=np.full(len(t),80.); night=((t//7200)%2).astype(int)
    a=ship_features(t,speed,course,nav,shore,night)
    b=ship_features(t+123456,speed*.8,(360-course)%360,nav,shore,night)
    assert np.allclose(a,b,equal_nan=True,rtol=2e-5,atol=2e-5), 'Reflection/speed/time-origin invariance failed.'
    gap_t=np.array([0.,600.,7200.,7800.])
    grid,rs,cs=common_grid(gap_t,np.ones(4),np.full(4,90.))
    assert np.isnan(rs[(grid>600)&(grid<7200)]).all(), 'Interpolation bridged a long gap.'
    assert np.isnan(cs[(grid>600)&(grid<7200)]).all()
    # Exact U-turn endpoints are common in survey-like tracks and their signed
    # interpolation direction is undefined. Check a reflected, rotated view.
    rt=np.arange(0,12*3600+1,2700,dtype=float)
    rs=3.+np.sin(rt/3600)
    rc=np.resize(np.array([0.,180.,90.,270.]),len(rt))
    rn=np.zeros(len(rt)); rsh=np.full(len(rt),100.)
    aa=ship_features(rt,rs,rc,rn,rsh,rn)
    bb=ship_features(rt+987654,rs*.84,(137-rc)%360,rn,rsh,rn)
    assert np.allclose(aa,bb,equal_nan=True,rtol=2e-5,atol=2e-5), 'U-turn reflection/rotation invariance failed.'
    print('Temporal self-checks passed: reflection, speed-scale, time-origin and no long-gap interpolation.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--name')
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--splits',nargs='+',default=['train','test','unlabelled'])
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    self_check()
    if args.input:
        assert args.name, '--name is required with --input'
        build_file(args.input,args.name,args.output,args.force)
    else:
        assert args.data, '--data or --input is required'
        for split in args.splits:
            build_file(args.data/f'{split}_pings.parquet',split,args.output,args.force)
