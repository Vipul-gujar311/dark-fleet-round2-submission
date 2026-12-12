"""Label-free multi-baseline position/telemetry physics, with matched observations.

64 dimensionless or time-unit features; no absolute location, direction, date,
ship ID, label, vessel type, or test-statistic fitting enters feature values.
"""
import os
os.environ.setdefault('POLARS_MAX_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
import pyarrow as pa

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/physical_v4_features'
OUT.mkdir(parents=True,exist_ok=True)
READ=['ship_id','ts','lat','lon','sog','cog','heading','current_speed','current_dir']
STEP=1800.
MAX_GAP=2700.
EPS=1e-10
NAMES=[]
for h in ['30m','60m','120m']:
    NAMES += [f'{h}_{n}' for n in ['geom_speed_rel_median','speed_ratio_median','vector_error_rel_mean',
        'vector_error_rel_q90','cross_error_rel_mean','along_error_rel_mean','course_alignment_mean','coverage_share']]
for h in ['30m','60m','120m']:
    NAMES += [f'{h}_{n}' for n in ['forward_backward_error_rel','forward_backward_alignment','forward_backward_speed_asymmetry']]
for h in ['30m','60m','120m']:
    NAMES += [f'{h}_{n}' for n in ['integral_error_rel_mean','integral_error_rel_q90','integral_signed_along_mean']]
NAMES += ['geom_vector_30_120_disagreement_rel','geom_direction_30_120_alignment',
    'error_decay_30to120_ratio','geom_speed_decay_30to120_ratio','reported_jitter_rel',
    'position_noise_cruise30_rel','best_telemetry_lag_h','telemetry_lag_gain_rel',
    'zero_lag_vector_error_rel','best_lag_vector_error_rel',
    'current_residual_rel_mean','current_residual_rel_q90','current_alignment_mean','heading_current_residual_alignment',
    'heading_geom_alignment','heading_anticipation_bias','heading_vs_course_geom_advantage','heading_lag_gain',
    'error60_burst_peak_ratio','error60_longest_high_share','error60_high_time_share','error60_half_contrast']
assert len(NAMES)==64 and len(set(NAMES))==64
COLS=['p4_'+x for x in NAMES]


def log(*args):
    print(*args,flush=True)


def q(v,quantile):
    v=np.asarray(v)
    v=v[np.isfinite(v)]
    return float(np.quantile(v,quantile)) if len(v) else np.nan


def mean(v):
    v=np.asarray(v)
    ok=np.isfinite(v)
    return float(v[ok].mean()) if ok.any() else np.nan


def norm(v):
    return np.sqrt(np.sum(v*v,axis=-1))


def cosine(a,b):
    den=norm(a)*norm(b)
    return np.divide(np.sum(a*b,axis=-1),den,out=np.full(len(a),np.nan),where=den>EPS).clip(-1,1)


def unit(a):
    n=norm(a)
    return np.divide(a,n[:,None],out=np.full_like(a,np.nan),where=n[:,None]>EPS)


def capped_weights(t):
    w=np.zeros(len(t),dtype=float)
    if len(t)>1:
        z=.5*np.minimum(np.diff(t),STEP)
        w[:-1]+=z;w[1:]+=z
    elif len(t):
        w[0]=1
    return w


def weighted_quantile(v,w,quantile):
    ok=np.isfinite(v)&np.isfinite(w)&(w>0)
    if not ok.any():return np.nan
    v,w=v[ok],w[ok]
    ix=np.argsort(v,kind='stable');v,w=v[ix],w[ix]
    return float(np.interp(quantile*w.sum(),np.cumsum(w)-.5*w,v,left=v[0],right=v[-1]))


def windows(valid,lag):
    if len(valid)<=lag:return np.zeros(0,dtype=bool)
    bad=np.r_[0,np.cumsum(~valid)]
    return bad[lag+1:]-bad[:-(lag+1)]==0


def grid_values(t,values):
    tt=t-t[0]
    grid=np.arange(0,tt[-1]+1e-6,STEP)
    right=np.minimum(np.searchsorted(tt,grid),len(tt)-1)
    left=np.maximum(0,right-1)
    span=tt[right]-tt[left]
    exact=tt[right]==grid
    allow=exact|((right>0)&(span>0)&(span<=MAX_GAP))
    frac=np.divide(grid-tt[left],span,out=np.zeros(len(grid)),where=span>0)
    out=values[left]+frac[:,None]*(values[right]-values[left])
    out[exact]=values[right[exact]]
    out[~allow]=np.nan
    return grid,out


def polar(speed,degrees):
    degrees=np.asarray(degrees,dtype=float)
    speed=np.asarray(speed,dtype=float)
    valid=np.isfinite(speed)&(speed>=0)&np.isfinite(degrees)&(degrees>=0)&(degrees<360)
    rad=np.deg2rad(degrees)
    v=np.column_stack([speed*np.sin(rad),speed*np.cos(rad)])
    v[~valid]=np.nan
    return v


def physical(t,pos,reported,heading,current,sog):
    f={n:np.nan for n in NAMES}
    t=np.asarray(t,dtype=float)
    if len(t)<3:return np.full(64,np.nan,dtype=np.float32)
    dt=np.diff(t)
    cruise=weighted_quantile(sog,capped_weights(t),.9)
    valid_diff=(dt>0)&(dt<=MAX_GAP)
    jitter=q(np.abs(np.diff(sog))[valid_diff],.5)/.954
    if not np.isfinite(jitter):jitter=0.
    if not np.isfinite(cruise):return np.full(64,np.nan,dtype=np.float32)
    scale=max(float(np.hypot(cruise,jitter)),EPS)
    f['reported_jitter_rel']=jitter/scale
    total=t[2:]-t[:-2]
    frac=np.divide(t[1:-1]-t[:-2],total,out=np.zeros(len(total)),where=total>0)
    expected=pos[:-2]+frac[:,None]*(pos[2:]-pos[:-2])
    innovation=norm(pos[1:-1]-expected)
    good=valid_diff[:-1]&valid_diff[1:]
    noise=q(innovation[good],.25)
    if not np.isfinite(noise):noise=0.
    f['position_noise_cruise30_rel']=noise/(scale*1.852*.5)
    grid,values=grid_values(t,np.column_stack([pos,reported,heading,current]))
    p,r,h,c=values[:,:2],values[:,2:4],values[:,4:6],values[:,6:8]
    n=len(grid)
    valid_p=np.isfinite(p).all(1)
    valid_r=np.isfinite(r).all(1)
    geom={};errs={}
    for lag,name in [(1,'30m'),(2,'60m'),(4,'120m')]:
        v=np.full((n,2),np.nan)
        fb=np.full((n,2),np.nan)
        vb=np.full((n,2),np.nan)
        if n>2*lag:
            ok=windows(valid_p,2*lag)
            centres=np.arange(lag,n-lag)[ok]
            hours=lag*STEP/3600
            fb[centres]=(p[centres+lag]-p[centres])/(hours*1.852)
            vb[centres]=(p[centres]-p[centres-lag])/(hours*1.852)
            v[centres]=.5*(fb[centres]+vb[centres])
        geom[lag]=v
        s=norm(v);rs=norm(r)
        error=v-r
        e=norm(error)/scale
        errs[lag]=e
        f[name+'_geom_speed_rel_median']=q(s/scale,.5)
        f[name+'_speed_ratio_median']=q(s/np.maximum(rs,jitter+.05*scale),.5)
        f[name+'_vector_error_rel_mean']=mean(e)
        f[name+'_vector_error_rel_q90']=q(e,.9)
        ru=unit(r)
        along=np.sum(error*ru,1)/scale
        cross=(error[:,0]*ru[:,1]-error[:,1]*ru[:,0])/scale
        f[name+'_cross_error_rel_mean']=mean(abs(cross))
        f[name+'_along_error_rel_mean']=mean(abs(along))
        f[name+'_course_alignment_mean']=mean(cosine(v,r))
        f[name+'_coverage_share']=float(np.isfinite(e).mean())
        f[name+'_forward_backward_error_rel']=mean(norm(fb-vb)/scale)
        f[name+'_forward_backward_alignment']=mean(cosine(fb,vb))
        f[name+'_forward_backward_speed_asymmetry']=mean(abs(norm(fb)-norm(vb))/np.maximum(norm(fb)+norm(vb),.05*scale))
        # Line integral of reported velocity, evaluated against real displacement.
        if n>lag:
            valid=windows(valid_p&valid_r,lag)
            trapezoid=.5*(r[:-1]+r[1:])*1.852*(STEP/3600)
            integral=np.vstack([np.zeros(2),np.cumsum(np.nan_to_num(trapezoid,nan=0),axis=0)])
            rd=integral[lag:]-integral[:-lag]
            observed=p[lag:]-p[:-lag]
            delta=observed-rd
            denom=scale*1.852*(lag*STEP/3600)+noise
            ie=norm(delta)/max(denom,EPS)
            ie[~valid]=np.nan
            ialong=np.sum(delta*unit(rd),1)/max(denom,EPS)
            ialong[~valid]=np.nan
            f[name+'_integral_error_rel_mean']=mean(ie)
            f[name+'_integral_error_rel_q90']=q(ie,.9)
            f[name+'_integral_signed_along_mean']=mean(ialong)
    fine,coarse=geom[1],geom[4]
    both=np.isfinite(fine).all(1)&np.isfinite(coarse).all(1)&valid_r
    f['geom_vector_30_120_disagreement_rel']=mean(norm(fine[both]-coarse[both])/scale)
    f['geom_direction_30_120_alignment']=mean(cosine(fine[both],coarse[both]))
    ef,ec=mean(errs[1][both]),mean(errs[4][both])
    f['error_decay_30to120_ratio']=ec/max(ef,EPS) if np.isfinite(ef) else np.nan
    sf,sc=mean(norm(fine[both])),mean(norm(coarse[both]))
    f['geom_speed_decay_30to120_ratio']=sc/max(sf,EPS) if np.isfinite(sf) else np.nan
    v=geom[2]
    # Compare telemetry phase lag on exactly the same supported times for all lags.
    if n>=7:
        centres=np.arange(2,n-2)
        shifts=[0,-1,1,-2,2]
        report_shift=[r[centres+shift] for shift in shifts]
        common=np.isfinite(v[centres]).all(1)
        for rr in report_shift:common&=np.isfinite(rr).all(1)
        if common.any():
            loss=np.array([mean(norm(v[centres][common]-rr[common])/scale) for rr in report_shift])
            win=int(np.argmin(loss))
            f['best_telemetry_lag_h']=shifts[win]*STEP/3600
            f['telemetry_lag_gain_rel']=(loss[0]-loss[win])/max(loss[0],EPS)
            f['zero_lag_vector_error_rel']=float(loss[0]);f['best_lag_vector_error_rel']=float(loss[win])
        head_shift=[h[centres+shift] for shift in shifts]
        hc=np.isfinite(v[centres]).all(1)
        for hh in head_shift:hc&=np.isfinite(hh).all(1)&(norm(hh)>EPS)
        if hc.any():
            align=np.array([mean(cosine(v[centres][hc],hh[hc])) for hh in head_shift])
            f['heading_lag_gain']=float(np.max(align)-align[0])
    residual=v-c
    cr=norm(residual)/scale
    f['current_residual_rel_mean']=mean(cr)
    f['current_residual_rel_q90']=q(cr,.9)
    f['current_alignment_mean']=mean(cosine(v,c))
    f['heading_current_residual_alignment']=mean(cosine(residual,h))
    gh=cosine(v,h);gr=cosine(v,r)
    f['heading_geom_alignment']=mean(gh)
    f['heading_vs_course_geom_advantage']=mean(gh-gr)
    if n>2:
        anticipation=cosine(h[1:-1],v[2:])-cosine(h[1:-1],v[:-2])
        f['heading_anticipation_bias']=mean(anticipation)
    e=errs[2]
    valid=np.isfinite(e)
    if valid.any():
        med=q(e,.5);mad=q(abs(e[valid]-med),.5)
        high=valid&(e>med+max(3*mad,.05))
        f['error60_high_time_share']=float(high.sum()/valid.sum())
        edges=np.diff(np.r_[False,high,False].astype(np.int8))
        lengths=np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)
        f['error60_longest_high_share']=float(lengths.max()/valid.sum()) if len(lengths) else 0.
        smooth=[]
        if n>=4:
            win=np.lib.stride_tricks.sliding_window_view(e,4)
            ok=np.isfinite(win).all(1)
            if ok.any():smooth=win[ok].mean(1)
        em=mean(e)
        f['error60_burst_peak_ratio']=float(np.max(smooth)/(em+jitter/scale*.1+EPS)) if len(smooth) else np.nan
        mid=n//2
        f['error60_half_contrast']=abs(mean(e[:mid])-mean(e[mid:]))/(em+jitter/scale+EPS)
    result=np.array([f[name] for name in NAMES],dtype=np.float32)
    result[~np.isfinite(result)]=np.nan
    return result


def frame_features(p):
    ids=p['ship_id'].to_numpy()
    cuts=np.flatnonzero(np.r_[True,ids[1:]!=ids[:-1],True])
    arrays={c:p[c].to_numpy() for c in READ if c!='ship_id'}
    result=np.empty((len(cuts)-1,64),dtype=np.float32)
    names=[]
    for i,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
        z={c:v[a:b].astype(float,copy=False) for c,v in arrays.items()}
        lat,lon=z['lat'],z['lon']
        x=(lon-np.nanmean(lon))*111.320*np.cos(np.deg2rad(np.nanmean(lat)))
        y=(lat-np.nanmean(lat))*110.574
        sog=z['sog'].copy();sog[(sog<0)|~np.isfinite(sog)]=np.nan
        reported=polar(sog,z['cog'])
        heading=polar(np.ones(len(sog)),z['heading'])
        current=polar(z['current_speed'],z['current_dir'])
        result[i]=physical(z['ts'],np.column_stack([x,y]),reported,heading,current,sog)
        names.append(str(ids[a]))
    return pd.DataFrame(result,index=pd.Index(names,name='ship_id'),columns=COLS)


def source_chunks(path):
    pf=pq.ParquetFile(path);carry=None;offset=0
    for j in range(pf.metadata.num_row_groups):
        table=pf.read_row_group(j,columns=READ)
        p=pl.from_arrow(table).with_columns(pl.Series('__source_row_index',np.arange(offset,offset+len(table),dtype=np.uint64)))
        offset+=len(table)
        if carry is not None:p=pl.concat([carry,p])
        last=p['ship_id'][-1]
        carry=p.filter(pl.col('ship_id')==last)
        p=p.filter(pl.col('ship_id')!=last)
        if len(p):yield p.unique(['ship_id','ts'],keep='first',maintain_order=True).sort(['ship_id','ts'])
    if carry is not None and len(carry):yield carry.unique(['ship_id','ts'],keep='first',maintain_order=True).sort(['ship_id','ts'])


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def self_check():
    t=np.arange(0,14*3600+1,600,dtype=float)
    speed=4+np.sin(t/2500)+.5*np.cos(t/1100)
    angle=30+t/200
    reported=polar(speed,angle%360)
    dt=np.diff(t)/3600
    pos=np.vstack([np.zeros(2),np.cumsum(.5*(reported[:-1]+reported[1:])*dt[:,None]*1.852,axis=0)])
    pos+=np.random.default_rng(764).normal(0,.008,pos.shape)
    heading=polar(np.ones(len(t)),(angle+5)%360)
    current=polar(np.full(len(t),.4),np.full(len(t),120.))
    a=physical(t,pos,reported,heading,current,speed)
    theta=.731
    rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])@np.diag([-1.,1.])
    scale=.84
    b=physical(t+987654,pos@rot.T*scale,reported@rot.T*scale,heading@rot.T,current@rot.T*scale,speed*scale)
    assert np.allclose(a,b,equal_nan=True,rtol=3e-5,atol=3e-5),[(NAMES[i],a[i],b[i]) for i in np.flatnonzero(~np.isclose(a,b,equal_nan=True,rtol=3e-5,atol=3e-5))]
    grid,values=grid_values(np.array([0.,600.,7200.,7800.]),np.ones((4,2)))
    assert np.isnan(values[(grid>600)&(grid<7200)]).all()
    return {'rotation_reflection_uniform_position_speed_current_scale_time_origin':True,'no_interpolation_across_long_gap':True,'features':64}


def split_frame(p):
    ids=p['ship_id'].to_numpy()
    cuts=np.flatnonzero(np.r_[True,ids[1:]!=ids[:-1]])
    if len(cuts)<2:return [p]
    mid=int(cuts[len(cuts)//2])
    return [p.slice(0,mid),p.slice(mid)]


def main(data,workers=2):
    start=time.time()
    checks=self_check()
    log('Physical v4 invariant checks passed')
    manifest={'version':'physical_v4_1','source_sha256':digest(Path(__file__)),'feature_columns':COLS,
        'self_checks':checks,'parameters':{'grid_seconds':STEP,'max_interpolation_gap_seconds':MAX_GAP,'baselines_seconds':[1800,3600,7200]},
        'mechanism':'Position-derived multi-baseline velocities and reported-vector line integrals, forward/back coherence, noise-normalized dynamics, current residuals, heading phase, localized mismatch bursts.',
        'scope':'Label-free. No data from other ships or labels enters values. Paired augmentation reselects all physical input columns by exact original source-row indices. No missing current fields are imputed from labels.',
        'datasets':{}}
    selected={}
    for key in ['a','b']:
        path=ROOT/f'artifacts/domain_v3_features/selected_ping_indices_{key}.parquet'
        selected[key]=np.sort(pq.read_table(path,columns=['__source_row_index'])['__source_row_index'].to_numpy())
        manifest.setdefault('augmentation_source_indices',{})[key]={'path':str(path),'sha256':digest(path)}
    writers={};seen={name:set() for name in ['train','test','unlabelled','train_observation_a','train_observation_b']}
    nulls={name:np.zeros(64,dtype=np.int64) for name in seen}
    executor=ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) if workers>1 else None
    for split in ['train','test','unlabelled']:
        source=data/f'{split}_pings.parquet'
        manifest.setdefault('input_sha256',{})[str(source)]=digest(source)
        for chunk,p in enumerate(source_chunks(source)):
            views={split:p}
            if split=='train':
                src=p['__source_row_index'].to_numpy();lo,hi=int(src.min()),int(src.max())
                for key in ['a','b']:
                    indices=selected[key]
                    local=indices[np.searchsorted(indices,lo):np.searchsorted(indices,hi,side='right')]
                    views['train_observation_'+key]=p.filter(pl.col('__source_row_index').is_in(pl.Series(local).implode()))
                    assert len(views['train_observation_'+key])==len(local)
            pending={name:[executor.submit(frame_features,part) for part in split_frame(view)] for name,view in views.items()} if executor else None
            for name,view in views.items():
                features=pd.concat([future.result() for future in pending[name]]) if executor else frame_features(view)
                assert features.index.is_unique and not seen[name].intersection(features.index)
                seen[name].update(features.index)
                nulls[name]+=features.isna().sum().to_numpy()
                table=pa.Table.from_pandas(features,preserve_index=True)
                if name not in writers:
                    writers[name]=pq.ParquetWriter(OUT/f'{name}_features.partial.parquet',table.schema,compression='zstd')
                writers[name].write_table(table)
                log('Physical',name,'chunk',chunk+1,'ships',len(features),'total',len(seen[name]),'elapsed',round(time.time()-start,1))
            del p,views,features,table,pending
            gc.collect()
    if executor:executor.shutdown()
    for writer in writers.values():writer.close()
    expected={'train':25000,'test':15000,'unlabelled':25000,'train_observation_a':25000,'train_observation_b':25000}
    assert seen['train']==seen['train_observation_a']==seen['train_observation_b']
    for name in seen:
        assert len(seen[name])==expected[name]
        final=OUT/f'{name}_features.parquet'
        (OUT/f'{name}_features.partial.parquet').replace(final)
        manifest['datasets'][name]={'rows':len(seen[name]),'features':64,'output_sha256':digest(final),
            'null_fraction':dict(zip(COLS,(nulls[name]/len(seen[name])).tolist()))}
    manifest['runtime_seconds']=time.time()-start
    manifest['worker_processes']=workers
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (OUT/'feature_definitions.json').write_text(json.dumps({'columns':COLS,'prefix':'p4_','reported_jitter':'Median absolute SOG step divided by .954 over <=45min source gaps.',
        'position_noise':'Lower-quartile actual-point innovation against adjacent-time linear position prediction.',
        'speed_scale':'hypot(capped-time-weighted per-ship reported speed p90, reported jitter).',
        'geometry':'Locally metric east/north; only norms, dot products, unsigned cross magnitude and temporal contrasts are exported.',
        'coverage':'Coarse centered velocity requires all 30min grid positions in the full baseline support to be finite.',
        'time_weighting':'Every supported regular-grid cell has equal duration. Original irregular pings receive capped-time weights for cruise estimation.',
        'lag':'Reported-vector lag comparison uses identical common support across candidate shifts 0,+/-30,+/-60min; ties prefer zero.',
        'missing':'NaN indicates insufficient observed support, absent heading/current or undefined direction. Do not silently fill by sea.'},indent=2))
    log('DONE Physical v4',round(time.time()-start,1),'seconds')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    main(args.data,args.workers)
