"""Two reproducible label-free target-reception observation variants of AS tracks.

Fits only on unlabelled BB timestamps and covariates. Selects actual AS pings by
nearest-observation renewal sampling; it never interpolates or perturbs a value.
Uses Arindam's supplied 160-column track helpers with global RSSI calibration.
"""
import argparse
import gc
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('POLARS_MAX_THREADS','4')
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'artifacts/domain_v3_features'
OUT.mkdir(parents=True,exist_ok=True)
SEEDS = {'a':20261211,'b':20261212}
SCALE = .65
MIN_POOL = 1000
PERSIST = ['ship_id','ts','lat','lon','sog','cog','nav_status','dist_shore_km','is_night','receiver','heading']


def log(*values):
    print(*values,flush=True)


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def groups(values):
    starts=np.flatnonzero(np.r_[True,values[1:]!=values[:-1]])
    return zip(starts,np.r_[starts[1:],len(values)])


def source_chunks(path,columns=None):
    """Input file is ship-sorted; retain boundary ships whole and attach raw indices."""
    pf=pq.ParquetFile(path)
    carry=None
    offset=0
    previous_last=None
    for row_group in range(pf.metadata.num_row_groups):
        arrow=pf.read_row_group(row_group,columns=columns)
        frame=pl.from_arrow(arrow).with_columns(pl.Series('__source_row_index',np.arange(offset,offset+arrow.num_rows,dtype=np.uint64)))
        offset+=arrow.num_rows
        if carry is not None:
            frame=pl.concat([carry,frame],how='vertical')
        first,last=frame['ship_id'][0],frame['ship_id'][-1]
        assert previous_last is None or first>=previous_last,'Source file must be sorted by ship_id.'
        carry=frame.filter(pl.col('ship_id')==last)
        complete=frame.filter(pl.col('ship_id')!=last)
        previous_last=last
        if len(complete):
            yield complete
    if carry is not None and len(carry):
        yield carry


def deduplicate(frame):
    return frame.group_by(['ship_id','ts']).agg(pl.all().first(),pl.len().alias('dup_count')).sort(['ship_id','ts'])


def shore_code(values):
    return np.where(values<20,0,np.where(values<100,1,2)).astype(np.int8)


def fit_pools(data,vessels):
    cols=['ship_id','ts','receiver','dist_shore_km']
    u=pl.read_parquet(data/'unlabelled_pings.parquet',columns=cols)
    u=u.group_by(['ship_id','ts']).agg(pl.all().first()).sort(['ship_id','ts'])
    u=u.join(vessels.select('ship_id','vessel_type'),on='ship_id',how='left').sort(['ship_id','ts'])
    s=pl.col
    q=u.with_columns(
        dt=s('ts').diff().over('ship_id'),
        pool_receiver=s('receiver').shift().over('ship_id'),
        pool_shore=s('dist_shore_km').shift().over('ship_id'))
    q=q.filter(s('dt')>0)
    dt=q['dt'].to_numpy().astype(np.float64)
    vt=q['vessel_type'].to_numpy()
    receiver=q['pool_receiver'].to_numpy()
    shore=shore_code(q['pool_shore'].to_numpy())
    pools={('global',):dt}
    pool_stats={}
    for t in sorted(set(vt)):
        for r in ['S','T']:
            for b in range(3):
                mask=(vt==t)&(receiver==r)&(shore==b)
                if mask.sum()>=MIN_POOL:
                    key=(str(t),r,int(b))
                    pools[key]=dt[mask]
                    pool_stats['|'.join(map(str,key))]={'intervals':int(mask.sum()),'mean_seconds':float(dt[mask].mean())}
    for r in ['S','T']:
        for b in range(3):
            mask=(receiver==r)&(shore==b)
            if mask.sum()>=MIN_POOL:
                key=('any_type',r,int(b))
                pools[key]=dt[mask]
                pool_stats['|'.join(map(str,key))]={'intervals':int(mask.sum()),'mean_seconds':float(dt[mask].mean())}
    u_summary=summary_from_pings(u)
    log('Fitted BB interval pools',len(pools),'from',len(dt),'positive intervals')
    del u,q,vt,receiver,shore
    gc.collect()
    return pools,pool_stats,u_summary


def summary_from_pings(p):
    g=p.group_by('ship_id').agg(pl.len().alias('n'),(pl.col('ts').max()-pl.col('ts').min()).alias('duration'))
    d=p.select(pl.col('ts').diff().over('ship_id').alias('dt'))['dt'].drop_nulls().to_numpy()
    d=d[d>0]
    return summarize(d,g['n'].to_numpy(),g['duration'].to_numpy(),float((p['receiver']=='T').mean()))


def summarize(d,n,duration,terr):
    return {'ships':int(len(n)),'pings':int(np.sum(n)),'positive_intervals':int(len(d)),
        'dt_seconds':{str(q):float(np.quantile(d,q)) for q in [.1,.5,.9,.95,.99]},
        'dt_mean_seconds':float(np.mean(d)),
        'gap_share_gt_1h':float(np.mean(d>3600)),'gap_share_gt_2h':float(np.mean(d>7200)),
        'gap_share_gt_4h':float(np.mean(d>14400)),'gap_share_gt_8h':float(np.mean(d>28800)),
        'messages_per_ship_mean':float(np.mean(n)),'messages_per_ship_median':float(np.median(n)),
        'duration_hours_mean':float(np.mean(duration)/3600),'duration_hours_median':float(np.median(duration)/3600),
        'terrestrial_share':terr}


def choose_indices(p,pools,vt_lookup,rng):
    ship=p['ship_id'].to_numpy()
    ts=p['ts'].to_numpy()
    recv=p['receiver'].to_numpy()
    shore=p['dist_shore_km'].to_numpy()
    indices=[]
    rows=[]
    pool_means={key:float(values.mean()) for key,values in pools.items()}
    for a,b in groups(ship):
        t=ts[a:b]
        r='T' if np.mean(recv[a:b]=='T')>=.5 else 'S'
        sb=int(shore_code(np.array([np.nanmedian(shore[a:b])]))[0])
        key=(vt_lookup[str(ship[a])],r,sb)
        if key not in pools:
            key=('any_type',r,sb)
        if key not in pools:
            key=('global',)
        pool=pools[key]
        if len(t)<3:
            picked=np.arange(len(t))
        else:
            ndraw=int((t[-1]-t[0])/(pool_means[key]*SCALE)*3)+32
            d=rng.choice(pool,size=ndraw)*SCALE
            phase=rng.uniform(0,1)*d[0]
            tt=t[0]+phase+np.cumsum(d)-d[0]
            while tt[-1]<t[-1]:
                more=rng.choice(pool,size=max(32,ndraw))*SCALE
                tt=np.r_[tt,tt[-1]+np.cumsum(more)]
            tt=tt[tt<=t[-1]]
            j=np.clip(np.searchsorted(t,tt),1,len(t)-1)
            picked=np.unique(np.where(tt-t[j-1]<=t[j]-tt,j-1,j))
            if len(picked)<3:
                picked=np.unique(np.r_[0,picked,len(t)-1])
        indices.append(a+picked)
        rows.append({'ship_id':str(ship[a]),'source_n':len(t),'selected_n':len(picked),
            'source_duration':int(t[-1]-t[0]),'selected_duration':int(t[picked[-1]]-t[picked[0]]),
            'pool_key':'|'.join(map(str,key))})
    return np.concatenate(indices),rows


def append_arrow(writers,name,table,path,schema=None):
    if schema is not None:
        table=table.select(schema.names).cast(schema)
    if name not in writers:
        writers[name]=pq.ParquetWriter(path,table.schema,compression='zstd')
    writers[name].write_table(table)


def rssicalibration(bin_parts,rssi_parts):
    bins=np.concatenate(bin_parts)
    rssi=np.concatenate(rssi_parts)
    f=pl.DataFrame({'key':bins,'rssi':rssi}).with_columns(pl.col('rssi').fill_nan(None))
    z=f.group_by('key').agg(pl.col('rssi').median().alias('rssi_ref'),pl.col('rssi').std().alias('rssi_sd'))
    return z.with_columns(
        pl.when(pl.col('key')>=81).then(pl.lit('T')).otherwise(pl.lit('S')).alias('receiver'),
        (pl.col('key')%81).cast(pl.Float64).alias('ds_bin')).drop('key')


def prepare_features(p,vessels,track,rssi_ref):
    c=pl.col
    lat_r=c('lat')*np.pi/180
    h=pl.when(c('heading')==511).then(None).otherwise(c('heading').cast(pl.Float64))
    p=p.with_columns(
        region=pl.lit('AS'),x_km=-(c('lon')-72.981)*111.320*lat_r.cos(),y_km=c('lat')*110.574,
        cog_m=(360-c('cog'))%360,heading_m=(360-h)%360,current_dir_m=(360-c('current_dir'))%360,
        rot_v=pl.when(c('rot')==-128).then(None).otherwise(c('rot').cast(pl.Float64)),
        spd_f=pl.lit(1.0),sog_n=c('sog'))
    p=p.join(vessels.select('ship_id','length_m'),on='ship_id',how='left').with_columns(
        dims=c('dim_bow')+c('dim_stern'),len_ref=c('length_m')).sort(['ship_id','ts'])
    p=track.add_geo_columns(p,'AS')
    p=track.licence_coverage(p,'AS')
    p=p.with_columns(ds_bin=(c('dist_shore_km')/10).floor().clip(0,80)).join(rssi_ref,on=['receiver','ds_bin'],how='left')
    p=p.with_columns(rssi_res=(c('rssi')-c('rssi_ref'))/c('rssi_sd').clip(.5,None)).sort(['ship_id','ts'])
    p=track.step_columns(p)
    return track.aggregate(p).with_columns(split=pl.lit('train'),region=pl.lit('AS'))


def main(data,bundle):
    started=time.time()
    helper_dir=bundle/'code/src/feature_engineering'
    sys.path.insert(0,str(helper_dir))
    common=importlib.import_module('common')
    track=importlib.import_module('track_features')
    common.DATA=str(data)
    common.FEAT=str(OUT)
    track.DATA=str(data)
    track.FEAT=str(OUT)
    schema=pq.read_schema(bundle/'features/track_v1_train.parquet')
    assert len(schema)==160
    template_ids=set(pq.read_table(bundle/'features/track_v1_train.parquet',columns=['ship_id'])['ship_id'].to_pylist())
    vessels=pl.read_csv(data/'vessels.csv')
    vt_lookup=dict(zip(vessels['ship_id'].to_list(),vessels['vessel_type'].to_list()))
    pools,pool_stats,bb_summary=fit_pools(data,vessels)
    generators={key:np.random.default_rng(seed) for key,seed in SEEDS.items()}
    writers={}
    profiles={key:[] for key in SEEDS}
    dt_parts={key:[] for key in ['source',*SEEDS]}
    n_parts={key:[] for key in ['source',*SEEDS]}
    dur_parts={key:[] for key in ['source',*SEEDS]}
    terr_counts={key:[0,0] for key in ['source',*SEEDS]}
    rssi_bins={key:[] for key in SEEDS}
    rssi_values={key:[] for key in SEEDS}
    selection_cols=['ship_id','ts','receiver','dist_shore_km','rssi',*PERSIST[2:]]
    selection_cols=list(dict.fromkeys(selection_cols))
    # Pass 1: select source indices; save compact exact-source pings and global RSSI.
    for i,raw in enumerate(source_chunks(data/'train_pings.parquet',selection_cols)):
        p=deduplicate(raw)
        for key in ['source',*SEEDS]:
            if key=='source':
                selected=p
            else:
                ix,rows=choose_indices(p,pools,vt_lookup,generators[key])
                selected=p[ix]
                profiles[key]+=rows
                manifest=selected.select('ship_id','ts','__source_row_index')
                append_arrow(writers,'indices_'+key,manifest.to_arrow(),OUT/f'selected_ping_indices_{key}.parquet')
                append_arrow(writers,'pings_'+key,selected.select(PERSIST).to_arrow(),OUT/f'train_observation_{key}_pings.parquet')
                bins=(selected['dist_shore_km'].to_numpy()/10).clip(0,80).astype(np.int16)
                bins+=81*(selected['receiver'].to_numpy()=='T').astype(np.int16)
                rssi_bins[key].append(bins)
                rssi_values[key].append(selected['rssi'].to_numpy())
            g=selected.group_by('ship_id').agg(pl.len().alias('n'),(pl.col('ts').max()-pl.col('ts').min()).alias('duration'))
            d=selected.select(pl.col('ts').diff().over('ship_id').alias('dt'))['dt'].drop_nulls().to_numpy()
            dt_parts[key].append(d[d>0])
            n_parts[key].append(g['n'].to_numpy())
            dur_parts[key].append(g['duration'].to_numpy())
            terr_counts[key][0]+=int((selected['receiver']=='T').sum())
            terr_counts[key][1]+=len(selected)
        log('Selection chunk',i+1,'source pings',len(p),'elapsed',round(time.time()-started,1))
        del raw,p,selected
        gc.collect()
    for writer in writers.values():
        writer.close()
    summaries={'unlabelled_bb':bb_summary}
    for key in ['source',*SEEDS]:
        summaries[key]=summarize(np.concatenate(dt_parts[key]),np.concatenate(n_parts[key]),np.concatenate(dur_parts[key]),terr_counts[key][0]/terr_counts[key][1])
    del dt_parts,n_parts,dur_parts
    refs={key:rssicalibration(rssi_bins[key],rssi_values[key]) for key in SEEDS}
    del rssi_bins,rssi_values,pools
    gc.collect()
    for key in SEEDS:
        refs[key].write_parquet(OUT/f'rssi_reference_{key}.parquet')
        pl.DataFrame(profiles[key]).write_parquet(OUT/f'selection_profiles_{key}.parquet')
    selected_indices={key:np.sort(pq.read_table(OUT/f'selected_ping_indices_{key}.parquet',columns=['__source_row_index'])['__source_row_index'].to_numpy()) for key in SEEDS}
    writers={}
    seen={key:set() for key in SEEDS}
    # Pass 2: rich helpers on selected real observations, retaining global references.
    for i,raw in enumerate(source_chunks(data/'train_pings.parquet')):
        p=deduplicate(raw)
        raw_ix=p['__source_row_index'].to_numpy()
        lo,hi=int(raw_ix.min()),int(raw_ix.max())
        for key in SEEDS:
            indices=selected_indices[key]
            local=indices[np.searchsorted(indices,lo):np.searchsorted(indices,hi,side='right')]
            select=p.filter(pl.col('__source_row_index').is_in(pl.Series(local).implode()))
            assert len(select)==len(local)
            features=prepare_features(select,vessels,track,refs[key])
            assert features.columns==schema.names
            ids=set(features['ship_id'].to_list())
            assert not seen[key].intersection(ids)
            seen[key]|=ids
            append_arrow(writers,key,features.to_arrow(),OUT/f'train_observation_{key}.parquet.partial',schema)
            log('Feature chunk',i+1,key,'ships',len(features),'elapsed',round(time.time()-started,1))
            del select,features
            gc.collect()
        del raw,p
        gc.collect()
    for writer in writers.values():
        writer.close()
    for key in SEEDS:
        assert seen[key]==template_ids
        source=OUT/f'train_observation_{key}.parquet.partial'
        target=OUT/f'train_observation_{key}.parquet'
        source.replace(target)
        assert pq.read_schema(target)==schema
    audit={'seeds':SEEDS,'scale':SCALE,'minimum_conditional_pool_intervals':MIN_POOL,
        'operator':'Nearest-source-ping renewal thinning; empirical unlabelled-BB intervals conditioned on vessel_type + track-modal receiver + track-median shore bin [0,20),[20,100),[100,infinity), with receiver/shore then global fallback.',
        'no_labels_used':True,'no_values_perturbed':True,'deliberate_source_gaps':'Preserved because only real AS ping indices may be selected; renewal times in an existing gap map to its edge.',
        'rssi_calibration':'Per-seed global selected-ping receiver/dist-shore-bin median/std; reused unchanged across feature chunks.',
        'side_encounter_caveat':'Only track observations are augmented; side and encounter tables are not recomputed. Restore evidence rules from original complete tracks when root evaluates submissions.',
        'schema_columns':schema.names,'schema_matches_original':True,'summaries':summaries,'conditional_pools':pool_stats,
        'runtime_seconds':time.time()-started,'source_sha256':{str(data/name):digest(data/name) for name in ['train_pings.parquet','unlabelled_pings.parquet','vessels.csv']},
        'helper_sha256':{str(helper_dir/name):digest(helper_dir/name) for name in ['common.py','track_features.py']}}
    (OUT/'observation_audit.json').write_text(json.dumps(audit,indent=2))
    log(json.dumps(summaries,indent=2))
    log('DONE',round(time.time()-started,1),'seconds',OUT)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--bundle',type=Path,required=True)
    args=parser.parse_args()
    main(args.data,args.bundle)
