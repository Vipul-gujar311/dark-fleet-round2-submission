"""Label-free nearest-counterpart vessel type features."""
import argparse
import gc
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from dark_fleet import OUT, log


def extra_interactions(data, splits, name):
    dest = OUT/f'{name}_counterparts.parquet'
    if dest.exists():
        return
    p = pd.concat([pd.read_parquet(OUT/f'{s}_positions.parquet') for s in splits], ignore_index=True)
    v = pd.read_csv(data/'vessels.csv').set_index('ship_id')
    types = ['fishing','cargo','tanker','research','reefer','bunker','tug']
    type_ids = pd.Categorical(p.ship_id.map(v.vessel_type), categories=types).codes
    ids,names = pd.factorize(p.ship_id,sort=True)
    lat,lon = np.deg2rad(p.lat.to_numpy()),np.deg2rad(p.lon.to_numpy())
    xyz = np.column_stack([6371*np.cos(lat)*np.cos(lon),6371*np.cos(lat)*np.sin(lon),6371*np.sin(lat),(p.ts.to_numpy()-p.ts.min())/900])
    tree = cKDTree(xyz)
    vals = np.full((len(p),len(types)),100,dtype=np.float32)
    partner = np.full(len(p),-1,dtype=np.int32)
    for start in range(0,len(p),100000):
        end = min(len(p),start+100000)
        dd,ii = tree.query(xyz[start:end],k=16,workers=3)
        tt = np.abs(p.ts.to_numpy()[ii]-p.ts.to_numpy()[start:end,None])
        spatial = np.sqrt(np.maximum(0,dd**2-(tt/900)**2))
        valid = (ids[ii]!=ids[start:end,None]) & (tt<=2100)
        spatial[~valid] = np.inf
        for k in range(len(types)):
            dst = np.where(type_ids[ii]==k,spatial,np.inf).min(1)
            vals[start:end,k] = np.minimum(dst,100)
        j = spatial.argmin(1)
        nearest = spatial[np.arange(end-start),j]
        partner[start:end] = np.where(nearest<2,ids[ii[np.arange(end-start),j]],-1)
    z = pd.DataFrame({'ship_id':p.ship_id})
    for k,t in enumerate(types):
        z[f'near_{t}_2km'] = (vals[:,k]<2).astype(np.float32)
        z[f'near_{t}_min'] = vals[:,k]
    feats = z.groupby('ship_id').agg({c:('min' if c.endswith('_min') else 'mean') for c in z if c!='ship_id'})
    counts = pd.DataFrame({'ship_id':p.ship_id,'partner':partner})
    sizes = counts.groupby('ship_id').size()
    close = counts[counts.partner>=0].groupby(['ship_id','partner']).size()
    feats['same_partner_fraction'] = close.groupby(level=0).max()/sizes
    feats['partner_count'] = close.groupby(level=0).size()
    feats.to_parquet(dest)
    log('Counterpart features',name,feats.shape)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    data = parser.parse_args().data
    extra_interactions(data, ['train'], 'train')
    gc.collect()
    extra_interactions(data, ['test', 'unlabelled'], 'target')
