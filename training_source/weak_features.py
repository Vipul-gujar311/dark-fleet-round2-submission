"""Label-free add-on features for survey, fishing compliance and offshore loitering.

Outputs are indexed by ship_id and can be joined into another team's pipeline.
All speeds remain in the units provided in the source files.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import polars as pl
from dark_fleet import OUT, polygon_contains, log


def safe_mean(x):
    return float(np.nanmean(x)) if len(x) and np.isfinite(x).any() else np.nan


def motion(ts,lat,lon,sog,cog,shore):
    valid = np.isfinite(sog)
    speed = np.nan_to_num(sog,nan=np.nanmedian(sog) if valid.any() else 0)
    course = np.nan_to_num(cog,nan=0)
    dt = np.diff(ts)
    good = (dt>0) & (dt<3600)
    turn = (np.diff(course)+180)%360-180
    rad = np.deg2rad(course)
    f = {}
    for k in [1,2,4]:
        f[f'course_harmonic_{k}'] = abs(np.mean(np.exp(1j*k*rad)))
    f['axial_vs_directional'] = f['course_harmonic_2']-f['course_harmonic_1']
    for angle in [10,30,60,120,150]:
        f[f'turn_above_{angle}'] = safe_mean(np.abs(turn[good])>angle)
    f['signed_turn_sum'] = abs(np.sum(turn[good]))/360
    f['turn_cancellation'] = abs(np.sum(turn[good]))/(np.sum(abs(turn[good]))+1)
    f['turn_per_hour'] = np.sum(abs(turn[good]))/(np.sum(dt[good])/3600+1)
    q = np.quantile(speed,[.1,.25,.5,.75,.9,.95])
    cruise = max(q[-1],.3)
    for name,val in zip(['q10','q25','q50','q75','q90'],q[:-1]):
        f['relative_speed_'+name] = val/cruise
    f['relative_speed_std'] = np.std(speed)/cruise
    f['relative_speed_step'] = safe_mean(abs(np.diff(speed)[good]))/cruise
    f['stop_go_fraction'] = safe_mean((speed[:-1]<.25*cruise)!=(speed[1:]<.25*cruise))
    for lag in [1,3,6,12]:
        f[f'speed_autocorr_{lag}'] = np.corrcoef(speed[:-lag],speed[lag:])[0,1] if len(speed)>lag+4 and np.std(speed[:-lag])>.01 and np.std(speed[lag:])>.01 else 0
    straight = good & (abs(turn)<10) & (speed[1:]>.4*cruise)
    edges = np.flatnonzero(np.r_[True,straight[1:]!=straight[:-1],True]) if len(straight) else np.array([0])
    legs = [np.sum(dt[a:b]) for a,b in zip(edges[:-1],edges[1:]) if straight[a]]
    f['straight_legs_count'] = len(legs)
    f['straight_legs_longest_hours'] = max(legs,default=0)/3600
    f['straight_legs_median_hours'] = np.median(legs)/3600 if legs else 0
    f['straight_time_fraction'] = np.sum(dt[straight])/(np.sum(dt[good])+1)
    f['reversal_count'] = np.sum(good & (abs(turn)>150))
    f['right_angle_count'] = np.sum(good & (abs(abs(turn)-90)<20))
    x = (lon-np.mean(lon))*111.195*np.cos(np.deg2rad(np.mean(lat)))
    yy = (lat-np.mean(lat))*111.195
    coords = np.column_stack([x,yy])
    if len(coords)>3 and np.isfinite(coords).all():
        eig,vec = np.linalg.eigh(np.cov(coords.T))
        f['pca_minor_major'] = max(0,eig[0])/(max(0,eig[1])+.001)
        projected = coords@vec
        f['cross_axis_reversals'] = safe_mean(np.diff(projected[:,0])[:-1]*np.diff(projected[:,0])[1:]<0)
        f['major_axis_reversals'] = safe_mean(np.diff(projected[:,1])[:-1]*np.diff(projected[:,1])[1:]<0)
        displacement = np.linalg.norm(coords[-1]-coords[0])
        path = np.linalg.norm(np.diff(coords,axis=0),axis=1).sum()
        f['path_displacement_ratio'] = min(1000,path/(displacement+.01))
        f['radius_cruise_hours'] = np.sqrt(np.mean(x*x+yy*yy))/(cruise*1.852)
        f['net_cruise_hours'] = displacement/(cruise*1.852)
    slow = speed<1.5
    offshore = shore>40
    f['slow_offshore_share'] = safe_mean(slow & offshore)
    f['offshore_given_slow'] = safe_mean(offshore[slow])
    f['slow_given_offshore'] = safe_mean(slow[offshore])
    for threshold in [20,60,100]:
        f[f'slow_beyond_{threshold}km'] = safe_mean(slow & (shore>threshold))
    return f


def build(data,split):
    output = OUT/f'{split}_weak_features.parquet'
    if output.exists():
        return
    log('Weak-class features',split)
    cols = ['ship_id','ts','lat','lon','sog','cog','nav_status','dist_shore_km','is_night']
    p = pl.read_parquet(data/f'{split}_pings.parquet',columns=cols).unique(['ship_id','ts']).sort(['ship_id','ts'])
    p = p.with_columns(pl.col(pl.Float64).cast(pl.Float32))
    pp = p.to_pandas()
    changes = np.flatnonzero(np.r_[True,pp.ship_id.to_numpy()[1:]!=pp.ship_id.to_numpy()[:-1],True])
    rows = []
    arrays = [pp[c].to_numpy() for c in ['ts','lat','lon','sog','cog','dist_shore_km']]
    for a,b in zip(changes[:-1],changes[1:]):
        f = motion(*(v[a:b] for v in arrays))
        f['ship_id'] = pp.ship_id.iloc[a]
        rows.append(f)
    result = pd.DataFrame(rows).set_index('ship_id')
    del pp,arrays,rows
    zone = np.zeros(len(p),dtype=bool)
    for _,z in pd.read_csv(data/'protected_zones.csv').groupby('zone_id'):
        z = z.sort_values('vertex')
        zone |= polygon_contains(p['lon'].to_numpy(),p['lat'].to_numpy(),z.lon.to_numpy(),z.lat.to_numpy())
    sectors = np.full(len(p),'',dtype=object)
    for r in pd.read_csv(data/'sectors.csv').itertuples():
        mask = (p['lat'].to_numpy()>=r.lat_min)&(p['lat'].to_numpy()<r.lat_max)&(p['lon'].to_numpy()>=r.lon_min)&(p['lon'].to_numpy()<r.lon_max)
        sectors[mask] = r.sector_id
    p = p.with_columns(pl.Series('sector_id',sectors),pl.Series('in_zone',zone),
        ((pl.col('sog')>=1.5)&(pl.col('sog')<=6)).alias('fishing_speed'))
    lic = pl.read_csv(data/'licences.csv').with_columns(
        pl.col('valid_from').str.to_date().cast(pl.Datetime('us')).dt.epoch('s').alias('start'),
        (pl.col('valid_to').str.to_date().cast(pl.Datetime('us')).dt.epoch('s')+86400).alias('end'))
    checks = p.select('ship_id','ts','sector_id').join(lic,on=['ship_id','sector_id'],how='left').with_columns(
        ((pl.col('ts')>=pl.col('start'))&(pl.col('ts')<pl.col('end'))).fill_null(False).alias('valid'))
    checks = checks.group_by(['ship_id','ts']).agg(*[
        (pl.col('valid')&(pl.col('gear')==gear)).fill_null(False).max().alias('valid_'+gear) for gear in ['trawl','longline','purse_seine']])
    p = p.join(checks,on=['ship_id','ts'],how='left')
    fish = pl.col('fishing_speed')
    aggs = [
        pl.col('in_zone').filter(fish).mean().alias('zone_given_fishing_speed'),
        pl.col('in_zone').filter(pl.col('nav_status')==7).mean().alias('zone_given_fishing_status'),
        pl.col('fishing_speed').filter(pl.col('in_zone')).mean().alias('fishing_given_zone'),
        pl.col('is_night').filter(fish).mean().alias('night_given_fishing_speed'),
        pl.col('dist_shore_km').filter(fish).mean().alias('shore_given_fishing_speed'),
        (pl.col('in_zone')&fish&(pl.col('is_night')==1)).mean().alias('night_fishing_zone_share')]
    for gear in ['trawl','longline','purse_seine']:
        aggs += [pl.col('valid_'+gear).filter(fish).mean().alias('licence_'+gear+'_given_fishing_speed'),
                 pl.col('valid_'+gear).filter(pl.col('nav_status')==7).mean().alias('licence_'+gear+'_given_fishing_status')]
    result = result.join(p.group_by('ship_id').agg(aggs).to_pandas().set_index('ship_id'))
    result = result.add_prefix('weak_').replace([np.inf,-np.inf],np.nan)
    result.to_parquet(output)
    log('Saved weak features',split,result.shape)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    args = parser.parse_args()
    for split in ['train','test']:
        build(args.data,split)
