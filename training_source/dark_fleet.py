"""Reproducible, data-only Dark Fleet training. See RUN_REPORT.md for results.

python dark_fleet.py --data PATH --stage features
python dark_fleet.py --data PATH --stage train
"""
import argparse
import gc
import json
import os
from pathlib import Path

os.environ.setdefault('POLARS_MAX_THREADS', '6')
import numpy as np
import pandas as pd
import polars as pl
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts'
OUT.mkdir(exist_ok=True)


def log(*args):
    print(*args, flush=True)


def angular(a, b):
    return ((a - b + 180) % 360 - 180).abs()


def polygon_contains(x, y, vx, vy):
    inside = np.zeros(len(x), dtype=bool)
    j = len(vx) - 1
    for i in range(len(vx)):
        inside ^= ((vy[i] > y) != (vy[j] > y)) & (x < (vx[j] - vx[i]) * (y - vy[i]) / (vy[j] - vy[i] + 1e-20) + vx[i])
        j = i
    return inside


def features(data, split):
    target = OUT / f'{split}_features.parquet'
    if target.exists():
        log('Cached:', target.name)
        return
    log('Reading', split)
    p = pl.read_parquet(data / f'{split}_pings.parquet').unique(['ship_id', 'ts'], maintain_order=True).sort(['ship_id', 'ts'])
    p = p.with_columns(pl.col(pl.Float64).cast(pl.Float32))
    # Coordinates are used to calculate geometry but never directly fed to models.
    lat = np.deg2rad(p['lat'].to_numpy())
    lon = np.deg2rad(p['lon'].to_numpy())
    zone = np.zeros(len(p), dtype=np.int8)
    zones = pd.read_csv(data / 'protected_zones.csv')
    for _, z in zones.groupby('zone_id'):
        z = z.sort_values('vertex')
        zone |= polygon_contains(p['lon'].to_numpy(), p['lat'].to_numpy(), z.lon.to_numpy(), z.lat.to_numpy()).astype(np.int8)
    ports = pd.read_csv(data / 'ports.csv')
    near = np.full(len(p), 1e6, dtype=np.float32)
    anch = near.copy()
    for row in ports.itertuples():
        dst = 6371 * 2 * np.arcsin(np.minimum(1, np.sqrt(np.sin((lat - np.deg2rad(row.lat)) / 2)**2 + np.cos(lat) * np.cos(np.deg2rad(row.lat)) * np.sin((lon - np.deg2rad(row.lon)) / 2)**2)))
        if row.kind == 'offshore_anchorage':
            anch = np.minimum(anch, dst)
        else:
            near = np.minimum(near, dst)
    p = p.with_columns(pl.Series('in_zone', zone), pl.Series('port_km', near), pl.Series('anchorage_km', anch))
    # Sector lookup is geometric, independently in each sea.
    sector = np.full(len(p), '', dtype=object)
    for r in pd.read_csv(data / 'sectors.csv').itertuples():
        mask = (p['lat'].to_numpy() >= r.lat_min) & (p['lat'].to_numpy() < r.lat_max) & (p['lon'].to_numpy() >= r.lon_min) & (p['lon'].to_numpy() < r.lon_max)
        sector[mask] = r.sector_id
    lic = pl.read_csv(data / 'licences.csv').with_columns(
        pl.col('valid_from').str.to_date().cast(pl.Datetime('us')).dt.epoch('s').alias('valid_start'),
        (pl.col('valid_to').str.to_date().cast(pl.Datetime('us')).dt.epoch('s') + 86400).alias('valid_end'))
    checks = p.select('ship_id', 'ts').with_columns(pl.Series('sector_id', sector)).join(lic, on=['ship_id', 'sector_id'], how='left').with_columns(
        ((pl.col('ts') >= pl.col('valid_start')) & (pl.col('ts') < pl.col('valid_end'))).fill_null(False).alias('licensed'))
    checks = checks.group_by(['ship_id', 'ts']).agg(pl.col('licensed').max())
    p = p.join(checks, on=['ship_id', 'ts'], how='left').sort(['ship_id', 'ts'])
    del checks, sector, lat, lon, zone, near, anch
    gc.collect()
    p = p.with_columns(
        pl.col('ts').diff().over('ship_id').alias('dt'),
        pl.col('lat').diff().over('ship_id').alias('dlat'),
        pl.col('lon').diff().over('ship_id').alias('dlon'),
        angular(pl.col('cog'), pl.col('cog').shift().over('ship_id')).alias('turn'),
        pl.col('sog').diff().over('ship_id').abs().alias('speed_change'),
        pl.when(pl.col('heading') < 360).then(angular(pl.col('heading'), pl.col('cog'))).alias('heading_error'),
        angular(pl.col('cog'), pl.col('current_dir')).alias('current_angle'),
        pl.when(pl.col('rot') != -128).then(pl.col('rot').abs()).alias('abs_rot'),
        pl.col('cog').radians().sin().alias('cog_sin'),
        pl.col('cog').radians().cos().alias('cog_cos'),
        pl.col('heading').diff().over('ship_id').abs().alias('heading_change'),
        pl.col('dim_bow').diff().over('ship_id').abs().alias('bow_change'),
        pl.col('dim_stern').diff().over('ship_id').abs().alias('stern_change'),
        pl.col('draught').diff().over('ship_id').abs().alias('draught_change'),
        (pl.col('sog') - pl.col('current_speed')).abs().alias('drift_speed_error'),
        (pl.col('in_zone') * (pl.col('sog') < 5)).alias('zone_slow'),
        ((~pl.col('licensed')) & (pl.col('sog') < 5)).alias('unlicensed_slow'),
        (pl.col('receiver') == 'T').alias('terrestrial'),
        (pl.col('ais_class') == 'B').alias('class_b'),
        (pl.col('heading') == 511).alias('heading_missing'),
        pl.col('sog').is_null().alias('sog_missing'))
    p = p.with_columns(
        (111.195 * (pl.col('dlat')**2 + (pl.col('dlon') * pl.col('lat').radians().cos())**2).sqrt()).alias('step_km'))
    p = p.with_columns(
        (pl.col('step_km') / pl.col('dt') * (3600 / 1.852)).alias('geo_speed'),
        (pl.col('step_km') - pl.col('sog') * pl.col('dt') * (1.852 / 3600)).abs().alias('distance_error'))
    p = p.with_columns(
        (pl.col('geo_speed') - pl.col('sog')).abs().alias('geo_speed_error'),
        (pl.col('dt') > 3600).alias('gap_1h'),
        (pl.col('dt') > 10800).alias('gap_3h'),
        (pl.col('geo_speed') > 35).alias('jump'),
        (pl.col('geo_speed') > 100).alias('huge_jump'))
    aggs = [pl.len().alias('n_msgs'), pl.col('ts').min().alias('start_ts'),
            ((pl.col('ts').max() - pl.col('ts').min()) / 3600).alias('hours'),
            pl.col('lat').std().alias('lat_std'), pl.col('lon').std().alias('lon_std'),
            (pl.col('lat').max() - pl.col('lat').min()).alias('lat_range'),
            (pl.col('lon').max() - pl.col('lon').min()).alias('lon_range'),
            (pl.col('lat').last() - pl.col('lat').first()).alias('lat_displacement'),
            (pl.col('lon').last() - pl.col('lon').first()).alias('lon_displacement'),
            pl.col('step_km').sum().alias('path_km')]
    numeric = ['sog', 'turn', 'speed_change', 'heading_error', 'current_angle', 'abs_rot',
               'draught', 'dim_bow', 'dim_stern', 'rssi', 'depth_m', 'dist_shore_km',
               'port_km', 'anchorage_km', 'dt', 'geo_speed', 'geo_speed_error', 'distance_error',
               'heading_change', 'bow_change', 'stern_change', 'draught_change',
               'drift_speed_error', 'wind_speed', 'wave_height', 'current_speed', 'cog_sin', 'cog_cos']
    for c in numeric:
        aggs.extend([pl.col(c).mean().alias(c+'_mean'), pl.col(c).std().alias(c+'_std'),
                     pl.col(c).min().alias(c+'_min'), pl.col(c).max().alias(c+'_max'),
                     pl.col(c).quantile(.1).alias(c+'_q10'), pl.col(c).median().alias(c+'_median'),
                     pl.col(c).quantile(.9).alias(c+'_q90')])
    for c in ['in_zone', 'zone_slow', 'licensed', 'unlicensed_slow', 'terrestrial', 'class_b',
              'is_night', 'heading_missing', 'sog_missing', 'gap_1h', 'gap_3h', 'jump', 'huge_jump']:
        aggs.append(pl.col(c).mean().alias(c+'_share'))
    for val in [0, 1, 2, 5, 7, 8, 15]:
        aggs.append((pl.col('nav_status') == val).mean().alias(f'nav_{val}'))
    for low, high in [(0, 1), (1, 3), (3, 5), (5, 8), (8, 12), (12, 30)]:
        aggs.append(((pl.col('sog') >= low) & (pl.col('sog') < high)).mean().alias(f'speed_{low}_{high}'))
    for c in ['destination', 'ais_class', 'firmware', 'dim_bow', 'dim_stern', 'draught']:
        aggs.append(pl.col(c).n_unique().alias(c+'_nunique'))
    # Compact positions for interactions; all target-sea ships will be matched together.
    positions = p.with_columns((pl.col('ts') // 1800).alias('bin')).group_by(['ship_id', 'bin']).agg(
        pl.col('ts').mean(), pl.col('lat').mean(), pl.col('lon').mean(), pl.col('sog').mean())
    positions.write_parquet(OUT / f'{split}_positions.parquet')
    result = p.group_by('ship_id').agg(aggs).to_pandas().set_index('ship_id')
    result['displacement_km'] = 111.195 * np.sqrt(result.lat_displacement**2 + result.lon_displacement**2)
    result['straightness'] = result.displacement_km / (result.path_km + .01)
    result['sampling_rate'] = result.n_msgs / (result.hours + .01)
    result['max_gap_ratio'] = result.dt_max / (result.dt_median + 1)
    result['dimension_length'] = result.dim_bow_median + result.dim_stern_median
    result['course_concentration'] = np.sqrt(result.cog_sin_mean**2 + result.cog_cos_mean**2)
    result['speed_cv'] = result.sog_std / (result.sog_mean + .1)
    result.to_parquet(target)
    log('Saved', split, result.shape)


def interactions(splits, name):
    dest = OUT / f'{name}_interactions.parquet'
    if dest.exists():
        return
    log('Matching ship interactions:', splits)
    p = pd.concat([pd.read_parquet(OUT / f'{s}_positions.parquet') for s in splits], ignore_index=True)
    ids, names = pd.factorize(p.ship_id, sort=True)
    # 3-D spatial + temporal search. Query several neighbours, removing own ship.
    lat = np.deg2rad(p.lat.to_numpy())
    lon = np.deg2rad(p.lon.to_numpy())
    xyz = np.column_stack([6371*np.cos(lat)*np.cos(lon), 6371*np.cos(lat)*np.sin(lon),
                           6371*np.sin(lat), (p.ts.to_numpy()-p.ts.min()) / 900])
    tree = cKDTree(xyz)
    values = np.full((len(p), 5), np.nan, dtype=np.float32)
    for start in range(0, len(p), 100000):
        end = min(start+100000, len(p))
        dd, ii = tree.query(xyz[start:end], k=12, workers=4)
        tt = np.abs(p.ts.to_numpy()[ii] - p.ts.to_numpy()[start:end, None])
        spatial = np.sqrt(np.maximum(0, dd**2 - (tt/900)**2))
        valid = (ids[ii] != ids[start:end, None]) & (tt <= 2100)
        spatial[~valid] = np.inf
        j = np.argmin(spatial, axis=1)
        nn = ii[np.arange(end-start), j]
        dst = spatial[np.arange(end-start), j]
        values[start:end, 0] = np.minimum(dst, 100)
        for k, radius in enumerate([.5, 2, 5], 1):
            values[start:end, k] = (dst < radius)
        values[start:end, 4] = np.where(dst < 5, np.abs(p.sog.to_numpy()[start:end] - p.sog.to_numpy()[nn]), np.nan)
    v = pd.DataFrame(values, columns=['neighbor_km', 'neighbor_500m', 'neighbor_2km', 'neighbor_5km', 'neighbor_speed_diff'])
    v['ship_id'] = p.ship_id.to_numpy()
    v['slow_close'] = ((p.sog.to_numpy()<3) & (values[:,0]<2)).astype(float)
    v['fast_close'] = ((p.sog.to_numpy()>3) & (values[:,0]<2)).astype(float)
    r = v.groupby('ship_id').agg(['mean', 'min', 'max', 'std'])
    r.columns = ['interaction_'+'_'.join(c) for c in r.columns]
    r.to_parquet(dest)
    log('Interaction features', r.shape)


def side_tables(data):
    v = pd.read_csv(data / 'vessels.csv').set_index('ship_id')
    v['vessel_age'] = 2026-v.pop('year_built')
    v['tonnage_length_ratio'] = v.gross_tonnage / (v.length_m**3 + 1)
    # IDs and sea-specific destinations cannot be trusted under the domain shift.
    v = v.drop(columns=['owner_id', 'flag'])
    h = pd.read_csv(data/'registry_history.csv')
    h['date'] = pd.to_datetime(h.date)
    counts = pd.crosstab(h.ship_id, h.field).add_prefix('registry_')
    v = v.join(counts).fillna({c:0 for c in counts})
    calls = pd.read_csv(data/'port_calls.csv')
    calls['arrival'] = pd.to_datetime(calls.arrival, format='ISO8601')
    calls['departure'] = pd.to_datetime(calls.departure, format='ISO8601')
    calls['dwell'] = (calls.departure-calls.arrival).dt.total_seconds()/3600
    calls = calls.merge(pd.read_csv(data/'ports.csv')[['port_id','kind']], on='port_id', how='left')
    g = calls.groupby('ship_id')
    c = g.dwell.agg(['size','mean','std','max']).add_prefix('port_calls_')
    c['port_calls_unique'] = g.port_id.nunique()
    c = c.join(pd.crosstab(calls.ship_id, calls.kind).add_prefix('calls_kind_'))
    v = v.join(c)
    lic = pd.read_csv(data/'licences.csv')
    l = lic.groupby('ship_id').agg(licence_count=('sector_id','size'), licence_sectors=('sector_id','nunique'), licence_gears=('gear','nunique'))
    l = l.join(pd.crosstab(lic.ship_id, lic.gear).add_prefix('licence_gear_'))
    return v.join(l)


def load_xy(data):
    side = side_tables(data)
    frames = []
    for split in ['train','test']:
        x = pd.read_parquet(OUT/f'{split}_features.parquet').join(side)
        inter = pd.read_parquet(OUT/('train_interactions.parquet' if split=='train' else 'target_interactions.parquet'))
        x = x.join(inter)
        x['dimension_registry_error'] = abs(x.dimension_length-x.length_m) / (x.length_m+1)
        frames.append(x)
    a,b = frames
    for c in a.select_dtypes('object'):
        cats = sorted(set(a[c].dropna()) | set(b[c].dropna()))
        a[c] = pd.Categorical(a[c].fillna('unknown'), categories=cats+['unknown'])
        b[c] = pd.Categorical(b[c].fillna('unknown'), categories=cats+['unknown'])
    y = pd.read_csv(data/'train_labels.csv').set_index('ship_id').label.reindex(a.index)
    return a.replace([np.inf,-np.inf],np.nan), b.replace([np.inf,-np.inf],np.nan), y


def train(data):
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import f1_score, classification_report
    x,t,y = load_xy(data)
    classes = np.array(sorted(y.unique()))
    yi = pd.Categorical(y, categories=classes).codes
    np.save(OUT/'classes.npy',classes)
    # Exclude time/location direction and environmental domain identifiers.
    excluded = ['start_ts','lat_displacement','lon_displacement']
    excluded += [c for c in x if c.startswith(('wind_speed_','wave_height_','current_speed_'))]
    cols = [c for c in x if c not in excluded]
    # Baseline mirrors the supplied notebook using identical held-out ships.
    baseline = ['n_msgs','hours','sog_mean','sog_std','sog_max','speed_0_1','nav_7','dist_shore_km_mean','depth_m_mean','terrestrial_share','length_m','vessel_type']
    rand_a, rand_b = train_test_split(np.arange(len(y)),test_size=.2,stratify=yi,random_state=42)
    cutoff = np.quantile(x.start_ts,.8)
    time_a = np.where(x.start_ts < cutoff)[0]
    time_b = np.where(x.start_ts >= cutoff)[0]
    report = {'caveat':'Both validation sets are in the Arabian Sea; neither estimates Bay of Bengal performance reliably.', 'experiments':[]}
    models = []
    for split,aa,bb in [('stratified',rand_a,rand_b),('chronological',time_a,time_b)]:
        for name,cc,leaves,reg in [('starter',baseline,31,2),('rich',cols,31,5),('rich_regularized',cols,15,15)]:
            log('Training', split, name, len(aa),len(bb),len(cc))
            model = lgb.LGBMClassifier(n_estimators=1000,learning_rate=.035,num_leaves=leaves,
                min_child_samples=40,reg_lambda=reg,colsample_bytree=.85,subsample=.85,subsample_freq=1,
                class_weight='balanced',verbosity=-1,n_jobs=6,random_state=42)
            model.fit(x.iloc[aa][cc],yi[aa],eval_set=[(x.iloc[bb][cc],yi[bb])],callbacks=[lgb.early_stopping(70,verbose=False)])
            pred = model.predict_proba(x.iloc[bb][cc])
            score = f1_score(yi[bb],pred.argmax(1),average='macro')
            row = {'split':split,'model':name,'macro_f1':float(score),'best_iteration':int(model.best_iteration_)}
            report['experiments'].append(row)
            log(row)
            (OUT/f'{split}_{name}_classification.txt').write_text(classification_report(yi[bb],pred.argmax(1),labels=np.arange(len(classes)),target_names=classes,zero_division=0))
            np.savez_compressed(OUT/f'{split}_{name}_validation.npz',index=bb,probs=pred,y=yi[bb])
            if name!='starter':
                models.append((split,name,cc,leaves,reg,model.best_iteration_))
            (OUT/'metrics.json').write_text(json.dumps(report,indent=2))
    # Pick iterations using chronological validation; blend two model capacities.
    final_probs = []
    for split,name,cc,leaves,reg,iters in models:
        if split!='chronological':
            continue
        log('Full-data model',name,iters)
        model = lgb.LGBMClassifier(n_estimators=max(150,iters),learning_rate=.035,num_leaves=leaves,
            min_child_samples=40,reg_lambda=reg,colsample_bytree=.85,subsample=.85,subsample_freq=1,
            class_weight='balanced',verbosity=-1,n_jobs=6,random_state=42)
        model.fit(x[cc],yi)
        model.booster_.save_model(str(OUT/f'{name}_model.txt'))
        probs = model.predict_proba(t[cc])
        final_probs.append(probs)
        pd.Series(model.feature_importances_, index=cc).sort_values(ascending=False).to_csv(OUT/f'{name}_importance.csv')
        pd.DataFrame({'id':t.index,'label':classes[probs.argmax(1)]}).to_csv(OUT/f'submission_{name}.csv',index=False)
    probabilities = np.mean(final_probs,axis=0)
    np.savez_compressed(OUT/'test_probabilities.npz',id=t.index.to_numpy(dtype=str),probs=probabilities,classes=classes)
    sample = pd.read_csv(data/'sample_submission.csv')
    submission = pd.DataFrame({'id':t.index,'label':classes[probabilities.argmax(1)]}).set_index('id').reindex(sample.id).reset_index()
    assert submission.shape==(15000,2) and submission.id.is_unique and submission.label.notna().all()
    assert set(submission.id)==set(sample.id) and set(submission.label)<=set(classes)
    submission.to_csv(OUT/'submission_ensemble.csv',index=False)
    log('Submission verified',submission.shape,submission.label.value_counts().to_dict())


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--stage',choices=['features','train','all'],default='all')
    args = parser.parse_args()
    if args.stage in ['features','all']:
        for split in ['train','test','unlabelled']:
            features(args.data,split)
            gc.collect()
        interactions(['train'],'train')
        gc.collect()
        interactions(['test','unlabelled'],'target')
    if args.stage in ['train','all']:
        train(args.data)
