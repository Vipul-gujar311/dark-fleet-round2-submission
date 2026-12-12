"""Build label-free 3D spatiotemporal encounter pair graph from cached 30-min positions.

Uses artifacts/{train,test,unlabelled}_positions.parquet (already in workspace).
Outputs symmetric directed edge tables:
  encounter_graph/as_edges.parquet  (25k train ships)
  encounter_graph/bb_edges.parquet  (40k unlabelled + test ships)
"""
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(__file__).resolve().parent
OUT = WORK / 'encounter_graph'
OUT.mkdir(parents=True, exist_ok=True)


def build_edges(pos_paths, out_path):
    t0 = time.time()
    p = pd.concat([pd.read_parquet(pth) for pth in pos_paths], ignore_index=True)
    p = p.dropna(subset=['lat', 'lon', 'ts']).reset_index(drop=True)
    ids, names = pd.factorize(p['ship_id'], sort=True)
    ts = p['ts'].to_numpy(dtype=np.float64)
    sog = p['sog'].fillna(0.0).to_numpy(dtype=np.float32)
    lat = np.deg2rad(p['lat'].to_numpy(dtype=np.float64))
    lon = np.deg2rad(p['lon'].to_numpy(dtype=np.float64))
    ts0 = ts.min()
    xyz = np.column_stack([
        6371.0 * np.cos(lat) * np.cos(lon),
        6371.0 * np.cos(lat) * np.sin(lon),
        6371.0 * np.sin(lat),
        (ts - ts0) / 900.0,
    ])
    print(f'Building cKDTree on {len(xyz)} position bins ({len(names)} ships)...', flush=True)
    tree = cKDTree(xyz)

    src_list, dst_list = [], []
    d_list, t_list, dsog_list, bslow_list, asym_list = [], [], [], [], []
    chunk = 100000
    for start in range(0, len(xyz), chunk):
        end = min(len(xyz), start + chunk)
        dd, ii = tree.query(xyz[start:end], k=16, distance_upper_bound=5.6, workers=8)
        # Valid neighbors (exclude self-ship and padding index == len(xyz))
        n_rows = end - start
        row_ids = ids[start:end, None]
        row_ts = ts[start:end, None]
        row_sog = sog[start:end, None]

        valid = (ii < len(xyz))
        ii_safe = np.where(valid, ii, 0)
        valid &= (ids[ii_safe] != row_ids)
        dt = np.abs(ts[ii_safe] - row_ts)
        valid &= (dt <= 2100.0)
        spatial2 = np.maximum(0.0, dd ** 2 - (dt / 900.0) ** 2)
        spatial = np.sqrt(spatial2)
        valid &= (spatial <= 5.0)

        r_idx, c_idx = np.nonzero(valid)
        if len(r_idx):
            u = ids[start + r_idx].astype(np.int32)
            v = ids[ii_safe[r_idx, c_idx]].astype(np.int32)
            sp_d = spatial[r_idx, c_idx].astype(np.float32)
            t_hit = ts[start + r_idx]
            sa = sog[start + r_idx]
            sb = sog[ii_safe[r_idx, c_idx]]
            src_list.append(u)
            dst_list.append(v)
            d_list.append(sp_d)
            t_list.append(t_hit)
            dsog_list.append(np.abs(sa - sb).astype(np.float32))
            bslow_list.append(((sa < 2.5) & (sb < 2.5)).astype(np.int8))
            asym_list.append(((sa < 2.5) != (sb < 2.5)).astype(np.int8))

    del xyz, tree, p
    gc.collect()

    df = pd.DataFrame({
        'u': np.concatenate(src_list),
        'v': np.concatenate(dst_list),
        'dist': np.concatenate(d_list),
        'ts': np.concatenate(t_list),
        'dsog': np.concatenate(dsog_list),
        'bslow': np.concatenate(bslow_list),
        'asym': np.concatenate(asym_list),
    })
    df['s2'] = (df['dist'] < 2.0).astype(np.int16)
    df['s1'] = (df['dist'] < 1.0).astype(np.int16)
    df['s05'] = (df['dist'] < 0.5).astype(np.int16)

    agg = df.groupby(['u', 'v'], sort=False).agg(
        n_slots_5km=('dist', 'size'),
        n_slots_2km=('s2', 'sum'),
        n_slots_1km=('s1', 'sum'),
        n_slots_05km=('s05', 'sum'),
        min_dist_km=('dist', 'min'),
        mean_dist_km=('dist', 'mean'),
        ts_min=('ts', 'min'),
        ts_max=('ts', 'max'),
        mean_dsog=('dsog', 'mean'),
        both_slow_slots=('bslow', 'sum'),
        asym_speed_slots=('asym', 'sum'),
    ).reset_index()
    agg['span_h'] = ((agg['ts_max'] - agg['ts_min']) / 3600.0).astype(np.float32)
    agg['ship_a'] = names[agg['u'].to_numpy()].astype(str)
    agg['ship_b'] = names[agg['v'].to_numpy()].astype(str)
    agg = agg.drop(columns=['u', 'v', 'ts_min', 'ts_max'])
    agg['weight'] = (
        agg['n_slots_2km'].astype(np.float32)
        + 0.25 * agg['n_slots_5km'].astype(np.float32)
        + 2.0 / (agg['min_dist_km'].astype(np.float32) + 0.2)
    )
    agg.to_parquet(out_path, index=False)
    print(f'Saved {out_path.name}: {len(agg)} directed edges across {agg.ship_a.nunique()} ships in {time.time()-t0:.1f}s', flush=True)


def main():
    build_edges([ROOT / 'artifacts' / 'train_positions.parquet'], OUT / 'as_edges.parquet')
    gc.collect()
    build_edges(
        [ROOT / 'artifacts' / 'test_positions.parquet', ROOT / 'artifacts' / 'unlabelled_positions.parquet'],
        OUT / 'bb_edges.parquet',
    )


if __name__ == '__main__':
    main()
