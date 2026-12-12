"""Extract 16 label-free MPA exact-boundary and Going-Dark pre-gap features.

Reads raw pings in ship-sorted chunks; uses selected_ping_indices_a/b for
matched observation augmentation. Local metric geometry for MPA polygons,
consistent fleet-normalised speed for fishing exposure, and label-free
(receiver, dist_shore_bin) RSSI reference per split/view.
"""
import argparse
import gc
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('POLARS_MAX_THREADS', '4')
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(__file__).resolve().parent
OUT = WORK / 'target_mech_features'
OUT.mkdir(parents=True, exist_ok=True)

SPEED_F_BB = {'cargo': 0.84, 'tanker': 0.84, 'fishing': 0.80, 'research': 0.80, 'reefer': 0.82, 'bunker': 0.82, 'tug': 0.82}
READ_COLS = ['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'nav_status', 'receiver', 'rssi', 'dist_shore_km']

COLS = [
    'mpa_signed_dist_min_km', 'mpa_signed_dist_fish_min_km', 'mpa_inside_depth_mean_km',
    'mpa_fish_hours', 'mpa_nav7_hours', 'mpa_fish_share_of_fish_time',
    'mpa_transitions', 'mpa_slow_near5_hours',
    'gd_max_gap_over_dtmed', 'gd_n_gap90m', 'gd_pregap_rssi_res_min',
    'gd_pregap_rssi_drop', 'gd_pregap_terr_near_share',
    'gd_gap_dist_excess_km', 'gd_gap_cog_change', 'gd_gap_sog_change',
]
assert len(COLS) == 16


def build_polygon_segs(zones_df, region):
    zr = zones_df[zones_df.region == region]
    polys = []
    for _, zz in zr.groupby('zone_id'):
        zz = zz.sort_values('vertex')
        lon = zz.lon.to_numpy(dtype=np.float64)
        lat = zz.lat.to_numpy(dtype=np.float64)
        clat = float(lat.mean())
        cos_lat = np.cos(np.deg2rad(clat))
        vx = lon * 111.320 * cos_lat
        vy = lat * 110.574
        x1 = vx
        y1 = vy
        x2 = np.roll(vx, -1)
        y2 = np.roll(vy, -1)
        dx = x2 - x1
        dy = y2 - y1
        seg_len2 = np.maximum(dx * dx + dy * dy, 1e-12)
        polys.append((MplPath(np.c_[lon, lat]), clat, cos_lat, x1, y1, dx, dy, seg_len2))
    return polys


def signed_mpa_dist(lat, lon, polys):
    n = len(lat)
    best = np.full(n, np.inf, dtype=np.float64)
    inside_any = np.zeros(n, dtype=bool)
    pts_lonlat = np.c_[lon, lat]
    for path, clat, cos_lat, x1, y1, dx, dy, seg_len2 in polys:
        ins = path.contains_points(pts_lonlat)
        inside_any |= ins
        px = (lon * 111.320 * cos_lat)[:, None]
        py = (lat * 110.574)[:, None]
        t = np.clip(((px - x1[None, :]) * dx[None, :] + (py - y1[None, :]) * dy[None, :]) / seg_len2[None, :], 0.0, 1.0)
        proj_x = x1[None, :] + t * dx[None, :]
        proj_y = y1[None, :] + t * dy[None, :]
        d_edge = np.sqrt(np.min((px - proj_x) ** 2 + (py - proj_y) ** 2, axis=1))
        sd = np.where(ins, -d_edge, d_edge)
        # Signed minimum: if inside any polygon, negative distance wins; if outside all, min positive wins
        best = np.where(sd < best, sd, best)
    return best, inside_any


def capped_weights(t):
    w = np.zeros(len(t), dtype=np.float64)
    if len(t) > 1:
        dt = np.diff(t)
        half = 0.5 * np.minimum(np.maximum(dt, 0.0), 1800.0)
        w[:-1] += half
        w[1:] += half
    elif len(t) == 1:
        w[0] = 1.0
    return w


def angdiff_abs(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def compute_ship(ts, lat, lon, sog_n, cog, nav, recv_t, rssi_res, dshore, mpa_sd, mpa_in):
    n = len(ts)
    if n < 3:
        return np.full(len(COLS), np.nan, dtype=np.float32)

    w = capped_weights(ts)
    fish_spd = np.isfinite(sog_n) & (sog_n >= 1.0) & (sog_n <= 6.5)
    fish_nav = (nav == 7)
    fish_any = fish_spd | fish_nav

    sd_min = float(np.nanmin(mpa_sd))
    sd_fish_min = float(np.nanmin(mpa_sd[fish_any])) if fish_any.any() else np.nan
    inside_depth_mean = float(np.mean(-mpa_sd[mpa_in])) if mpa_in.any() else 0.0

    mpa_fish_h = float(w[mpa_in & fish_spd].sum() / 3600.0)
    mpa_nav7_h = float(w[mpa_in & fish_nav].sum() / 3600.0)
    total_fish_h = float(w[fish_spd].sum() / 3600.0)
    mpa_fish_share = float(mpa_fish_h / total_fish_h) if total_fish_h > 0.05 else 0.0

    dt = np.diff(ts)
    cont = (dt > 0) & (dt <= 7200.0)
    transitions = int(np.sum((mpa_in[:-1] != mpa_in[1:]) & cont))
    near5_h = float(w[(mpa_sd <= 5.0) & fish_spd].sum() / 3600.0)

    # Going dark pre-gap & continuity features
    pos_dt = dt[dt > 0]
    dt_med = float(np.median(pos_dt)) if len(pos_dt) else np.nan
    gap_max_s = float(np.max(pos_dt)) if len(pos_dt) else np.nan
    max_gap_ratio = gap_max_s / max(dt_med, 60.0) if (np.isfinite(gap_max_s) and np.isfinite(dt_med)) else np.nan

    gap90 = np.flatnonzero(dt > 5400.0)
    n_gap90 = float(len(gap90))

    pre_min = np.nan
    pre_drop = np.nan
    terr_near_share = np.nan
    dist_excess = np.nan
    cog_chg = np.nan
    sog_chg = np.nan

    if len(gap90):
        # Collect pre-gap rssi_res up to 2 pings before each >90m gap
        pre_vals = []
        terr_flags = []
        for idx in gap90:
            s_i = max(0, idx - 1)
            v = rssi_res[s_i:idx + 1]
            v = v[np.isfinite(v)]
            if len(v):
                pre_vals.append(float(np.min(v)))
            terr_flags.append(bool(recv_t[idx] and np.isfinite(dshore[idx]) and dshore[idx] < 60.0))
        if pre_vals:
            pre_min = float(np.min(pre_vals))
        terr_near_share = float(np.mean(terr_flags))

        # Inspect largest gap
        g_idx = int(gap90[np.argmax(dt[gap90])])
        med_rssi = float(np.nanmedian(rssi_res)) if np.isfinite(rssi_res).any() else np.nan
        win_pre = rssi_res[max(0, g_idx - 2):g_idx + 1]
        win_pre = win_pre[np.isfinite(win_pre)]
        if len(win_pre) and np.isfinite(med_rssi):
            pre_drop = float(np.mean(win_pre) - med_rssi)

        lat_m = 0.5 * (lat[g_idx] + lat[g_idx + 1])
        dx = (lon[g_idx + 1] - lon[g_idx]) * 111.320 * np.cos(np.deg2rad(lat_m))
        dy = (lat[g_idx + 1] - lat[g_idx]) * 110.574
        step_km = float(np.hypot(dx, dy))
        dt_h = float(dt[g_idx] / 3600.0)
        if np.isfinite(sog_n[g_idx]) and np.isfinite(sog_n[g_idx + 1]):
            exp_km = 0.5 * (sog_n[g_idx] + sog_n[g_idx + 1]) * 1.852 * dt_h
            dist_excess = abs(step_km - exp_km)
            sog_chg = abs(float(sog_n[g_idx + 1] - sog_n[g_idx]))
        if np.isfinite(cog[g_idx]) and np.isfinite(cog[g_idx + 1]):
            cog_chg = angdiff_abs(float(cog[g_idx + 1]), float(cog[g_idx]))

    res = np.array([
        sd_min, sd_fish_min, inside_depth_mean,
        mpa_fish_h, mpa_nav7_h, mpa_fish_share,
        float(transitions), near5_h,
        max_gap_ratio, n_gap90, pre_min,
        pre_drop, terr_near_share,
        dist_excess, cog_chg, sog_chg,
    ], dtype=np.float32)
    res[~np.isfinite(res)] = np.nan
    return res


def build_rssi_ref(path, indices=None):
    cols = ['ship_id', 'ts', 'receiver', 'dist_shore_km', 'rssi']
    pf = pq.ParquetFile(path)
    bins_l, rssi_l = [], []
    offset = 0
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=cols)
        n = len(t)
        if indices is not None:
            lo, hi = offset, offset + n
            local = indices[np.searchsorted(indices, lo, side='left'):np.searchsorted(indices, hi, side='left')] - lo
            t = t.take(local)
        offset += n
        if len(t) == 0:
            continue
        p = pl.from_arrow(t).unique(['ship_id', 'ts'], keep='first')
        b = (p['dist_shore_km'].to_numpy() / 10.0).clip(0, 80).astype(np.int16) + 81 * (p['receiver'].to_numpy() == 'T').astype(np.int16)
        bins_l.append(b)
        rssi_l.append(p['rssi'].to_numpy())
    df = pl.DataFrame({'key': np.concatenate(bins_l), 'rssi': np.concatenate(rssi_l)}).with_columns(pl.col('rssi').fill_nan(None))
    ref = df.group_by('key').agg(pl.col('rssi').median().alias('ref'), pl.col('rssi').std().alias('sd'))
    ref_map = {}
    for row in ref.iter_rows():
        ref_map[int(row[0])] = (float(row[1]) if row[1] is not None else np.nan, max(0.5, float(row[2])) if row[2] is not None else 1.0)
    return ref_map


def frame_features(p, polys, spd_map, rssi_ref):
    ids = p['ship_id'].to_numpy()
    cuts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True])
    ts = p['ts'].to_numpy().astype(np.float64, copy=False)
    lat = p['lat'].to_numpy().astype(np.float64, copy=False)
    lon = p['lon'].to_numpy().astype(np.float64, copy=False)
    sog = p['sog'].to_numpy().astype(np.float64, copy=False).copy()
    sog[(sog < 0) | ~np.isfinite(sog)] = np.nan
    cog = p['cog'].to_numpy().astype(np.float64, copy=False).copy()
    cog[(cog < 0) | (cog >= 360) | ~np.isfinite(cog)] = np.nan
    nav = p['nav_status'].to_numpy()
    recv_t = (p['receiver'].to_numpy() == 'T')
    dshore = p['dist_shore_km'].to_numpy().astype(np.float64, copy=False)
    rssi = p['rssi'].to_numpy().astype(np.float64, copy=False)

    # Compute rssi_res using split/view reference
    keys = (np.nan_to_num(dshore, nan=0.0) / 10.0).clip(0, 80).astype(np.int16) + 81 * recv_t.astype(np.int16)
    ref_vals = np.array([rssi_ref.get(int(k), (np.nan, 1.0))[0] for k in keys], dtype=np.float64)
    sd_vals = np.array([rssi_ref.get(int(k), (np.nan, 1.0))[1] for k in keys], dtype=np.float64)
    rssi_res = (rssi - ref_vals) / sd_vals

    # Vectorized MPA distance for entire chunk!
    mpa_sd, mpa_in = signed_mpa_dist(lat, lon, polys)

    out = np.empty((len(cuts) - 1, len(COLS)), dtype=np.float32)
    names = []
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        sid = str(ids[a])
        sf = spd_map.get(sid, 1.0)
        sog_n = sog[a:b] / sf
        out[i] = compute_ship(
            ts[a:b], lat[a:b], lon[a:b], sog_n, cog[a:b], nav[a:b],
            recv_t[a:b], rssi_res[a:b], dshore[a:b], mpa_sd[a:b], mpa_in[a:b],
        )
        names.append(sid)
    return pd.DataFrame(out, index=pd.Index(names, name='ship_id'), columns=COLS)


def source_chunks(path):
    pf = pq.ParquetFile(path)
    carry = None
    offset = 0
    for j in range(pf.metadata.num_row_groups):
        table = pf.read_row_group(j, columns=READ_COLS)
        p = pl.from_arrow(table).with_columns(
            pl.Series('__source_row_index', np.arange(offset, offset + len(table), dtype=np.uint64))
        )
        offset += len(table)
        if carry is not None:
            p = pl.concat([carry, p])
        last = p['ship_id'][-1]
        carry = p.filter(pl.col('ship_id') == last)
        p = p.filter(pl.col('ship_id') != last)
        if len(p):
            yield p.unique(['ship_id', 'ts'], keep='first', maintain_order=True).sort(['ship_id', 'ts'])
    if carry is not None and len(carry):
        yield carry.unique(['ship_id', 'ts'], keep='first', maintain_order=True).sort(['ship_id', 'ts'])


def main(data):
    t0 = time.time()
    zones = pd.read_csv(data / 'protected_zones.csv')
    polys_as = build_polygon_segs(zones, 'AS')
    polys_bb = build_polygon_segs(zones, 'BB')
    vessels = pd.read_csv(data / 'vessels.csv')
    bb_spd = {r.ship_id: SPEED_F_BB.get(r.vessel_type, 0.82) for r in vessels.itertuples()}
    as_spd = {r.ship_id: 1.0 for r in vessels.itertuples()}

    selected = {}
    for key in ['a', 'b']:
        path = ROOT / f'artifacts/domain_v3_features/selected_ping_indices_{key}.parquet'
        selected[key] = np.sort(pq.read_table(path, columns=['__source_row_index'])['__source_row_index'].to_numpy())

    print('Building label-free RSSI references...', flush=True)
    rssi_refs = {
        'train': build_rssi_ref(data / 'train_pings.parquet'),
        'train_observation_a': build_rssi_ref(data / 'train_pings.parquet', selected['a']),
        'train_observation_b': build_rssi_ref(data / 'train_pings.parquet', selected['b']),
        'test': build_rssi_ref(data / 'test_pings.parquet'),
        'unlabelled': build_rssi_ref(data / 'unlabelled_pings.parquet'),
    }

    writers = {}
    seen = {name: set() for name in ['train', 'train_observation_a', 'train_observation_b', 'test', 'unlabelled']}
    for split in ['train', 'test', 'unlabelled']:
        polys = polys_as if split == 'train' else polys_bb
        spd_map = as_spd if split == 'train' else bb_spd
        for chunk, p in enumerate(source_chunks(data / f'{split}_pings.parquet')):
            views = {split: p}
            if split == 'train':
                src = p['__source_row_index'].to_numpy()
                lo, hi = int(src.min()), int(src.max())
                for key in ['a', 'b']:
                    idx = selected[key]
                    local = idx[np.searchsorted(idx, lo):np.searchsorted(idx, hi, side='right')]
                    views[f'train_observation_{key}'] = p.filter(pl.col('__source_row_index').is_in(pl.Series(local).implode()))
            for name, view in views.items():
                feats = frame_features(view, polys, spd_map, rssi_refs[name])
                assert feats.index.is_unique and not seen[name].intersection(feats.index)
                seen[name].update(feats.index)
                tbl = pa.Table.from_pandas(feats, preserve_index=True)
                if name not in writers:
                    writers[name] = pq.ParquetWriter(OUT / f'{name}_features.partial.parquet', tbl.schema, compression='zstd')
                writers[name].write_table(tbl)
            if (chunk + 1) % 3 == 0:
                print(f'{split} chunk {chunk+1} elapsed {time.time()-t0:.1f}s', flush=True)
            del p, views, feats, tbl
            gc.collect()

    for w in writers.values():
        w.close()
    expected = {'train': 25000, 'train_observation_a': 25000, 'train_observation_b': 25000, 'test': 15000, 'unlabelled': 25000}
    for name, exp_n in expected.items():
        assert len(seen[name]) == exp_n
        (OUT / f'{name}_features.partial.parquet').replace(OUT / f'{name}_features.parquet')
    print(f'DONE target_mech_features in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path(r'C:\Users\tempadmin\OneDrive\Desktop\ML_Challenge\dark-fleet-round2'))
    args = p.parse_args()
    main(args.data)
