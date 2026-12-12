"""Compute 18 slow-phase, speed-drop, and long-baseline drift physics features.

Reads raw pings in ship-sorted chunks; computes identical feature definitions on
train, train_observation_a, train_observation_b (via exact __source_row_index),
test, and unlabelled. Label-free, local-metric coordinates only, no sea-specific
constants.
"""
import argparse
import gc
import hashlib
import json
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

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(__file__).resolve().parent
OUT = WORK / 'stationary_features'
OUT.mkdir(parents=True, exist_ok=True)

READ_COLS = [
    'ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'heading',
    'nav_status', 'current_speed', 'current_dir', 'dist_shore_km',
]

COLS = [
    'st_slow_share', 'st_vslow_share',
    'st_sog_half1_med', 'st_sog_half2_med', 'st_sog_drop_half',
    'st_max_drop_1h', 'st_post_drop_slow_share',
    'st_slow_dur_h', 'st_slow_net_disp_km', 'st_slow_rgyr_km',
    'st_slow_speed_geom_kn', 'st_drift_speed_ratio', 'st_drift_resid_kn', 'st_drift_cos_align',
    'st_slow_hdg_valid_share', 'st_slow_hdg_cog_mis', 'st_slow_hdg_cur_mis',
    'st_nav2_slow_share', 'st_nav1_slow_share', 'st_slow_offshore_share',
]
assert len(COLS) == 20


def angdiff_abs(a, b):
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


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


def wmean(val, w):
    ok = np.isfinite(val) & np.isfinite(w) & (w > 0)
    return float(np.sum(val[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else np.nan


def compute_ship(ts, lat, lon, sog, cog, hdg, nav, cur_spd, cur_dir, dshore):
    n = len(ts)
    if n < 3:
        return np.full(len(COLS), np.nan, dtype=np.float32)

    sog_c = sog.copy()
    sog_c[(sog_c < 0) | ~np.isfinite(sog_c)] = np.nan
    w = capped_weights(ts)
    slow = np.isfinite(sog_c) & (sog_c < 2.5)
    vslow = np.isfinite(sog_c) & (sog_c < 0.4)

    ok_sog = np.isfinite(sog_c)
    slow_share = wmean(slow[ok_sog].astype(float), w[ok_sog]) if ok_sog.any() else np.nan
    vslow_share = wmean(vslow[ok_sog].astype(float), w[ok_sog]) if ok_sog.any() else np.nan

    t_rel = ts - ts[0]
    dur_h = float(t_rel[-1]) / 3600.0
    mid_t = 0.5 * t_rel[-1]
    h1 = ok_sog & (t_rel <= mid_t)
    h2 = ok_sog & (t_rel > mid_t)
    h1_med = float(np.median(sog_c[h1])) if h1.any() else np.nan
    h2_med = float(np.median(sog_c[h2])) if h2.any() else np.nan
    drop_half = float(np.quantile(sog_c[h1], 0.75) - np.quantile(sog_c[h2], 0.25)) if (h1.any() and h2.any()) else np.nan

    # Max 1h speed drop across track
    max_drop = np.nan
    post_drop_slow = np.nan
    if n >= 6 and dur_h >= 2.0 and ok_sog.sum() >= 6:
        # Evaluate at each ping i: mean speed in [t_i - 3600, t_i] vs [t_i, t_i + 3600]
        left_idx = np.searchsorted(ts, ts - 3600.0, side='left')
        right_idx = np.searchsorted(ts, ts + 3600.0, side='right')
        s_clean = np.where(ok_sog, sog_c, 0.0)
        c_sum = np.r_[0.0, np.cumsum(s_clean)]
        c_cnt = np.r_[0, np.cumsum(ok_sog.astype(np.int64))]
        l_cnt = np.arange(n) - left_idx
        # exclude i from right window or include cleanly: [left, i] vs [i+1, right)
        l_c = c_cnt[1:] - c_cnt[left_idx]
        l_s = c_sum[1:] - c_sum[left_idx]
        r_c = c_cnt[right_idx] - c_cnt[1:]
        r_s = c_sum[right_idx] - c_sum[1:]
        valid_drop = (l_c >= 2) & (r_c >= 2)
        if valid_drop.any():
            drops = np.where(valid_drop, (l_s / np.maximum(1, l_c)) - (r_s / np.maximum(1, r_c)), -np.inf)
            best_i = int(np.argmax(drops))
            max_drop = float(drops[best_i])
            after_mask = (np.arange(n) > best_i) & ok_sog
            if after_mask.any():
                post_drop_slow = wmean(slow[after_mask].astype(float), w[after_mask])

    # Local metric coords centered on ship mean
    lat0 = float(np.nanmean(lat))
    lon0 = float(np.nanmean(lon))
    x = (lon - lon0) * 111.320 * np.cos(np.deg2rad(lat0))
    y = (lat - lat0) * 110.574

    slow_dur_h = float(w[slow].sum() / 3600.0) if slow.any() else 0.0
    slow_rgyr = np.nan
    if slow.sum() >= 2:
        xs, ys = x[slow], y[slow]
        xm, ym = wmean(xs, w[slow]), wmean(ys, w[slow])
        if np.isfinite(xm) and np.isfinite(ym):
            slow_rgyr = float(np.sqrt(wmean((xs - xm) ** 2 + (ys - ym) ** 2, w[slow])))

    # Contiguous slow runs (allow gaps <= 2h inside a slow segment)
    slow_net_disp = np.nan
    slow_geom_kn = np.nan
    drift_ratio = np.nan
    drift_resid = np.nan
    drift_cos = np.nan
    if slow.sum() >= 3:
        idx_s = np.flatnonzero(slow)
        dt_s = np.diff(ts[idx_s])
        cuts = np.flatnonzero(np.r_[True, dt_s > 7200.0, True])
        best_span = 0.0
        best_ab = None
        for a_i, b_i in zip(cuts[:-1], cuts[1:]):
            seg = idx_s[a_i:b_i]
            if len(seg) >= 3:
                span = float(ts[seg[-1]] - ts[seg[0]])
                if span > best_span:
                    best_span = span
                    best_ab = seg
        if best_ab is not None and best_span >= 3600.0:
            dx = x[best_ab[-1]] - x[best_ab[0]]
            dy = y[best_ab[-1]] - y[best_ab[0]]
            disp = float(np.hypot(dx, dy))
            slow_net_disp = disp
            if best_span >= 7200.0:
                span_h = best_span / 3600.0
                vx = dx / (span_h * 1.852)
                vy = dy / (span_h * 1.852)
                v_norm = float(np.hypot(vx, vy))
                slow_geom_kn = v_norm
                # Current vector over same segment (time-weighted)
                ok_cur = np.isfinite(cur_spd[best_ab]) & np.isfinite(cur_dir[best_ab]) & (cur_dir[best_ab] >= 0) & (cur_dir[best_ab] < 360)
                if ok_cur.any():
                    w_seg = capped_weights(ts[best_ab])
                    cr = np.deg2rad(cur_dir[best_ab])
                    cx = wmean(cur_spd[best_ab] * np.sin(cr), w_seg)
                    cy = wmean(cur_spd[best_ab] * np.cos(cr), w_seg)
                    c_norm = float(np.hypot(cx, cy))
                    drift_ratio = v_norm / max(c_norm, 0.1)
                    drift_resid = float(np.hypot(vx - cx, vy - cy))
                    if v_norm > 0.05 and c_norm > 0.05:
                        drift_cos = float(np.clip((vx * cx + vy * cy) / (v_norm * c_norm), -1.0, 1.0))

    # Heading / nav / offshore during slow phase
    hdg_valid = np.isfinite(hdg) & (hdg >= 0) & (hdg < 360)
    cog_valid = np.isfinite(cog) & (cog >= 0) & (cog < 360)
    cur_valid = np.isfinite(cur_dir) & (cur_dir >= 0) & (cur_dir < 360)

    hdg_valid_slow = wmean(hdg_valid[slow].astype(float), w[slow]) if slow.any() else np.nan
    m_hcog = slow & (sog_c >= 0.4) & hdg_valid & cog_valid
    hdg_cog_mis = wmean(angdiff_abs(hdg[m_hcog], cog[m_hcog]), w[m_hcog]) if m_hcog.any() else np.nan
    m_hcur = slow & hdg_valid & cur_valid
    hdg_cur_mis = wmean(angdiff_abs(hdg[m_hcur], cur_dir[m_hcur]), w[m_hcur]) if m_hcur.any() else np.nan

    nav2_slow = wmean((nav[slow] == 2).astype(float), w[slow]) if slow.any() else np.nan
    nav1_slow = wmean((nav[slow] == 1).astype(float), w[slow]) if slow.any() else np.nan
    ok_dsh = ok_sog & np.isfinite(dshore)
    slow_offshore = wmean((slow & (dshore > 40.0))[ok_dsh].astype(float), w[ok_dsh]) if ok_dsh.any() else np.nan

    res = np.array([
        slow_share, vslow_share,
        h1_med, h2_med, drop_half,
        max_drop, post_drop_slow,
        slow_dur_h, slow_net_disp, slow_rgyr,
        slow_geom_kn, drift_ratio, drift_resid, drift_cos,
        hdg_valid_slow, hdg_cog_mis, hdg_cur_mis,
        nav2_slow, nav1_slow, slow_offshore,
    ], dtype=np.float32)
    res[~np.isfinite(res)] = np.nan
    return res


def frame_features(p):
    ids = p['ship_id'].to_numpy()
    cuts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True])
    cols = ['ts', 'lat', 'lon', 'sog', 'cog', 'heading', 'nav_status', 'current_speed', 'current_dir', 'dist_shore_km']
    arr = [p[c].to_numpy().astype(np.float64, copy=False) for c in cols]
    out = np.empty((len(cuts) - 1, len(COLS)), dtype=np.float32)
    names = []
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        out[i] = compute_ship(*(v[a:b] for v in arr))
        names.append(str(ids[a]))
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
    selected = {}
    for key in ['a', 'b']:
        path = ROOT / f'artifacts/domain_v3_features/selected_ping_indices_{key}.parquet'
        selected[key] = np.sort(pq.read_table(path, columns=['__source_row_index'])['__source_row_index'].to_numpy())

    writers = {}
    seen = {name: set() for name in ['train', 'train_observation_a', 'train_observation_b', 'test', 'unlabelled']}
    for split in ['train', 'test', 'unlabelled']:
        src_path = data / f'{split}_pings.parquet'
        for chunk, p in enumerate(source_chunks(src_path)):
            views = {split: p}
            if split == 'train':
                src = p['__source_row_index'].to_numpy()
                lo, hi = int(src.min()), int(src.max())
                for key in ['a', 'b']:
                    idx = selected[key]
                    local = idx[np.searchsorted(idx, lo):np.searchsorted(idx, hi, side='right')]
                    views[f'train_observation_{key}'] = p.filter(pl.col('__source_row_index').is_in(pl.Series(local).implode()))
            for name, view in views.items():
                feats = frame_features(view)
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
        assert len(seen[name]) == exp_n, (name, len(seen[name]))
        (OUT / f'{name}_features.partial.parquet').replace(OUT / f'{name}_features.parquet')
    print(f'DONE stationary features in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path(r'C:\Users\tempadmin\OneDrive\Desktop\ML_Challenge\dark-fleet-round2'))
    args = p.parse_args()
    main(args.data)
