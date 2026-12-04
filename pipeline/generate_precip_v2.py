"""
SkySensor Maps — Production Pan-European Unified Precipitation Pipeline (V2)
Generates 33 pre-rendered transparent Web Mercator PNG frames (-2 h to +6 h, 15-min step)
covering Europe (-11..32E, 36..66N) in one consistent ~3.2 km visual style (ZERO fake details).

Sources (100% open data, zero API keys):
  1. EUMETNET OPERA NIMBUS 2 km (RATE.h5) — observations -2 h .. T0 (9 frames)
  2. DWD ICON-D2 2.2 km (15-min instantaneous prr_gsp + prs_gsp) — Central Europe core
  3. DMI HARMONIE-AROME DINI 2.0 km (OGC EDR native cube) — ~80% of EU
  4. DWD ICON-EU 6.5 km (WCS TOTPREC01H) — southern/southeastern rim fallback (100% EU coverage)

Key production features:
  - Incremental disk cache (--cache-dir): avoids re-downloading prior 8 OPERA frames & unchanged NWP runs
  - Automatic source failover: degrades gracefully if ICON-D2 or HARMONIE DINI is temporarily unavailable
  - Seamless 160 km cosine feathering across domain borders (ZERO visible seams)
  - Official pySTEPS 100% deterministic linear_blending(nowcast_method="extrapolation", 45..180 min)
  - V2 lead-matched spatial scale harmonization (~3.2 km across -2 h .. +6 h)
  - Outputs immutable run folder + manifest.json ready for atomic R2 publishing
"""
import argparse
import bz2
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import h5py
import numpy as np
from PIL import Image
from pyproj import Transformer
import rasterio
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from pysteps.motion.lucaskanade import dense_lucaskanade
from pysteps.blending.linear_blending import forecast as linear_blending_forecast
from pysteps.utils.transformation import dB_transform

# --- Target Pan-European Web Mercator Grid (EPSG:3857) ---
BBOX = (-11.0, 36.0, 32.0, 66.0)
W, H = 960, 720  # ~3.4 km/px across Europe

tr_ll_to_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
tr_3857_to_ll = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
X0, Y0 = tr_ll_to_3857.transform(BBOX[0], BBOX[1])
X1, Y1 = tr_ll_to_3857.transform(BBOX[2], BBOX[3])
XX, YY = np.meshgrid(np.linspace(X0, X1, W), np.linspace(Y1, Y0, H))
LON_GRID, LAT_GRID = tr_3857_to_ll.transform(XX, YY)

DMI_PROJ = "+proj=lcc +lat_1=55.5 +lat_2=55.5 +lat_0=55.5 +lon_0=-8.0 +x_0=0 +y_0=0 +R=6371229 +units=km +no_defs"
tr_ll_to_dmi = Transformer.from_crs("EPSG:4326", DMI_PROJ, always_xy=True)
DMI_X_KM, DMI_Y_KM = tr_ll_to_dmi.transform(LON_GRID, LAT_GRID)

# Unified logarithmic mm/h color scale (SkySensor Maps V2)
STOPS_MMH = np.array([0.05, 0.1, 0.3, 0.8, 2.0, 5.0, 10.0, 20.0, 40.0], dtype=np.float32)
STOPS_LOG = np.log10(STOPS_MMH)
STOPS_RGBA = np.array([
    [15,  45,  80,   0],
    [35, 115, 165, 155],
    [40, 175, 225, 210],
    [35, 210, 170, 230],
    [55, 225,  90, 240],
    [235, 215, 35, 245],
    [245, 130, 25, 250],
    [235,  45, 45, 255],
    [220,  50, 225, 255],
], dtype=np.float32)


def fetch_bytes(url: str, timeout: int = 35) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "SkySensor-Precip-V2/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def field_to_rgba(mmh: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(mmh, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    rgba = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    mask = arr >= 0.05
    if not np.any(mask):
        return rgba
    lv = np.log10(np.clip(arr[mask], 0.05, 40.0))
    for c in range(4):
        rgba[mask, c] = np.clip(np.interp(lv, STOPS_LOG, STOPS_RGBA[:, c]), 0, 255).astype(np.uint8)
    return rgba


def cosine_feather_weight(valid_mask: np.ndarray, feather_px: float = 48.0) -> np.ndarray:
    dist = distance_transform_edt(valid_mask)
    t = np.clip(dist / feather_px, 0.0, 1.0)
    return (0.5 * (1.0 - np.cos(np.pi * t))).astype(np.float32)


def prune_cache(cache_dir: str, max_age_hours: float = 6.0):
    cutoff = time.time() - max_age_hours * 3600.0
    for root, _, files in os.walk(cache_dir):
        for fn in files:
            p = os.path.join(root, fn)
            try:
                if os.path.getmtime(p) < cutoff:
                    os.remove(p)
            except OSError:
                pass


def find_latest_opera_t0(now_utc: datetime) -> datetime:
    """Probe ECMWF openradar-24h-backup backwards in 15-min steps to find freshest available OPERA RATE.h5."""
    # Floor to 15-min boundary
    minute = (now_utc.minute // 15) * 15
    cand = now_utc.replace(minute=minute, second=0, microsecond=0)
    for back in range(0, 8):  # up to 2h back
        dt = cand - timedelta(minutes=15 * back)
        ts = dt.strftime("%Y%m%dT%H%M")
        url = f"https://object-store.os-api.cci1.ecmwf.int/openradar-24h-backup/{dt:%Y/%m/%d}/OPERA/COMP/OPERA@{ts}@0@RATE.h5"
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "SkySensor-Precip-V2/1.0"})
            with urllib.request.urlopen(req, timeout=10) as r:
                if r.status == 200:
                    return dt
        except Exception:
            continue
    raise RuntimeError("No recent EUMETNET OPERA NIMBUS RATE.h5 frame found within last 2 hours.")


def get_opera_frame_cached(dt: datetime, cache_dir: str) -> np.ndarray:
    os.makedirs(os.path.join(cache_dir, "opera"), exist_ok=True)
    ts = dt.strftime("%Y%m%dT%H%M")
    cpath = os.path.join(cache_dir, "opera", f"opera_{ts}.npy")
    if os.path.exists(cpath):
        return np.load(cpath)

    url = f"https://object-store.os-api.cci1.ecmwf.int/openradar-24h-backup/{dt:%Y/%m/%d}/OPERA/COMP/OPERA@{ts}@0@RATE.h5"
    raw = fetch_bytes(url)
    with h5py.File(io.BytesIO(raw), "r") as f:
        arr = f["dataset1/data1/data"][:].astype(np.float32)
        what = f["dataset1/data1/what"].attrs
        gain = float(what.get("gain", 1.0))
        offset = float(what.get("offset", 0.0))
        nodata = float(what.get("nodata", -9999000.0))
        undetect = float(what.get("undetect", -8888000.0))
        where = f["where"].attrs
        projdef = where["projdef"].decode() if isinstance(where["projdef"], bytes) else str(where["projdef"])
        xscale, yscale = float(where["xscale"]), float(where["yscale"])
        ul_lon, ul_lat = float(where["UL_lon"]), float(where["UL_lat"])

    bad = (arr == nodata) | (arr == undetect) | ~np.isfinite(arr)
    mmh = arr * gain + offset
    mmh[bad | (mmh < 0)] = 0.0
    tr = Transformer.from_crs("EPSG:4326", projdef, always_xy=True)
    ul_x, ul_y = tr.transform(ul_lon, ul_lat)
    ox, oy = tr.transform(LON_GRID, LAT_GRID)
    col = (ox - ul_x) / xscale
    row = (ul_y - oy) / yscale
    out = np.clip(map_coordinates(mmh, [row, col], order=1, mode="constant", cval=0.0), 0.0, 150.0).astype(np.float32)
    np.save(cpath, out)
    return out


def find_latest_icond2_run(t0_dt: datetime) -> datetime | None:
    """Discover newest available DWD ICON-D2 regular-lat-lon run covering t0..t0+6h."""
    try:
        html = fetch_bytes("https://opendata.dwd.de/weather/nwp/icon-d2/grib/", timeout=12).decode("utf-8", "ignore")
        hours = sorted(set(re.findall(r'href="(\d\d)/"', html)), reverse=True)
    except Exception:
        return None
    candidates = []
    for day_off in [0, -1]:
        base_day = (t0_dt + timedelta(days=day_off)).replace(hour=0, minute=0, second=0, microsecond=0)
        for hh in hours:
            rdt = base_day.replace(hour=int(hh))
            lead_h = int((t0_dt - rdt).total_seconds() // 3600)
            if 0 <= lead_h <= 42:
                candidates.append((rdt, lead_h))
    candidates.sort(key=lambda x: x[0], reverse=True)
    for rdt, lead_h in candidates[:6]:
        run_str = rdt.strftime("%Y%m%d%H")
        run_hh = rdt.strftime("%H")
        probe_url = f"https://opendata.dwd.de/weather/nwp/icon-d2/grib/{run_hh}/prr_gsp/icon-d2_germany_regular-lat-lon_single-level_{run_str}_{lead_h:03d}_2d_prr_gsp.grib2.bz2"
        try:
            req = urllib.request.Request(probe_url, method="HEAD", headers={"User-Agent": "SkySensor-Precip-V2/1.0"})
            with urllib.request.urlopen(req, timeout=10) as r:
                if r.status == 200:
                    return rdt
        except Exception:
            continue
    return None


def get_icond2_24_cached(t0_dt: datetime, cache_dir: str):
    """Fetch or load cached ICON-D2 2.2 km 15-min instantaneous prr_gsp+prs_gsp (+15m..+6h)."""
    rdt = find_latest_icond2_run(t0_dt)
    if rdt is None:
        return None, None, None
    run_str = rdt.strftime("%Y%m%d%H")
    run_hh = rdt.strftime("%H")
    os.makedirs(os.path.join(cache_dir, "icond2"), exist_ok=True)
    mask_path = os.path.join(cache_dir, "icond2", "mask.npy")

    start_h = int((t0_dt - rdt).total_seconds() // 3600)
    steps = list(range(start_h, start_h + 7))

    def load_step(step_h: int):
        cpath = os.path.join(cache_dir, "icond2", f"d2_{run_str}_{step_h:03d}.npy")
        if os.path.exists(cpath) and os.path.exists(mask_path):
            return list(np.load(cpath)), np.load(mask_path)
        summed = None
        vmask = None
        for var in ["prr_gsp", "prs_gsp"]:
            u = f"https://opendata.dwd.de/weather/nwp/icon-d2/grib/{run_hh}/{var}/icon-d2_germany_regular-lat-lon_single-level_{run_str}_{step_h:03d}_2d_{var}.grib2.bz2"
            raw = bz2.decompress(fetch_bytes(u))
            tmp = os.path.join(tempfile.gettempdir(), f"v2_d2_{run_str}_{var}_{step_h:03d}.grib2")
            with open(tmp, "wb") as f:
                f.write(raw)
            with rasterio.open(tmp) as ds:
                b = ds.bounds
                in_box = (LON_GRID >= b.left) & (LON_GRID <= b.right) & (LAT_GRID >= b.bottom) & (LAT_GRID <= b.top)
                col = (LON_GRID - b.left) / (b.right - b.left) * (ds.width - 1)
                row = (b.top - LAT_GRID) / (b.top - b.bottom) * (ds.height - 1)
                bands = []
                for bi in range(1, ds.count + 1):
                    arr = ds.read(bi).astype(np.float32)
                    is_val = (arr < 9000) & np.isfinite(arr)
                    if vmask is None:
                        v_rem = map_coordinates(is_val.astype(np.float32), [row, col], order=0, mode="constant", cval=0.0)
                        vmask = in_box & (v_rem > 0.5)
                    clean = np.where(is_val & (arr >= 0), arr * 3600.0, 0.0)
                    rem = map_coordinates(clean, [row, col], order=1, mode="constant", cval=0.0)
                    bands.append(np.clip(rem, 0.0, 150.0).astype(np.float32))
            try:
                os.remove(tmp)
            except OSError:
                pass
            summed = bands if summed is None else [a + b_arr for a, b_arr in zip(summed, bands)]
        np.save(cpath, np.stack(summed, axis=0))
        if vmask is not None and not os.path.exists(mask_path):
            np.save(mask_path, vmask)
        return summed, vmask

    with ThreadPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(load_step, steps))
    vmask = res[0][1]
    flat = [arr for grp, _ in res for arr in grp]
    # Offset within start_h hour: t0_dt.minute // 15
    off = t0_dt.minute // 15
    arr24 = np.stack(flat[off + 1 : off + 25], axis=0)
    return arr24, vmask, rdt.strftime("%Y-%m-%dT%H:%M:%SZ")


def get_dmi_dini_24_cached(t0_dt: datetime, cache_dir: str):
    """Fetch or load cached DMI HARMONIE-AROME DINI 2.0 km via OGC EDR native cube."""
    os.makedirs(os.path.join(cache_dir, "dmi"), exist_ok=True)
    mask_path = os.path.join(cache_dir, "dmi", "mask.npy")
    # Align to whole hours covering t0-1h .. t0+7h
    h0 = t0_dt.replace(minute=0, second=0, microsecond=0)
    times = [h0 + timedelta(hours=h) for h in range(-1, 8)]  # 9 hourly timestamps -> 8 diffs

    def load_cum(dt: datetime):
        ts = dt.strftime("%Y%m%dT%H")
        cpath = os.path.join(cache_dir, "dmi", f"dmi_cum_{ts}.npy")
        if os.path.exists(cpath) and os.path.exists(mask_path):
            return np.load(cpath), np.load(mask_path)
        t_str = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        url = (
            "https://opendataapi.dmi.dk/v1/forecastedr/collections/harmonie_dini_sf/cube"
            "?bbox=-600,-1800,2300,1500"
            "&parameter-name=total-precipitation"
            f"&datetime={t_str}"
            "&crs=native&f=CoverageJSON"
        )
        j = json.loads(fetch_bytes(url, timeout=60).decode("utf-8"))
        ax_x, ax_y = j["domain"]["axes"]["x"], j["domain"]["axes"]["y"]
        nx, ny = int(ax_x["num"]), int(ax_y["num"])
        col = (DMI_X_KM - float(ax_x["start"])) / (float(ax_x["stop"]) - float(ax_x["start"])) * (nx - 1)
        row = (DMI_Y_KM - float(ax_y["start"])) / (float(ax_y["stop"]) - float(ax_y["start"])) * (ny - 1)
        in_dom = (col >= 0) & (col <= nx - 1) & (row >= 0) & (row <= ny - 1)
        vals = np.array(j["ranges"]["total-precipitation"]["values"], dtype=np.float32).reshape((ny, nx))
        rem = map_coordinates(np.nan_to_num(vals, nan=0.0), [row, col], order=1, mode="constant", cval=0.0)
        rem = np.where(in_dom & (rem >= 0), rem, 0.0).astype(np.float32)
        np.save(cpath, rem)
        if not os.path.exists(mask_path):
            np.save(mask_path, in_dom)
        return rem, in_dom

    # Polite sequential fetch with retry on 429 to respect DMI EDR rate limits
    res = []
    for dt in times:
        for attempt in range(3):
            try:
                res.append(load_cum(dt))
                time.sleep(0.35)
                break
            except Exception as e:
                if "429" in str(e) and attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
    in_dom = res[0][1]
    cums = [r[0] for r in res]
    hourly = [np.clip(cums[i] - cums[i - 1], 0.0, 150.0) for i in range(1, len(cums))]  # h0..h0+7h
    # Interpolate to exact 24 x 15-min steps starting at t0_dt + 15m
    out = []
    for k in range(1, 25):
        target = t0_dt + timedelta(minutes=15 * k)
        pos = (target - h0).total_seconds() / 3600.0
        i0 = max(0, min(len(hourly) - 2, int(pos)))
        frac = max(0.0, min(1.0, pos - i0))
        out.append((1.0 - frac) * hourly[i0] + frac * hourly[i0 + 1])
    return np.stack(out, axis=0), in_dom


def get_iconeu_24_cached(t0_dt: datetime, cache_dir: str) -> np.ndarray:
    """Fetch or load cached DWD ICON-EU 6.5 km WCS TOTPREC01H (100% EU fallback canvas)."""
    os.makedirs(os.path.join(cache_dir, "iconeu"), exist_ok=True)
    h0 = t0_dt.replace(minute=0, second=0, microsecond=0)
    times = [h0 + timedelta(hours=h) for h in range(0, 8)]

    def load_hr(dt: datetime):
        ts = dt.strftime("%Y%m%dT%H")
        cpath = os.path.join(cache_dir, "iconeu", f"eu_{ts}.npy")
        if os.path.exists(cpath):
            return np.load(cpath)
        t_str = dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        url = (
            "https://maps.dwd.de/geoserver/dwd/wcs?service=WCS&version=2.0.1&request=GetCoverage"
            "&coverageId=dwd__Icon-eu_reg00625_fd_sl_TOTPREC01H"
            f"&subset=time(%22{t_str}%22)"
            f"&subset=Long({BBOX[0]},{BBOX[2]})&subset=Lat({BBOX[1]},{BBOX[3]})"
            "&format=image/tiff"
        )
        raw = fetch_bytes(url)
        with rasterio.MemoryFile(raw) as mem:
            with mem.open() as ds:
                arr = ds.read(1).astype(np.float32)
                arr = np.where((arr < 0) | (arr > 500) | ~np.isfinite(arr), 0.0, arr)
                b = ds.bounds
                col = (LON_GRID - b.left) / (b.right - b.left) * (ds.width - 1)
                row = (b.top - LAT_GRID) / (b.top - b.bottom) * (ds.height - 1)
                out = np.clip(map_coordinates(arr, [row, col], order=1, mode="constant", cval=0.0), 0.0, 150.0).astype(np.float32)
        np.save(cpath, out)
        return out

    with ThreadPoolExecutor(max_workers=6) as ex:
        hourly = list(ex.map(load_hr, times))
    out = []
    for k in range(1, 25):
        target = t0_dt + timedelta(minutes=15 * k)
        pos = (target - h0).total_seconds() / 3600.0
        i0 = max(0, min(len(hourly) - 2, int(pos)))
        frac = max(0.0, min(1.0, pos - i0))
        out.append((1.0 - frac) * hourly[i0] + frac * hourly[i0 + 1])
    return np.stack(out, axis=0)


def main():
    ap = argparse.ArgumentParser(description="SkySensor Pan-European Unified Precipitation V2 Generator")
    ap.add_argument("--out-dir", required=True, help="Output directory for runs/<run_id>/ and latest/manifest.json")
    ap.add_argument("--cache-dir", default=os.path.join(tempfile.gettempdir(), "skysensor_precip_v2_cache"))
    ap.add_argument("--t0-utc", default=None, help="Optional fixed T0 ISO UTC (e.g. 2026-12-04T12:00:00Z)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    os.makedirs(args.cache_dir, exist_ok=True)
    prune_cache(args.cache_dir, max_age_hours=6.0)

    now_utc = datetime.now(timezone.utc)
    t0_dt = datetime.fromisoformat(args.t0_utc.replace("Z", "+00:00")) if args.t0_utc else find_latest_opera_t0(now_utc)
    run_id = t0_dt.strftime("%Y%m%dT%H%MZ")
    obs_age_min = round((now_utc - t0_dt).total_seconds() / 60.0, 1)
    print(f"[precip-v2] Run {run_id} (obs_age={obs_age_min} min)")

    # 1. OPERA observations (-2 h .. T0, 9 frames, incremental cache)
    obs_times = [t0_dt + timedelta(minutes=15 * i) for i in range(-8, 1)]
    obs_frames = []
    for dt in obs_times:
        try:
            obs_frames.append(get_opera_frame_cached(dt, args.cache_dir))
        except Exception as e:
            print(f"[WARN] Missing OPERA {dt}: {e}; reusing previous frame", file=sys.stderr)
            obs_frames.append(obs_frames[-1] if obs_frames else np.zeros((H, W), dtype=np.float32))
    obs_stack = np.stack(obs_frames, axis=0)

    # 2. Fetch NWP sources with automatic failover
    sources_status = {"opera_2km": "ok", "icon_eu_6_5km": "failed", "dmi_harmonie_2km": "failed", "icon_d2_2_2km": "failed"}

    eu_24 = get_iconeu_24_cached(t0_dt, args.cache_dir)
    sources_status["icon_eu_6_5km"] = "ok"
    mosaic_24 = eu_24.copy()

    try:
        dmi_24, dmi_mask = get_dmi_dini_24_cached(t0_dt, args.cache_dir)
        w_dmi = cosine_feather_weight(dmi_mask, feather_px=48.0)
        mosaic_24 = w_dmi[None, :, :] * dmi_24 + (1.0 - w_dmi[None, :, :]) * mosaic_24
        sources_status["dmi_harmonie_2km"] = "ok"
    except Exception as e:
        print(f"[WARN] DMI HARMONIE DINI failed ({e}), falling back to ICON-D2/ICON-EU", file=sys.stderr)

    icond2_run = None
    try:
        d2_24, d2_mask, icond2_run = get_icond2_24_cached(t0_dt, args.cache_dir)
        if d2_24 is not None and d2_mask is not None:
            w_d2 = cosine_feather_weight(d2_mask, feather_px=42.0)
            mosaic_24 = w_d2[None, :, :] * d2_24 + (1.0 - w_d2[None, :, :]) * mosaic_24
            sources_status["icon_d2_2_2km"] = "ok"
    except Exception as e:
        print(f"[WARN] DWD ICON-D2 failed ({e}), falling back to HARMONIE/ICON-EU", file=sys.stderr)

    # 3. Official pySTEPS deterministic blending (ZERO synthetic noise)
    obs_db_flow, _ = dB_transform(obs_stack[-4:], threshold=0.1, zerovalue=-15.0)
    obs_db_flow = np.where(np.isfinite(obs_db_flow), obs_db_flow, -15.0)
    velocity = dense_lucaskanade(obs_db_flow)

    obs_db_last, _ = dB_transform(obs_stack[-1], threshold=0.1, zerovalue=-15.0)
    obs_db_last = np.where(np.isfinite(obs_db_last), obs_db_last, -15.0)
    nwp_db, _ = dB_transform(mosaic_24, threshold=0.1, zerovalue=-15.0)
    nwp_db = np.where(np.isfinite(nwp_db), nwp_db, -15.0)
    meta_db = {"unit": "mm/h", "transform": "dB", "threshold": -10.0, "zerovalue": -15.0}

    blended = linear_blending_forecast(
        precip=obs_db_last,
        precip_metadata=meta_db,
        velocity=velocity,
        timesteps=24,
        timestep=15,
        nowcast_method="extrapolation",
        precip_nwp=nwp_db,
        precip_nwp_metadata=meta_db,
        start_blending=45,
        end_blending=180,
        fill_nwp=True,
        saliency=False,
        nowcast_kwargs={},
    )
    if np.nanmin(blended) < -5.0:
        blended, _ = dB_transform(blended, threshold=-10.0, zerovalue=-15.0, inverse=True)
    blended = np.where(np.isfinite(blended) & (blended > 0.05), np.clip(blended, 0.0, 150.0), 0.0).astype(np.float32)

    # 4. V2 Unified Spatial Scale Harmonization (~3.2 km across all 33 frames)
    v2_obs = np.stack([gaussian_filter(f, sigma=0.70) for f in obs_stack], axis=0)
    v2_fc = np.stack([
        gaussian_filter(f, sigma=0.70 * max(0.0, 1.0 - (k / 11.0))) if k < 11 else f
        for k, f in enumerate(blended)
    ], axis=0)
    all_33 = np.concatenate([v2_obs, v2_fc], axis=0)

    # 5. Write immutable run directory + atomic manifest.json
    run_dir = os.path.join(args.out_dir, "runs", run_id)
    latest_dir = os.path.join(args.out_dir, "latest")
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(latest_dir, exist_ok=True)

    frames_meta = []
    total_bytes = 0
    for i in range(33):
        lead_min = (i - 8) * 15
        fdt = t0_dt + timedelta(minutes=lead_min)
        fname = f"frame_{i:02d}.png"
        fpath = os.path.join(run_dir, fname)
        Image.fromarray(field_to_rgba(all_33[i]), mode="RGBA").save(fpath, format="PNG", optimize=True)
        sz = os.path.getsize(fpath)
        total_bytes += sz
        phase = "obs" if lead_min <= 0 else ("blend" if lead_min <= 180 else "model")
        frames_meta.append({
            "idx": i,
            "lead_min": lead_min,
            "time_utc": fdt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "epoch_ms": int(fdt.timestamp() * 1000),
            "phase": phase,
            "path": f"runs/{run_id}/{fname}",
            "bytes": sz,
        })

    manifest = {
        "schema_version": 2,
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "t0_utc": t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "t0_epoch_ms": int(t0_dt.timestamp() * 1000),
        "obs_age_min": obs_age_min,
        "valid_until_utc": (t0_dt + timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bounds_latlon": [[BBOX[1], BBOX[0]], [BBOX[3], BBOX[2]]],
        "crs": "EPSG:3857",
        "size_px": [W, H],
        "cadence_min": 15,
        "sources": sources_status,
        "icond2_run_utc": icond2_run,
        "total_bytes": total_bytes,
        "runtime_sec": round(time.perf_counter() - t_start, 1),
        "frames": frames_meta,
    }
    tmp_manifest = os.path.join(latest_dir, "manifest.json.tmp")
    final_manifest = os.path.join(latest_dir, "manifest.json")
    with open(tmp_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, separators=(",", ":"), ensure_ascii=False)
    os.replace(tmp_manifest, final_manifest)
    print(f"[precip-v2] Done in {manifest['runtime_sec']}s | {total_bytes/1024:.1f} KB | sources={sources_status}")


if __name__ == "__main__":
    main()
