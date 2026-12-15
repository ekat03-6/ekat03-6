#!/usr/bin/env python3
"""Prototype public-only ACE/SDO input fetcher for Benchlab.

IMPORTANT: Observation time is NOT publication time. Collected URLs, UTC fetch
stamps and SHA256 are audit aids, not proof that a value was public by t0.
Do not claim official t0 compliance until data-publication evidence is checked.
"""
from __future__ import annotations
import argparse
import concurrent.futures
from datetime import datetime, timezone, timedelta
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import urljoin, urlencode

import numpy as np
import pandas as pd
import requests
from PIL import Image

RTSW_URL = 'https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json'
ACE_TEXT_URL = 'https://services.swpc.noaa.gov/text/ace-swepam.txt'
ACE_MONTH_URL = 'https://sohoftp.nascom.nasa.gov/sdb/ace/monthly/{ym}_ace_swepam_1h.txt'
SDO_BROWSE_URL = 'https://sdo.gsfc.nasa.gov/assets/img/browse/{y:04d}/{m:02d}/{d:02d}/'
HELIOVIEWER_API = 'https://api.helioviewer.org/v2'
HELIOVIEWER_SOURCE_IDS = {193: 11, 211: 12}
SDO_SLOT_TOLERANCE = pd.Timedelta(hours=6)
UA = 'BenchlabSolarWind/1.0 (public research; no credentials)'
MISSING = [-9999.9, 9999.9, 9999, -999.9, -100000.0]
ACE_COLS = ['bulk_speed', 'proton_density', 'ion_temp']
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def utc_stamp():
    return datetime.now(timezone.utc).isoformat()


def get_bytes(url, max_bytes=8_000_000):
    """HTTP fetch with retries for temporary errors."""
    retry_status = {429, 500, 502, 503, 504}
    last_error = None

    for attempt in range(1, 4):
        try:
            with requests.get(
                url,
                headers={'User-Agent': UA, 'Accept': '*/*'},
                timeout=(15, 30)
            ) as resp:
                resp.raise_for_status()
                body = resp.content

            if len(body) > max_bytes:
                raise ValueError(
                    f'Response too large ({len(body)} bytes): {url}'
                )
            return body

        except (requests.exceptions.Timeout,
                requests.exceptions.ConnectionError) as exc:
            last_error = exc

        except requests.exceptions.HTTPError as exc:
            if exc.response is None or exc.response.status_code not in retry_status:
                raise
            last_error = exc

        if attempt == 3:
            raise RuntimeError(
                f'HTTP fetch failed after 3 attempts: {url}'
            ) from last_error

        print(f'[HTTP RETRY] {attempt}/3: {url}: {last_error}', flush=True)
        time.sleep(attempt)


def raw_manifest_entry(url, data, **extra):
    return {'url': url, 'fetched_at_utc': utc_stamp(),
            'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data), **extra}


def clean_frame(data: pd.DataFrame):
    out = pd.DataFrame(index=data.index)
    for c in ACE_COLS:
        x = pd.to_numeric(data[c], errors='coerce').replace(MISSING, np.nan).astype(float)
        x[~np.isfinite(x) | (x <= 0)] = np.nan
        out[c] = x
    out.loc[(out['bulk_speed'] <= 150) | (out['bulk_speed'] > 1500), 'bulk_speed'] = np.nan
    out.loc[out['proton_density'] > 10000, 'proton_density'] = np.nan
    out.loc[out['ion_temp'] > 1e9, 'ion_temp'] = np.nan
    return out.astype(np.float32)


def parse_rtsw(data: bytes, cutoff: pd.Timestamp):
    payload = json.loads(data.decode('utf-8'))
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
        raise ValueError('Unexpected NOAA 2026 RTSW structure')
    frame = pd.DataFrame(payload)
    required = {'time_tag', 'source', 'proton_speed', 'proton_density', 'proton_temperature'}
    if required - set(frame.columns):
        raise ValueError('RTSW columns changed: '+repr(sorted(required - set(frame.columns))))
    # NEVER treat DSCOVR/IMAP/SOLAR-1 as ACE without a separately validated model.
    frame = frame.loc[frame['source'].astype(str).str.upper().str.contains(r'\bACE\b', regex=True)].copy()
    if frame.empty:
        return pd.DataFrame(columns=ACE_COLS, dtype=np.float32)
    frame.index = pd.to_datetime(frame['time_tag'], utc=True, errors='coerce')
    frame = frame.loc[frame.index.notna() & (frame.index <= cutoff)]
    x = frame[['proton_speed', 'proton_density', 'proton_temperature']].copy()
    x.columns = ACE_COLS
    x = clean_frame(x)
    return x.resample('1h', closed='right', label='right').mean().astype(np.float32)


def parse_ace_text(data: bytes, cutoff: pd.Timestamp, shift_hour=False):
    text = data.decode('utf-8', errors='replace')
    rows = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 10 or not fields[0].isdigit() or len(fields[0]) != 4:
            continue
        try:
            year, month, day = map(int, fields[:3])
            sec = float(fields[5])
            status = int(fields[6])
            dens, speed, temp = map(float, fields[7:10])
            stamp = pd.Timestamp(datetime(year, month, day, tzinfo=timezone.utc)) + pd.Timedelta(seconds=sec)
            if shift_hour:
                stamp += pd.Timedelta(hours=1)
            if stamp <= cutoff:
                rows.append((stamp, speed, dens, temp, status))
        except (ValueError, OverflowError):
            continue
    if not rows:
        return pd.DataFrame(columns=ACE_COLS, dtype=np.float32)
    df = pd.DataFrame(rows, columns=['time', *ACE_COLS, 'status']).set_index('time').sort_index()
    x = clean_frame(df[ACE_COLS])
    x.loc[df['status'] != 0, :] = np.nan
    return x.resample('1h', closed='right', label='right').mean().astype(np.float32)


def selected_sdo_listing(body: bytes, browse_url, cutoff: pd.Timestamp, wave: int):
    text = body.decode('utf-8', errors='replace')
    pat = re.compile(rf'href=["\']((\d{{8}})_(\d{{6}})_512_{wave:04d}\.jpg)["\']', re.IGNORECASE)
    found = []
    for match in pat.finditer(text):
        name, day, hhmmss = match.groups()
        t = pd.Timestamp(datetime.strptime(day+hhmmss, '%Y%m%d%H%M%S'), tz='UTC')
        if t <= cutoff:
            found.append((t, urljoin(browse_url, name)))
    return found


def _fetch_one(item):
    name, url = item
    body = get_bytes(url)
    return name, body, raw_manifest_entry(url, body)


def fetch_sdo_browse_index(browse_url):
    """Fetch NASA browse index, preferring Apache filename filtering.

    A normal daily index can exceed the original 1.5 MB cap. A filtering
    query is only an optimization: servers that ignore it are supported too.
    Never fabricate image filenames or relax the pre-t0 selection window.
    """
    # Apache mod_autoindex supports P=<glob>. We need both 0193 and 0211.
    filtered_url = browse_url + '?P=*512_0*.jpg'
    failures = []
    for url in (filtered_url, browse_url):
        try:
            raw = get_bytes(url, max_bytes=16_000_000)
            # Some hosts ignore P, others send a valid but empty listing.
            c193 = selected_sdo_listing(raw, browse_url, pd.Timestamp.max.tz_localize('UTC'), 193)
            c211 = selected_sdo_listing(raw, browse_url, pd.Timestamp.max.tz_localize('UTC'), 211)
            if c193 or c211:
                return raw, {'url':url, 'records_193':len(c193),
                             'records_211':len(c211), 'bytes':len(raw)}
            failures.append(f'{url}: HTTP OK but 512x512 AIA193/211 matching filenames = 0 (bytes={len(raw)})')
        except Exception as exc:
            failures.append(f'{url}: {type(exc).__name__}: {exc}')
    raise RuntimeError('SDO index retrieval failed: ' + ' | '.join(failures))


def get_sdo_source_map(t0, sdo_cutoff, threads, entries):
    slots = [t0 - pd.Timedelta(hours=h) for h in range(108, -1, -12)]
    requests_to_make = {}
    for slot in slots:
        for wave in (193, 211):
            for day in (slot, slot - pd.Timedelta(hours=6)):
                u = SDO_BROWSE_URL.format(y=day.year, m=day.month, d=day.day)
                requests_to_make[u] = u
    listings = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        futures = {pool.submit(fetch_sdo_browse_index, u): u for u in requests_to_make}
        for future in concurrent.futures.as_completed(futures):
            u = futures[future]
            try:
                b, meta = future.result()
                listings[u] = b
                entries.append(raw_manifest_entry(meta['url'], b, kind='sdo_index',
                                                  records_193=meta['records_193'],
                                                  records_211=meta['records_211']))
            except Exception as e:
                entries.append({'url':u, 'error':str(e), 'kind':'sdo_index'})
    selected = []
    for slot in slots:
        for wave in (193, 211):
            candidates = []
            limit = min(slot, sdo_cutoff)
            for day in (slot, slot - pd.Timedelta(hours=6)):
                u = SDO_BROWSE_URL.format(y=day.year, m=day.month, d=day.day)
                if u in listings:
                    candidates += selected_sdo_listing(listings[u], u, limit, wave)
            candidates = [(ts,u) for ts,u in candidates if pd.Timedelta(0) <= slot-ts <= pd.Timedelta(hours=6)]
            if not candidates:
                relevant = [x for x in entries if x.get('kind') == 'sdo_index' and
                            x.get('url', '').split('?')[0] in {
                                SDO_BROWSE_URL.format(y=d.year,m=d.month,d=d.day)
                                for d in (slot, slot-pd.Timedelta(hours=6))}]
                failures = [x['error'] for x in relevant if 'error' in x]
                diag = ('; '.join(failures)[:900] if failures else
                        'index downloaded; no matching file in permitted 6h interval')
                raise RuntimeError(f'SDO {wave}Å no 512x512 observation within 6h at/before {slot.isoformat()} '
                                   f'(limited to {limit.isoformat()}). Detail: {diag}')
            ts, u = max(candidates, key=lambda p:p[0])
            selected.append({'slot':slot.isoformat(), 'wave':wave,
                             'observation_time_utc':ts.isoformat(), 'url':u})
    return selected


def sdo_to_array(data: bytes):
    # Do not replace with Pillow's resize: the frozen training input used SunPy resample.
    from sunpy.image.resample import resample
    with Image.open(io.BytesIO(data)) as im:
        if im.format != 'JPEG' or im.size != (512, 512):
            raise ValueError(f'Unexpected SDO JPEG; format={im.format} size={im.size}')
        a = np.asarray(im.convert('L'), dtype=np.float32)
    a = np.asarray(resample(a, (64, 64), method='linear', center=True), dtype=np.float32) / 255
    if a.shape != (64, 64) or not np.isfinite(a).all():
        raise ValueError('SDO image preprocessing failed')
    return a


def _browse_url(ts):
    return SDO_BROWSE_URL.format(y=ts.year, m=ts.month, d=ts.day)


def _index_urls_for_slots(slots):
    return sorted({_browse_url(d) for slot in slots
                   for d in (slot, slot-pd.Timedelta(hours=6))})


def _load_browse_indexes(slots, threads, entries):
    """Parallel, de-duplicated daily index fetch; an index error is not a missing image."""
    listings = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        futures = {pool.submit(fetch_sdo_browse_index, u): u
                   for u in _index_urls_for_slots(slots)}
        for future in concurrent.futures.as_completed(futures):
            url = futures[future]
            try:
                body, meta = future.result()
                listings[url] = body
                entries.append(raw_manifest_entry(meta['url'], body, kind='sdo_index',
                                                   records_193=meta['records_193'],
                                                   records_211=meta['records_211']))
            except Exception as exc:
                entries.append({'url':url, 'kind':'sdo_index',
                                'error':f'{type(exc).__name__}: {exc}'})
    return listings


def _sdo_frame_info(slot, wave, observation, url, source, *, proxy_slot=None,
                    image_id=None, listing_url=None):
    age_hours = (slot-observation).total_seconds()/3600.
    rotation_days = (slot-proxy_slot).total_seconds()/86400. if proxy_slot is not None else 0.
    return dict(slot=slot.isoformat(), wave=wave,
                observation_time_utc=observation.isoformat(), url=url, source=source,
                fallback_used=(source!='nasa_browse'),
                proxy_slot_utc=proxy_slot.isoformat() if proxy_slot is not None else None,
                solar_rotation_days=round(rotation_days,5) if proxy_slot is not None else None,
                observation_age_hours=round(age_hours,4),
                image_id=image_id, listing_url=listing_url,
                # These two flags must remain false until separately proven.
                publication_time_verified=False,
                equivalent_to_training_image_unverified=(source.startswith('helioviewer') or proxy_slot is not None))


def _try_nasa_image(slot, wave, source_slot, cutoff, listings, entries, *, rotated=False):
    """Use the closest real browse image BEFORE source_slot; retry older valid files."""
    bound = min(source_slot, cutoff)
    candidates = []
    for day in (source_slot, source_slot-pd.Timedelta(hours=6)):
        index_url = _browse_url(day)
        if index_url in listings:
            candidates.extend((ts, url, index_url) for ts,url in
                              selected_sdo_listing(listings[index_url], index_url, bound, wave)
                              if pd.Timedelta(0) <= source_slot-ts <= SDO_SLOT_TOLERANCE)
    for ts,url,index_url in sorted(set(candidates), reverse=True)[:3]:
        try:
            raw = get_bytes(url, max_bytes=4_000_000)
            arr = sdo_to_array(raw)
            entries.append(raw_manifest_entry(url, raw, kind='sdo_jpeg',
                                              wave=wave, observation_time_utc=ts.isoformat()))
            return arr, _sdo_frame_info(slot, wave, ts, url,
                                        'nasa_browse_rotation27' if rotated else 'nasa_browse',
                                        proxy_slot=source_slot if rotated else None,
                                        listing_url=index_url)
        except Exception as exc:
            entries.append({'url':url,'kind':'sdo_jpeg','wave':wave,
                            'error':f'{type(exc).__name__}: {exc}'})
    return None


def _parse_helioviewer_time(value):
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize('UTC')
    return ts.tz_convert('UTC')


def _try_helioviewer_image(slot, wave, source_slot, cutoff, entries, *, rotated=False):
    """Inspect closest-image metadata BEFORE download; reject future and stale frames.

    getClosestImage returns the *closest*, not necessarily the previous image.
    We retry with earlier query instants, but never accept a future timestamp.
    """
    bound = min(source_slot, cutoff)
    candidate = None
    errors = []
    for minutes_back in (0, 10, 30, 60, 120, 240, 350):
        query = bound-pd.Timedelta(minutes=minutes_back)
        if source_slot-query > SDO_SLOT_TOLERANCE:
            continue
        date = query.strftime('%Y-%m-%dT%H:%M:%SZ')
        meta_url = HELIOVIEWER_API+'/getClosestImage/?'+urlencode({
            'date':date,'sourceId':HELIOVIEWER_SOURCE_IDS[wave]})
        try:
            body = get_bytes(meta_url, max_bytes=2_000_000)
            entries.append(raw_manifest_entry(meta_url,body,kind='helioviewer_metadata',wave=wave))
            meta = json.loads(body.decode('utf-8'))
            if not isinstance(meta,dict) or 'id' not in meta or 'date' not in meta:
                errors.append(f'Invalid metadata at {date}: {str(meta)[:100]}')
                continue
            ts = _parse_helioviewer_time(meta['date'])
            if not (ts <= cutoff and pd.Timedelta(0) <= source_slot-ts <= SDO_SLOT_TOLERANCE):
                errors.append(f'Out-of-window metadata image at {ts.isoformat()} for {date}')
                continue
            name = str(meta.get('name',''))
            if name and (str(wave) not in name or 'AIA' not in name.upper()):
                errors.append(f'Unexpected source {name!r} for wave={wave}')
                continue
            candidate=(ts,meta['id'],meta_url)
            break
        except Exception as exc:
            errors.append(f'{type(exc).__name__}: {exc}')
            # Service/network failures are not an observation-time issue.
            # Retrying seven timestamps against a failed endpoint can exceed
            # the competition's 15-minute end-to-end runtime budget.
            break
    if candidate is None:
        entries.append({'kind':'helioviewer_search', 'wave':wave,
                        'source_slot_utc':source_slot.isoformat(),
                        'error':' | '.join(errors[-4:]) or 'No eligible Helioviewer metadata'})
        return None
    ts, image_id, meta_url = candidate
    image_url = HELIOVIEWER_API+'/downloadImage/?'+urlencode({'id':image_id, 'width':512,'type':'jpg'})
    try:
        raw = get_bytes(image_url, max_bytes=8_000_000)
        arr = sdo_to_array(raw)
        entries.append(raw_manifest_entry(image_url,raw,kind='helioviewer_jpeg',
                                          wave=wave, image_id=image_id,
                                          observation_time_utc=ts.isoformat()))
        return arr, _sdo_frame_info(slot,wave,ts,image_url,
                                     'helioviewer_rotation27' if rotated else 'helioviewer',
                                     proxy_slot=source_slot if rotated else None,
                                     image_id=image_id,listing_url=meta_url)
    except Exception as exc:
        entries.append({'url':image_url,'kind':'helioviewer_jpeg', 'wave':wave,
                        'error':f'{type(exc).__name__}: {exc}'})
        return None


def fetch_sdo(t0, cutoff, threads, entries, *, enable_helioviewer=True,
              enable_rotation=True, rotation_days=27.0,
              enable_interpolation=True, max_interpolation_gap_hours=36.0):
    """Priority: NASA current -> Helioviewer current -> linear fill -> -27d.

    27-day images are a *physical proxy*, not the missing current observation.
    They must be separately validated on held-out time blocks before competition.
    """
    if not 26 <= rotation_days <= 29:
        raise ValueError('rotation_days must be in range 26..29')
    slots = [t0-pd.Timedelta(hours=h) for h in range(108,-1,-12)]
    tasks = [(k,wave,slot) for k,slot in enumerate(slots) for wave in (193,211)]
    results={}
    listings = _load_browse_indexes(slots,threads,entries)

    def run_stage(remaining, stage, index_map=None):
        def one(task):
            k,wave,slot=task
            proxy=slot-pd.Timedelta(days=rotation_days) if stage.endswith('rotation') else slot
            if stage.startswith('nasa'):
                result = _try_nasa_image(slot,wave,proxy,cutoff,index_map,entries,
                                         rotated=stage.endswith('rotation'))
            else:
                result = _try_helioviewer_image(slot,wave,proxy,cutoff,entries,
                                                rotated=stage.endswith('rotation'))
            return k,wave,result
        with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
            futures = {pool.submit(one,task):task for task in remaining}
            for fut in concurrent.futures.as_completed(futures):
                k,wave,result = fut.result()
                if result is not None:
                    results[(k,wave)]=result
        return [task for task in tasks if (task[0],task[1]) not in results]

    remaining=run_stage(tasks,'nasa',listings)
    if remaining and enable_helioviewer:
        remaining=run_stage(remaining,'helioviewer')
    if remaining and enable_interpolation:
        if __package__:
            from .sdo_interpolation import fill_sdo_by_time
        else:
            from sdo_interpolation import fill_sdo_by_time
        fills = fill_sdo_by_time(slots, results, cutoff,
                                 max_gap_hours=max_interpolation_gap_hours)
        if fills:
            entries.append({'kind':'sdo_interpolation_summary',
                            'count':len(fills),
                            'max_gap_hours':float(max_interpolation_gap_hours)})
        remaining=[task for task in tasks if (task[0],task[1]) not in results]
    if remaining and enable_rotation:
        proxy_slots=[task[2]-pd.Timedelta(days=rotation_days) for task in remaining]
        older_indexes=_load_browse_indexes(proxy_slots,threads,entries)
        remaining=run_stage(remaining,'nasa_rotation',older_indexes)
        if remaining and enable_helioviewer:
            remaining=run_stage(remaining,'helioviewer_rotation')
    if remaining:
        details=', '.join(f'{wave}A@{slot.isoformat()}' for _,wave,slot in remaining)
        raise RuntimeError(f'SDO source cascade exhausted: {details}. '
                           'Check retrieval_records and preserve actual observation timestamps.')
    frames=[]; selected=[]
    for k,slot in enumerate(slots):
        pair=[]
        for wave in (193,211):
            arr,info=results[(k,wave)]
            pair.append(arr); selected.append(info)
        frames.append(np.stack(pair))
    return np.stack(frames)[np.newaxis,...].astype(np.float32),selected


def fetch_ace(t0, cutoff, threads, entries):
    start = t0 - pd.Timedelta(hours=239)
    months = sorted({x.strftime('%Y%m') for x in pd.date_range(start, t0, freq='D')} |
                    {start.strftime('%Y%m'), t0.strftime('%Y%m')})
    jobs = {'rtsw':RTSW_URL, 'ace_text':ACE_TEXT_URL}
    jobs.update({f'month_{ym}':ACE_MONTH_URL.format(ym=ym) for ym in months})
    raw={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        futures={pool.submit(get_bytes,url,8_000_000):name for name,url in jobs.items()}
        for future in concurrent.futures.as_completed(futures):
            name=futures[future]
            try:
                body=future.result()
                raw[name]=body
                entries.append(raw_manifest_entry(jobs[name],body,kind='ace_feed',name=name))
            except Exception as e:
                entries.append({'url':jobs[name], 'error':repr(e), 'kind':'ace_feed', 'name':name})
    dfs=[]
    for name in ('rtsw','ace_text', *[f'month_{ym}' for ym in months]):
        if name not in raw: continue
        try:
            if name == 'rtsw':df=parse_rtsw(raw[name],cutoff)
            else: df=parse_ace_text(raw[name],cutoff, shift_hour=name.startswith('month_'))
            if not df.empty:
                df=df.loc[~df.index.duplicated(keep='last')]
                dfs.append(df)
        except Exception as e:
            entries.append({'name':name,'error':'parse_error '+repr(e)})
    # More real-time data takes precedence for each nonmissing (hour, column).
    index = pd.date_range(start, t0, freq='1h', tz='UTC')
    combined = pd.DataFrame(index=index, columns=ACE_COLS, dtype=np.float32)
    for df in dfs:
        # combine_first would preserve the first non-null value; use only within time window.
        df=df.reindex(index)
        combined=combined.combine_first(df)
    valid_speed = combined['bulk_speed'].dropna()
    if valid_speed.empty:
        raise RuntimeError('No ACE SPEED observations in requested 240h. Refusing fallback from another satellite.')
    vlast = float(valid_speed.iloc[-1])
    last_valid = valid_speed.index[-1]
    if t0 - last_valid > pd.Timedelta(hours=6):
        raise RuntimeError(f'Latest ACE speed is stale: {last_valid}, t0={t0}')
    return combined, vlast, {'last_ace_speed_time_utc':last_valid.isoformat(),
                              'observed_fraction':{col:float(combined[col].notna().mean()) for col in ACE_COLS}}


def create_live_inputs(*, t0, output_dir, io_threads=4, lag_minutes=60,
                       enable_helioviewer=True, enable_rotation=True,
                       rotation_days=27.0, enable_interpolation=True,
                       max_interpolation_gap_hours=36.0):
    """DATA ONLY: fetch & prepare features, save NPZ + manifest, no model loads.

    No fallback to fake ACE/SDO data. Any failure writes a failure_manifest.
    The feature extractor is the frozen training function, NOT a new heuristic.
    """
    if not 1 <= io_threads <= 4 or not 0 <= lag_minutes <= 360:
        raise ValueError('io_threads range 1..4, lag_minutes range 0..360')
    if not 26 <= rotation_days <= 29:
        raise ValueError('rotation_days range 26..29')
    t0=pd.Timestamp(t0)
    if t0.tzinfo is None:
        raise ValueError('t0 must have explicit UTC timezone')
    t0=t0.tz_convert('UTC')
    if pd.Timestamp.now(tz='UTC') < t0:
        raise ValueError('future t0 is forbidden')
    cutoff=t0-pd.Timedelta(minutes=lag_minutes)
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    stamp=time.perf_counter()
    records=[]
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as outer:
            fut_ace=outer.submit(fetch_ace,t0,cutoff,io_threads,records)
            fut_sdo=outer.submit(fetch_sdo,t0,cutoff,io_threads,records,
                                 enable_helioviewer=enable_helioviewer,
                                 enable_rotation=enable_rotation,
                                 rotation_days=rotation_days,
                                 enable_interpolation=enable_interpolation,
                                 max_interpolation_gap_hours=max_interpolation_gap_hours)
            ace,vlast,ace_info=fut_ace.result()
            images,sdo_info=fut_sdo.result()
        if len(ace)!=240 or images.shape!=(1,10,2,64,64):
            raise ValueError('Input shape contract mismatch')
        # This is the exact same preprocessing used by the existing ACE model.
        # Check ACE feasibility before marking snapshot as successfully created.
        from train_ace_only_nasa_ab_v1 import feature_from_240
        ace_features = np.asarray(feature_from_240(ace.to_numpy(dtype=np.float64),
                                                   max_gap=72), dtype=np.float32)
        if ace_features.shape!=(20,6) or not np.isfinite(ace_features).all():
            raise ValueError('ACE training preprocessing failed or returned invalid values')
        if not np.isfinite(images).all():
            raise ValueError('Non-finite SDO input tensor')
        result_npz=output_dir/'inputs.npz'
        np.savez_compressed(result_npz,
                            t0_utc=np.asarray(t0.isoformat()),
                            ace_context_hourly=ace.to_numpy(dtype=np.float32),
                            ace_features=ace_features[np.newaxis,...],
                            images=images, vlast_raw=np.float32(vlast))
        sources=sorted({f['source'] for f in sdo_info})
        manifest={
            't0_utc':t0.isoformat(), 'allowed_observation_cutoff_utc':cutoff.isoformat(),
            'lag_minutes':lag_minutes,'ace_info':ace_info,'sdo_frames':sdo_info,
            'sdo_source_counts':{source:sum(f['source']==source for f in sdo_info) for source in sources},
            'sdo_interpolation_count':sum(f['source']=='temporal_linear_interpolation' for f in sdo_info),
            'sdo_27day_fallback_count':sum('rotation27' in f['source'] for f in sdo_info),
            'sdo_helioviewer_count':sum('helioviewer' in f['source'] for f in sdo_info),
            'sdo_proxy_scientific_validation_complete':False,
            'retrieval_records':records,
            'fetch_seconds':round(time.perf_counter()-stamp,3),
            'publication_available_by_t0_verified':False,
            'warning':'Observation-time cutoff does NOT prove public availability by t0.',
            'ace_feature_method':'train_ace_only_nasa_ab_v1.feature_from_240(max_gap=72)',
        }
        manifest_path=output_dir/'manifest.json'
        manifest_path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
        (output_dir/'failure_manifest.json').unlink(missing_ok=True)
        return {'inputs_path':result_npz,'manifest_path':manifest_path,'manifest':manifest}
    except Exception as e:
        failure={
            'status':'failed','t0_utc':t0.isoformat(), 'cutoff_utc':cutoff.isoformat(),
            'error':f'{type(e).__name__}: {e}', 'retrieval_records':records,
            'elapsed_seconds':round(time.perf_counter()-stamp,3),
            'publication_available_by_t0_verified':False,
            'ace_failure_policy':'fail_closed; no unvalidated SDO-only switch',
        }
        out=output_dir/'failure_manifest.json'
        out.write_text(json.dumps(failure,indent=2,ensure_ascii=False),encoding='utf-8')
        # On a rerun, do not leave a successful-looking old snapshot around.
        (output_dir/'inputs.npz').unlink(missing_ok=True)
        (output_dir/'manifest.json').unlink(missing_ok=True)
        print(f'[ERROR] {failure["error"]}\n[DIAGNOSTICS] {out}',flush=True)
        raise


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--t0',required=True)
    ap.add_argument('--output-dir',type=Path,default=Path('live_inputs'))
    ap.add_argument('--lag-minutes',type=int,default=60)
    ap.add_argument('--io-threads',type=int,default=4)
    ap.add_argument('--no-helioviewer',action='store_true')
    ap.add_argument('--no-rotation-fallback',action='store_true')
    ap.add_argument('--no-interpolation',action='store_true')
    ap.add_argument('--max-interpolation-gap-hours',type=float,default=36.0)
    ap.add_argument('--rotation-days',type=float,default=27.0)
    args=ap.parse_args()
    result=create_live_inputs(t0=args.t0, output_dir=args.output_dir,
                              lag_minutes=args.lag_minutes,io_threads=args.io_threads,
                              enable_helioviewer=not args.no_helioviewer,
                              enable_rotation=not args.no_rotation_fallback,
                              enable_interpolation=not args.no_interpolation,
                              max_interpolation_gap_hours=args.max_interpolation_gap_hours,
                              rotation_days=args.rotation_days)
    m=result['manifest']
    print('Wrote inputs.npz & manifest.json; publication-time eligibility NOT VERIFIED')
    print('ACE observed fraction:',m['ace_info']['observed_fraction'])
    print('Latest ACE sample:',m['ace_info']['last_ace_speed_time_utc'])
    print('SDO sources:',m['sdo_source_counts'])
    print('SDO linear interpolation count:',m['sdo_interpolation_count'])
    print('SDO 27-day proxy count:',m['sdo_27day_fallback_count'])
    print('Fetch seconds:',m['fetch_seconds'])


if __name__=='__main__':main()
