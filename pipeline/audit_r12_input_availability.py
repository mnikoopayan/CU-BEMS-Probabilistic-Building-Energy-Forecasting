from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from paths import ROOT, SAVED
WEATHER = {'temp': 'Outdoor_Temp', 'rhum': 'Outdoor_RH', 'wspd': 'Outdoor_WindSpeed'}
LOCAL_TZ = 'Asia/Bangkok'
LOOKBACK = 24


def cached_weather(index):
    from meteostat import Base, Hourly, Point

    Base.cache_dir = str(ROOT / '.meteostat')
    Base.max_age = 2**31
    Base.autoclean = False

    def cache_miss(endpoint, filename, *args, **kwargs):
        raise RuntimeError(f'Weather cache miss: {filename}')

    with patch('meteostat.interface.stations.load_handler', cache_miss), patch(
        'meteostat.interface.timeseries.load_handler', cache_miss
    ):
        return Hourly(Point(13.7563, 100.5018), index[0], index[-1]).fetch()[list(WEATHER)].rename(columns=WEATHER)


def split_bounds(n):
    a, b = int(n * .70), int(n * .85)
    return {'train': (0, a), 'validation': (a, b), 'test': (b, n)}


def count_future(donors, origin, start, end, horizon):
    n = end - start - LOOKBACK - horizon + 1
    windows = np.lib.stride_tricks.sliding_window_view(donors[start:end], LOOKBACK)[:n]
    issue_times = origin[start + LOOKBACK : start + LOOKBACK + len(windows)]
    late = windows > issue_times[:, None]
    at_issue = windows == issue_times[:, None]
    return {
        'windows': len(late),
        'affected': int(late.any(axis=1).sum()),
        'lookback_slots_after_issuance': int(late.sum()),
        'lookback_slots_at_issuance': int(at_issue.sum()),
    }


def as_local_naive(index):
    return index.tz_localize('UTC').tz_convert(LOCAL_TZ).tz_localize(None)


def audit_floor(floor, destination, check_local_weather_cache=False):
    path = ROOT / 'data' / 'raw' / f'Floor{floor}.csv'
    raw = pd.read_csv(path, usecols=lambda col: col == 'Date' or col.endswith('(kW)'))
    raw.index = pd.to_datetime(raw.pop('Date'), format='mixed')
    assert raw.index.is_monotonic_increasing and raw.index.is_unique
    power_past = raw.ffill()
    power_submitted = power_past.bfill()
    backed = power_past.isna() & power_submitted.notna()
    power_donors = pd.DataFrame({c: pd.Series(raw.index.where(raw[c].notna()), index=raw.index).bfill().where(backed[c]) for c in raw})
    power_donor_hour = power_donors.max(axis=1).resample('h').max()
    power_backfilled = backed.sum(axis=1).resample('h').sum()
    power_forward = (raw.isna() & power_past.notna()).sum(axis=1).resample('h').sum()
    power_hourly = power_submitted.sum(axis=1).resample('h').mean()
    # Preserve measured-hour outcomes where a leading power gap has no past observation.
    past_hourly = power_past.sum(axis=1, min_count=len(raw.columns)).resample('h').mean()
    past_valid = power_past.notna().all(axis=1).resample('h').sum().eq(raw.resample('h').size())
    idx = power_hourly.index

    if check_local_weather_cache:
        observed = cached_weather(idx).reindex(idx).notna()
    else:
        snapshot = pd.read_csv(
            SAVED / f"r12_audit/floor{floor}_alignment.csv",
            index_col="hour_start_bangkok", parse_dates=["hour_start_bangkok", "latest_weather_donor"],
        ).reindex(idx)
        # In the audited archive all three series were present on every joined hour.
        assert snapshot["latest_weather_donor"].notna().all()
        assert np.array_equal(snapshot["latest_weather_donor"].to_numpy(), as_local_naive(idx).to_numpy())
        observed = pd.DataFrame(True, index=idx, columns=list(WEATHER.values()))
    weather_dates = pd.Series(as_local_naive(idx), index=idx)
    weather_donors = []
    for col in observed:
        date = weather_dates.where(observed[col])
        # Filled interior and leading cells can use the subsequent sample, if any.
        weather_donors.append(date.bfill().fillna(date.ffill()))
    weather_donor_hour = pd.concat(weather_donors, axis=1).max(axis=1)

    audit = {
        'floor': floor,
        'power_channels': len(raw.columns),
        'power_missing_cells': int(raw.isna().sum().sum()),
        'weather_timezone': 'UTC',
        'building_timezone': LOCAL_TZ,
        'partitions': {},
    }
    for split, (start, end) in split_bounds(len(idx)).items():
        block = slice(start, end)
        row_counts = {
            'hours': end - start,
            'from': str(idx[start]),
            'through': str(idx[end - 1]),
            'power_ffill_cells': int(power_forward.iloc[block].sum()),
            'power_bfill_cells': int(power_backfilled.iloc[block].sum()),
            'power_bfill_hours': int(power_backfilled.iloc[block].gt(0).sum()),
            'power_bfill_after_hour_close': int((power_donor_hour.iloc[block].to_numpy() >= (idx[block] + pd.Timedelta(hours=1)).to_numpy()).sum()),
            'weather_fill_cells': int((~observed.iloc[block]).sum().sum()),
            'weather_missing_hours': int((~observed.iloc[block]).any(axis=1).sum()),
        }
        for horizon in ([1, 24] if floor == 6 else [1]):
            row_counts[f'lookbacks_at_max_horizon_{horizon}'] = {
                'power': count_future(power_donor_hour.to_numpy(), idx.to_numpy(), start, end, horizon),
                'weather': count_future(weather_donor_hour.to_numpy(), idx.to_numpy(), start, end, horizon),
            }
        audit['partitions'][split] = row_counts

    data = pd.concat([
        power_hourly.rename('submitted_load'), past_hourly.where(past_valid).rename('causal_load'),
        power_donor_hour.rename('latest_power_backfill_donor'), weather_donor_hour.rename('latest_weather_donor'),
    ], axis=1)
    data.to_csv(destination / f'floor{floor}_alignment.csv', index_label='hour_start_bangkok')
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--check-local-weather-cache', action='store_true',
                        help='Check original cached Meteostat records instead of the saved donor timestamps.')
    args = parser.parse_args()
    dest = args.output
    if dest.resolve() == (SAVED / "r12_audit").resolve():
        parser.error("Choose a separate directory for replay outputs.")
    dest.mkdir(parents=True, exist_ok=True)
    result = [audit_floor(floor, dest, args.check_local_weather_cache) for floor in (6, 4)]
    payload = json.dumps(result, indent=2)
    (dest / 'input_audit.json').write_text(payload + '\n')
    print(payload)


if __name__ == '__main__':
    main()
