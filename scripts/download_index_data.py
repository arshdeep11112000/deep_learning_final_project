"""Download dated IVV holdings and adjusted prices; retain raw source responses."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ('https://www.blackrock.com/varnish-api/blk-one01-product-data/product-data/api/v2/'
        'get-product-data?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=us-ishares'
        '&locale=en_US&portfolioId=239726&userType=individual&component=holdings&asOfDate=')
PRICES = ('https://query2.finance.yahoo.com/v8/finance/chart/IVV?'
          'period1=1451606400&period2=1606262400&interval=1d')


def parse_holdings(payload, requested_date):
    points = payload['componentsByNameMap']['holdings']['containersByNameMap']['all']['dataPointsByNameMap']
    actual = pd.to_datetime(str(points['asOfDate']['value']), format='%Y%m%d')
    if actual != pd.Timestamp(requested_date):
        raise ValueError(f'Wrong holdings date: requested {requested_date}, received {actual}')
    frame = pd.DataFrame({k: points[k]['value'] for k in
                          ['ticker', 'assetClass', 'unitPrice', 'unitsHeld', 'currencyCode', 'cusip']})
    frame = frame.loc[frame.assetClass.eq('Equity')].copy()
    if not frame.currencyCode.eq('USD').all():
        raise ValueError('Non-USD equity requires explicit FX conversion')
    frame['market_value'] = pd.to_numeric(frame.unitPrice) * pd.to_numeric(frame.unitsHeld)
    if len(frame) < 450 or not np.isfinite(frame.market_value).all() or (frame.market_value <= 0).any():
        raise ValueError('Incomplete/invalid historical equity holdings')
    # These are equity-sleeve weights, excluding ETF cash and derivatives.
    frame['weight'] = frame.market_value / frame.market_value.sum()
    frame['as_of_date'] = actual
    frame['ticker'] = frame.ticker.replace({'BRKB': 'BRK.B', 'BFB': 'BF.B'})
    if frame.ticker.duplicated().any():
        raise ValueError('Duplicate equity ticker; resolve identifiers before use')
    return frame[['as_of_date', 'ticker', 'cusip', 'weight', 'market_value']]


def fetch(url, path):
    if not path.exists():
        with urlopen(Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=45) as response:
            raw = response.read()
        json.loads(raw)  # Never cache HTML/error pages as data.
        path.write_bytes(raw)
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/index_proxy')
    args = parser.parse_args()
    raw = args.output / 'raw'; raw.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range('2016-09-30', '2020-10-31', freq='BM')

    def one(date):
        stamp = date.strftime('%Y%m%d')
        path = raw / f'ivv_{stamp}.json'
        payload = fetch(BASE + stamp, path)
        try:
            frame = parse_holdings(payload, date)
        except ValueError as exc:
            print(f'REJECTED {stamp}: {exc}', flush=True)
            return None, {'requested_date': stamp, 'error': str(exc), 'url': BASE + stamp}
        print(f'{stamp}: {len(frame)} equities', flush=True)
        return frame, {'url': BASE + stamp, 'file': str(path.relative_to(args.output)),
                       'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

    with ThreadPoolExecutor(max_workers=3) as pool:
        snapshots = list(pool.map(one, dates))
    rejected = [item[1] for item in snapshots if item[0] is None]
    snapshots = [item for item in snapshots if item[0] is not None]
    pd.concat([item[0] for item in snapshots]).to_csv(args.output / 'holdings.csv', index=False)
    price_path = raw / 'ivv_prices.json'
    result = fetch(PRICES, price_path)['chart']['result'][0]
    if result['meta']['symbol'] != 'IVV':
        raise ValueError('Wrong ETF price symbol')
    prices = pd.DataFrame({'date': pd.to_datetime(result['timestamp'], unit='s', utc=True)
                           .tz_convert('America/New_York').tz_localize(None).normalize(),
                           'adj_close': result['indicators']['adjclose'][0]['adjclose']})
    if prices.date.duplicated().any() or prices.adj_close.isna().any() or (prices.adj_close <= 0).any():
        raise ValueError('Invalid adjusted IVV prices')
    prices.to_csv(args.output / 'ivv_prices.csv', index=False)
    manifest = {'retrieved_at_utc': datetime.now(timezone.utc).isoformat(),
                'description': 'IVV historical equity-sleeve weight proxy, NOT official S&P index weights',
                'weight_method': 'unitsHeld * unitPrice, normalized across USD equities',
                'holdings': [item[1] for item in snapshots],
                'rejected_snapshots': rejected,
                'prices': {'url': PRICES, 'sha256': hashlib.sha256(price_path.read_bytes()).hexdigest()},
                'publication_timestamps_verified': False}
    (args.output / 'sources.json').write_text(json.dumps(manifest, indent=2))
    print(f'Saved {len(snapshots)} snapshots and {len(prices)} daily prices to {args.output}')


if __name__ == '__main__':
    main()
