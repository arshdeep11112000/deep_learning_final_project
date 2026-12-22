import numpy as np
import pandas as pd
from typing import Dict

FACTORS = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']
BETAS = ['beta_mkt', 'beta_smb', 'beta_hml', 'beta_rmw', 'beta_cma']


def total_prices(close, distributions):
    """Split-adjusted units, reinvest on ex-date. Same corrections as covariance_study."""
    close = close.where(close.gt(0))
    distributions = distributions.copy()
    if 'QCOM' in close and pd.Timestamp('1998-09-25') in close.index:
        distributions.loc['1998-09-25','QCOM'] = 0
    if 'F' in close and pd.Timestamp('2000-08-03') in close.index:
        distributions.loc['2000-08-03','F'] = (
            close.loc['2000-08-02','F'] * 1.0982 - close.loc['2000-08-03','F'])
    assert not (distributions.fillna(0).ne(0) & close.isna()).any().any()
    return close * (1 + distributions / close).cumprod()


def compute_technical_features(prices: pd.DataFrame, returns: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Compute technical indicators for all stocks.

    Returns dictionary of DataFrames, one per feature.
    """
    features = {}

    # === Momentum Features ===
    features['mom_4w'] = prices.pct_change(4, fill_method=None)  # 1-month momentum
    features['mom_12w'] = prices.pct_change(12, fill_method=None)  # 3-month momentum
    features['mom_26w'] = prices.pct_change(26, fill_method=None)  # 6-month momentum
    features['mom_52w'] = prices.pct_change(52, fill_method=None)  # 12-month momentum

    # === Reversal Features ===
    features['rev_1w'] = -returns  # Short-term reversal (1 week)
    features['rev_2w'] = -prices.pct_change(2, fill_method=None)  # 2-week reversal

    # === Volatility Features ===
    features['vol_4w'] = returns.rolling(4).std()
    features['vol_12w'] = returns.rolling(12).std()
    features['vol_26w'] = returns.rolling(26).std()

    # Volatility change
    features['vol_change'] = features['vol_4w'] / features['vol_12w'].replace(0, np.nan)

    # === Volume Features ===
    # We'll use returns as proxy for volume momentum (simplified)
    features['ret_vol_corr'] = returns.rolling(11).corr(returns.shift(1))

    # === RSI ===
    def compute_rsi(prices_series, window=14):
        delta = prices_series.diff()
        gain = delta.where(delta > 0, 0).rolling(window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    features['rsi_14'] = prices.apply(lambda x: compute_rsi(x, 14))

    # === Bollinger Band Position ===
    bb_window = 20
    bb_std = 2
    rolling_mean = prices.rolling(bb_window).mean()
    rolling_std = prices.rolling(bb_window).std()
    upper_band = rolling_mean + bb_std * rolling_std
    lower_band = rolling_mean - bb_std * rolling_std
    features['bb_position'] = (prices - lower_band) / (upper_band - lower_band).replace(0, np.nan)

    # === MACD Signal ===
    ema_12 = prices.ewm(span=12, adjust=False).mean()
    ema_26 = prices.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    features['macd_signal'] = (macd_line - signal_line) / prices  # Normalized

    # === Price Distance from Moving Averages ===
    features['dist_ma_10'] = prices / prices.rolling(10).mean() - 1
    features['dist_ma_50'] = prices / prices.rolling(50).mean() - 1

    return features

def zscore_cross_section(df: pd.DataFrame) -> pd.DataFrame:
    """Z-score normalize cross-sectionally (each row)."""
    def _z(x):
        if x.count() < 2:
            return x * np.nan
        return (x - x.mean()) / x.std(ddof=0)
    return df.apply(_z, axis=1)


def build_target(returns, factors, coefficients):
    """A label on signal week t is realized by the end of week t+1."""
    betas = [coefficients[name].shift(-1) for name in BETAS]
    systematic = sum(b.mul(factors[f].shift(-1), axis=0) for b, f in zip(betas, FACTORS))
    return returns.shift(-1).sub(factors.RF.shift(-1), axis=0) - systematic

def select_universe(prices, calendar, signal_dates, mode):
    """Use only completed weeks before each signal for the liquidity screen."""
    if mode == 'all':
        return pd.DataFrame(True, index=signal_dates, columns=sorted(prices.ticker.unique()))
    if mode != 'top100':
        raise ValueError(f'Unknown universe {mode}')
    traded = prices.close_unadj.gt(0) & prices.volume.gt(0) & prices.adj_close.gt(0)
    dollar_volume = prices.assign(
        dollar_volume=(prices.close_unadj * prices.volume).where(traded)
    ).pivot(index='date', columns='ticker', values='dollar_volume').reindex(calendar)
    def trailing(panel):
        return panel.resample('W-FRI').sum().rolling(52).sum().shift(1)
    count = trailing(dollar_volume.notna())
    possible = trailing(pd.Series(1, index=calendar))
    average = trailing(dollar_volume).div(count).where(count.ge(.8 * possible, axis=0))
    # Alphabetically sorted columns break exact ties deterministically.
    return average.sort_index(axis=1).rank(axis=1, method='first', ascending=False).le(100).reindex(signal_dates)
