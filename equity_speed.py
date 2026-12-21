"""Lossless array caches and rolling calculations for the optimized notebook."""

import json
import marshal
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info


FF5_COLUMNS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
PROGRESS_EVERY = 10
# Retain the verified forecast cache across instrumentation-only changes.
# Update this revision when forecast inputs or computation change.
FORECAST_CACHE_REVISION = "3ce7f28987d8a1db7c396c2e6571db2c9cb3d69634b2487467355b64f36b28e6"
COEFFICIENTS = (
    "alpha_estimates", "beta_mkt", "beta_smb", "beta_hml", "beta_rmw", "beta_cma"
)


def _digest_array(digest, values):
    array = np.ascontiguousarray(values)
    digest.update(repr((array.shape, array.dtype.str)).encode())
    digest.update(array.tobytes())


def _digest_frame(digest, frame):
    _digest_array(digest, frame.index.to_numpy())
    _digest_array(digest, frame.columns.to_numpy(dtype=str))
    _digest_array(digest, frame.to_numpy())


@lru_cache(maxsize=128)
def _code_digest(original):
    # Fold notebook functions by their code, independent of kernel cell names.
    def normalize(code):
        return code.replace(
            co_filename="",
            co_firstlineno=1,
            co_consts=tuple(
                normalize(value) if isinstance(value, type(code)) else value
                for value in code.co_consts
            ),
        )

    return sha256(marshal.dumps(normalize(original), 2)).hexdigest()


class ArrayCache:
    def __init__(self, root):
        self.root = Path(root)
        self.versions = (
            sys.version,
            tuple(version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "xgboost",
                "PyPortfolioOpt", "cvxpy",
            )),
        )

    def path(self, kind, settings=(), frames=(), arrays=(), functions=(), revisions=()):
        digest = sha256(repr((self.versions, kind, settings)).encode())
        for revision in revisions:
            digest.update(revision.encode())
        for function in functions:
            digest.update(_code_digest(function.__code__).encode())
        for frame in frames:
            _digest_frame(digest, frame)
        for array in arrays:
            _digest_array(digest, array)
        return self.root / kind / f"{digest.hexdigest()}.npz"

    @staticmethod
    def read(path):
        try:
            with np.load(path, allow_pickle=False) as archive:
                return dict(archive.items())
        except FileNotFoundError:
            return None

    @staticmethod
    def write(path, arrays):
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            np.savez(temporary_path, **arrays)
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)


def _pack_frames(frames):
    arrays = {}
    for name, frame in frames.items():
        index = frame.index.to_numpy()
        arrays[f"{name}_index"] = index.astype(str) if index.dtype == object else index
        arrays[f"{name}_columns"] = frame.columns.to_numpy(dtype=str)
        arrays[f"{name}_values"] = frame.to_numpy()
        arrays[f"{name}_axis_metadata"] = np.asarray(json.dumps({
            "index": frame.index.name,
            "columns": frame.columns.name,
            "frequency": getattr(frame.index, "freqstr", None),
        }))
    return arrays


def _unpack_frames(arrays):
    frames = {}
    for key in arrays:
        if not key.endswith("_values"):
            continue
        name = key.removesuffix("_values")
        metadata = json.loads(arrays[f"{name}_axis_metadata"].item())
        index = pd.Index(arrays[f"{name}_index"], name=metadata["index"])
        if isinstance(index, pd.DatetimeIndex):
            index.freq = metadata["frequency"]
        frames[name] = pd.DataFrame(
            arrays[f"{name}_values"],
            index=index,
            columns=pd.Index(arrays[f"{name}_columns"], name=metadata["columns"]),
        )
    return frames


def rolling_ff5(returns, factors, window):
    """Use the starter's per-stock least squares on date-aligned arrays."""
    factors = factors.reindex(returns.index)
    observations = returns.to_numpy()
    rf = factors["RF"].to_numpy()
    design = np.column_stack([np.ones(len(factors)), factors[FF5_COLUMNS].to_numpy()])
    result = np.full((*observations.shape, len(COEFFICIENTS)), np.nan)
    for end in range(window, len(returns)):
        period = slice(end - window, end)
        for stock, values in enumerate(observations[period].T):
            valid = ~np.isnan(values)
            if valid.sum() < window // 2:
                continue
            try:
                coefficients = np.linalg.lstsq(
                    design[period][valid], values[valid] - rf[period][valid], rcond=None,
                )[0]
            except np.linalg.LinAlgError:
                continue
            result[end, stock, 0] = coefficients[0]
            if not np.isnan(coefficients[1]):
                result[end, stock, 1:] = coefficients[1:]
    return {
        name: pd.DataFrame(result[:, :, column], index=returns.index, columns=returns.columns)
        for column, name in enumerate(COEFFICIENTS)
    }


def cached_ff5(cache, returns, factors, window):
    factors = factors.loc[returns.index, FF5_COLUMNS + ["RF"]]
    path = cache.path("ff5", (window,), (returns, factors), functions=(rolling_ff5, _pack_frames))
    arrays = cache.read(path)
    if arrays is not None:
        print("Loaded cached rolling FF5 coefficients.")
        return _unpack_frames(arrays)
    frames = rolling_ff5(returns, factors, window)
    cache.write(path, _pack_frames(frames))
    return frames


def cached_features(cache, prices, returns, coefficients, compute_features, zscore):
    beta_names = COEFFICIENTS[1:]
    betas = {name: coefficients[name] for name in beta_names}
    path = cache.path(
        "features", ("forward-alpha-1w",),
        (prices, returns, *(coefficients[name] for name in COEFFICIENTS)),
        functions=(compute_features, zscore, cached_features, _pack_frames),
    )
    arrays = cache.read(path)
    if arrays is None:
        raw = compute_features(prices, returns) | betas
        normalized = {name: zscore(frame) for name, frame in raw.items()}
        target_alpha = coefficients["alpha_estimates"].shift(-1)
        target_zscore = zscore(target_alpha)
        cache.write(path, _pack_frames(
            {f"raw_{name}": value for name, value in raw.items()}
            | {f"z_{name}": value for name, value in normalized.items()}
            | {"target_alpha": target_alpha, "target_alpha_zscore": target_zscore},
        ))
        return raw, normalized, target_alpha, target_zscore

    print("Loaded cached feature panels and forward alpha labels.")
    frames = _unpack_frames(arrays)
    raw = {name.removeprefix("raw_"): value for name, value in frames.items() if name.startswith("raw_")}
    normalized = {name.removeprefix("z_"): value for name, value in frames.items() if name.startswith("z_")}
    return raw, normalized, frames["target_alpha"], frames["target_alpha_zscore"]


def cached_covariances(cache, returns, signal_dates, build_covariance, pypfopt_available):
    path = cache.path(
        "covariances", (52, 0.2, pypfopt_available), (returns,),
        (signal_dates.to_numpy(),), (build_covariance, cached_covariances, _pack_frames),
    )
    arrays = cache.read(path)
    if arrays is None:
        matrices = {
            date: build_covariance(returns.loc[:date].iloc[-52:], shrinkage=0.2)
            for date in signal_dates
        }
        cache.write(path, _pack_frames({date.isoformat(): frame for date, frame in matrices.items()}))
        return matrices

    print("Loaded cached weekly covariance matrices.")
    return {pd.Timestamp(date): frame for date, frame in _unpack_frames(arrays).items()}


class ForecastFailure(Exception):
    """Replay the original sequential predictor when a fit or forecast fails."""


def _forecast_cache_path(cache, input_key, name, model):
    get_params = getattr(model, "get_params", None)
    if not callable(get_params):
        return None

    params = json.dumps(get_params(), sort_keys=True, default=str)
    model_functions = tuple(
        method for method in (model.fit, model.predict) if hasattr(method, "__code__")
    )
    return cache.path(
        "forecasts", (input_key, name, type(model).__module__, type(model).__qualname__, params),
        functions=model_functions,
        revisions=(FORECAST_CACHE_REVISION,),
    )


def _forecast_date(cache, date, data, predictor_factory, numerical_threads, timings, model_stats):
    if data is None:
        return None

    start = perf_counter()
    X, y, prediction_inputs, stocks, *group_data = data
    predictor = predictor_factory()
    X_scaled = predictor.scaler.fit_transform(X)
    X_prediction = predictor.scaler.transform(prediction_inputs)
    timings["scaling and setup"] += perf_counter() - start
    start = perf_counter()
    input_key = cache.path(
        "forecast-inputs", (str(date), numerical_threads), (),
        (X_scaled, y, X_prediction, np.asarray(stocks, dtype=str), *group_data),
    ).stem
    timings["forecast cache and keys"] += perf_counter() - start
    predictions = {}
    for name, model in predictor.models.items():
        counts = model_stats.setdefault(name, Counter())
        start = perf_counter()
        path = _forecast_cache_path(cache, input_key, name, model)
        cached = cache.read(path) if path is not None else None
        timings["forecast cache and keys"] += perf_counter() - start
        if cached is not None:
            predictions[name] = cached["prediction"]
            counts["cache hits"] += 1
            continue
        try:
            start = perf_counter()
            if group_data:
                predictor.fit_model(name, model, X_scaled, y, group_data[0])
            else:
                model.fit(X_scaled, y)
            counts["fit time"] += perf_counter() - start
            counts["fits"] += 1
            start = perf_counter()
            prediction = model.predict(X_prediction)
            timings["prediction"] += perf_counter() - start
        except Exception as exc:
            raise ForecastFailure(f"{date.date()} {name}: {exc}") from exc
        predictions[name] = prediction
        if path is not None:
            start = perf_counter()
            cache.write(path, {"prediction": prediction})
            timings["forecast cache and keys"] += perf_counter() - start

    ensemble = np.mean(np.array(list(predictions.values())), axis=0)
    return pd.Series(ensemble, index=stocks)


def weekly_forecasts(cache, dates, load_inputs, predictor_factory, workers, forecast_timings, model_stats):
    """Compute independent forecasts in date order and keep the portfolio loop sequential."""
    if workers < 1:
        raise ValueError("Forecast worker count must be at least one.")
    numerical_threads = tuple(
        (pool["prefix"], pool["version"], pool["num_threads"]) for pool in threadpool_info()
    )
    input_lock = Lock()

    def on_date(date):
        timings = Counter()
        stats = {}
        # Pandas can initialize shared index caches during an apparently read-only lookup.
        with input_lock:
            start = perf_counter()
            data = load_inputs(date)
            timings["input preparation"] += perf_counter() - start
        forecast = _forecast_date(cache, date, data, predictor_factory, numerical_threads, timings, stats)
        return forecast, timings, stats

    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    results = []
    start = perf_counter()
    try:
        with pool as executor:
            pending = executor.map(on_date, dates) if executor is not None else map(on_date, dates)
            for index, (forecast, timings, stats) in enumerate(pending, start=1):
                results.append(forecast)
                forecast_timings.update(timings)
                for name, counts in stats.items():
                    model_stats.setdefault(name, Counter()).update(counts)
                if index == 1 or index % PROGRESS_EVERY == 0 or index == len(dates):
                    training = ", ".join(
                        f"{name} {counts['fit time']:.1f}s fit / {counts['cache hits']} cached"
                        for name, counts in model_stats.items()
                    )
                    print(
                        f"Forecast weeks {index}/{len(dates)} after {perf_counter() - start:.1f}s"
                        + (f" | {training}" if training else ""),
                        flush=True,
                    )
    except ForecastFailure as error:
        print(f"Weekly forecast failed ({error}). Replaying the original sequential predictor.")
        return None

    hits = sum(counts["cache hits"] for counts in model_stats.values())
    fits = sum(counts["fits"] for counts in model_stats.values())
    print(f"Weekly model forecasts: {hits} cache hits, {fits} model fits, {workers} date worker(s).")
    return dict(zip(dates, results))
