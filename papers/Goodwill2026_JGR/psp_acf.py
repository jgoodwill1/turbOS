"""Pérez et al. (2026), Eqs. 22–25 and Sect. 4.2, for PSP RTN magnetic fields."""

import numpy as np
import pandas as pd
from scipy.signal import correlate


def _forward_covariance(field, valid, max_lag):
    """Correlate the first half with samples at nonnegative lags."""
    half = len(field) // 2
    lags = slice(half - 1, half + max_lag)
    mask = valid.astype(float)
    pairs = np.rint(correlate(mask, mask[:half], method="fft")[lags]).astype(int)
    trace = np.zeros(max_lag + 1)
    for component in field.T:
        trace += correlate(component, component[:half], method="fft")[lags]
    return trace / pairs, pairs


def _trace_covariance(field, valid, mean, max_lag):
    fluctuations = np.where(valid[:, None], field - mean, 0.0)
    forward, forward_pairs = _forward_covariance(fluctuations, valid, max_lag)
    backward, backward_pairs = _forward_covariance(
        fluctuations[::-1], valid[::-1], max_lag
    )
    return (forward + backward) / 2, forward_pairs + backward_pairs


def _normalize(covariance):
    if covariance[0] <= 0:
        return np.full_like(covariance, np.nan)
    return covariance / covariance[0]


def _mean_field(field):
    # Preserve exact zero fluctuations for a constant field.
    reference = field[0]
    return reference + (field - reference).mean(axis=0)


def _efolding_time(tau, acf):
    """Linearly interpolate the first downward crossing of 1/e."""
    target = np.exp(-1)
    crossings = np.flatnonzero((acf[:-1] > target) & (acf[1:] <= target))
    if not crossings.size:
        return np.nan
    i = crossings[0]
    fraction = (acf[i] - target) / (acf[i] - acf[i + 1])
    return tau[i] + fraction * (tau[i + 1] - tau[i])


def PSP_acf(
    df,
    window="4h",
    step=None,
    dt_seconds=10.0,
    max_lag=None,
    *,
    centering="ensemble",
    max_missing=0.05,
):
    """Estimate magnetic trace ACFs for regularly sampled PSP encounters.

    Parameters
    ----------
    df : pandas.DataFrame
        DatetimeIndex on a common cadence within each encounter, with columns
        BR, BT, BN. Missing timestamps and nonfinite vectors count as gaps.
        Optional columns MA, R and encounter follow the input PSP script.
        Select the solar-wind regime of interest before calling.
    window, step : str or pandas.Timedelta
        Window is half-open [start, end) and must span an even number of
        samples. Step defaults to the window duration. Both must be exact
        multiples of the cadence.
    dt_seconds : float
        Sample cadence in seconds.
    max_lag : int or None
        Largest lag in samples, inclusive. Defaults to N//2 - 1, where N is
        the number of samples on the window grid (Eq. 22).
    centering : {"ensemble", "local"}
        Use the mean of the accepted window means within each encounter, or
        center each window on its own mean for comparison. If encounter is
        absent, the input is treated as one ensemble with key None.
    max_missing : float
        Maximum missing-vector fraction per window. Default is 0.05.
        Values must be in [0, 0.25), so both directions have pairs at every lag.

    Returns
    -------
    dict
        Parallel lists: acf, tau (seconds), tau_c, tau_1e (both the first 1/e
        time in seconds, NaN if absent), ma, R, enc, start, end, center,
        valid_fraction, and n_pairs (forward plus backward valid terms at each
        lag). MA and R are averaged over rows with valid magnetic vectors.

        The ensemble entry is a dict keyed by encounter. Each value contains
        tau, acov, acf, tau_1e, mean_B (RTN), and n_windows. The ensemble
        averages window covariances before dividing by zero-lag covariance.
        With missing data, each direction averages its own valid pairs, then
        both directions receive equal weight, as in the complete-data formula.
    """
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.hasnans:
        raise ValueError("df must have a DatetimeIndex without NaT")
    columns = ["BR", "BT", "BN"]
    if not set(columns).issubset(df.columns):
        raise ValueError("df must contain BR, BT, and BN")
    if centering not in {"ensemble", "local"}:
        raise ValueError("centering must be 'ensemble' or 'local'")
    if not 0 <= max_missing < 0.25:
        raise ValueError("max_missing must be in [0, 0.25)")
    if not np.isfinite(dt_seconds) or dt_seconds <= 0:
        raise ValueError("dt_seconds must be finite and positive")
    cadence = pd.to_timedelta(dt_seconds, unit="s")
    duration = pd.Timedelta(window)
    stride = duration if step is None else pd.Timedelta(step)
    if cadence <= pd.Timedelta(0) or pd.isna(duration) or pd.isna(stride):
        raise ValueError("window, step and cadence must be valid durations")
    if duration <= pd.Timedelta(0) or duration % (2 * cadence):
        raise ValueError("window must span an even number of samples")
    if stride <= pd.Timedelta(0) or stride % cadence:
        raise ValueError("step must be a positive multiple of the cadence")

    n_samples = duration // cadence
    limit = n_samples // 2 - 1
    if max_lag is None:
        max_lag = limit
    if not isinstance(max_lag, (int, np.integer)) or not 0 <= max_lag <= limit:
        raise ValueError(f"max_lag must be an integer from 0 to {limit}")
    tau = np.arange(max_lag + 1) * (cadence / pd.Timedelta(seconds=1))

    if "encounter" in df:
        if df["encounter"].isna().any():
            raise ValueError("encounter contains missing labels")
        groups = df.groupby("encounter", sort=False, observed=True)
    else:
        groups = [(None, df)]

    keys = (
        "acf", "tau", "tau_1e", "ma", "R", "enc", "start", "end", "center",
        "valid_fraction", "n_pairs",
    )
    results = {key: [] for key in keys}
    results["ensemble"] = {}

    for encounter, data in groups:
        if data.empty:
            continue
        data = data.sort_index()
        first, last = data.index[[0, -1]]
        offsets = data.index - first
        if data.index.has_duplicates or (offsets % cadence != pd.Timedelta(0)).any():
            raise ValueError(
                f"Encounter {encounter!r} must have unique timestamps on the "
                "cadence grid. Resample onto the desired cadence first."
            )

        starts = pd.date_range(first, last + cadence - duration, freq=stride)
        windows = []
        for start in starts:
            grid = pd.date_range(start, periods=n_samples, freq=cadence)
            samples = data.reindex(grid)
            field = samples[columns].to_numpy(dtype=float, na_value=np.nan)
            valid = np.isfinite(field).all(axis=1)
            if (n_samples - valid.sum()) / n_samples > max_missing:
                continue
            metadata = samples.loc[valid, samples.columns.intersection(["MA", "R"])]
            windows.append((start, field, valid, _mean_field(field[valid]), metadata.mean()))

        if not windows:
            continue
        ensemble_mean = _mean_field(np.stack([local_mean for _, _, _, local_mean, _ in windows]))
        covariance_sum = np.zeros_like(tau)

        for start, field, valid, local_mean, metadata in windows:
            mean = ensemble_mean if centering == "ensemble" else local_mean
            covariance, pairs = _trace_covariance(field, valid, mean, max_lag)
            covariance_sum += covariance
            acf = _normalize(covariance)
            results["acf"].append(acf)
            results["tau"].append(tau.copy())
            results["tau_1e"].append(_efolding_time(tau, acf))
            results["ma"].append(metadata.get("MA", np.nan))
            results["R"].append(metadata.get("R", np.nan))
            results["enc"].append(encounter)
            results["start"].append(start)
            results["end"].append(start + duration)
            results["center"].append(start + duration / 2)
            results["valid_fraction"].append(valid.mean())
            results["n_pairs"].append(pairs)

        ensemble_covariance = covariance_sum / len(windows)
        ensemble_acf = _normalize(ensemble_covariance)
        results["ensemble"][encounter] = {
            "tau": tau.copy(),
            "acov": ensemble_covariance,
            "acf": ensemble_acf,
            "tau_1e": _efolding_time(tau, ensemble_acf),
            "mean_B": ensemble_mean,
            "n_windows": len(windows),
        }

    results["tau_c"] = results["tau_1e"].copy()
    return results
