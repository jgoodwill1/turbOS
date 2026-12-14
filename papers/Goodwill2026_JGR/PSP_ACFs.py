# %%
import encs as E
import matplotlib.pyplot as plt
import matplotlib.colors as col
import matplotlib as mpl
import numpy as np
import pandas as pd
import math

# %%
import pandas as pd
import numpy as np
import encs as E

dfs = []
enc_range = np.arange(1,20)
for enc in enc_range:
    if enc < 8:
        print(f"Loading {enc}")
        
        df = pd.read_parquet(f"psp_E1_E25_10s_comb/E{enc}_comb_10s.parquet")
        df.index = pd.to_datetime(df.index)
        df = df.rename(columns={
        "Br": "BR",
        "Bt": "BT",
        "Bn": "BN",
        "MA_comb" : "MA",
        'r_AU':'R',
        })
        df = df.select_dtypes(include="number").resample("10s").mean()
        
        # optional: add encounter label
        
    elif enc > 8:
        df = E.load_all_encounters([enc], res = 10)
        df['MA'] = E.M_A(df)
        df['R'] = E.load_R(df.index, 60)
        df['R'] = df['R'] * 0.00465047
        # print(df.keys())
        
    print(f"Loading {enc}")
        
    df["encounter"] = enc
    dfs.append(df)

# combine everything
df = pd.concat(dfs).sort_index()

# print(df.head())

# %%
def BT_acf(x, max_lag=None, lag_window = None):
    """
    Estimate the autocovariance using the Blackman-Tukey approach.

    Parameters
    ----------
    x : array-like
        1D signal.
    max_lag : int or None
        Maximum lag in samples. If None, use len(x)//4.
    lag_window : str or None
        Lag window applied to the autocovariance estimate.
        Options:
            None       -> no lag window
            "blackman" -> Blackman lag window
            "hann"     -> Hann lag window
            "bartlett" -> Bartlett (triangular) lag window

    Returns
    -------
    acov : ndarray
        Autocovariance estimate from lag 0 to max_lag.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    n = len(x)
    if n < 10:
        return np.array([])

    if max_lag is None:
        max_lag = n // 4

    max_lag = min(max_lag, n - 1)

    x = x - np.nanmean(x)
    acov = np.empty(max_lag + 1)

    for lag in range(max_lag + 1):
        left = x[: n - lag]
        right = x[lag:]
        acov[lag] = np.nanmean(left * right)
        
        
    if lag_window is not None:
        m = max_lag + 1
        if lag_window == "blackman":
            w = np.blackman(2 * m - 1)[m - 1 :]
        acov = acov * w
        # print('XXXXXXXXXXXXXX')
        # print(w)
    if len(acov) == 0 or not np.isfinite(acov[0]) or acov[0] <= 0:
        return np.array([])
    acov = acov / acov[0]
    return acov




def mag_acf(
    br, bt, bn, max_lag=None, lag_window=None
):
    """
    Trace autocorrelation of vector magnetic fluctuations using
    Blackman-Tukey component autocorrelations weighted by variance.

    Parameters
    ----------
    br, bt, bn : array-like
        Magnetic field components.
    max_lag : int or None
        Maximum lag in samples.
    lag_window : str or None
        Lag window for Blackman-Tukey estimation.

    Returns
    -------
    R : ndarray
        Normalized trace autocorrelation, with R[0] = 1.
    """
    br = np.asarray(br, dtype=float)
    bt = np.asarray(bt, dtype=float)
    bn = np.asarray(bn, dtype=float)

    mask = np.isfinite(br) & np.isfinite(bt) & np.isfinite(bn)
    br, bt, bn = br[mask], bt[mask], bn[mask]

    if len(br) < 10:
        return np.array([])

    dbr = br - np.mean(br)
    dbt = bt - np.mean(bt)
    dbn = bn - np.mean(bn)

    Rr = BT_acf(dbr, max_lag=max_lag, lag_window= lag_window)
    Rt = BT_acf(dbt, max_lag=max_lag, lag_window= lag_window)
    Rn = BT_acf(dbn, max_lag=max_lag, lag_window= lag_window)

    nmin = min(len(Rr), len(Rt), len(Rn))
    if nmin == 0:
        return np.array([])
    R = Rr + Rt + Rn


    return R/R[0]


def efolding_time(acf, dt_seconds):
    """
    Correlation time from first 1/e crossing of the ACF.
    """
    acf = np.asarray(acf, dtype=float)

    if len(acf) < 2:
        return np.nan

    target = 1.0 / np.e
    idx = np.where(acf <= target)[0]

    if len(idx) == 0:
        return np.nan

    i = idx[0]
    if i == 0:
        return 0.0

    x0, x1 = (i - 1) * dt_seconds, i * dt_seconds
    y0, y1 = acf[i - 1], acf[i]

    if y1 == y0:
        return x1

    return x0 + (target - y0) * (x1 - x0) / (y1 - y0)


def integral_time(acf, dt_seconds):
    """
    Integral correlation time, integrated to first zero crossing.
    """
    acf = np.asarray(acf, dtype=float)

    if len(acf) < 2:
        return np.nan

    idx = np.where(acf <= 0)[0]
    end = idx[0] if len(idx) > 0 else len(acf) - 1

    tau = np.arange(end + 1) * dt_seconds
    return np.trapz(acf[: end + 1], tau)


def PSP_acf(
    df,
    window="3h",
    step="3h",
    dt_seconds=10.0,
    max_lag=1000,
    lag_window=None,
    method="efolding",
):
    """
    Run sliding-window analysis over PSP data and store ALL ACFs + metadata.

    Returns
    -------
    results : dict of lists
        {
            "acf": [...],         # each is array
            "tau": [...],         # lag arrays (same length as acf)
            "tau_c": [...],       # correlation time [seconds]
            "tau_1e": [...],      # preliminary 1/e time
            "ma": [...],          # mean M_A
            "start": [...],
            "end": [...],
            "center": [...],
        }
    """

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("df must have DatetimeIndex")

    df = df.sort_index()

    window = pd.Timedelta(window)
    step = pd.Timedelta(step)

    starts = pd.date_range(
        start=df.index.min(),
        end=df.index.max() - window,
        freq=step,
    )


    acf_list = []
    tau_list = []
    tau_c_list = []
    tau_1e_list = []
    ma_list = []
    start_list = []
    end_list = []
    center_list = []
    R_list = []
    enc_list = []


    for start in starts:
        end = start + window
        center = start + window / 2

        dfw = df.loc[start:end]

        if len(dfw) == 0:
            continue

        # valid rows
        mask = np.isfinite(dfw["BR"]) & np.isfinite(dfw["BT"]) & np.isfinite(dfw["BN"])

        n_total = len(dfw)
        n_valid = mask.sum()

        br = dfw.loc[mask, "BR"].to_numpy()
        bt = dfw.loc[mask, "BT"].to_numpy()
        bn = dfw.loc[mask, "BN"].to_numpy()


        acf = mag_acf(
            br, bt, bn, max_lag=max_lag, lag_window=lag_window
        )

        if ((len(acf) < max_lag)) or (np.any(np.abs(acf[max_lag//2:]) > 1/np.e)):
            continue

        tau = np.arange(len(acf)) * dt_seconds


        if method == "efolding":
            tau_c = efolding_time(acf, dt_seconds)
        elif method == "integral":
            tau_c = integral_time(acf, dt_seconds)
        else:
            raise ValueError("method must be 'efolding' or 'integral'")

        tau_1e = efolding_time(acf, dt_seconds)

        ma_mean = np.nan
        if "MA" in dfw.columns:
            ma_mean = np.nanmean(dfw.loc[mask, "MA"])


        acf_list.append(acf)
        tau_list.append(tau)
        tau_c_list.append(tau_c)
        tau_1e_list.append(tau_1e)
        ma_list.append(ma_mean)
        start_list.append(start)
        end_list.append(end)
        center_list.append(center)
        R_list.append(np.mean(dfw['R']))
        enc_list.append(dfw['encounter'].iloc[0])


    return {
        "acf": acf_list,
        "R" : R_list,
        "tau": tau_list,
        "tau_c": tau_c_list,
        "tau_1e": tau_1e_list,
        "ma": ma_list,
        "start": start_list,
        "end": end_list,
        "center": center_list,
        'enc': enc_list
    }


# %%
df.keys()

# %%
win = '4h'
# from BT_E1_E19 import PSP_acf
results = PSP_acf(
    df,
    window=win,
    step='4h',
    dt_seconds=10.0,
    max_lag=720,
    lag_window='blackman',
    method="efolding",
)
print(results)


acf_list = results["acf"]
tau_list = results["tau"]
tau_c_list = results["tau_c"]
ma_list = results["ma"]
R_list = np.array(results['R'])
enc_list = np.array(results['enc'])

fig, ax = plt.subplots(figsize=(8, 5))

for tau, acf in zip(tau_list, acf_list):
    ax.plot(tau / 60.0, acf, alpha=0.2)

ax.axhline(1 / np.e, color="red", ls="--")

ax.set_xlabel("Lag [min]")
ax.set_ylabel("R(τ)")
# ax.set_title("All ACFs")

plt.tight_layout()
plt.savefig(f"fig/corr_{win}.png")
# plt.close()

tau_c = np.array(results["tau_c"])
ma = np.array(results["ma"])
mask = np.isfinite(tau_c) & np.isfinite(ma) & (tau_c > 0)
tau_c = tau_c[mask]
ma = ma[mask]
R_list = R_list[mask]
enc_list = enc_list[mask]

# %%



