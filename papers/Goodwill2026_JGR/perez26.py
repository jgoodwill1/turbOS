from psp_acf import PSP_acf
import numpy as np
import pandas as pd
import encs as E
import matplotlib.pyplot as plt
import matplotlib.colors as col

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

results = PSP_acf(df, window="4h", dt_seconds=10)
f, ax = plt.subplot()
# Encounter 9 ensemble ACF and interpolated 1/e correlation time
e9 = results["ensemble"][9]
ax.plot(e9["tau"] / 60, e9["acf"])
tau_1e_minutes = e9["tau_1e"] / 60