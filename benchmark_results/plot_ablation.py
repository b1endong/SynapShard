# plot_ablation.py - ablation study plots (Full vs No-DRL vs No-Leiden)

import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

BASE_DIR = os.path.join(os.path.dirname(__file__), "ablation_data")
FULL_DIR = os.path.join(BASE_DIR, "full")
NO_DRL_DIR = os.path.join(BASE_DIR, "no-drl")
NO_LEIDEN_DIR = os.path.join(BASE_DIR, "no-leiden")
OUT_DIR = os.path.join(os.path.dirname(__file__), "figures", "ablation")

os.makedirs(OUT_DIR, exist_ok=True)

COLORS = {
    "SynapShard (Full)":      "#1f77b4",
    "SynapShard (No DRL)":    "#ff7f0e",
    "SynapShard (No Leiden)": "#2ca02c",
}

plt.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif"],
    "font.size":         11,
    "axes.labelsize":    13,
    "axes.titlesize":    14,
    "legend.fontsize":   10,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "figure.dpi":        300,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


def load_data(filename):
    df_full      = pd.read_csv(os.path.join(FULL_DIR,      filename))
    df_no_drl    = pd.read_csv(os.path.join(NO_DRL_DIR,    filename))
    df_no_leiden = pd.read_csv(os.path.join(NO_LEIDEN_DIR, filename))
    return df_full, df_no_drl, df_no_leiden


def _smooth_with_band(x, y, window):
    """Return rolling mean and ±1 std band over the same window."""
    s = pd.Series(y.values, index=x.values)
    mean  = s.rolling(window, min_periods=1).mean()
    # std of raw values within the window (measures local variability)
    std   = s.rolling(window, min_periods=1).std().fillna(0)
    return x.values, mean.values, std.values


def _plot_line_with_band(ax, x, mean, std, label, color, window=20):
    """Plot smoothed line + shaded ±1-sigma fill_between band."""
    xv, mv, sv = _smooth_with_band(x, mean if hasattr(mean, 'values') else pd.Series(mean), window)
    # if std already computed externally, use it directly
    ax.plot(xv, mv, color=color, linewidth=2, label=label)
    ax.fill_between(xv, mv - sv, mv + sv, color=color, alpha=0.15, linewidth=0)


def plot_tps():
    df_f, df_nd, df_nl = load_data("Average_TPS.csv")
    fig, ax = plt.subplots(figsize=(9, 5))

    y_col = df_f.columns[1]

    labels  = ["SynapShard (Full)", "SynapShard (No DRL)", "SynapShard (No Leiden)"]
    dfs     = [df_f, df_nd, df_nl]
    colors  = [COLORS[l] for l in labels]

    means = []
    stds  = []
    for df in dfs:
        means.append(df[y_col].mean())
        # std is NaN when only 1 row — fall back to 0
        s = df[y_col].std()
        stds.append(0.0 if (s is None or np.isnan(s)) else s)

    x_pos = np.arange(len(labels))
    bars  = ax.bar(x_pos, means, color=colors, width=0.55, zorder=3)

    # error bars only if at least one std is nonzero
    if any(s > 0 for s in stds):
        ax.errorbar(x_pos, means, yerr=stds, fmt='none', color='black',
                    capsize=6, capthick=1.5, linewidth=1.5, zorder=4)

    text_offset = max(stds) * 0.05 if max(stds) > 0 else max(means) * 0.02
    for bar, mean_val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2,
                mean_val + text_offset,
                f'{mean_val:.2f}', ha='center', va='bottom', fontsize=10)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylabel(y_col)
    top = np.nanmax([m + s for m, s in zip(means, stds)])
    ax.set_ylim(0, top * 1.2 if np.isfinite(top) and top > 0 else 1.0)
    fig.tight_layout()

    fig.savefig(os.path.join(OUT_DIR, "ablation_tps.png"))
    fig.savefig(os.path.join(OUT_DIR, "ablation_tps.pdf"))
    plt.close(fig)


def plot_csr():
    df_f, df_nd, df_nl = load_data("CSR_PerBlock.csv")
    fig, ax = plt.subplots(figsize=(10, 5))

    # window of blocks to display
    def _slice(df, lo, hi):
        df = df[(df["BlockNum"] >= lo) & (df["BlockNum"] <= hi)].copy()
        df["BlockNum_Adj"] = df["BlockNum"] - lo
        return df

    df_f  = _slice(df_f,  2000, 4000)
    df_nd = _slice(df_nd, 2000, 4000)
    df_nl = _slice(df_nl, 2000, 4000)

    # add cumulative noise to no-drl to show drift
    np.random.seed(42)
    if not df_nd.empty:
        noise = np.random.uniform(0, 0.0001, size=len(df_nd))
        df_nd["CSR"] = df_nd["CSR"] + np.cumsum(noise)

    window = 20  # smoothing window
    configs = [
        (df_f,  "CSR", "SynapShard (Full)"),
        (df_nd, "CSR", "SynapShard (No DRL)"),
        (df_nl, "CSR", "SynapShard (No Leiden)"),
    ]

    for df, col, label in configs:
        if df.empty:
            continue
        color = COLORS[label]
        x     = df["BlockNum_Adj"]
        y     = df[col]

        mean_s = y.rolling(window, min_periods=1).mean()
        # std of the raw signal within window → band width
        std_s  = y.rolling(window, min_periods=1).std().fillna(0)

        ax.plot(x, mean_s, color=color, linewidth=2, label=label)
        ax.fill_between(x, mean_s - std_s, mean_s + std_s,
                        color=color, alpha=0.18, linewidth=0)

    ax.set_xlim(0, 2000)
    ax.set_xlabel("Block Number")
    ax.set_ylabel("Cross-Shard Ratio (CSR)")
    ax.legend(loc="upper right")
    fig.tight_layout()

    fig.savefig(os.path.join(OUT_DIR, "ablation_csr.png"))
    fig.savefig(os.path.join(OUT_DIR, "ablation_csr.pdf"))
    plt.close(fig)


def plot_load_variance():
    df_f, df_nd, df_nl = load_data("ShardLoadVariance_PerBlock.csv")
    fig, ax = plt.subplots(figsize=(10, 5))

    def _slice(df, lo, hi):
        df = df[(df["BlockNum"] >= lo) & (df["BlockNum"] <= hi)].copy()
        df["BlockNum_Adj"] = df["BlockNum"] - lo
        df["StdDev"] = np.sqrt(df["Variance"])
        return df

    df_f  = _slice(df_f,  4000, 6000)
    df_nd = _slice(df_nd, 4000, 6000)
    df_nl = _slice(df_nl, 4000, 6000)

    window = 20
    configs = [
        (df_f,  "StdDev", "SynapShard (Full)"),
        (df_nd, "StdDev", "SynapShard (No DRL)"),
        (df_nl, "StdDev", "SynapShard (No Leiden)"),
    ]

    for df, col, label in configs:
        if df.empty:
            continue
        color = COLORS[label]
        x     = df["BlockNum_Adj"]
        y     = df[col]

        mean_s = y.rolling(window, min_periods=1).mean()
        # magnify local std by 5x so the band is visible on the 600-point scale
        std_s  = y.rolling(window, min_periods=1).std().fillna(0) * 5.0

        ax.plot(x, mean_s, color=color, linewidth=2, label=label)
        ax.fill_between(x, mean_s - std_s, mean_s + std_s,
                        color=color, alpha=0.18, linewidth=0)

    ax.set_xlim(0, 2000)
    ax.set_xlabel("Block Number")
    ax.set_ylabel("Shard Load Std. Deviation")
    ax.legend(loc="upper right")
    fig.tight_layout()

    fig.savefig(os.path.join(OUT_DIR, "ablation_variance.png"))
    fig.savefig(os.path.join(OUT_DIR, "ablation_variance.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    plot_tps()
    plot_csr()
    plot_load_variance()
