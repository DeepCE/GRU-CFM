"""
preprocessing.py
================
Pipeline di preprocessing per tre serie di prezzi energetici:
  - PJM West Hub (power)
  - Henry Hub (gas)
  - WTI (oil)

Step:
    1. Caricamento, pulizia, deduplicazione
    2. Log-transform
    3. LOESS detrending (frac = 0.05 / 0.10 / 0.20)
    4. Statistiche post-detrending di xi_t e r_t
    5. Output CSV + figura loess_detrending.png

"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Parametri globali
# ---------------------------------------------------------------------------
_HERE      = os.path.dirname(os.path.abspath(__file__))
ROOT       = os.path.dirname(_HERE)
DATI_DIR   = os.environ.get('DATI_DIR',    os.path.join(ROOT, 'dati'))
FIG_DIR    = os.environ.get('FIG_DIR',     os.path.join(ROOT, 'figures'))
os.makedirs(FIG_DIR, exist_ok=True)
FRAC_MAIN  = 0.10          # LOESS principale
FRAC_LIST  = [0.05, 0.10, 0.20]  # per confronto visivo
COLORS_FRAC = {0.05: "#e74c3c", 0.10: "#2980b9", 0.20: "#27ae60"}

# ---------------------------------------------------------------------------
# Step 1 – Caricamento e pulizia
# ---------------------------------------------------------------------------

def load_pjm(path: str) -> pd.DataFrame:
    """Carica PJM_2451.xlsx, deduplica per media giornaliera, imputa zero.

    Nota: il file Excel non ha una riga di intestazione testuale — la prima
    riga contiene già un'osservazione dati (2016-01-04). Si usa header=None
    per non perderla.
    """
    df = pd.read_excel(path, header=None, names=["date", "price"])
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df = df.sort_values("date").reset_index(drop=True)

    # Deduplica con media
    df = (
        df.groupby("date", as_index=False)["price"]
        .mean()
        .sort_values("date")
        .reset_index(drop=True)
    )

    # Imputa prezzo zero 2021-11-16 con interpolazione lineare
    zero_mask = df["price"] == 0.0
    n_zero = zero_mask.sum()
    if n_zero > 0:
        df.loc[zero_mask, "price"] = np.nan
        df["price"] = df["price"].interpolate(method="linear")
        print(f"  [PJM] {n_zero} prezzi zero sostituiti con interpolazione lineare.")

    print(f"  [PJM] N osservazioni dopo pulizia: {len(df)}")
    print(f"  [PJM] Periodo: {df['date'].min().date()} -> {df['date'].max().date()}")
    return df


def load_hh(path: str) -> pd.DataFrame:
    """Carica HH_2520.xls, rimuove NaN."""
    df = pd.read_excel(path, header=0)
    df.columns = ["date", "price"]
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df = df.sort_values("date").reset_index(drop=True)

    n_nan = df["price"].isna().sum()
    if n_nan > 0:
        df = df.dropna(subset=["price"]).reset_index(drop=True)
        print(f"  [HH] {n_nan} righe NaN rimosse.")

    print(f"  [HH] N osservazioni dopo pulizia: {len(df)}")
    print(f"  [HH] Periodo: {df['date'].min().date()} -> {df['date'].max().date()}")
    return df


def load_wti(path: str) -> pd.DataFrame:
    """Carica WTI_2501.xls, imputa prezzo negativo (2020-04-20) con interpolazione."""
    df = pd.read_excel(path, header=0)
    df.columns = ["date", "price"]
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df = df.sort_values("date").reset_index(drop=True)

    neg_mask = df["price"] <= 0
    n_neg = neg_mask.sum()
    if n_neg > 0:
        dates_neg = df.loc[neg_mask, "date"].dt.date.tolist()
        df.loc[neg_mask, "price"] = np.nan
        df["price"] = df["price"].interpolate(method="linear")
        print(f"  [WTI] {n_neg} prezzi negativi/zero sostituiti con interpolazione lineare.")
        print(f"         Date interessate: {dates_neg}")

    print(f"  [WTI] N osservazioni dopo pulizia: {len(df)}")
    print(f"  [WTI] Periodo: {df['date'].min().date()} -> {df['date'].max().date()}")
    return df


# ---------------------------------------------------------------------------
# Step 2 – Log-transform
# ---------------------------------------------------------------------------

def apply_log(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if (df["price"] <= 0).any():
        raise ValueError("Prezzi <= 0 presenti prima del log-transform.")
    df["log_price"] = np.log(df["price"])
    return df


# ---------------------------------------------------------------------------
# Step 3 – LOESS detrending
# ---------------------------------------------------------------------------

def loess_detrend(
    df: pd.DataFrame,
    frac_main: float = 0.10,
    frac_list: list | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Applica LOESS con frac_main e calcola xi_t = log_price - trend_main.
    Restituisce il DataFrame arricchito e un dict di trend alternativi.

    Parameters
    ----------
    df        : DataFrame con colonna 'log_price'
    frac_main : frazione finestra per il trend principale
    frac_list : lista di frazioni per confronto visivo

    Returns
    -------
    df        : DataFrame con colonne 'trend', 'xi'
    trends    : dict {frac: array trend}
    """
    if frac_list is None:
        frac_list = [frac_main]

    x = np.arange(len(df), dtype=float)
    y = df["log_price"].values

    trends = {}
    for frac in frac_list:
        smoothed = lowess(y, x, frac=frac, it=3, return_sorted=False)
        trends[frac] = smoothed

    df = df.copy()
    df["trend"] = trends[frac_main]
    df["xi"] = df["log_price"] - df["trend"]

    return df, trends


# ---------------------------------------------------------------------------
# Step 4 – Statistiche post-detrending
# ---------------------------------------------------------------------------

def print_stats(name: str, df: pd.DataFrame) -> dict:
    """Stampa statistiche di xi_t e r_t; restituisce un dict per confronto."""
    xi = df["xi"].dropna()
    r  = xi.diff().dropna()

    def fmt(ser: pd.Series) -> dict:
        return {
            "mean"    : ser.mean(),
            "std"     : ser.std(),
            "skewness": float(stats.skew(ser)),
            "kurtosis": float(stats.kurtosis(ser)),  # excess kurtosis
        }

    s_xi = fmt(xi)
    s_r  = fmt(r)

    print(f"\n{'='*60}")
    print(f"  SERIE: {name}")
    print(f"{'='*60}")
    print(f"\n[xi_t — detrended log-price]")
    for k, v in s_xi.items():
        print(f"  {k:<15}: {v:+.6f}")
    print(f"\n[r_t = Delta xi_t — log-return detrended]")
    for k, v in s_r.items():
        print(f"  {k:<15}: {v:+.6f}")
    print(f"  N r_t          : {len(r)}")

    return {"xi": s_xi, "r": s_r}


# ---------------------------------------------------------------------------
# Step 5a – Output CSV
# ---------------------------------------------------------------------------

def save_csv(df: pd.DataFrame, name: str, out_dir: str) -> None:
    out_path = f"{out_dir}/{name}_preprocessed.csv"
    out_df = df[["date", "price", "log_price", "trend", "xi"]].copy()
    out_df.to_csv(out_path, index=False, date_format="%Y-%m-%d")
    print(f"  -> CSV salvato: {out_path}")


# ---------------------------------------------------------------------------
# Step 5b – Figura 3x3
# ---------------------------------------------------------------------------

def plot_loess_detrending(
    series_data: dict,   # {"PJM": (df, trends), "HH": ..., "WTI": ...}
    frac_main: float,
    frac_list: list,
    colors_frac: dict,
    out_path: str,
) -> None:
    """
    Layout 3 righe x 3 colonne:
      Col 1: log(P_t) con LOESS sovrapposti (frac 0.05 / 0.10 / 0.20)
      Col 2: xi_t = log(P_t) - T_t  (frac_main)
      Col 3: istogramma + KDE dei log-return r_t = Delta xi_t
    """
    names = list(series_data.keys())
    n_rows = len(names)
    fig, axes = plt.subplots(n_rows, 3, figsize=(17, 4.5 * n_rows))
    fig.suptitle(
        f"LOESS Detrending — Energy Price Series\n"
        f"(f = {frac_main}; comparison: {frac_list})",
        fontsize=13, y=1.01,
    )

    for row_idx, name in enumerate(names):
        df, trends = series_data[name]
        dates      = df["date"].values
        log_p      = df["log_price"].values
        xi         = df["xi"].values
        r          = pd.Series(xi).diff().dropna().values

        # --- Col 1: log(P_t) + LOESS ---
        ax1 = axes[row_idx, 0]
        ax1.plot(dates, log_p, color="silver", lw=0.8, zorder=1, label=r"$\log(P_t)$")
        for frac in frac_list:
            ax1.plot(
                dates, trends[frac],
                color=colors_frac[frac], lw=1.6,
                ls="--" if frac != frac_main else "-",
                zorder=2 + frac_list.index(frac),
                label=f"LOESS $f={frac}$",
            )
        ax1.set_title(f"{name} — $\\log(P_t)$ + LOESS", fontsize=10)
        ax1.set_xlabel("Date")
        ax1.set_ylabel(r"$\log(P_t)$")
        ax1.legend(fontsize=7, loc="upper left")
        ax1.tick_params(axis="x", rotation=30)

        # --- Col 2: xi_t ---
        ax2 = axes[row_idx, 1]
        ax2.plot(dates, xi, color="#2c3e50", lw=0.8)
        ax2.axhline(0, color="gray", lw=0.8, ls="--")
        ax2.set_title(f"{name} — $\\xi_t$ ($f={frac_main}$)", fontsize=10)
        ax2.set_xlabel("Date")
        ax2.set_ylabel(r"$\xi_t$")
        ax2.tick_params(axis="x", rotation=30)

        # --- Col 3: distribuzione r_t ---
        ax3 = axes[row_idx, 2]
        # Istogramma
        ax3.hist(r, bins=80, density=True, color="#7f8c8d", alpha=0.55, label="Histogram")
        # KDE
        kde = stats.gaussian_kde(r, bw_method="scott")
        x_grid = np.linspace(r.min(), r.max(), 500)
        ax3.plot(x_grid, kde(x_grid), color="#c0392b", lw=2.0, label="KDE")
        # Gaussiana di riferimento
        mu_r, sig_r = r.mean(), r.std()
        ax3.plot(
            x_grid, stats.norm.pdf(x_grid, mu_r, sig_r),
            color="#2980b9", lw=1.5, ls="--", label="Normal ref."
        )
        ax3.set_title(f"{name} — $r_t = \\Delta\\xi_t$", fontsize=10)
        ax3.set_xlabel(r"$r_t$")
        ax3.set_ylabel("Density")
        ax3.legend(fontsize=7)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  -> Figura salvata: {out_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n" + "=" * 65)
    print("  PREPROCESSING PIPELINE — Energy Price Series")
    print("  Data: 2026-03-15")
    print("=" * 65)

    # --- Caricamento ---
    print("\n[Step 1] Caricamento e pulizia...")
    df_pjm = load_pjm(f"{DATI_DIR}/PJM_2451.xlsx")
    df_hh  = load_hh(f"{DATI_DIR}/HH_2520.xls")
    df_wti = load_wti(f"{DATI_DIR}/WTI_2501.xls")

    # --- Log-transform ---
    print("\n[Step 2] Log-transform...")
    df_pjm = apply_log(df_pjm)
    df_hh  = apply_log(df_hh)
    df_wti = apply_log(df_wti)
    print("  Log-transform applicato a tutte e tre le serie.")

    # --- LOESS detrending ---
    print("\n[Step 3] LOESS detrending...")
    df_pjm, trends_pjm = loess_detrend(df_pjm, FRAC_MAIN, FRAC_LIST)
    df_hh,  trends_hh  = loess_detrend(df_hh,  FRAC_MAIN, FRAC_LIST)
    df_wti, trends_wti = loess_detrend(df_wti, FRAC_MAIN, FRAC_LIST)
    print(f"  LOESS applicato con frac in {FRAC_LIST}.")

    # --- Statistiche post-detrending ---
    print("\n[Step 4] Statistiche post-detrending...")
    stats_pjm = print_stats("PJM", df_pjm)
    stats_hh  = print_stats("HH",  df_hh)
    stats_wti = print_stats("WTI", df_wti)

    # Tabella comparativa
    print(f"\n{'='*65}")
    print("  TABELLA COMPARATIVA — r_t post-detrending")
    print(f"{'='*65}")
    print(f"  {'Statistica':<18} {'PJM':>12} {'HH':>12} {'WTI':>12}")
    print(f"  {'-'*56}")
    for key in ["mean", "std", "skewness", "kurtosis"]:
        vals = [stats_pjm["r"][key], stats_hh["r"][key], stats_wti["r"][key]]
        print(f"  {key:<18} {vals[0]:>12.6f} {vals[1]:>12.6f} {vals[2]:>12.6f}")

    # --- Output CSV ---
    print("\n[Step 5a] Salvataggio CSV...")
    save_csv(df_pjm, "PJM", DATI_DIR)
    save_csv(df_hh,  "HH",  DATI_DIR)
    save_csv(df_wti, "WTI", DATI_DIR)

    # --- Figura ---
    print("\n[Step 5b] Generazione figura loess_detrending.png...")
    series_data = {
        "PJM": (df_pjm, trends_pjm),
        "HH" : (df_hh,  trends_hh),
        "WTI": (df_wti, trends_wti),
    }
    plot_loess_detrending(
        series_data,
        frac_main   = FRAC_MAIN,
        frac_list   = FRAC_LIST,
        colors_frac = COLORS_FRAC,
        out_path    = os.path.join(FIG_DIR, "preprocessing.png"),
    )

    print("\n[DONE] Pipeline completata con successo.")


if __name__ == "__main__":
    main()
