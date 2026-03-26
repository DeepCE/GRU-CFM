"""
robustness_garch.py
===================
Test di robustezza del TCN v3 (stimatore universale di alpha) in presenza
di innovazioni GARCH(1,1) — cioe' con dipendenza temporale nelle quadratiche.

Domanda scientifica
-------------------
Il TCN e' addestrato su serie AR(1) con innovazioni SAS i.i.d.
Le innovazioni reali hanno struttura GARCH (rho > 0).
La dipendenza temporale nelle quadratiche (non presente in training) introduce
bias sistematico in alpha_hat?

Design
------
Grid 2D:
  alpha_grid = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70]
  rho_grid   = [0.00, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95]
     rho=0.00: baseline i.i.d. (nessun GARCH)
     rho>0:    GARCH(1,1) con persistenza rho = alpha1 + beta1

Per ogni (alpha, rho): N_REPS=500 serie, T=T_MAX=1826.
Innovazioni z_t ~ N(0,1) (Gaussiane) per isolare l'effetto GARCH dalla
distribuzione marginale (effetto gia' studiato in robustness_higkappa.py).

Output
------
  figures/robustness_garch.csv   — tabella completa (alpha, rho, mae, bias, std)
  figures/robustness_garch.png   — heatmap MAE[alpha x rho]
  stampa tabella MAE su stdout

Uso
---
  py -3.11 code/robustness_garch.py

"""

import io
import os
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from minio import Minio

# ---------------------------------------------------------------------------
# Configurazione
# ---------------------------------------------------------------------------

T_MAX       = 2500
BURNIN      = 200
N_REPS      = 500     # serie per punto della griglia
INFER_BATCH = 256

ALPHA_GRID = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70]
RHO_GRID   = [0.00, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95]

# MinIO — TCN v3
MINIO_EP   = os.environ.get('MINIO_ENDPOINT', 'localhost:9000')
MINIO_AK   = os.environ.get('MINIO_ACCESS_KEY', '')
MINIO_SK   = os.environ.get('MINIO_SECRET_KEY', '')
BUCKET     = "ray-cluster"
CKPT_OBJ   = os.environ.get('TCN_CHECKPOINT_PATH',
             'runs/mean-reversion-tcn-v4/checkpoint_YYYY-MM-DD_HH-MM-SS/model.pt')
CKPT_LOCAL = os.path.join(tempfile.gettempdir(), "tcn_v4_ckpt", "model.pt")

_HERE    = os.path.dirname(os.path.abspath(__file__))
ROOT     = os.path.dirname(_HERE)
FIG_DIR  = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# TCN (identica a rho_persistence.py)
# ---------------------------------------------------------------------------

N_BLOCKS    = 8
KERNEL_SIZE = 8
N_FILTERS   = 64
DROPOUT     = 0.05


class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size,
                              dilation=dilation, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, (self.left_pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout=0.05):
        super().__init__()
        self.conv1    = CausalConv1d(in_ch,  out_ch, kernel_size, dilation)
        self.conv2    = CausalConv1d(out_ch, out_ch, kernel_size, dilation)
        self.dropout  = nn.Dropout(dropout)
        self.relu     = nn.ReLU()
        self.residual = (nn.Conv1d(in_ch, out_ch, 1)
                         if in_ch != out_ch else nn.Identity())

    def forward(self, x):
        out = self.dropout(self.relu(self.conv1(x)))
        out = self.dropout(self.relu(self.conv2(out)))
        return self.relu(out + self.residual(x))


class TCN(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        for i in range(N_BLOCKS):
            in_ch = 1 if i == 0 else N_FILTERS
            blocks.append(TCNBlock(in_ch, N_FILTERS, KERNEL_SIZE,
                                   dilation=2**i, dropout=DROPOUT))
        self.tcn      = nn.Sequential(*blocks)
        self.gap_norm = nn.LayerNorm(N_FILTERS)
        self.head     = nn.Sequential(
            nn.Linear(N_FILTERS, 64), nn.ReLU(), nn.Linear(64, 1)
        )

    def forward(self, x, lengths=None):
        out = self.tcn(x)                          # (B, C, T)
        out = out.mean(dim=2)                      # GAP
        out = self.gap_norm(out)
        return torch.sigmoid(self.head(out)).squeeze(1)


# ---------------------------------------------------------------------------
# Generatore AR(1)-GARCH(1,1)
# ---------------------------------------------------------------------------

def _f_arch_max(rho: float) -> float:
    """Massimo f_arch = a_arch/rho che garantisce quarto momento finito.

    GARCH(1,1) con z_t~N(0,1): condizione kurtosi finita:
      rho^2 + 2*a_arch^2 < 1  =>  a_arch < sqrt((1-rho^2)/2)
      => f_arch < sqrt((1-rho^2)/2) / rho

    Nota: rho = a_arch + b_garch e' la persistenza GARCH, DIVERSA da alpha
    (velocita' di mean-reversion dell'AR(1)).
    """
    if rho < 1e-6:
        return 1.0
    return np.sqrt((1.0 - rho ** 2) / 2.0) / rho


def generate_ar1_garch(
    alpha: float,
    rho: float,
    n: int,
    seed: int,
) -> list:
    """Genera n serie AR(1)-GARCH(1,1) con parametri (alpha, rho) noti.

    Notazione (per evitare confusione con il mean-reversion alpha):
      AR(1):     xi_t  = (1 - alpha) * xi_{t-1} + eps_t      [alpha = mean reversion]
      GARCH(1,1): sigma_t^2 = omega + a_arch * eps_{t-1}^2
                                     + b_garch * sigma_{t-1}^2
                 rho    = a_arch + b_garch   (persistenza GARCH, NON alpha AR)
                 omega  = 1 - rho            (normalizza E[sigma^2] = 1)
                 f_arch = a_arch / rho ~ U[0.05, min(0.40, f_max*0.90)]
                 (randomizzato per coprire range di kurtosi a rho fisso)

    Per rho=0: innovazioni i.i.d. N(0,1) (baseline).

    Restituisce lista di array float32 standardizzati di lunghezza T_MAX.
    """
    rng   = np.random.default_rng(seed)
    T_gen = T_MAX + BURNIN
    phi   = 1.0 - alpha          # phi = AR(1) root (mean reversion)

    f_max  = _f_arch_max(rho) * 0.90         # margine di sicurezza 10%
    f_lo   = min(0.05, f_max - 1e-6)
    f_hi   = min(0.40, f_max)

    series = []
    for _ in range(n):
        z = rng.standard_normal(T_gen)          # innovazioni Gaussiane

        if rho < 1e-6:
            eps = z                              # i.i.d. baseline
        else:
            f_arch  = float(rng.uniform(f_lo, f_hi))
            a_arch  = rho * f_arch               # ARCH coeff  (NON alpha AR)
            b_garch = rho - a_arch               # GARCH coeff (NON beta in altri contesti)
            omega   = 1.0 - rho                  # E[sigma^2] = 1

            sigma2  = np.ones(T_gen)
            eps     = np.empty(T_gen)
            eps[0]  = np.sqrt(sigma2[0]) * z[0]
            for t in range(1, T_gen):
                sigma2[t] = omega + a_arch * eps[t-1]**2 + b_garch * sigma2[t-1]
                sigma2[t] = max(sigma2[t], 1e-8)
                eps[t]    = np.sqrt(sigma2[t]) * z[t]

        # AR(1) filter: xi_t = phi * xi_{t-1} + eps_t
        xi = np.empty(T_gen)
        xi[0] = eps[0]
        for t in range(1, T_gen):
            xi[t] = phi * xi[t-1] + eps[t]

        xi = xi[BURNIN:]                         # scarta burn-in
        s  = xi.std()
        if s > 1e-8:
            xi = (xi - xi.mean()) / s

        series.append(xi.astype(np.float32))

    return series


# ---------------------------------------------------------------------------
# Inferenza TCN
# ---------------------------------------------------------------------------

def tcn_predict(model: TCN, series_list: list) -> np.ndarray:
    n, preds = len(series_list), []
    with torch.no_grad():
        for start in range(0, n, INFER_BATCH):
            end  = min(start + INFER_BATCH, n)
            X_b  = torch.tensor(
                np.stack(series_list[start:end])[:, None, :],
                dtype=torch.float32,
            )
            L_b  = torch.full((end - start,), T_MAX, dtype=torch.long)
            preds.append(model(X_b, lengths=L_b).numpy().flatten())
    return np.concatenate(preds)


# ---------------------------------------------------------------------------
# Figura heatmap
# ---------------------------------------------------------------------------

def plot_heatmap(df_grid: pd.DataFrame, out_path: str) -> None:
    """Heatmap MAE[alpha, rho] con annotazioni numeriche."""
    alpha_vals = sorted(df_grid["alpha"].unique())
    rho_vals   = sorted(df_grid["rho"].unique())

    mae_mat  = np.zeros((len(alpha_vals), len(rho_vals)))
    bias_mat = np.zeros_like(mae_mat)

    for i, a in enumerate(alpha_vals):
        for j, r in enumerate(rho_vals):
            row = df_grid[(df_grid["alpha"] == a) & (df_grid["rho"] == r)]
            if not row.empty:
                mae_mat[i, j]  = row["mae"].values[0]
                bias_mat[i, j] = row["bias"].values[0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "TCN robustness to GARCH volatility clustering\n"
        r"$\xi_t = (1-\alpha)\xi_{t-1} + \epsilon_t$, "
        r"$\epsilon_t = \sigma_t z_t$, $z_t \sim N(0,1)$, "
        r"GARCH(1,1) persistence $\rho$",
        fontsize=11,
    )

    for ax, mat, title, fmt in zip(
        axes,
        [mae_mat, bias_mat],
        ["MAE($\\hat{\\alpha}$)", "Bias($\\hat{\\alpha}$)"],
        [".4f", "+.4f"],
    ):
        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd" if "MAE" in title else "RdBu_r")
        ax.set_xticks(range(len(rho_vals)))
        ax.set_xticklabels([f"{r:.2f}" for r in rho_vals])
        ax.set_yticks(range(len(alpha_vals)))
        ax.set_yticklabels([f"{a:.2f}" for a in alpha_vals])
        ax.set_xlabel(r"GARCH persistence $\rho$")
        ax.set_ylabel(r"True $\alpha$")
        ax.set_title(title)
        plt.colorbar(im, ax=ax, shrink=0.85)
        for i in range(len(alpha_vals)):
            for j in range(len(rho_vals)):
                ax.text(j, i, format(mat[i, j], fmt),
                        ha="center", va="center", fontsize=7.5,
                        color="black" if mat[i, j] < mat.max() * 0.6 else "white")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Figura salvata: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()

    print("\n" + "=" * 68)
    print("  ROBUSTNESS TEST — TCN v3 su AR(1)-GARCH")
    print(f"  Grid: alpha={ALPHA_GRID}")
    print(f"        rho  ={RHO_GRID}")
    print(f"  N_REPS={N_REPS} serie/punto, T={T_MAX}, z_t~N(0,1)")
    print("=" * 68)

    # --- Download checkpoint ---
    if not os.path.exists(CKPT_LOCAL):
        print(f"\nDownload TCN v3 da MinIO ({CKPT_OBJ})...")
        os.makedirs(os.path.dirname(CKPT_LOCAL), exist_ok=True)
        client = Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK,
                       secure=False)
        buf = io.BytesIO()
        resp = client.get_object(BUCKET, CKPT_OBJ)
        buf.write(resp.read())
        buf.seek(0)
        with open(CKPT_LOCAL, "wb") as f:
            f.write(buf.read())
        print(f"  Checkpoint salvato: {CKPT_LOCAL}")

    print(f"\nCaricamento TCN v3 da {CKPT_LOCAL}...")
    model = TCN()
    model.load_state_dict(torch.load(CKPT_LOCAL, map_location="cpu"))
    model.eval()
    print("  TCN caricato.")

    # --- Grid loop ---
    records = []
    total   = len(ALPHA_GRID) * len(RHO_GRID)
    done    = 0

    for alpha in ALPHA_GRID:
        for rho in RHO_GRID:
            seed = int(alpha * 1000) * 100 + int(rho * 100)

            series = generate_ar1_garch(alpha, rho, N_REPS, seed)
            preds  = tcn_predict(model, series)
            true_a = np.full(N_REPS, alpha, dtype=np.float32)
            errors = preds - true_a

            mae  = float(np.abs(errors).mean())
            bias = float(errors.mean())
            std  = float(errors.std())

            records.append(dict(alpha=alpha, rho=rho,
                                mae=mae, bias=bias, std=std))
            done += 1
            rho_tag = "iid" if rho < 1e-6 else f"{rho:.2f}"
            print(f"  [{done:>2}/{total}]  alpha={alpha:.2f}  rho={rho_tag}  "
                  f"MAE={mae:.5f}  bias={bias:+.5f}")

    # --- Salva CSV ---
    df = pd.DataFrame(records)
    csv_path = os.path.join(FIG_DIR, "robustness_garch.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n  -> CSV salvato: {csv_path}")

    # --- Tabella riassuntiva ---
    print(f"\n{'='*68}")
    print("  MAE(alpha_hat)  [righe=alpha, colonne=rho]")
    print(f"{'='*68}")
    rho_header = "  alpha\\rho  " + "".join(f" {r:>7.2f}" for r in RHO_GRID)
    print(rho_header)
    print("  " + "-" * (len(rho_header) - 2))
    for alpha in ALPHA_GRID:
        row_vals = []
        for rho in RHO_GRID:
            mae = df[(df["alpha"] == alpha) & (df["rho"] == rho)]["mae"].values[0]
            row_vals.append(f"{mae:>8.5f}")
        print(f"  {alpha:>9.2f}  " + " ".join(row_vals))

    print(f"\n{'='*68}")
    print("  BIAS(alpha_hat)  [righe=alpha, colonne=rho]")
    print(f"{'='*68}")
    print(rho_header)
    print("  " + "-" * (len(rho_header) - 2))
    for alpha in ALPHA_GRID:
        row_vals = []
        for rho in RHO_GRID:
            bias = df[(df["alpha"] == alpha) & (df["rho"] == rho)]["bias"].values[0]
            row_vals.append(f"{bias:>+8.5f}")
        print(f"  {alpha:>9.2f}  " + " ".join(row_vals))

    # --- Figura ---
    print()
    plot_heatmap(df, os.path.join(FIG_DIR, "robustness_garch.png"))

    elapsed = time.time() - t0
    print(f"\n[DONE]  Tempo totale: {elapsed:.0f}s")


if __name__ == "__main__":
    main()
