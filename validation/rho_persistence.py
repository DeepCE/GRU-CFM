"""
rho_persistence.py — Stima distribution-free della persistenza di volatilita'
==============================================================================
Applica il TCN universale (v3, kappa in [3,120]) alla serie eps^2_t per
stimare rho_hat: la persistenza AR(1) della varianza delle innovazioni.

Pipeline:
  eps_t  (da {market}_residuals.csv)
  eps^2_t = eps_t ** 2
  eps^2_t standardizzata -> TCN -> rho_hat in [0.01, 1.00]

Il TCN e' lo stesso stimatore distribution-free usato per alfa, riapplicato
alla serie dei quadrati. Non assume alcun modello (GARCH o altro) per la
struttura della volatilita'.

Output:
  Tabella comparativa rho_hat per dati empirici e tutti i modelli generativi.

Uso:
  py -3.11 code/validation/rho_persistence.py
"""

import os
import io
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from minio import Minio

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

MARKETS   = ['PJM', 'HH', 'WTI']
T_MAX     = 2500   # lunghezza massima di training del TCN (v4)

_HERE    = os.path.dirname(os.path.abspath(__file__))
ROOT     = os.path.dirname(os.path.dirname(_HERE))
DATI     = os.path.join(ROOT, 'dati')

MINIO_EP = os.environ.get('MINIO_ENDPOINT', 'localhost:9000')
MINIO_AK = os.environ.get('MINIO_ACCESS_KEY', '')
MINIO_SK = os.environ.get('MINIO_SECRET_KEY', '')
BUCKET   = 'ray-cluster'
CKPT_OBJ = os.environ.get('TCN_CHECKPOINT_PATH', 'runs/mean-reversion-tcn-v4/checkpoint_YYYY-MM-DD_HH-MM-SS/model.pt')

# Mapping modelli -> path su MinIO
MINIO_SAMPLES = {
    'TCN-CFM+EVT':  'experiments/cfm_tcn/samples/{market}_eps.npy',
    'GRU-CFM+EVT':  'experiments/gru_cfm_mini/samples/{market}_eps.npy',
}

# ---------------------------------------------------------------------------
# TCN architecture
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

    def forward(self, x):
        # x: (B, 1, T)
        out = self.tcn(x).mean(dim=2)   # GAP -> (B, N_FILTERS)
        out = self.gap_norm(out)
        return torch.sigmoid(self.head(out)) * 0.99 + 0.01   # (B, 1)


# ---------------------------------------------------------------------------
# INFERENZA
# ---------------------------------------------------------------------------

def load_tcn():
    """Scarica checkpoint v3 da MinIO e carica il TCN."""
    client = Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK,
                   secure=False)
    r   = client.get_object(BUCKET, CKPT_OBJ)
    buf = io.BytesIO(r.read())
    ckpt = torch.load(buf, map_location='cpu')

    model = TCN()
    # Il checkpoint puo' essere il modello diretto o un dict con 'model_state_dict'
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        state = ckpt['model_state_dict']
    elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state = ckpt['state_dict']
    else:
        state = ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def rho_hat(series: np.ndarray, model: torch.nn.Module) -> float:
    """
    Stima rho dalla serie eps^2_t.
    series: 1D array di eps_t (non quadrati — quadriamo qui dentro)
    """
    eps2 = series ** 2

    # Standardizza
    mu, sigma = eps2.mean(), eps2.std()
    if sigma < 1e-10:
        return float('nan')
    eps2_norm = (eps2 - mu) / sigma

    # Se piu' lungo di T_MAX, usa le ultime T_MAX osservazioni
    if len(eps2_norm) > T_MAX:
        eps2_norm = eps2_norm[-T_MAX:]

    tensor = torch.tensor(eps2_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        return float(model(tensor).item())


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    print('Caricamento TCN v4 da MinIO...')
    model = load_tcn()
    client = Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK, secure=False)
    print('  OK\n')

    rows = []

    for market in MARKETS:
        # Dati empirici
        df      = pd.read_csv(os.path.join(DATI, f'{market}_residuals.csv'))
        eps_emp = df['epsilon'].values

        rho_emp = rho_hat(eps_emp, model)

        for model_name, obj_tmpl in MINIO_SAMPLES.items():
            obj = obj_tmpl.format(market=market)
            try:
                buf = io.BytesIO(client.get_object(BUCKET, obj).read())
                mat = np.load(buf)             # (N_PATHS, N_STEPS)
                rhos = [rho_hat(mat[i], model) for i in range(mat.shape[0])]
                rho_gen = float(np.mean(rhos))
            except Exception:
                rho_gen = float('nan')

            rows.append({
                'market':  market,
                'model':   model_name,
                'rho_emp': rho_emp,
                'rho_gen': rho_gen,
                'gap':     rho_gen - rho_emp,
            })

    df_out = pd.DataFrame(rows)

    # Stampa tabella
    print(f"{'Market':<7} {'Model':<15} {'rho_emp':<10} {'rho_gen':<10} {'gap':<8}")
    print('-' * 52)
    for _, r in df_out.iterrows():
        print(f"{r['market']:<7} {r['model']:<15} "
              f"{r['rho_emp']:<10.3f} {r['rho_gen']:<10.3f} "
              f"{r['gap']:+.3f}")
        if r['model'] == 'GRU-CFM+EVT':
            print()

    # Salva
    out_path = os.path.join(ROOT, 'figures', 'rho_persistence.csv')
    df_out.to_csv(out_path, index=False)
    print(f'\nSalvato: {out_path}')


if __name__ == '__main__':
    main()
