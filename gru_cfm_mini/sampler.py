"""
sampler.py — GRU-CFM Mini: campionamento bulk + GPD
====================================================
Genera N_PATHS traiettorie di lunghezza N_STEPS per il mercato
specificato dalla variabile d'ambiente MARKET.

Pipeline per ogni step t:
  1. h_t aggiornato dal GRU con eps_{t-1}
  2. Campiona bulk: ODE integration x_0~N(0,1) -> eps_t_bulk (10 step)
  3. GPD overlay con probabilita' empiriche di coda
  4. GRU aggiornato con eps_t effettivo (bulk o estremo)

Output (MinIO):
  experiments/gru_cfm_mini/samples/{market}_eps.npy  (N_PATHS, N_STEPS)
  experiments/gru_cfm_mini/samples/{market}_stats.json

Uso: lanciato da submit.py
"""

import io, os, json, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from minio import Minio

MINIO_EP = os.environ.get('MINIO_ENDPOINT', 'localhost:9000')
MINIO_AK = os.environ.get('MINIO_ACCESS_KEY', '')
MINIO_SK = os.environ.get('MINIO_SECRET_KEY', '')
BUCKET   = 'ray-cluster'

MARKET   = os.environ.get('MARKET', 'PJM')
N_PATHS  = 2000
N_STEPS  = 2500
K_WARMUP = 64
GRU_CLIP = 5.0
N_ODE    = 10
SEED     = 42

GRU_HIDDEN = 32
GRU_LAYERS = 1
T_EMB_DIM  = 16
CFM_HIDDEN = 64


# ---------------------------------------------------------------------------
# MODELLO (identico a train_ray.py)
# ---------------------------------------------------------------------------

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, t):
        half  = self.d // 2
        freqs = torch.exp(-math.log(10000.0) *
                          torch.arange(half, device=t.device) / half)
        angles = t.unsqueeze(1) * freqs.unsqueeze(0) * 1000.0
        return torch.cat([angles.sin(), angles.cos()], dim=1)


class GRUCFMMini(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru   = nn.GRU(1, GRU_HIDDEN, GRU_LAYERS, batch_first=True)
        self.t_emb = SinusoidalTimeEmbedding(T_EMB_DIM)
        in_dim     = 1 + T_EMB_DIM + GRU_HIDDEN
        self.vel   = nn.Sequential(
            nn.Linear(in_dim + 1, CFM_HIDDEN), nn.SiLU(),
            nn.Linear(CFM_HIDDEN, 1),
        )

    def velocity(self, x_tau, tau, h, eps2_prev):
        return self.vel(torch.cat([x_tau, self.t_emb(tau), h, eps2_prev], dim=1))

    def forward_gru(self, seq, h0=None):
        return self.gru(seq, h0)


# ---------------------------------------------------------------------------
# SAMPLING
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_market(model, eps_emp, ckpt, evt_row, seed=SEED):
    model.eval()
    std_eps = float(ckpt['std_eps'])
    u_up    = float(evt_row['u_upper'])
    u_lo    = float(evt_row['u_lower'])
    sh_up   = float(evt_row['shape_upper'])
    sc_up   = float(evt_row['scale_upper'])
    sh_lo   = float(evt_row['shape_lower'])
    sc_lo   = float(evt_row['scale_lower'])
    cap_up  = float(eps_emp.max()) * 1.5
    cap_lo  = float(np.abs(eps_emp.min())) * 1.5

    # Probabilita' empiriche di coda
    p_up = float(np.mean(eps_emp >  u_up))
    p_lo = float(np.mean(eps_emp < -u_lo))
    print(f'  p_tail_up={p_up:.5f}  p_tail_lo={p_lo:.5f}')

    # Warmup GRU con ultime K_WARMUP osservazioni empiriche
    wu   = (eps_emp[-K_WARMUP:] / std_eps).astype(np.float32)
    wu_t = torch.tensor(wu).unsqueeze(0).unsqueeze(-1)   # (1, K, 1)
    _, h = model.forward_gru(wu_t)                        # h: (1, 1, H)
    h = h.expand(GRU_LAYERS, N_PATHS, GRU_HIDDEN).contiguous()

    rng      = np.random.default_rng(seed)
    all_eps  = np.zeros((N_PATHS, N_STEPS), dtype=np.float64)
    dt       = 1.0 / N_ODE
    # eps^2 del passo precedente (normalizzato), inizializzato con ultimo step warmup
    eps2_prev = torch.tensor(
        (eps_emp[-1] / std_eps) ** 2, dtype=torch.float32
    ).expand(N_PATHS).unsqueeze(1).contiguous()   # (N_PATHS, 1)

    for step in range(N_STEPS):
        h_last = h[-1]   # (N_PATHS, H)

        # ODE integration: x_0 ~ N(0,1) -> x_1 (bulk normalizzato)
        xn = torch.randn(N_PATHS, 1)
        for i in range(N_ODE):
            tau = torch.full((N_PATHS,), i * dt)
            v   = model.velocity(xn, tau, h_last, eps2_prev)
            xn  = xn + v * dt

        eps_t = xn.squeeze(1).numpy() * std_eps   # scala originale

        # Clip bulk al range POT — gli estremi vengono dalla GPD
        eps_t = np.clip(eps_t, -u_lo, u_up)

        # Overlay GPD coda superiore
        mask_up = rng.random(N_PATHS) < p_up
        n_up    = int(mask_up.sum())
        if n_up > 0:
            exc = (rng.exponential(scale=sc_up, size=n_up) if abs(sh_up) < 1e-8
                   else sc_up / sh_up * ((1 - rng.uniform(0, 1, n_up))**(-sh_up) - 1))
            eps_t[mask_up] = np.minimum(u_up + exc, cap_up)

        # Overlay GPD coda inferiore
        mask_lo = rng.random(N_PATHS) < p_lo
        n_lo    = int(mask_lo.sum())
        if n_lo > 0:
            exc = (rng.exponential(scale=sc_lo, size=n_lo) if abs(sh_lo) < 1e-8
                   else sc_lo / sh_lo * ((1 - rng.uniform(0, 1, n_lo))**(-sh_lo) - 1))
            eps_t[mask_lo] = -np.minimum(u_lo + exc, cap_lo)

        all_eps[:, step] = eps_t

        # Aggiorna GRU e eps2_prev con eps_t effettivo (bulk + estremi)
        eps_norm_t = torch.clamp(
            torch.tensor(eps_t / std_eps, dtype=torch.float32),
            -GRU_CLIP, GRU_CLIP)
        _, h = model.forward_gru(eps_norm_t.unsqueeze(1).unsqueeze(2), h)
        eps2_prev = eps_norm_t.pow(2).unsqueeze(1)   # (N_PATHS, 1)

    return all_eps


# ---------------------------------------------------------------------------
# STATISTICHE
# ---------------------------------------------------------------------------

def compute_stats(mat, eps_emp):
    from scipy import stats as sp
    emp_std  = float(np.std(eps_emp))
    emp_skew = float(sp.skew(eps_emp))
    emp_kurt = float(sp.kurtosis(eps_emp, fisher=False))

    def summary(arr):
        a = np.array(arr)
        return {'median': float(np.median(a)),
                'p5':     float(np.percentile(a, 5)),
                'p95':    float(np.percentile(a, 95))}

    std_r = [float(np.std(mat[i])) / emp_std       for i in range(N_PATHS)]
    skews = [float(sp.skew(mat[i]))                 for i in range(N_PATHS)]
    kurts = [float(sp.kurtosis(mat[i], fisher=False)) for i in range(N_PATHS)]

    return {
        'emp':       {'std': emp_std, 'skew': emp_skew, 'kurt': emp_kurt},
        'std_ratio': summary(std_r),
        'skew':      summary(skews),
        'kurt':      summary(kurts),
    }


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    print(f'Mercato: {MARKET}')
    client = Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK, secure=False)

    def read_csv(obj):
        return pd.read_csv(io.BytesIO(client.get_object(BUCKET, obj).read()))
    def read_pt(obj):
        return torch.load(io.BytesIO(client.get_object(BUCKET, obj).read()),
                          map_location='cpu')

    eps_emp = read_csv(f'datasets/{MARKET}_residuals.csv')['epsilon'].values
    ckpt    = read_pt(f'experiments/gru_cfm_mini/{MARKET}_mini.pt')
    evt_row = read_csv('datasets/evt_gpd_params.csv')
    evt_row = evt_row[evt_row['market'] == MARKET].iloc[0]

    model = GRUCFMMini()
    model.load_state_dict(ckpt['state'])

    print('  Campionamento...')
    mat = sample_market(model, eps_emp, ckpt, evt_row)
    print(f'  Shape: {mat.shape}')

    # Salva samples
    buf = io.BytesIO()
    np.save(buf, mat)
    buf.seek(0); data = buf.read()
    obj_npy = f'experiments/gru_cfm_mini/samples/{MARKET}_eps.npy'
    client.put_object(BUCKET, obj_npy, io.BytesIO(data), length=len(data))
    print(f'  Salvato: {obj_npy}')

    # Salva statistiche
    stats = compute_stats(mat, eps_emp)
    out   = json.dumps({'market': MARKET, 'stats': stats}, indent=2).encode()
    obj_j = f'experiments/gru_cfm_mini/samples/{MARKET}_stats.json'
    client.put_object(BUCKET, obj_j, io.BytesIO(out), length=len(out))
    print(f'  Salvato: {obj_j}')
    print('Done.')


if __name__ == '__main__':
    main()
