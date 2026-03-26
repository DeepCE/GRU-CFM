"""
train_ray.py — GRU-CFM Mini: training su bulk (|eps| <= u_99.2)
================================================================
Architettura minimale:
  GRU  : input=1, hidden=32, layers=1
  CFM  : MLP 2-layer hidden=64, time embedding sinusoidale dim=16
  Loss : OT-CFM solo sugli step bulk della sequenza

La variabile d'ambiente MARKET seleziona il mercato.
Checkpoint salvato su MinIO: experiments/gru_cfm_mini/{market}_mini.pt

Uso: lanciato da submit.py
"""

import io, os, math, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from minio import Minio

MINIO_EP = os.environ.get('MINIO_ENDPOINT', 'localhost:9000')
MINIO_AK = os.environ.get('MINIO_ACCESS_KEY', '')
MINIO_SK = os.environ.get('MINIO_SECRET_KEY', '')
BUCKET   = 'ray-cluster'

MARKET   = os.environ.get('MARKET', 'PJM')

# Architettura
GRU_HIDDEN  = 32
GRU_LAYERS  = 1
T_EMB_DIM   = 16
CFM_HIDDEN  = 64
N_ODE       = 10

# Training
SEQ_LEN  = 128
STRIDE   = 8
BATCH    = 64
EPOCHS   = 400
PATIENCE = 40
LR       = 3e-4
SEED     = 42


# ---------------------------------------------------------------------------
# MODELLO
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
        self.gru    = nn.GRU(1, GRU_HIDDEN, GRU_LAYERS, batch_first=True)
        self.t_emb  = SinusoidalTimeEmbedding(T_EMB_DIM)
        in_dim      = 1 + T_EMB_DIM + GRU_HIDDEN + 1   # +1 per eps2_prev
        self.vel    = nn.Sequential(
            nn.Linear(in_dim, CFM_HIDDEN), nn.SiLU(),
            nn.Linear(CFM_HIDDEN, 1),
        )

    def velocity(self, x_tau, tau, h, eps2_prev):
        """h: (B, GRU_HIDDEN)  eps2_prev: (B, 1) — eps^2_{t-1} normalizzato"""
        return self.vel(torch.cat([x_tau, self.t_emb(tau), h, eps2_prev], dim=1))

    def forward_gru(self, seq, h0=None):
        """seq: (B, T, 1) → out: (B, T, GRU_HIDDEN), h: (layers, B, GRU_HIDDEN)"""
        return self.gru(seq, h0)


# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------

def build_sequences(eps_norm, bulk_mask, seq_len, stride):
    """
    eps_norm : array normalizzato (N,)
    bulk_mask: bool array (N,) — True se step bulk
    Restituisce lista di (seq, mask) dove seq e' (seq_len,) e mask (seq_len,)
    """
    seqs, masks = [], []
    N = len(eps_norm)
    for start in range(0, N - seq_len, stride):
        s = eps_norm[start:start + seq_len]
        m = bulk_mask[start:start + seq_len]
        if m.sum() < 4:          # scarta sequenze quasi tutte estreme
            continue
        seqs.append(s)
        masks.append(m)
    return (np.array(seqs, dtype=np.float32),
            np.array(masks, dtype=bool))


# ---------------------------------------------------------------------------
# TRAINING
# ---------------------------------------------------------------------------

def train(market):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    client = Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK, secure=False)

    def read_csv(obj):
        return pd.read_csv(io.BytesIO(client.get_object(BUCKET, obj).read()))

    eps_df  = read_csv(f'datasets/{market}_residuals.csv')
    evt_df  = read_csv('datasets/evt_gpd_params.csv')

    eps_emp = eps_df['epsilon'].values.astype(np.float64)
    evt_row = evt_df[evt_df['market'] == market].iloc[0]
    u_up    = float(evt_row['u_upper'])
    u_lo    = float(evt_row['u_lower'])

    std_eps   = float(np.std(eps_emp))
    eps_norm  = (eps_emp / std_eps).astype(np.float32)
    bulk_mask = (eps_emp <= u_up) & (eps_emp >= -u_lo)

    n_bulk = int(bulk_mask.sum())
    n_tot  = len(eps_emp)
    print(f'  {market}: {n_bulk}/{n_tot} bulk obs ({100*n_bulk/n_tot:.1f}%)'
          f'  u_up={u_up:.4f}  u_lo={u_lo:.4f}  std={std_eps:.5f}')

    seqs, masks = build_sequences(eps_norm, bulk_mask, SEQ_LEN, STRIDE)
    print(f'  Sequenze training: {len(seqs)}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'  Device: {device}')

    model = GRUCFMMini().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  Parametri: {n_params:,}')

    opt   = AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    sched = CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR * 0.05)

    N_seq     = len(seqs)
    best_loss = float('inf')
    patience  = 0
    t0        = time.time()

    for epoch in range(1, EPOCHS + 1):
        # shuffle
        idx = rng.permutation(N_seq)
        epoch_loss = 0.0
        n_steps    = 0

        for start in range(0, N_seq, BATCH):
            batch_idx = idx[start:start + BATCH]
            if len(batch_idx) == 0:
                continue

            seq_b  = torch.tensor(seqs[batch_idx]).to(device)   # (B, T)
            mask_b = masks[batch_idx]                             # (B, T) bool

            # GRU su intera sequenza (teacher forcing)
            inp = seq_b[:, :-1].unsqueeze(-1)                    # (B, T-1, 1)
            out_gru, _ = model.forward_gru(inp)                  # (B, T-1, H)

            # Target: eps_{t} al tempo t (l'output al passo t-1 predice eps_t)
            target = seq_b[:, 1:]                                 # (B, T-1)

            # Calcola loss OT-CFM solo su step bulk
            B, T = target.shape
            loss = torch.tensor(0.0, device=device)

            # Loss CFM su TUTTI gli step (non solo bulk)
            h_t       = out_gru                              # (B, T, H)
            x1        = target.unsqueeze(2)                  # (B, T, 1)
            eps2_prev = seq_b[:, :-1].pow(2).unsqueeze(2)    # (B, T, 1)
            B2, T2, _ = x1.shape
            N_flat    = B2 * T2

            x0    = torch.randn_like(x1)                     # (B, T, 1)
            tau   = torch.rand(B2, T2, device=device)        # (B, T)
            x_tau = (1 - tau).unsqueeze(2) * x0 + tau.unsqueeze(2) * x1
            v_tgt = x1 - x0

            v_pred = model.velocity(
                x_tau.reshape(N_flat, 1),
                tau.reshape(N_flat),
                h_t.reshape(N_flat, -1),
                eps2_prev.reshape(N_flat, 1),
            )
            loss   = loss + F.mse_loss(v_pred, v_tgt.reshape(N_flat, 1))
            n_steps += 1

            if n_steps == 0:
                continue

            loss = loss / max(n_steps, 1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += loss.item()

        sched.step()
        avg_loss = epoch_loss / max(1, N_seq // BATCH)

        if avg_loss < best_loss - 1e-6:
            best_loss = avg_loss
            patience  = 0
            # Salva checkpoint migliore in memoria
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1

        if epoch % 50 == 0 or patience == 0:
            elapsed = time.time() - t0
            print(f'  epoch {epoch:3d}  loss={avg_loss:.6f}'
                  f'  best={best_loss:.6f}  pat={patience}  {elapsed:.0f}s')

        if patience >= PATIENCE:
            print(f'  Early stop a epoch {epoch}')
            break

    # Salva checkpoint su MinIO
    ckpt = {
        'state':   best_state,
        'std_eps': std_eps,
        'u_upper': u_up,
        'u_lower': u_lo,
        'market':  market,
        'loss':    best_loss,
    }
    buf = io.BytesIO()
    torch.save(ckpt, buf)
    buf.seek(0)
    data = buf.read()
    obj  = f'experiments/gru_cfm_mini/{market}_mini.pt'
    client.put_object(BUCKET, obj, io.BytesIO(data), length=len(data))
    print(f'  Salvato: {obj}  (best_loss={best_loss:.6f})')


if __name__ == '__main__':
    train(MARKET)
