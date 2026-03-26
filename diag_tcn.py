"""
diag_tcn.py -- Diagnostico: cosa produce il TCN v4 su serie AR(1) e eps^2
"""
import io, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pandas as pd
from minio import Minio

MINIO_EP = os.environ.get('MINIO_ENDPOINT', 'localhost:9000')
MINIO_AK = os.environ.get('MINIO_ACCESS_KEY', '')
MINIO_SK = os.environ.get('MINIO_SECRET_KEY', '')
BUCKET = 'ray-cluster'
CKPT = os.environ.get('TCN_CHECKPOINT_PATH', 'runs/mean-reversion-tcn-v4/checkpoint_YYYY-MM-DD_HH-MM-SS/model.pt')

class CausalConv1d(nn.Module):
    def __init__(self, ic, oc, k, d):
        super().__init__()
        self.left_pad = (k-1)*d
        self.conv = nn.Conv1d(ic, oc, k, dilation=d, padding=0)
    def forward(self, x): return self.conv(F.pad(x, (self.left_pad, 0)))

class TCNBlock(nn.Module):
    def __init__(self, ic, oc, k, d, dr=0.05):
        super().__init__()
        self.conv1 = CausalConv1d(ic, oc, k, d); self.conv2 = CausalConv1d(oc, oc, k, d)
        self.dropout = nn.Dropout(dr); self.relu = nn.ReLU()
        self.residual = nn.Conv1d(ic, oc, 1) if ic != oc else nn.Identity()
    def forward(self, x):
        out = self.dropout(self.relu(self.conv1(x)))
        out = self.dropout(self.relu(self.conv2(out)))
        return self.relu(out + self.residual(x))

class TCN(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        for i in range(8):
            blocks.append(TCNBlock(1 if i==0 else 64, 64, 8, 2**i))
        self.tcn = nn.Sequential(*blocks)
        self.gap_norm = nn.LayerNorm(64)
        self.head = nn.Sequential(nn.Linear(64,64), nn.ReLU(), nn.Linear(64,1))
    def forward(self, x):
        out = self.tcn(x).mean(dim=2)
        out = self.gap_norm(out)
        return torch.sigmoid(self.head(out)) * 0.99 + 0.01

client = Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK, secure=False)
buf = io.BytesIO(client.get_object(BUCKET, CKPT).read())
ckpt = torch.load(buf, map_location='cpu')
model = TCN(); model.load_state_dict(ckpt.get('model_state_dict') or ckpt.get('state_dict') or ckpt)
model.eval()

@torch.no_grad()
def predict(series):
    x = series.copy().astype(float)
    mu, sigma = x.mean(), x.std()
    if sigma < 1e-10: return float('nan')
    x = (x - mu) / sigma
    if len(x) > 2500: x = x[-2500:]
    t = torch.tensor(x, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return float(model(t).item())

# Test su AR(1) sintetico (input come e' stato addestrato)
print('TCN su AR(1) sintetico xi_t = (1-alpha)*xi_{t-1} + N(0,1):')
np.random.seed(42)
for alpha in [0.05, 0.10, 0.20, 0.30, 0.50, 0.80]:
    xi = np.zeros(2500)
    for t in range(1, 2500): xi[t] = (1-alpha)*xi[t-1] + np.random.randn()
    print('  alpha=%.2f  TCN_output=%.4f' % (alpha, predict(xi)))

# Test su eps^2 dei dati reali
print()
print('TCN su eps^2 reali (come fa rho_persistence.py):')
for mkt in ['PJM','HH','WTI']:
    df = pd.read_csv('dati/%s_residuals.csv' % mkt)
    eps = df['epsilon'].values
    eps2 = eps**2
    out_eps2 = predict(eps2)
    out_eps  = predict(eps)
    print('  %s: TCN(eps^2)=%.4f   TCN(eps)=%.4f' % (mkt, out_eps2, out_eps))

# Test su AR(1) sintetico di eps^2 (simula struttura GARCH-like)
print()
print('TCN su AR(1) sintetico di eps^2:')
for rho_true in [0.10, 0.20, 0.30, 0.50, 0.80, 0.95]:
    np.random.seed(7)
    e2 = np.zeros(2500); e2[0] = 1.0
    for t in range(1, 2500):
        e2[t] = rho_true * e2[t-1] + (1 - rho_true) * np.random.exponential(1.0)
    out = predict(e2)
    print('  rho_true=%.2f  TCN(e2)=%.4f' % (rho_true, out))
