
import os, sys, json, warnings, gc
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import numpy as np, h5py, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score
DEVICE = 'cuda'; SEEDS = [42, 123, 2024, 2025, 7]; N_SPLITS = 5; SFREQ = 250; WINDOW = 1000
CH30 = ['FP1','FP2','F7','F3','FZ','F4','F8','FT7','FC3','FCZ','FC4','FT8',
        'T3','C3','CZ','C4','T4','TP7','CP3','CPZ','CP4','TP8',
        'T5','P3','PZ','P4','T6','O1','OZ','O2']
DATA_PATH = '/kaggle/working/emotion-data-depression'
subjs = []
for folder in ['Train/Normal','Train/Patient']:
    d = f'{DATA_PATH}/{folder}'
    if not os.path.isdir(d): continue
    for f in sorted(os.listdir(d)):
        if f.endswith('.mat'):
            with h5py.File(f'{d}/{f}','r') as h:
                subjs.append((np.array(h['EEG_data_neu']).astype(np.float32), np.array(h['EEG_data_pos']).astype(np.float32)))
X_4s_l,y_4s_l,g_4s_l = [],[],[]
for idx,(neu,pos) in enumerate(subjs):
    nf = neu.shape[0]//WINDOW
    for w in range(nf): X_4s_l.append(neu[w*WINDOW:(w+1)*WINDOW]); y_4s_l.append(0); g_4s_l.append(idx)
    for w in range(nf): X_4s_l.append(pos[w*WINDOW:(w+1)*WINDOW]); y_4s_l.append(1); g_4s_l.append(idx)
X_4s = np.array(X_4s_l, dtype=np.float32); y_4s = np.array(y_4s_l); g_4s = np.array(g_4s_l)
for i in range(len(X_4s)):
    mu,sig = X_4s[i].mean(), X_4s[i].std(); X_4s[i] = (X_4s[i]-mu)/(sig+1e-8)
X_bct = X_4s.transpose(0,2,1)

def eval_model(model_fn, X, y, groups, name, n_ep=50, lr=5e-4, bs=32):
    gkf = GroupKFold(n_splits=N_SPLITS)
    all_accs = []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        fa = []
        for fi,(tri,tei) in enumerate(gkf.split(X,y,groups)):
            torch.manual_seed(seed+fi)
            try: model = model_fn().to(DEVICE)
            except Exception as e: print(f"    {name} f{fi}:{e}",flush=True); fa.append(0.5); continue
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=1e-6)
            crit = nn.CrossEntropyLoss(label_smoothing=0.05)
            ds = TensorDataset(torch.FloatTensor(X[tri]), torch.LongTensor(y[tri]))
            dl = DataLoader(ds, batch_size=bs, shuffle=True, pin_memory=True)
            Xv = torch.FloatTensor(X[tei]).to(DEVICE); yv = y[tei]
            best=0; bst=None; wait=0
            for ep in range(n_ep):
                model.train()
                for xb,yb in dl:
                    xb,yb=xb.to(DEVICE),yb.to(DEVICE)
                    opt.zero_grad(); loss=crit(model(xb),yb); loss.backward(); opt.step()
                sch.step()
                model.eval()
                with torch.no_grad(): pred=model(Xv).argmax(1).cpu().numpy()
                acc=accuracy_score(yv,pred)
                if acc>best: best=acc; bst={k:v.cpu().clone() for k,v in model.state_dict().items()}; wait=0
                else: wait+=1
                if wait>=15: break
            fa.append(best)
            del model; torch.cuda.empty_cache(); gc.collect()
        sa=np.mean(fa); all_accs.append(sa)
        print(f"    {name} s{seed}:{sa:.4f}",flush=True)
    m,s=np.mean(all_accs),np.std(all_accs)
    print(f"  -> {name}: {m:.4f}+/-{s:.4f}",flush=True)
    return m,s

# 新架构1: SpatialTemporalAttention - 空间+时间双注意力
class SpatialTemporalAttention(nn.Module):
    def __init__(self, nch=30):
        super().__init__()
        # 空间注意力
        self.spatial_attn = nn.Sequential(
            nn.Conv1d(nch, nch, 1), nn.Sigmoid())
        # 时间特征
        self.conv1 = nn.Conv1d(nch, 128, 25, stride=5)
        self.bn1 = nn.BatchNorm1d(128)
        # 时间注意力
        self.temporal_attn = nn.MultiheadAttention(128, 4, dropout=0.1, batch_first=True)
        self.fc = nn.Linear(128, 2)
    def forward(self, x):
        # 空间注意力
        s = self.spatial_attn(x)
        x = x * s
        # 时间卷积
        f = torch.relu(self.bn1(self.conv1(x))).permute(0, 2, 1)
        # 时间注意力
        f, _ = self.temporal_attn(f, f, f)
        return self.fc(f.mean(dim=1))

# 新架构2: EEGConformer (Conv+Attention hybrid)
class PatchEmbedding(nn.Module):
    def __init__(self, nch=30, d_model=64, patch_size=25):
        super().__init__()
        self.conv = nn.Conv1d(nch, d_model, patch_size, stride=patch_size//2)
        self.bn = nn.BatchNorm1d(d_model)
    def forward(self, x):
        return torch.relu(self.bn(self.conv(x))).permute(0, 2, 1)

class EEGConformer(nn.Module):
    def __init__(self, nch=30, d_model=64, nhead=4, nlayers=3):
        super().__init__()
        self.embed = PatchEmbedding(nch, d_model, patch_size=25)
        self.pos = nn.Parameter(torch.randn(1, 200, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, d_model*4, dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, nlayers)
        self.fc = nn.Linear(d_model, 2)
    def forward(self, x):
        f = self.embed(x) + self.pos[:, :self.embed(x).size(1)]
        f = self.transformer(f)
        return self.fc(f.mean(dim=1))

# 新架构3: InceptionEEG - 多尺度卷积 + Transformer
class InceptionBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.b1 = nn.Conv1d(in_ch, out_ch//4, 1)
        self.b2 = nn.Conv1d(in_ch, out_ch//4, 3, padding=1)
        self.b3 = nn.Conv1d(in_ch, out_ch//4, 5, padding=2)
        self.b4 = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(in_ch, out_ch//4, 1))
        self.bn = nn.BatchNorm1d(out_ch)
    def forward(self, x):
        return torch.relu(self.bn(torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)))

class InceptionEEG(nn.Module):
    def __init__(self, nch=30):
        super().__init__()
        self.inception1 = InceptionBlock(nch, 64)
        self.inception2 = InceptionBlock(64, 128)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, 2)
    def forward(self, x):
        x = self.inception1(x)
        x = self.inception2(x)
        return self.fc(self.pool(x).squeeze(-1))

# 新架构4: ChannelAttentionNet - 通道注意力 + 残差
class ChannelAttention(nn.Module):
    def __init__(self, nch, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(nch, nch//reduction), nn.ReLU(),
            nn.Linear(nch//reduction, nch), nn.Sigmoid())
    def forward(self, x):
        # x: (batch, ch, time)
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w

class ChannelAttentionNet(nn.Module):
    def __init__(self, nch=30):
        super().__init__()
        self.ch_attn = ChannelAttention(nch)
        self.conv1 = nn.Conv1d(nch, 64, 15, stride=3, padding=7)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, 7, stride=2, padding=3)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, 2)
    def forward(self, x):
        x = self.ch_attn(x)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        return self.fc(self.pool(x).squeeze(-1))

results = {}
N = len(CH30)
for name, fn in [
    ('SpatialTemporalAttn', lambda: SpatialTemporalAttention(N)),
    ('EEGConformer', lambda: EEGConformer(N)),
    ('InceptionEEG', lambda: InceptionEEG(N)),
    ('ChannelAttnNet', lambda: ChannelAttentionNet(N)),
]:
    t0 = time.time()
    try:
        m,s = eval_model(fn, X_bct, y_4s, g_4s, name, n_ep=60, lr=3e-4)
        results[name] = {'mean':float(m),'std':float(s),'time':time.time()-t0}
    except Exception as e:
        results[name] = {'error':str(e)}
        print(f"  {name} failed: {e}", flush=True)

with open(f'/kaggle/working/eeg_emotion/results/new_arch_results.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(json.dumps(results, indent=2), flush=True)
