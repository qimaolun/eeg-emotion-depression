"""
GPU0: 集成学习 + 新架构 + Optuna调优
"""
import os, sys, json, time, warnings, gc
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import numpy as np, h5py, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score

DEVICE = 'cuda'
SEEDS = [42, 123, 2024, 2025, 7]
N_SPLITS = 5; SFREQ = 250; WINDOW = 1000
OUT_DIR = "/kaggle/working/eeg_emotion/results"

CH30 = ['FP1','FP2','F7','F3','FZ','F4','F8','FT7','FC3','FCZ','FC4','FT8',
        'T3','C3','CZ','C4','T4','TP7','CP3','CPZ','CP4','TP8',
        'T5','P3','PZ','P4','T6','O1','OZ','O2']
BD19_NAMES = ['FP1','FP2','F7','F3','FZ','F4','F8','T3','C3','CZ','C4','T4','T5','P3','PZ','P4','T6','O1','O2']
N_CH = len(CH30)

print("=== Loading data ===", flush=True)
DATA_PATH = '/kaggle/working/emotion-data-depression'
subjs = []
for folder in ['Train/Normal','Train/Patient']:
    d = f'{DATA_PATH}/{folder}'
    if not os.path.isdir(d): continue
    for f in sorted(os.listdir(d)):
        if f.endswith('.mat'):
            with h5py.File(f'{d}/{f}','r') as h:
                subjs.append((np.array(h['EEG_data_neu']).astype(np.float32),
                              np.array(h['EEG_data_pos']).astype(np.float32)))

X_4s_l,y_4s_l,g_4s_l = [],[],[]
for idx,(neu,pos) in enumerate(subjs):
    nf = neu.shape[0]//WINDOW
    for w in range(nf): X_4s_l.append(neu[w*WINDOW:(w+1)*WINDOW]); y_4s_l.append(0); g_4s_l.append(idx)
    for w in range(nf): X_4s_l.append(pos[w*WINDOW:(w+1)*WINDOW]); y_4s_l.append(1); g_4s_l.append(idx)
X_4s = np.array(X_4s_l, dtype=np.float32); y_4s = np.array(y_4s_l); g_4s = np.array(g_4s_l)
for i in range(len(X_4s)):
    mu,sig = X_4s[i].mean(), X_4s[i].std(); X_4s[i] = (X_4s[i]-mu)/(sig+1e-8)
X_bct = X_4s.transpose(0,2,1)
bd_sub = [CH30.index(c) for c in BD19_NAMES]; X_sub = X_bct[:,bd_sub,:]
print(f"  BCT={X_bct.shape}, Sub={X_sub.shape}", flush=True)

# === Model definitions ===
class TemporalAttention(nn.Module):
    def __init__(self,nch=N_CH):
        super().__init__()
        self.conv=nn.Conv1d(nch,128,25,stride=5); self.attn=nn.MultiheadAttention(128,4,dropout=0.1,batch_first=True); self.fc=nn.Linear(128,2)
    def forward(self,x):
        f=torch.relu(self.conv(x)).permute(0,2,1); f,_=self.attn(f,f,f); return self.fc(f.mean(dim=1))

class EEGNetLite(nn.Module):
    def __init__(self,nch=N_CH):
        super().__init__()
        self.conv1=nn.Conv2d(1,16,(1,64),padding=(0,32)); self.bn1=nn.BatchNorm2d(16)
        self.conv2=nn.Conv2d(16,32,(nch,1)); self.bn2=nn.BatchNorm2d(32)
        self.pool=nn.AvgPool2d((1,4)); self.conv3=nn.Conv1d(32,32,8,padding=4); self.bn3=nn.BatchNorm1d(32)
        self.fc=nn.Linear(32,2)
    def forward(self,x):
        x=x.unsqueeze(1); x=self.pool(torch.relu(self.bn1(self.conv1(x))))
        x=torch.relu(self.bn2(self.conv2(x))).squeeze(2); x=torch.relu(self.bn3(self.conv3(x)))
        return self.fc(x.mean(dim=-1))

class MultiScaleCNN(nn.Module):
    def __init__(self,nch=N_CH):
        super().__init__()
        self.conv_s=nn.Conv1d(nch,32,15,stride=3,padding=7); self.conv_m=nn.Conv1d(nch,32,63,stride=5,padding=31)
        self.conv_l=nn.Conv1d(nch,32,251,stride=10,padding=125); self.bn=nn.BatchNorm1d(96)
        self.pool=nn.AdaptiveAvgPool1d(1); self.fc=nn.Linear(96,2)
    def forward(self,x):
        s=torch.relu(self.conv_s(x)); m=torch.relu(self.conv_m(x)); l=torch.relu(self.conv_l(x))
        ml=min(s.size(2),m.size(2),l.size(2)); f=torch.cat([s[:,:,:ml],m[:,:,:ml],l[:,:,:ml]],dim=1)
        return self.fc(self.pool(self.bn(f)).squeeze(-1))

class FreqAttention(nn.Module):
    def __init__(self,nch=N_CH):
        super().__init__()
        self.conv=nn.Conv1d(nch,128,50,stride=10); self.freq_fc=nn.Linear(128,128); self.fc=nn.Linear(128,2)
    def forward(self,x):
        f=torch.relu(self.conv(x)).permute(0,2,1); a=torch.softmax(self.freq_fc(f),dim=1)
        return self.fc((f*a).sum(dim=1))

class DualPath(nn.Module):
    def __init__(self,nch=N_CH):
        super().__init__()
        self.tconv=nn.Conv1d(nch,64,25,stride=5); self.fconv=nn.Conv1d(nch,64,125,stride=20)
        self.pool=nn.AdaptiveAvgPool1d(1); self.fc=nn.Linear(128,2)
    def forward(self,x):
        t=self.pool(torch.relu(self.tconv(x))).squeeze(-1); f=self.pool(torch.relu(self.fconv(x))).squeeze(-1)
        return self.fc(torch.cat([t,f],dim=1))

class ResBlock1D(nn.Module):
    def __init__(self,ch):
        super().__init__()
        self.c1=nn.Conv1d(ch,ch,7,padding=3); self.b1=nn.BatchNorm1d(ch)
        self.c2=nn.Conv1d(ch,ch,7,padding=3); self.b2=nn.BatchNorm1d(ch)
    def forward(self,x): return torch.relu(self.b2(self.c2(torch.relu(self.b1(self.c1(x)))))+x)

class ResNet1D(nn.Module):
    def __init__(self,nch=N_CH):
        super().__init__()
        self.c0=nn.Conv1d(nch,64,15,stride=3,padding=7); self.b0=nn.BatchNorm1d(64)
        self.blocks=nn.Sequential(*[ResBlock1D(64) for _ in range(3)]); self.pool=nn.AdaptiveAvgPool1d(1); self.fc=nn.Linear(64,2)
    def forward(self,x): return self.fc(self.pool(self.blocks(torch.relu(self.b0(self.c0(x))))).squeeze(-1))

# New architectures
class SpatialTemporalAttention(nn.Module):
    def __init__(self, nch=N_CH):
        super().__init__()
        self.spatial_attn = nn.Sequential(nn.Conv1d(nch, nch, 1), nn.Sigmoid())
        self.conv1 = nn.Conv1d(nch, 128, 25, stride=5)
        self.bn1 = nn.BatchNorm1d(128)
        self.temporal_attn = nn.MultiheadAttention(128, 4, dropout=0.1, batch_first=True)
        self.fc = nn.Linear(128, 2)
    def forward(self, x):
        x = x * self.spatial_attn(x)
        f = torch.relu(self.bn1(self.conv1(x))).permute(0, 2, 1)
        f, _ = self.temporal_attn(f, f, f)
        return self.fc(f.mean(dim=1))

class PatchEmbedding(nn.Module):
    def __init__(self, nch=N_CH, d_model=64, patch_size=25):
        super().__init__()
        self.conv = nn.Conv1d(nch, d_model, patch_size, stride=patch_size//2)
        self.bn = nn.BatchNorm1d(d_model)
    def forward(self, x):
        return torch.relu(self.bn(self.conv(x))).permute(0, 2, 1)

class EEGConformer(nn.Module):
    def __init__(self, nch=N_CH, d_model=64, nhead=4, nlayers=3):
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
    def __init__(self, nch=N_CH):
        super().__init__()
        self.inception1 = InceptionBlock(nch, 64)
        self.inception2 = InceptionBlock(64, 128)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, 2)
    def forward(self, x):
        return self.fc(self.pool(self.inception2(self.inception1(x))).squeeze(-1))

class ChannelAttention(nn.Module):
    def __init__(self, nch, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(nch, nch//reduction), nn.ReLU(), nn.Linear(nch//reduction, nch), nn.Sigmoid())
    def forward(self, x):
        return x * self.fc(x.mean(dim=-1)).unsqueeze(-1)

class ChannelAttentionNet(nn.Module):
    def __init__(self, nch=N_CH):
        super().__init__()
        self.ch_attn = ChannelAttention(nch)
        self.conv1 = nn.Conv1d(nch, 64, 15, stride=3, padding=7); self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, 7, stride=2, padding=3); self.bn2 = nn.BatchNorm1d(128)
        self.pool = nn.AdaptiveAvgPool1d(1); self.fc = nn.Linear(128, 2)
    def forward(self, x):
        x = self.ch_attn(x)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        return self.fc(self.pool(x).squeeze(-1))

# braindecode
try:
    from braindecode.models import ATCNet, EEGNet as BD_EEGNet, FBCNet, SCCNet
    HAS_BD = True
except ImportError:
    HAS_BD = False

def make_bd(cls, **kw):
    class W(nn.Module):
        def __init__(self): super().__init__(); self.backbone=cls(**kw)
        def forward(self,x): return self.backbone(x)
    return W

# Training function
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

results = {}

# ====== PHASE 1: Ensemble Learning ======
print("\n" + "="*60, flush=True)
print("=== PHASE 1: Ensemble Top-3 Soft Voting (30ch) ===", flush=True)
print("="*60, flush=True)

def ensemble_eval(model_fns, X, y, groups, name, n_ep=50):
    gkf = GroupKFold(n_splits=N_SPLITS)
    all_accs = []
    for seed in SEEDS[:3]:  # 3 seeds to save time
        torch.manual_seed(seed); np.random.seed(seed)
        fold_accs = []
        for fi,(tri,tei) in enumerate(gkf.split(X,y,groups)):
            models = []
            for mname, mfn in model_fns:
                torch.manual_seed(seed+fi)
                try:
                    model = mfn().to(DEVICE)
                    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
                    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=1e-6)
                    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
                    ds = TensorDataset(torch.FloatTensor(X[tri]), torch.LongTensor(y[tri]))
                    dl = DataLoader(ds, batch_size=32, shuffle=True, pin_memory=True)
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
                    model.load_state_dict(bst); model.eval()
                    models.append(model)
                except Exception as e:
                    models.append(None)
            Xv = torch.FloatTensor(X[tei]).to(DEVICE)
            probs = []
            for m in models:
                if m is not None:
                    m.eval()
                    with torch.no_grad(): probs.append(torch.softmax(m(Xv), dim=1).cpu().numpy())
            if probs:
                pred = np.mean(probs, axis=0).argmax(axis=1)
                acc = accuracy_score(y[tei], pred)
            else:
                acc = 0.5
            fold_accs.append(acc)
            for m in models:
                if m is not None: del m
            torch.cuda.empty_cache(); gc.collect()
        sa = np.mean(fold_accs); all_accs.append(sa)
        print(f"    {name} s{seed}:{sa:.4f}", flush=True)
    m,s = np.mean(all_accs), np.std(all_accs)
    print(f"  -> {name}: {m:.4f}+/-{s:.4f}", flush=True)
    return m,s

top3_30 = [
    ('BD_FBCNet_30', lambda: make_bd(FBCNet, n_chans=N_CH, n_outputs=2, n_times=WINDOW, sfreq=SFREQ)()),
    ('EEGNetLite_30', lambda: EEGNetLite(N_CH)),
    ('ResNet1D_30', lambda: ResNet1D(N_CH)),
]

t0 = time.time()
m,s = ensemble_eval(top3_30, X_bct, y_4s, g_4s, "Ensemble_Top3_30ch")
results['Ensemble_Top3_30ch'] = {'mean':float(m),'std':float(s),'time':time.time()-t0}

# ====== PHASE 2: New Architectures ======
print("\n" + "="*60, flush=True)
print("=== PHASE 2: New Model Architectures ===", flush=True)
print("="*60, flush=True)

for name, fn in [
    ('SpatialTemporalAttn', lambda: SpatialTemporalAttention(N_CH)),
    ('EEGConformer', lambda: EEGConformer(N_CH)),
    ('InceptionEEG', lambda: InceptionEEG(N_CH)),
    ('ChannelAttnNet', lambda: ChannelAttentionNet(N_CH)),
]:
    t0 = time.time()
    try:
        m,s = eval_model(fn, X_bct, y_4s, g_4s, name, n_ep=60, lr=3e-4)
        results[name] = {'mean':float(m),'std':float(s),'time':time.time()-t0}
    except Exception as e:
        results[name] = {'error':str(e)}
        print(f"  {name} failed: {e}", flush=True)

# ====== PHASE 3: Optuna Deep Tuning ======
print("\n" + "="*60, flush=True)
print("=== PHASE 3: Optuna EEGNetLiteV2 (100 trials) ===", flush=True)
print("="*60, flush=True)

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

class EEGNetLiteV2(nn.Module):
    def __init__(self, nch=N_CH, F1=16, F2=32, D=2, kern=64, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, kern), padding=(0, kern//2))
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv2 = nn.Conv2d(F1, F1*D, (nch, 1), groups=F1)
        self.bn2 = nn.BatchNorm2d(F1*D)
        self.pool = nn.AvgPool2d((1, 4))
        self.drop = nn.Dropout(dropout)
        self.conv3 = nn.Conv1d(F1*D, F2, 8, padding=4)
        self.bn3 = nn.BatchNorm1d(F2)
        self.pool2 = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(F2, 2)
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = torch.relu(self.bn2(self.conv2(x))).squeeze(2)
        x = self.drop(torch.relu(self.bn3(self.conv3(x))))
        return self.fc(self.pool2(x).squeeze(-1))

def objective(trial):
    F1 = trial.suggest_categorical('F1', [8, 16, 32])
    F2 = trial.suggest_categorical('F2', [16, 32, 64])
    D = trial.suggest_int('D', 1, 3)
    kern = trial.suggest_categorical('kern', [32, 64, 128])
    dropout = trial.suggest_float('dropout', 0.1, 0.5)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    wd = trial.suggest_float('wd', 1e-5, 1e-2, log=True)
    bs = trial.suggest_categorical('bs', [16, 32, 64])
    n_ep = trial.suggest_int('n_ep', 30, 80)
    gkf = GroupKFold(n_splits=N_SPLITS)
    accs = []
    for seed in SEEDS[:2]:
        torch.manual_seed(seed); np.random.seed(seed)
        for fi,(tri,tei) in enumerate(gkf.split(X_bct, y_4s, g_4s)):
            torch.manual_seed(seed+fi)
            try:
                model = EEGNetLiteV2(N_CH, F1, F2, D, kern, dropout).to(DEVICE)
            except:
                return 0.5
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=1e-6)
            crit = nn.CrossEntropyLoss(label_smoothing=0.05)
            ds = TensorDataset(torch.FloatTensor(X_bct[tri]), torch.LongTensor(y_4s[tri]))
            dl = DataLoader(ds, batch_size=bs, shuffle=True, pin_memory=True)
            Xv = torch.FloatTensor(X_bct[tei]).to(DEVICE); yv = y_4s[tei]
            best=0; wait=0
            for ep in range(n_ep):
                model.train()
                for xb,yb in dl:
                    xb,yb=xb.to(DEVICE),yb.to(DEVICE)
                    opt.zero_grad(); loss=crit(model(xb),yb); loss.backward(); opt.step()
                sch.step()
                model.eval()
                with torch.no_grad(): pred=model(Xv).argmax(1).cpu().numpy()
                acc=accuracy_score(yv,pred)
                if acc>best: best=acc; wait=0
                else: wait+=1
                if wait>=15: break
            accs.append(best)
            del model; torch.cuda.empty_cache(); gc.collect()
    return np.mean(accs)

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=100, show_progress_bar=True)
results['EEGNetLiteV2_optuna'] = {'best_value': study.best_value, 'best_params': study.best_params}
print(f"Best: {study.best_value:.4f}", flush=True)
print(f"Params: {study.best_params}", flush=True)

# Final eval with best params
bp = study.best_params
k_best = bp.get('k', 300)
class BestV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = EEGNetLiteV2(N_CH, bp['F1'], bp['F2'], bp['D'], bp['kern'], bp['dropout'])
    def forward(self, x): return self.model(x)

t0 = time.time()
m,s = eval_model(BestV2, X_bct, y_4s, g_4s, "EEGNetLiteV2_best", n_ep=bp['n_ep'], lr=bp['lr'], bs=bp['bs'])
results['EEGNetLiteV2_best'] = {'mean':float(m),'std':float(s),'time':time.time()-t0}

# Save
with open(f'{OUT_DIR}/remaining_results.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)
print("\n" + "="*60, flush=True)
print("ALL DONE!", flush=True)
print(json.dumps(results, indent=2), flush=True)
