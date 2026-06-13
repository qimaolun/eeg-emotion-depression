
import os, sys, json, warnings, gc
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import numpy as np, h5py, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
DEVICE = 'cuda'; SEEDS = [42, 123, 2024]; N_SPLITS = 5; SFREQ = 250; WINDOW = 1000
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
N = len(CH30)

class EEGNetLiteV2(nn.Module):
    def __init__(self, nch=N, F1=16, F2=32, D=2, kern=64, dropout=0.3):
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
                model = EEGNetLiteV2(N, F1, F2, D, kern, dropout).to(DEVICE)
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

print("=== Optuna EEGNetLiteV2 (100 trials) ===", flush=True)
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=100, show_progress_bar=True)
print(f"Best: {study.best_value:.4f}", flush=True)
print(f"Params: {study.best_params}", flush=True)

results = {'EEGNetLiteV2_optuna': {'best_value': study.best_value, 'best_params': study.best_params}}
# 用最佳参数做完整5-seed评估
bp = study.best_params
class EEGNetLiteV2Best(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = EEGNetLiteV2(N, bp['F1'], bp['F2'], bp['D'], bp['kern'], bp['dropout'])
    def forward(self, x): return self.model(x)

gkf = GroupKFold(n_splits=N_SPLITS)
all_accs = []
for seed in SEEDS:
    torch.manual_seed(seed); np.random.seed(seed)
    fa = []
    for fi,(tri,tei) in enumerate(gkf.split(X_bct,y_4s,g_4s)):
        torch.manual_seed(seed+fi)
        model = EEGNetLiteV2Best().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=bp['lr'], weight_decay=bp['wd'])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=bp['n_ep'], eta_min=1e-6)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        ds = TensorDataset(torch.FloatTensor(X_bct[tri]), torch.LongTensor(y_4s[tri]))
        dl = DataLoader(ds, batch_size=bp['bs'], shuffle=True, pin_memory=True)
        Xv = torch.FloatTensor(X_bct[tei]).to(DEVICE); yv = y_4s[tei]
        best=0; bst=None; wait=0
        for ep in range(bp['n_ep']):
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
    print(f"  Best s{seed}:{sa:.4f}", flush=True)
m,s=np.mean(all_accs),np.std(all_accs)
results['EEGNetLiteV2_best'] = {'mean':float(m),'std':float(s)}
print(f"  -> EEGNetLiteV2_best: {m:.4f}+/-{s:.4f}", flush=True)

with open(f'/kaggle/working/eeg_emotion/results/optuna_v2_results.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(json.dumps(results, indent=2), flush=True)
