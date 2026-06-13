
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
BD19_NAMES = ['FP1','FP2','F7','F3','FZ','F4','F8','T3','C3','CZ','C4','T4','T5','P3','PZ','P4','T6','O1','O2']
DATA_PATH = '/kaggle/working/emotion-data-depression'
subjs = []
for folder in ['Train/Normal','Train/Patient']:
    d = f'{DATA_PATH}/{folder}'
    if not os.path.isdir(d): continue
    for f in sorted(os.listdir(d)):
        if f.endswith('.mat'):
            with h5py.File(f'{d}/{f}','r') as h:
                subjs.append((np.array(h['EEG_data_neu']).astype(np.float32), np.array(h['EEG_data_pos']).astype(np.float32)))
X_50s = np.concatenate([np.stack([s[0],s[1]]) for s in subjs]).astype(np.float32)
y_50s = np.concatenate([np.zeros(len(subjs)), np.ones(len(subjs))]).astype(int)
g_50s = np.concatenate([np.arange(len(subjs)), np.arange(len(subjs))])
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

# 模型定义
class TemporalAttention(nn.Module):
    def __init__(self,nch=30):
        super().__init__()
        self.conv=nn.Conv1d(nch,128,25,stride=5); self.attn=nn.MultiheadAttention(128,4,dropout=0.1,batch_first=True); self.fc=nn.Linear(128,2)
    def forward(self,x):
        f=torch.relu(self.conv(x)).permute(0,2,1); f,_=self.attn(f,f,f); return self.fc(f.mean(dim=1))
class EEGNetLite(nn.Module):
    def __init__(self,nch=30):
        super().__init__()
        self.conv1=nn.Conv2d(1,16,(1,64),padding=(0,32)); self.bn1=nn.BatchNorm2d(16)
        self.conv2=nn.Conv2d(16,32,(nch,1)); self.bn2=nn.BatchNorm2d(32)
        self.pool=nn.AvgPool2d((1,4)); self.conv3=nn.Conv1d(32,32,8,padding=4); self.bn3=nn.BatchNorm1d(32); self.fc=nn.Linear(32,2)
    def forward(self,x):
        x=x.unsqueeze(1); x=self.pool(torch.relu(self.bn1(self.conv1(x))))
        x=torch.relu(self.bn2(self.conv2(x))).squeeze(2); x=torch.relu(self.bn3(self.conv3(x))); return self.fc(x.mean(dim=-1))
class MultiScaleCNN(nn.Module):
    def __init__(self,nch=30):
        super().__init__()
        self.conv_s=nn.Conv1d(nch,32,15,stride=3,padding=7); self.conv_m=nn.Conv1d(nch,32,63,stride=5,padding=31)
        self.conv_l=nn.Conv1d(nch,32,251,stride=10,padding=125); self.bn=nn.BatchNorm1d(96)
        self.pool=nn.AdaptiveAvgPool1d(1); self.fc=nn.Linear(96,2)
    def forward(self,x):
        s=torch.relu(self.conv_s(x)); m=torch.relu(self.conv_m(x)); l=torch.relu(self.conv_l(x))
        ml=min(s.size(2),m.size(2),l.size(2)); f=torch.cat([s[:,:,:ml],m[:,:,:ml],l[:,:,:ml]],dim=1)
        return self.fc(self.pool(self.bn(f)).squeeze(-1))
class ResBlock1D(nn.Module):
    def __init__(self,ch):
        super().__init__()
        self.c1=nn.Conv1d(ch,ch,7,padding=3); self.b1=nn.BatchNorm1d(ch)
        self.c2=nn.Conv1d(ch,ch,7,padding=3); self.b2=nn.BatchNorm1d(ch)
    def forward(self,x): return torch.relu(self.b2(self.c2(torch.relu(self.b1(self.c1(x)))))+x)
class ResNet1D(nn.Module):
    def __init__(self,nch=30):
        super().__init__()
        self.c0=nn.Conv1d(nch,64,15,stride=3,padding=7); self.b0=nn.BatchNorm1d(64)
        self.blocks=nn.Sequential(*[ResBlock1D(64) for _ in range(3)]); self.pool=nn.AdaptiveAvgPool1d(1); self.fc=nn.Linear(64,2)
    def forward(self,x): return self.fc(self.pool(self.blocks(torch.relu(self.b0(self.c0(x))))).squeeze(-1))
try:
    from braindecode.models import ATCNet, EEGNet as BD_EEGNet, FBCNet, SCCNet
    HAS_BD=True
except: HAS_BD=False
def make_bd(cls,**kw):
    class W(nn.Module):
        def __init__(self): super().__init__(); self.backbone=cls(**kw)
        def forward(self,x): return self.backbone(x)
    return W

# 集成学习: Top模型软投票
print("=== Ensemble: Top-3 Soft Voting (30ch) ===", flush=True)
top3_30 = [
    ('BD_FBCNet_30', lambda: make_bd(FBCNet, n_chans=30, n_outputs=2, n_times=WINDOW, sfreq=SFREQ)()),
    ('EEGNetLite_30', lambda: EEGNetLite(30)),
    ('ResNet1D_30', lambda: ResNet1D(30)),
]
top5_30 = top3_30 + [
    ('BD_ATCNet_30', lambda: make_bd(ATCNet, n_chans=30, n_outputs=2, n_times=WINDOW, sfreq=SFREQ)()),
    ('TemporalAttn_30', lambda: TemporalAttention(30)),
]

def ensemble_eval(model_fns, X, y, groups, name, n_ep=50, seeds=None):
    if seeds is None: seeds = SEEDS
    gkf = GroupKFold(n_splits=N_SPLITS)
    all_accs = []
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        fold_accs = []
        for fi,(tri,tei) in enumerate(gkf.split(X,y,groups)):
            # 训练所有子模型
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
                        with torch.no_grad(): logits=model(Xv); pred=logits.argmax(1).cpu().numpy()
                        acc=accuracy_score(yv,pred)
                        if acc>best: best=acc; bst={k:v.cpu().clone() for k,v in model.state_dict().items()}; wait=0
                        else: wait+=1
                        if wait>=15: break
                    model.load_state_dict(bst); model.eval()
                    models.append(model)
                except Exception as e:
                    print(f"    {mname} fold{fi} failed: {e}", flush=True)
                    models.append(None)
            # 集成预测
            Xv = torch.FloatTensor(X[tei]).to(DEVICE)
            probs = []
            for m in models:
                if m is not None:
                    m.eval()
                    with torch.no_grad(): probs.append(torch.softmax(m(Xv), dim=1).cpu().numpy())
            if probs:
                avg_prob = np.mean(probs, axis=0)
                pred = avg_prob.argmax(axis=1)
                acc = accuracy_score(y[tei], pred)
            else:
                acc = 0.5
            fold_accs.append(acc)
            # 清理
            for m in models:
                if m is not None: del m
            torch.cuda.empty_cache(); gc.collect()
        sa = np.mean(fold_accs); all_accs.append(sa)
        print(f"    {name} s{seed}:{sa:.4f}", flush=True)
    m,s = np.mean(all_accs), np.std(all_accs)
    print(f"  -> {name}: {m:.4f}+/-{s:.4f}", flush=True)
    return m,s

results = {}
t0 = time.time()
m,s = ensemble_eval(top3_30, X_bct, y_4s, g_4s, "Ensemble_Top3_30ch")
results['Ensemble_Top3_30ch'] = {'mean':float(m),'std':float(s),'time':time.time()-t0}

t0 = time.time()
m,s = ensemble_eval(top5_30, X_bct, y_4s, g_4s, "Ensemble_Top5_30ch")
results['Ensemble_Top5_30ch'] = {'mean':float(m),'std':float(s),'time':time.time()-t0}

# 19ch ensemble
nsub = len(bd_sub)
top3_19 = [
    ('BD_FBCNet_19', lambda: make_bd(FBCNet, n_chans=nsub, n_outputs=2, n_times=WINDOW, sfreq=SFREQ)()),
    ('EEGNetLite_19', lambda: EEGNetLite(nsub)),
    ('ResNet1D_19', lambda: ResNet1D(nsub)),
]
t0 = time.time()
m,s = ensemble_eval(top3_19, X_sub, y_4s, g_4s, "Ensemble_Top3_19ch")
results['Ensemble_Top3_19ch'] = {'mean':float(m),'std':float(s),'time':time.time()-t0}

with open(f'{OUT_DIR}/ensemble_results.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(f"\nEnsemble done! Results saved.", flush=True)
print(json.dumps(results, indent=2), flush=True)
