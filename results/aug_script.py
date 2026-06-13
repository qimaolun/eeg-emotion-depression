
import os, sys, json, warnings, gc
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import numpy as np, h5py, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score
DEVICE = 'cuda'; SEEDS = [42, 123, 2024]; N_SPLITS = 5; SFREQ = 250; WINDOW = 1000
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
X_4s_l,y_4s_l,g_4s_l = [],[],[]
for idx,(neu,pos) in enumerate(subjs):
    nf = neu.shape[0]//WINDOW
    for w in range(nf): X_4s_l.append(neu[w*WINDOW:(w+1)*WINDOW]); y_4s_l.append(0); g_4s_l.append(idx)
    for w in range(nf): X_4s_l.append(pos[w*WINDOW:(w+1)*WINDOW]); y_4s_l.append(1); g_4s_l.append(idx)
X_4s = np.array(X_4s_l, dtype=np.float32); y_4s = np.array(y_4s_l); g_4s = np.array(g_4s_l)
for i in range(len(X_4s)):
    mu,sig = X_4s[i].mean(), X_4s[i].std(); X_4s[i] = (X_4s[i]-mu)/(sig+1e-8)
X_bct = X_4s.transpose(0,2,1)

# 数据增强函数
def augment_batch(x, noise_level=0.05, shift_max=50, scale_range=(0.8, 1.2)):
    """对batch数据做随机增强"""
    x_aug = x.clone()
    # 高斯噪声
    if np.random.rand() < 0.5:
        noise = torch.randn_like(x_aug) * noise_level * x_aug.std()
        x_aug = x_aug + noise
    # 时间平移
    if np.random.rand() < 0.5:
        shift = np.random.randint(-shift_max, shift_max)
        x_aug = torch.roll(x_aug, shifts=shift, dims=-1)
    # 随机缩放
    if np.random.rand() < 0.5:
        scale = np.random.uniform(*scale_range)
        x_aug = x_aug * scale
    # 通道dropout
    if np.random.rand() < 0.3:
        n_drop = np.random.randint(1, 4)
        ch_idx = np.random.choice(x_aug.size(1), n_drop, replace=False)
        x_aug[:, ch_idx, :] = 0
    return x_aug

class EEGNetLite(nn.Module):
    def __init__(self,nch=30):
        super().__init__()
        self.conv1=nn.Conv2d(1,16,(1,64),padding=(0,32)); self.bn1=nn.BatchNorm2d(16)
        self.conv2=nn.Conv2d(16,32,(nch,1)); self.bn2=nn.BatchNorm2d(32)
        self.pool=nn.AvgPool2d((1,4)); self.conv3=nn.Conv1d(32,32,8,padding=4); self.bn3=nn.BatchNorm1d(32)
        self.fc=nn.Linear(32,2)
    def forward(self,x):
        x=x.unsqueeze(1); x=self.pool(torch.relu(self.bn1(self.conv1(x))))
        x=torch.relu(self.bn2(self.conv2(x))).squeeze(2); x=torch.relu(self.bn3(self.conv3(x)))
        return self.fc(x.mean(dim=-1))

class AugmentedDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, augment=True):
        self.X = torch.FloatTensor(X); self.y = torch.LongTensor(y); self.augment = augment
    def __len__(self): return len(self.X)
    def __getitem__(self, idx):
        x = self.X[idx]; y = self.y[idx]
        if self.augment: x = augment_batch(x.unsqueeze(0)).squeeze(0)
        return x, y

def eval_with_aug(X, y, groups, aug_ratio=2, n_ep=80, lr=3e-4):
    gkf = GroupKFold(n_splits=N_SPLITS)
    all_accs = []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        fa = []
        for fi,(tri,tei) in enumerate(gkf.split(X,y,groups)):
            torch.manual_seed(seed+fi)
            model = EEGNetLite(X.shape[1]).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=1e-6)
            crit = nn.CrossEntropyLoss(label_smoothing=0.05)
            # 增强数据集
            ds = AugmentedDataset(X[tri], y[tri], augment=True)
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
                if wait>=20: break
            fa.append(best)
            del model; torch.cuda.empty_cache(); gc.collect()
        sa=np.mean(fa); all_accs.append(sa)
        print(f"    s{seed}:{sa:.4f}", flush=True)
    m,s=np.mean(all_accs),np.std(all_accs)
    print(f"  -> Augmented_EEGNetLite: {m:.4f}+/-{s:.4f}", flush=True)
    return m,s

results = {}
print("=== Data Augmentation: EEGNetLite 30ch ===", flush=True)
m,s = eval_with_aug(X_bct, y_4s, g_4s, aug_ratio=2, n_ep=80)
results['Aug_EEGNetLite_30ch'] = {'mean':float(m),'std':float(s)}

with open(f'/kaggle/working/eeg_emotion/results/augmentation_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2), flush=True)
