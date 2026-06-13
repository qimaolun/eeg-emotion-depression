"""
12小时持续优化主控脚本
- 等待当前GPU0/GPU1任务完成
- 然后依次运行: 集成学习、数据增强、更多Optuna trials、新模型变体
- 每2小时输出进度报告
"""
import os, sys, json, time, subprocess, warnings, gc
warnings.filterwarnings('ignore')

OUT_DIR = "/kaggle/working/eeg_emotion/results"
PROGRESS_FILE = f"{OUT_DIR}/optimization_progress.json"
START_TIME = time.time()
MAX_RUNTIME = 12 * 3600  # 12小时

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f: return json.load(f)
    return {"phase": "waiting", "completed_phases": [], "results": {}, "start_time": time.time()}

def save_progress(prog):
    with open(PROGRESS_FILE, 'w') as f: json.dump(prog, f, indent=2, default=str)

def elapsed():
    return (time.time() - START_TIME) / 3600

def time_up():
    return (time.time() - START_TIME) > MAX_RUNTIME

def wait_for_process(pid):
    """等待进程结束"""
    while True:
        try:
            os.kill(pid, 0)
            if time_up(): return False
            time.sleep(60)
        except ProcessLookupError:
            return True

def run_cmd(cmd, timeout=7200):
    """运行命令并返回输出"""
    print(f"  Running: {cmd[:80]}...", flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired:
        return "TIMEOUT", -1

prog = load_progress()

# === Phase 0: 等待当前GPU任务完成 ===
if prog["phase"] == "waiting":
    prog["phase"] = "waiting_for_gpus"
    save_progress(prog)
    print(f"[{elapsed():.1f}h] Waiting for current GPU tasks...", flush=True)
    
    # 检查GPU进程是否还在运行
    for _ in range(360):  # 最多等6小时
        r = subprocess.run("ps aux | grep run_gpu | grep -v grep | wc -l", shell=True, capture_output=True, text=True)
        count = int(r.stdout.strip())
        if count == 0:
            break
        if time_up():
            print(f"[{elapsed():.1f}h] Time limit reached while waiting", flush=True)
            break
        time.sleep(60)
    
    # 读取GPU任务结果
    for gid in ['0', '1']:
        rfile = f"{OUT_DIR}/gpu{gid}_task{'A' if gid=='0' else 'B'}_results.json"
        if os.path.exists(rfile):
            with open(rfile) as f:
                prog["results"][f"gpu{gid}_initial"] = json.load(f)
    prog["completed_phases"].append("initial_training")
    prog["phase"] = "interp_labram_dp"
    save_progress(prog)

# 加载已有结果
all_results = {}
for rfile in ["gpu0_taskA_results.json", "gpu1_taskB_results.json"]:
    path = f"{OUT_DIR}/{rfile}"
    if os.path.exists(path):
        with open(path) as f: all_results.update(json.load(f))

print(f"\n[{elapsed():.1f}h] === 已有结果 ===", flush=True)
for k,v in sorted(all_results.items()):
    if isinstance(v, dict) and 'mean' in v:
        print(f"  {k}: {v['mean']:.4f}±{v.get('std',0):.4f}", flush=True)

# === Phase 0.5: InterpLaBraM 双卡并行 ===
if prog["phase"] == "interp_labram_dp" and not time_up():
    print(f"\n[{elapsed():.1f}h] === Phase 0.5: InterpLaBraM 双卡并行 ===", flush=True)
    prog["phase"] = "interp_labram_dp_running"
    save_progress(prog)

    out, rc = run_cmd(f"cd /kaggle/working/eeg_emotion && python3 experiments/interp_labram_dual_gpu.py 2>&1", timeout=14400)
    print(out[-2000:] if len(out) > 2000 else out, flush=True)

    if os.path.exists(f"{OUT_DIR}/interp_labram_dual_gpu_results.json"):
        with open(f"{OUT_DIR}/interp_labram_dual_gpu_results.json") as f:
            prog["results"]["interp_labram_dp"] = json.load(f)
    prog["completed_phases"].append("interp_labram_dp")
    prog["phase"] = "ensemble"
    save_progress(prog)

# === Phase 1: 集成学习 ===
if prog["phase"] == "ensemble" and not time_up():
    print(f"\n[{elapsed():.1f}h] === Phase 1: 集成学习 ===", flush=True)
    prog["phase"] = "ensemble_running"
    save_progress(prog)
    
    ensemble_script = '''
import os, sys, json, time, warnings, gc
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
print(f"\\nEnsemble done! Results saved.", flush=True)
print(json.dumps(results, indent=2), flush=True)
'''
    
    with open(f"{OUT_DIR}/ensemble_script.py", "w") as f:
        f.write(ensemble_script)
    
    out, rc = run_cmd(f"cd /kaggle/working/eeg_emotion && CUDA_VISIBLE_DEVICES=0 python3 {OUT_DIR}/ensemble_script.py 2>&1", timeout=14400)
    print(out[-2000:] if len(out) > 2000 else out, flush=True)
    
    if os.path.exists(f"{OUT_DIR}/ensemble_results.json"):
        with open(f"{OUT_DIR}/ensemble_results.json") as f:
            prog["results"]["ensemble"] = json.load(f)
    prog["completed_phases"].append("ensemble")
    prog["phase"] = "augmentation"
    save_progress(prog)

# === Phase 2: 数据增强实验 ===
if prog["phase"] == "augmentation" and not time_up():
    print(f"\n[{elapsed():.1f}h] === Phase 2: 数据增强 ===", flush=True)
    prog["phase"] = "augmentation_running"
    save_progress(prog)
    
    aug_script = '''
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
    \"\"\"对batch数据做随机增强\"\"\"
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
'''
    
    with open(f"{OUT_DIR}/aug_script.py", "w") as f:
        f.write(aug_script)
    
    out, rc = run_cmd(f"cd /kaggle/working/eeg_emotion && CUDA_VISIBLE_DEVICES=0 python3 {OUT_DIR}/aug_script.py 2>&1", timeout=7200)
    print(out[-1000:] if len(out) > 1000 else out, flush=True)
    
    if os.path.exists(f"{OUT_DIR}/augmentation_results.json"):
        with open(f"{OUT_DIR}/augmentation_results.json") as f:
            prog["results"]["augmentation"] = json.load(f)
    prog["completed_phases"].append("augmentation")
    prog["phase"] = "new_architectures"
    save_progress(prog)

# === Phase 3: 新模型架构 ===
if prog["phase"] == "new_architectures" and not time_up():
    print(f"\n[{elapsed():.1f}h] === Phase 3: 新模型架构探索 ===", flush=True)
    prog["phase"] = "new_architectures_running"
    save_progress(prog)
    
    arch_script = '''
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
'''
    
    with open(f"{OUT_DIR}/arch_script.py", "w") as f:
        f.write(arch_script)
    
    out, rc = run_cmd(f"cd /kaggle/working/eeg_emotion && CUDA_VISIBLE_DEVICES=0 python3 {OUT_DIR}/arch_script.py 2>&1", timeout=14400)
    print(out[-2000:] if len(out) > 2000 else out, flush=True)
    
    if os.path.exists(f"{OUT_DIR}/new_arch_results.json"):
        with open(f"{OUT_DIR}/new_arch_results.json") as f:
            prog["results"]["new_architectures"] = json.load(f)
    prog["completed_phases"].append("new_architectures")
    prog["phase"] = "optuna_v2"
    save_progress(prog)

# === Phase 4: Optuna深度调优最佳模型 ===
if prog["phase"] == "optuna_v2" and not time_up():
    print(f"\n[{elapsed():.1f}h] === Phase 4: Optuna深度调优 ===", flush=True)
    prog["phase"] = "optuna_v2_running"
    save_progress(prog)
    
    optuna_script = '''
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
'''
    
    with open(f"{OUT_DIR}/optuna_v2_script.py", "w") as f:
        f.write(optuna_script)
    
    out, rc = run_cmd(f"cd /kaggle/working/eeg_emotion && CUDA_VISIBLE_DEVICES=0 python3 {OUT_DIR}/optuna_v2_script.py 2>&1", timeout=14400)
    print(out[-2000:] if len(out) > 2000 else out, flush=True)
    
    if os.path.exists(f"{OUT_DIR}/optuna_v2_results.json"):
        with open(f"{OUT_DIR}/optuna_v2_results.json") as f:
            prog["results"]["optuna_v2"] = json.load(f)
    prog["completed_phases"].append("optuna_v2")
    prog["phase"] = "summary"
    save_progress(prog)

# === Phase 5: 最终汇总 ===
if prog["phase"] == "summary" or time_up():
    print(f"\n[{elapsed():.1f}h] === 最终汇总 ===", flush=True)
    prog["phase"] = "completed"
    prog["total_hours"] = elapsed()
    save_progress(prog)
    
    print("\n" + "="*60, flush=True)
    print("  12小时持续优化完成!", flush=True)
    print("="*60, flush=True)
    print(f"  总耗时: {elapsed():.1f}小时", flush=True)
    print(f"  完成阶段: {prog['completed_phases']}", flush=True)
    print(f"  结果: {json.dumps(prog['results'], indent=2)}", flush=True)
    print("="*60, flush=True)
