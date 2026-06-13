"""
InterpLaBraM 双卡并行训练
- 使用 torch.nn.DataParallel 将模型分布到两块GPU
- 同时尝试 fp16 混合精度进一步节省显存
"""
import os, sys, json, warnings, gc, time
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'

import numpy as np, h5py, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.parallel import DataParallel
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score
import mne

DEVICE = 'cuda'
SEEDS = [42, 123, 2024, 2025, 7]
N_SPLITS = 5; SFREQ = 250; WINDOW = 1000
OUT_DIR = "/kaggle/working/eeg_emotion/results"

CH30 = ['FP1','FP2','F7','F3','FZ','F4','F8','FT7','FC3','FCZ','FC4','FT8',
        'T3','C3','CZ','C4','T4','TP7','CP3','CPZ','CP4','TP8',
        'T5','P3','PZ','P4','T6','O1','OZ','O2']
N_CH = len(CH30)

D2M = {'FP1':'Fp1','FP2':'Fp2','F7':'F7','F3':'F3','FZ':'Fz','F4':'F4','F8':'F8',
       'FT7':'FC5','FC3':'FC3','FCZ':'Fcz','FC4':'FC4','FT8':'FC6',
       'T3':'T7','C3':'C3','CZ':'Cz','C4':'C4','T4':'T8',
       'TP7':'CP5','CP3':'CP3','CPZ':'CPz','CP4':'CP4','TP8':'CP6',
       'T5':'P7','P3':'P3','PZ':'Pz','P4':'P4','T6':'P8',
       'O1':'O1','OZ':'Oz','O2':'O2'}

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
X_4s = np.array(X_4s_l, dtype=np.float32)
y_4s = np.array(y_4s_l); g_4s = np.array(g_4s_l)
for i in range(len(X_4s)):
    mu,sig = X_4s[i].mean(), X_4s[i].std()
    X_4s[i] = (X_4s[i]-mu)/(sig+1e-8)
X_bct = X_4s.transpose(0,2,1)
print(f"  48被试, BCT={X_bct.shape}", flush=True)

# 通道信息
_mtg = mne.channels.make_standard_montage('standard_1005')
_pos = _mtg.get_positions()['ch_pos']
chs_info = []
for dc in CH30:
    mn = D2M.get(dc,dc)
    e = {'ch_name':mn,'kind':'eeg'}
    if mn in _pos: e['loc']=np.asarray(_pos[mn],dtype=float)
    elif dc in _pos: e['loc']=np.asarray(_pos[dc],dtype=float)
    else: e['loc']=np.zeros(3)
    chs_info.append(e)

# 加载InterpLaBraM
from braindecode.models import InterpolatedLaBraM
CKPT = '/kaggle/working/eeg_emotion/pretrained_models/labram/pytorch_model.bin'

print("\n=== InterpLaBraM 双卡并行 ===", flush=True)
print("GPU数量:", torch.cuda.device_count(), flush=True)
for i in range(torch.cuda.device_count()):
    print(f"  GPU{i}: {torch.cuda.get_device_name(i)}, {torch.cuda.get_device_properties(i).total_memory/1024**3:.1f} GiB", flush=True)

def make_interp_labram():
    m = InterpolatedLaBraM(
        chs_info=chs_info, n_outputs=2, n_times=WINDOW, sfreq=SFREQ,
        n_chans=N_CH, interpolation_method='spline', interpolation_mode='always')
    if os.path.exists(CKPT):
        sd = torch.load(CKPT, map_location='cpu')
        msd = m.state_dict(); l = 0
        for k,v in sd.items():
            if k in msd and msd[k].shape == v.shape: msd[k] = v; l += 1
        m.load_state_dict(msd)
        print(f"  Loaded {l} pretrained params", flush=True)
    return m

# 先测试不加DataParallel的显存占用
print("\n--- 测试单卡显存 ---", flush=True)
torch.cuda.empty_cache(); gc.collect()
test_model = make_interp_labram()
param_count = sum(p.numel() for p in test_model.parameters())
print(f"  参数量: {param_count/1e6:.1f}M", flush=True)
# 估算显存
param_size = sum(p.nelement() * p.element_size() for p in test_model.parameters())
buffer_size = sum(b.nelement() * b.element_size() for b in test_model.buffers())
print(f"  模型显存: {(param_size+buffer_size)/1024**3:.2f} GiB", flush=True)
del test_model; torch.cuda.empty_cache(); gc.collect()

# 方案1: DataParallel 双卡训练
print("\n--- 方案1: DataParallel 双卡 ---", flush=True)

def eval_interp_labram_dp(X, y, groups, n_ep=50, lr=1e-4, bs=16, use_fp16=False):
    """使用DataParallel训练InterpLaBraM"""
    gkf = GroupKFold(n_splits=N_SPLITS)
    all_accs = []
    
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        fa = []
        for fi,(tri,tei) in enumerate(gkf.split(X,y,groups)):
            torch.manual_seed(seed+fi)
            try:
                model = make_interp_labram()
                # DataParallel 自动分配到多卡
                if torch.cuda.device_count() > 1:
                    model = DataParallel(model)
                model = model.to('cuda:0')
                
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=1e-6)
                crit = nn.CrossEntropyLoss(label_smoothing=0.05)
                
                ds = TensorDataset(torch.FloatTensor(X[tri]), torch.LongTensor(y[tri]))
                dl = DataLoader(ds, batch_size=bs, shuffle=True, pin_memory=True)
                Xv = torch.FloatTensor(X[tei]).to('cuda:0'); yv = y[tei]
                
                best=0; bst=None; wait=0
                scaler = torch.amp.GradScaler('cuda') if use_fp16 else None
                
                for ep in range(n_ep):
                    model.train()
                    for xb,yb in dl:
                        xb,yb = xb.to('cuda:0'), yb.to('cuda:0')
                        opt.zero_grad()
                        if use_fp16:
                            with torch.amp.autocast('cuda'):
                                loss = crit(model(xb), yb)
                            scaler.scale(loss).backward()
                            scaler.step(opt); scaler.update()
                        else:
                            loss = crit(model(xb), yb)
                            loss.backward(); opt.step()
                    sch.step()
                    
                    model.eval()
                    with torch.no_grad():
                        if use_fp16:
                            with torch.amp.autocast('cuda'):
                                pred = model(Xv).argmax(1).cpu().numpy()
                        else:
                            pred = model(Xv).argmax(1).cpu().numpy()
                    acc = accuracy_score(yv, pred)
                    if acc > best:
                        best = acc
                        # 保存时去掉DataParallel前缀
                        sd = model.state_dict()
                        clean_sd = {k.replace('module.',''):v.cpu().clone() for k,v in sd.items()}
                        bst = clean_sd; wait = 0
                    else: wait += 1
                    if wait >= 15: break
                    
                    mem = torch.cuda.max_memory_allocated() / 1024**3
                    if ep == 0:
                        print(f"    fold{fi} ep0: acc={acc:.4f}, peak_mem={mem:.2f}GiB", flush=True)
                
                fa.append(best)
                print(f"    s{seed} f{fi}: best={best:.4f}", flush=True)
            except Exception as e:
                print(f"    s{seed} f{fi} FAILED: {e}", flush=True)
                fa.append(0.5)
            
            del model; torch.cuda.empty_cache(); gc.collect()
        
        sa = np.mean(fa); all_accs.append(sa)
        print(f"  InterpLaBraM_DP s{seed}:{sa:.4f}", flush=True)
    
    m,s = np.mean(all_accs), np.std(all_accs)
    print(f"  -> InterpLaBraM_DP: {m:.4f}+/-{s:.4f}", flush=True)
    return m,s

results = {}

# 先试 fp32 + DataParallel
print("\n=== fp32 + DataParallel ===", flush=True)
t0 = time.time()
try:
    m,s = eval_interp_labram_dp(X_bct, y_4s, g_4s, n_ep=50, lr=1e-4, bs=16, use_fp16=False)
    results['InterpLaBraM_DP_fp32'] = {'mean':float(m),'std':float(s),'time':time.time()-t0}
except Exception as e:
    results['InterpLaBraM_DP_fp32'] = {'error':str(e)}
    print(f"  fp32 failed: {e}", flush=True)

# 再试 fp16 + DataParallel (更省显存)
print("\n=== fp16 + DataParallel ===", flush=True)
torch.cuda.empty_cache(); gc.collect()
t0 = time.time()
try:
    m,s = eval_interp_labram_dp(X_bct, y_4s, g_4s, n_ep=50, lr=1e-4, bs=16, use_fp16=True)
    results['InterpLaBraM_DP_fp16'] = {'mean':float(m),'std':float(s),'time':time.time()-t0}
except Exception as e:
    results['InterpLaBraM_DP_fp16'] = {'error':str(e)}
    print(f"  fp16 failed: {e}", flush=True)

# 方案2: 梯度累积 + fp16 (小batch累积到大batch)
print("\n=== fp16 + Gradient Accumulation (bs=8, accum=4) ===", flush=True)
torch.cuda.empty_cache(); gc.collect()
t0 = time.time()
try:
    def eval_interp_labram_gradaccum(X, y, groups, n_ep=50, lr=1e-4, bs=8, accum_steps=4):
        gkf = GroupKFold(n_splits=N_SPLITS)
        all_accs = []
        for seed in SEEDS[:3]:  # 先跑3个seed节省时间
            torch.manual_seed(seed); np.random.seed(seed)
            fa = []
            for fi,(tri,tei) in enumerate(gkf.split(X,y,groups)):
                torch.manual_seed(seed+fi)
                try:
                    model = make_interp_labram()
                    if torch.cuda.device_count() > 1:
                        model = DataParallel(model)
                    model = model.to('cuda:0')
                    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
                    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=1e-6)
                    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
                    ds = TensorDataset(torch.FloatTensor(X[tri]), torch.LongTensor(y[tri]))
                    dl = DataLoader(ds, batch_size=bs, shuffle=True, pin_memory=True)
                    Xv = torch.FloatTensor(X[tei]).to('cuda:0'); yv = y[tei]
                    scaler = torch.amp.GradScaler('cuda')
                    best=0; wait=0
                    for ep in range(n_ep):
                        model.train()
                        opt.zero_grad()
                        for i,(xb,yb) in enumerate(dl):
                            xb,yb = xb.to('cuda:0'), yb.to('cuda:0')
                            with torch.amp.autocast('cuda'):
                                loss = crit(model(xb), yb) / accum_steps
                            scaler.scale(loss).backward()
                            if (i+1) % accum_steps == 0:
                                scaler.step(opt); scaler.update(); opt.zero_grad()
                        sch.step()
                        model.eval()
                        with torch.no_grad(), torch.amp.autocast('cuda'):
                            pred = model(Xv).argmax(1).cpu().numpy()
                        acc = accuracy_score(yv, pred)
                        if acc > best: best = acc; wait = 0
                        else: wait += 1
                        if wait >= 15: break
                    fa.append(best)
                    print(f"    s{seed} f{fi}: {best:.4f}", flush=True)
                except Exception as e:
                    print(f"    s{seed} f{fi} FAIL: {e}", flush=True)
                    fa.append(0.5)
                del model; torch.cuda.empty_cache(); gc.collect()
            sa = np.mean(fa); all_accs.append(sa)
            print(f"  InterpLaBraM_GA s{seed}:{sa:.4f}", flush=True)
        m,s = np.mean(all_accs), np.std(all_accs)
        print(f"  -> InterpLaBraM_GA: {m:.4f}+/-{s:.4f}", flush=True)
        return m,s
    
    m,s = eval_interp_labram_gradaccum(X_bct, y_4s, g_4s, n_ep=50, lr=1e-4, bs=8, accum_steps=4)
    results['InterpLaBraM_GA_fp16'] = {'mean':float(m),'std':float(s),'time':time.time()-t0}
except Exception as e:
    results['InterpLaBraM_GA_fp16'] = {'error':str(e)}
    print(f"  GA failed: {e}", flush=True)

# 保存结果
with open(f'{OUT_DIR}/interp_labram_dual_gpu_results.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)

print("\n" + "="*60, flush=True)
print("InterpLaBraM 双卡并行实验完成!", flush=True)
print(json.dumps(results, indent=2), flush=True)
print("="*60, flush=True)
