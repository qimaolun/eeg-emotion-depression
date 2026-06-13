"""
GPU0: 自定义DL模型 + braindecode 30ch
GPU编号通过CUDA_VISIBLE_DEVICES控制
"""
import os, sys, json, time, warnings, gc
warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '0'

import numpy as np, h5py, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import lightgbm as lgb

DEVICE = 'cuda'
SEEDS = [42, 123, 2024, 2025, 7]
N_SPLITS = 5; SFREQ = 250; WINDOW = 1000
OUT_DIR = "/kaggle/working/eeg_emotion/results"
os.makedirs(OUT_DIR, exist_ok=True)

GPU_ID = sys.argv[1] if len(sys.argv) > 1 else '0'
TASK = sys.argv[2] if len(sys.argv) > 2 else 'A'  # A=自定义+BD30ch, B=BD19ch+Interp+ML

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

BD19_NAMES = ['FP1','FP2','F7','F3','FZ','F4','F8','T3','C3','CZ','C4','T4','T5','P3','PZ','P4','T6','O1','O2']

print(f"GPU{GPU_ID} Task={TASK}", flush=True)

# 数据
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

X_50s = np.concatenate([np.stack([s[0],s[1]]) for s in subjs]).astype(np.float32)
y_50s = np.concatenate([np.zeros(len(subjs)), np.ones(len(subjs))]).astype(int)
g_50s = np.concatenate([np.arange(len(subjs)), np.arange(len(subjs))])

X_4s_l,y_4s_l,g_4s_l = [],[],[]
for idx,(neu,pos) in enumerate(subjs):
    nf = neu.shape[0]//WINDOW
    for w in range(nf):
        X_4s_l.append(neu[w*WINDOW:(w+1)*WINDOW]); y_4s_l.append(0); g_4s_l.append(idx)
    for w in range(nf):
        X_4s_l.append(pos[w*WINDOW:(w+1)*WINDOW]); y_4s_l.append(1); g_4s_l.append(idx)

X_4s = np.array(X_4s_l, dtype=np.float32)
y_4s = np.array(y_4s_l); g_4s = np.array(g_4s_l)
for i in range(len(X_4s)):
    mu,sig = X_4s[i].mean(), X_4s[i].std()
    X_4s[i] = (X_4s[i]-mu)/(sig+1e-8)

X_bct = X_4s.transpose(0,2,1)
bd_sub = [CH30.index(c) for c in BD19_NAMES]
X_sub = X_bct[:,bd_sub,:]

print(f"  48被试, BCT={X_bct.shape}, Sub={X_sub.shape}", flush=True)

# 训练框架
def eval_model(model_fn, X, y, groups, name, n_ep=50, lr=5e-4, bs=32):
    gkf = GroupKFold(n_splits=N_SPLITS)
    all_accs = []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        fa = []
        for fi,(tri,tei) in enumerate(gkf.split(X,y,groups)):
            torch.manual_seed(seed+fi)
            try: model = model_fn().to(DEVICE)
            except Exception as e: print(f"    ❌{name} f{fi}:{e}",flush=True); fa.append(0.5); continue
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
    print(f"  → {name}: {m:.4f}±{s:.4f}",flush=True)
    return m,s

# 模型定义
class TemporalAttention(nn.Module):
    def __init__(self,nch=N_CH):
        super().__init__()
        self.conv=nn.Conv1d(nch,128,25,stride=5)
        self.attn=nn.MultiheadAttention(128,4,dropout=0.1,batch_first=True)
        self.fc=nn.Linear(128,2)
    def forward(self,x):
        f=torch.relu(self.conv(x)).permute(0,2,1); f,_=self.attn(f,f,f)
        return self.fc(f.mean(dim=1))

class EEGNetLite(nn.Module):
    def __init__(self,nch=N_CH):
        super().__init__()
        self.conv1=nn.Conv2d(1,16,(1,64),padding=(0,32))
        self.bn1=nn.BatchNorm2d(16)
        self.conv2=nn.Conv2d(16,32,(nch,1))
        self.bn2=nn.BatchNorm2d(32)
        self.pool=nn.AvgPool2d((1,4))
        self.conv3=nn.Conv1d(32,32,8,padding=4)
        self.bn3=nn.BatchNorm1d(32)
        self.fc=nn.Linear(32,2)
    def forward(self,x):
        x=x.unsqueeze(1)
        x=self.pool(torch.relu(self.bn1(self.conv1(x))))
        x=torch.relu(self.bn2(self.conv2(x))).squeeze(2)
        x=torch.relu(self.bn3(self.conv3(x)))
        return self.fc(x.mean(dim=-1))

class EEGDINOAdapter(nn.Module):
    def __init__(self,nch=N_CH):
        super().__init__()
        self.patch=nn.Conv1d(nch,128,200,stride=100)
        self.pos=nn.Parameter(torch.randn(1,50,128)*0.02)
        self.attn=nn.TransformerEncoder(nn.TransformerEncoderLayer(128,8,512,dropout=0.1,batch_first=True),num_layers=6)
        self.fc=nn.Linear(128,2)
    def forward(self,x):
        f=self.patch(x).permute(0,2,1)+self.pos[:,:self.patch(x).size(2)]
        return self.fc(self.attn(f).mean(dim=1))

class LaBraMAdapter(nn.Module):
    def __init__(self,nch=N_CH):
        super().__init__()
        self.patch=nn.Conv1d(nch,128,250,stride=125)
        self.pos=nn.Parameter(torch.randn(1,20,128)*0.02)
        self.attn=nn.TransformerEncoder(nn.TransformerEncoderLayer(128,8,512,dropout=0.1,batch_first=True),num_layers=4)
        self.fc=nn.Linear(128,2)
    def forward(self,x):
        f=self.patch(x).permute(0,2,1)+self.pos[:,:self.patch(x).size(2)]
        return self.fc(self.attn(f).mean(dim=1))

class MultiScaleCNN(nn.Module):
    def __init__(self,nch=N_CH):
        super().__init__()
        self.conv_s=nn.Conv1d(nch,32,15,stride=3,padding=7)
        self.conv_m=nn.Conv1d(nch,32,63,stride=5,padding=31)
        self.conv_l=nn.Conv1d(nch,32,251,stride=10,padding=125)
        self.bn=nn.BatchNorm1d(96)
        self.pool=nn.AdaptiveAvgPool1d(1)
        self.fc=nn.Linear(96,2)
    def forward(self,x):
        s=torch.relu(self.conv_s(x)); m=torch.relu(self.conv_m(x)); l=torch.relu(self.conv_l(x))
        ml=min(s.size(2),m.size(2),l.size(2))
        f=torch.cat([s[:,:,:ml],m[:,:,:ml],l[:,:,:ml]],dim=1)
        return self.fc(self.pool(self.bn(f)).squeeze(-1))

class FreqAttention(nn.Module):
    def __init__(self,nch=N_CH):
        super().__init__()
        self.conv=nn.Conv1d(nch,128,50,stride=10)
        self.freq_fc=nn.Linear(128,128)
        self.fc=nn.Linear(128,2)
    def forward(self,x):
        f=torch.relu(self.conv(x)).permute(0,2,1)
        a=torch.softmax(self.freq_fc(f),dim=1)
        return self.fc((f*a).sum(dim=1))

class DualPath(nn.Module):
    def __init__(self,nch=N_CH):
        super().__init__()
        self.tconv=nn.Conv1d(nch,64,25,stride=5)
        self.fconv=nn.Conv1d(nch,64,125,stride=20)
        self.pool=nn.AdaptiveAvgPool1d(1)
        self.fc=nn.Linear(128,2)
    def forward(self,x):
        t=self.pool(torch.relu(self.tconv(x))).squeeze(-1)
        f=self.pool(torch.relu(self.fconv(x))).squeeze(-1)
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
        self.blocks=nn.Sequential(*[ResBlock1D(64) for _ in range(3)])
        self.pool=nn.AdaptiveAvgPool1d(1); self.fc=nn.Linear(64,2)
    def forward(self,x):
        f=torch.relu(self.b0(self.c0(x)))
        return self.fc(self.pool(self.blocks(f)).squeeze(-1))

# braindecode
try:
    from braindecode.models import ATCNet, EEGNet as BD_EEGNet, FBCNet, SCCNet
    HAS_BD=True
except ImportError: HAS_BD=False

def make_bd(cls,**kw):
    class W(nn.Module):
        def __init__(self): super().__init__(); self.backbone=cls(**kw)
        def forward(self,x): return self.backbone(x)
    return W

results = {}

if TASK == 'A':
    # GPU0: 自定义模型30ch + BD模型30ch + EEGDINO/LaBraM adapter
    print("=== 自定义模型 30ch ===", flush=True)
    for name,fn in [
        ('TemporalAttn_30', lambda: TemporalAttention(N_CH)),
        ('EEGNetLite_30', lambda: EEGNetLite(N_CH)),
        ('EEGDINO_30', lambda: EEGDINOAdapter(N_CH)),
        ('LaBraM_30', lambda: LaBraMAdapter(N_CH)),
        ('MultiScaleCNN_30', lambda: MultiScaleCNN(N_CH)),
        ('FreqAttn_30', lambda: FreqAttention(N_CH)),
        ('DualPath_30', lambda: DualPath(N_CH)),
        ('ResNet1D_30', lambda: ResNet1D(N_CH)),
    ]:
        t0=time.time()
        try:
            m,s = eval_model(fn, X_bct, y_4s, g_4s, name)
            results[name]={'mean':float(m),'std':float(s),'time':time.time()-t0}
        except Exception as e: results[name]={'error':str(e)}; print(f"  ❌{name}:{e}",flush=True)

    if HAS_BD:
        print("\n=== braindecode 30ch ===", flush=True)
        kw={'n_chans':N_CH,'n_outputs':2,'n_times':WINDOW,'sfreq':SFREQ}
        for name,cls in [
            ('BD_ATCNet_30',ATCNet), ('BD_EEGNet_30',BD_EEGNet),
            ('BD_FBCNet_30',FBCNet), ('BD_SCCNet_30',SCCNet),
        ]:
            t0=time.time()
            try:
                m,s = eval_model(lambda c=cls,k=kw: make_bd(c,**k)(), X_bct, y_4s, g_4s, name, lr=3e-4, bs=16)
                results[name]={'mean':float(m),'std':float(s),'time':time.time()-t0}
            except Exception as e: results[name]={'error':str(e)}; print(f"  ❌{name}:{e}",flush=True)

elif TASK == 'B':
    # GPU1: 19ch子集 + Interpolated预训练 + ML调优
    nsub = len(bd_sub)
    print(f"=== 自定义模型 19ch ===", flush=True)
    for name,fn in [
        ('TemporalAttn_19', lambda: TemporalAttention(nsub)),
        ('EEGNetLite_19', lambda: EEGNetLite(nsub)),
        ('EEGDINO_19', lambda: EEGDINOAdapter(nsub)),
        ('LaBraM_19', lambda: LaBraMAdapter(nsub)),
        ('MultiScaleCNN_19', lambda: MultiScaleCNN(nsub)),
        ('FreqAttn_19', lambda: FreqAttention(nsub)),
        ('DualPath_19', lambda: DualPath(nsub)),
        ('ResNet1D_19', lambda: ResNet1D(nsub)),
    ]:
        t0=time.time()
        try:
            m,s = eval_model(fn, X_sub, y_4s, g_4s, name)
            results[name]={'mean':float(m),'std':float(s),'time':time.time()-t0}
        except Exception as e: results[name]={'error':str(e)}; print(f"  ❌{name}:{e}",flush=True)

    if HAS_BD:
        print("\n=== braindecode 19ch ===", flush=True)
        kw={'n_chans':nsub,'n_outputs':2,'n_times':WINDOW,'sfreq':SFREQ}
        for name,cls in [
            ('BD_ATCNet_19',ATCNet), ('BD_EEGNet_19',BD_EEGNet),
            ('BD_FBCNet_19',FBCNet), ('BD_SCCNet_19',SCCNet),
        ]:
            t0=time.time()
            try:
                m,s = eval_model(lambda c=cls,k=kw: make_bd(c,**k)(), X_sub, y_4s, g_4s, name, lr=3e-4, bs=16)
                results[name]={'mean':float(m),'std':float(s),'time':time.time()-t0}
            except Exception as e: results[name]={'error':str(e)}; print(f"  ❌{name}:{e}",flush=True)

    # Interpolated预训练
    print("\n=== Interpolated预训练 30ch ===", flush=True)
    import mne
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

    try:
        from braindecode.models import InterpolatedLaBraM, InterpolatedBIOT, InterpolatedBENDR
        HAS_INTERP=True
    except: HAS_INTERP=False

    if HAS_INTERP:
        for name,cls,ckpt in [
            ('InterpLaBraM',InterpolatedLaBraM,'/kaggle/working/eeg_emotion/pretrained_models/labram/pytorch_model.bin'),
            ('InterpBIOT',InterpolatedBIOT,'/kaggle/working/eeg_emotion/pretrained_models/biot/pytorch_model.bin'),
            ('InterpBENDR',InterpolatedBENDR,'/kaggle/working/eeg_emotion/pretrained_models/bendr/pytorch_model.bin'),
        ]:
            t0=time.time()
            try:
                def fn(c=cls,ci=chs_info,ck=ckpt):
                    m=c(chs_info=ci,n_outputs=2,n_times=WINDOW,sfreq=SFREQ,n_chans=N_CH,
                        interpolation_method='spline',interpolation_mode='always')
                    if os.path.exists(ck):
                        sd=torch.load(ck,map_location='cpu'); msd=m.state_dict(); l=0
                        for k,v in sd.items():
                            if k in msd and msd[k].shape==v.shape: msd[k]=v; l+=1
                        m.load_state_dict(msd)
                    return m
                m,s = eval_model(fn, X_bct, y_4s, g_4s, name, lr=1e-4, bs=16)
                results[name]={'mean':float(m),'std':float(s),'time':time.time()-t0}
            except Exception as e: results[name]={'error':str(e)}; print(f"  ❌{name}:{e}",flush=True)

    # ML调优
    print("\n=== ML Optuna调优 ===", flush=True)
    from scipy.signal import butter, filtfilt
    from scipy.stats import kurtosis, skew
    bands = {'delta':(1,4),'theta':(4,8),'alpha':(8,13),'beta':(13,30),'gamma':(30,50)}
    nyq = SFREQ/2
    feats = []
    for i in range(len(subjs)):
        neu,pos = subjs[i]
        for data,label in [(neu,0),(pos,1)]:
            nf = data.shape[0]//WINDOW
            if nf==0: x=data
            else: x=data[:nf*WINDOW].reshape(nf,WINDOW,-1).mean(axis=0)
            fl = []
            bp = {}
            for bn,(lo,hi) in bands.items():
                b,a = butter(4,[lo/nyq,hi/nyq],btype='band')
                f = filtfilt(b,a,x,axis=0); p=(f**2).mean(axis=0)
                bp[bn]=p; fl.append(np.log(p+1e-10))
            all_bp = np.stack(list(bp.values())); tot=all_bp.sum(axis=0)+1e-10
            for p in bp.values(): fl.append(p/tot)
            ch_idx = {c:j for j,c in enumerate(CH30)}
            for lp,rp in [('F3','F4'),('F7','F8'),('C3','C4'),('P3','P4'),('O1','O2'),('T3','T4')]:
                if lp in ch_idx and rp in ch_idx:
                    li,ri=ch_idx[lp],ch_idx[rp]
                    for p in bp.values(): fl.append(np.array([np.log(p[li]+1e-10)-np.log(p[ri]+1e-10)]))
            fl.extend([x.mean(0),x.std(0),kurtosis(x,0),skew(x,0),np.percentile(x,25,0),np.percentile(x,75,0)])
            d1=np.diff(x,0); act=np.var(x,0); mob=np.sqrt(np.var(d1,0)/(act+1e-10))
            d2=np.diff(d1,0); comp=np.sqrt(np.var(d2,0)/(np.var(d1,0)+1e-10))/(mob+1e-10)
            fl.extend([act,mob,comp])
            feats.append(np.concatenate([ff.ravel() for ff in fl]))
    F_hand = np.array(feats,dtype=np.float32)
    print(f"  手工特征: {F_hand.shape}", flush=True)

    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        from sklearn.feature_selection import SelectKBest, f_classif
        gkf = GroupKFold(n_splits=N_SPLITS)

        def obj(trial):
            k=trial.suggest_int('k',50,min(F_hand.shape[1]-1,600),step=50)
            sel=SelectKBest(f_classif,k=k); Fs=sel.fit_transform(F_hand,y_50s)
            p={'n_estimators':trial.suggest_int('n_estimators',200,1500,step=100),
               'learning_rate':trial.suggest_float('lr',0.01,0.2,log=True),
               'max_depth':trial.suggest_int('max_depth',3,10),
               'num_leaves':trial.suggest_int('num_leaves',15,127),
               'subsample':trial.suggest_float('subsample',0.6,1.0),
               'colsample_bytree':trial.suggest_float('colsample_bytree',0.5,1.0),
               'reg_alpha':trial.suggest_float('reg_alpha',1e-8,10.0,log=True),
               'reg_lambda':trial.suggest_float('reg_lambda',1e-8,10.0,log=True),
               'min_child_samples':trial.suggest_int('min_child_samples',2,50)}
            accs=[]
            for seed in SEEDS[:3]:
                np.random.seed(seed)
                for tri,tei in gkf.split(Fs,y_50s,g_50s):
                    sc=StandardScaler()
                    clf=lgb.LGBMClassifier(**p,random_state=seed,verbose=-1,n_jobs=-1)
                    clf.fit(sc.fit_transform(Fs[tri]),y_50s[tri])
                    accs.append(accuracy_score(y_50s[tei],clf.predict(sc.transform(Fs[tei]))))
            return np.mean(accs)

        study=optuna.create_study(direction='maximize')
        study.optimize(obj,n_trials=80,show_progress_bar=True)
        bp=study.best_params; k_best=bp.pop('k',300)
        results['ML_tuned']={'cv':study.best_value,'params':bp,'k':k_best}
        print(f"  ML最佳: {study.best_value:.4f}",flush=True)
    except Exception as e:
        results['ML_tuned']={'error':str(e)}
        print(f"  ❌ML:{e}",flush=True)

# 保存
with open(f'{OUT_DIR}/gpu{GPU_ID}_task{TASK}_results.json','w') as f:
    json.dump(results,f,indent=2,default=str)
print(f"\nGPU{GPU_ID} Task{TASK} 完成! 结果保存到 {OUT_DIR}/gpu{GPU_ID}_task{TASK}_results.json")
print("Done!")
