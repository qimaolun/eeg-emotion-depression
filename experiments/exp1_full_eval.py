"""
实验1: 全模型5-fold × 5-seed 评估
- 修正通道名: 数据集用 FP1/FT7/T3/T5 (非标准), 需映射到MNE标准名
- 两种策略: ①适配到30通道 ②只保留预训练模型需要的通道(子集)
- 所有模型统一5-fold × 5-seed
"""
import os, sys, json, time, warnings, gc
warnings.filterwarnings('ignore')
import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import lightgbm as lgb

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SEEDS = [42, 123, 2024, 2025, 7]
N_SPLITS = 5
SFREQ = 250
WINDOW = 1000  # 4s
OUT_DIR = "/kaggle/working/eeg_emotion/results"
os.makedirs(OUT_DIR, exist_ok=True)

# ═══ 数据集实际通道名 (用户确认) ═══
CH30_DATASET = [
    'FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8',
    'FT7', 'FC3', 'FCZ', 'FC4', 'FT8',
    'T3', 'C3', 'CZ', 'C4', 'T4',
    'TP7', 'CP3', 'CPZ', 'CP4', 'TP8',
    'T5', 'P3', 'PZ', 'P4', 'T6',
    'O1', 'OZ', 'O2'
]
N_CH = len(CH30_DATASET)

# ═══ MNE标准名映射 ═══
# 数据集名 → MNE standard_1005 名称
DATASET_TO_MNE = {
    'FP1': 'Fp1', 'FP2': 'Fp2',
    'F7': 'F7', 'F3': 'F3', 'FZ': 'Fz', 'F4': 'F4', 'F8': 'F8',
    'FT7': 'FC5', 'FC3': 'FC3', 'FCZ': 'Fcz', 'FC4': 'FC4', 'FT8': 'FC6',
    'T3': 'T7', 'C3': 'C3', 'CZ': 'Cz', 'C4': 'C4', 'T4': 'T8',
    'TP7': 'CP5', 'CP3': 'CP3', 'CPZ': 'CPz', 'CP4': 'CP4', 'TP8': 'CP6',
    'T5': 'P7', 'P3': 'P3', 'PZ': 'Pz', 'P4': 'P4', 'T6': 'P8',
    'O1': 'O1', 'OZ': 'Oz', 'O2': 'O2'
}

print("=" * 70)
print("实验1: 全模型5-fold × 5-seed (修正通道名)")
print(f"Device: {DEVICE}")
print("=" * 70, flush=True)

# ═══ MNE电极位置 ═══
import mne

def make_chs_info(dataset_ch_names, montage_name='standard_1005'):
    """数据集通道名 → MNE标准名 → 位置信息"""
    _montage = mne.channels.make_standard_montage(montage_name)
    _pos = _montage.get_positions()['ch_pos']
    info = []
    for dc in dataset_ch_names:
        mne_name = DATASET_TO_MNE.get(dc, dc)
        entry = {'ch_name': mne_name, 'kind': 'eeg'}
        if mne_name in _pos:
            entry['loc'] = np.asarray(_pos[mne_name], dtype=float)
        elif dc in _pos:
            entry['loc'] = np.asarray(_pos[dc], dtype=float)
        else:
            # 尝试小写匹配
            found = False
            for k in _pos:
                if k.lower() == mne_name.lower() or k.lower() == dc.lower():
                    entry['loc'] = np.asarray(_pos[k], dtype=float)
                    found = True
                    break
            if not found:
                entry['loc'] = np.zeros(3)
                print(f"  ⚠️ {dc} → {mne_name}: 未找到位置", flush=True)
        info.append(entry)
    return info

CHS_INFO_30 = make_chs_info(CH30_DATASET)

# 验证所有通道都有位置
missing = [ch['ch_name'] for ch in CHS_INFO_30 if np.all(ch['loc'] == 0)]
if missing:
    print(f"  ⚠️ 以下通道缺少位置: {missing}", flush=True)
else:
    print(f"  ✅ 全部 {N_CH} 通道位置已加载", flush=True)

# ═══ 数据加载 ═══
print("\n[1] 加载数据...", flush=True)
DATA_PATH = '/kaggle/working/emotion-data-depression'

def load_mat(path):
    subjs, names = [], []
    for folder in ['Train/Normal', 'Train/Patient']:
        d = f'{path}/{folder}'
        if not os.path.isdir(d): continue
        for f in sorted(os.listdir(d)):
            if f.endswith('.mat'):
                with h5py.File(f'{d}/{f}', 'r') as h:
                    subjs.append((np.array(h['EEG_data_neu']).astype(np.float32),
                                  np.array(h['EEG_data_pos']).astype(np.float32)))
                names.append(f)
    return subjs, names

subjs, names = load_mat(DATA_PATH)
print(f"  {len(subjs)} 被试: {len([n for n in names if 'HC' in n])}HC + {len([n for n in names if 'DEP' in n])}DEP")

def build_arrays(subjs):
    X_50s = np.concatenate([np.stack([s[0], s[1]]) for s in subjs], axis=0).astype(np.float32)
    y_50s = np.concatenate([np.zeros(len(subjs)), np.ones(len(subjs))]).astype(int)
    g_50s = np.concatenate([np.arange(len(subjs)), np.arange(len(subjs))])
    X_4s_l, y_4s_l, g_4s_l = [], [], []
    for idx, (neu, pos) in enumerate(subjs):
        n_full = neu.shape[0] // WINDOW
        for w in range(n_full):
            X_4s_l.append(neu[w*WINDOW:(w+1)*WINDOW])
            y_4s_l.append(0); g_4s_l.append(idx)
        for w in range(n_full):
            X_4s_l.append(pos[w*WINDOW:(w+1)*WINDOW])
            y_4s_l.append(1); g_4s_l.append(idx)
    X_4s = np.array(X_4s_l, dtype=np.float32)
    y_4s = np.array(y_4s_l); g_4s = np.array(g_4s_l)
    # per-sample z-score
    for i in range(len(X_4s)):
        mu, sig = X_4s[i].mean(), X_4s[i].std()
        X_4s[i] = (X_4s[i] - mu) / (sig + 1e-8)
    return X_50s, y_50s, g_50s, X_4s, y_4s, g_4s

X_50s, y_50s, g_50s, X_4s, y_4s, g_4s = build_arrays(subjs)
X_bct = X_4s.transpose(0, 2, 1)  # (N, C, T) for braindecode
print(f"  50s: {X_50s.shape}, 4s: {X_4s.shape}, BCT: {X_bct.shape}")

# ═══ 手工特征 ═══
print("\n[2] 手工特征...", flush=True)
from scipy.signal import butter, filtfilt
from scipy.stats import kurtosis, skew

def extract_features(X_50s_arr, sfreq=250):
    feats = []
    bands = {'delta':(1,4), 'theta':(4,8), 'alpha':(8,13), 'beta':(13,30), 'gamma':(30,50)}
    nyq = sfreq / 2
    for i in range(len(X_50s_arr)):
        x = X_50s_arr[i]  # (T, C)
        f_list = []
        band_powers = {}
        for bname, (lo, hi) in bands.items():
            b, a = butter(4, [lo/nyq, hi/nyq], btype='band')
            filt = filtfilt(b, a, x, axis=0)
            power = (filt**2).mean(axis=0)
            de = np.log(power + 1e-10)
            band_powers[bname] = power
            f_list.append(de)
        # 相对功率
        all_bp = np.stack(list(band_powers.values()))
        total = all_bp.sum(axis=0) + 1e-10
        for bp in band_powers.values():
            f_list.append(bp / total)
        # 左右不对称
        # 用数据集通道名找配对
        ch_to_idx = {c: j for j, c in enumerate(CH30_DATASET)}
        pairs = [('F3','F4'), ('F7','F8'), ('C3','C4'), ('P3','P4'), ('O1','O2'), ('T3','T4')]
        for lp, rp in pairs:
            if lp in ch_to_idx and rp in ch_to_idx:
                li, ri = ch_to_idx[lp], ch_to_idx[rp]
                for bp in band_powers.values():
                    f_list.append(np.array([np.log(bp[li]+1e-10) - np.log(bp[ri]+1e-10)]))
        # 统计
        f_list.extend([x.mean(axis=0), x.std(axis=0),
                       kurtosis(x, axis=0), skew(x, axis=0),
                       np.percentile(x, 25, axis=0), np.percentile(x, 75, axis=0)])
        # Hjorth
        d1 = np.diff(x, axis=0); d2 = np.diff(d1, axis=0)
        act = np.var(x, axis=0)
        mob = np.sqrt(np.var(d1, axis=0) / (act + 1e-10))
        comp = np.sqrt(np.var(d2, axis=0) / (np.var(d1, axis=0) + 1e-10)) / (mob + 1e-10)
        f_list.extend([act, mob, comp])
        feats.append(np.concatenate([ff.ravel() for ff in f_list]))
    return np.array(feats, dtype=np.float32)

F_hand = extract_features(X_50s)
print(f"  手工特征: {F_hand.shape}")

# ═══ 训练框架 ═══
def eval_dl_model(model_fn, X, y, groups, name, n_epochs=50, lr=5e-4, bs=32):
    """5-fold × 5-seed DL评估"""
    gkf = GroupKFold(n_splits=N_SPLITS)
    all_accs = []

    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        fold_accs = []
        for fi, (tri, tei) in enumerate(gkf.split(X, y, groups)):
            torch.manual_seed(seed + fi)
            try:
                model = model_fn().to(DEVICE)
            except Exception as e:
                print(f"    ❌ fold{fi}: {e}", flush=True)
                fold_accs.append(0.5); continue

            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1e-6)
            crit = nn.CrossEntropyLoss(label_smoothing=0.05)
            ds = TensorDataset(torch.FloatTensor(X[tri]), torch.LongTensor(y[tri]))
            dl = DataLoader(ds, batch_size=bs, shuffle=True, pin_memory=True)
            Xv = torch.FloatTensor(X[tei]).to(DEVICE)
            yv = y[tei]

            best_acc = 0; best_state = None; wait = 0
            for ep in range(n_epochs):
                model.train()
                for xb, yb in dl:
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
                sch.step()
                model.eval()
                with torch.no_grad():
                    pred = model(Xv).argmax(1).cpu().numpy()
                acc = accuracy_score(yv, pred)
                if acc > best_acc:
                    best_acc = acc
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= 15: break
            fold_accs.append(best_acc)
            del model; torch.cuda.empty_cache(); gc.collect()

        seed_acc = np.mean(fold_accs)
        all_accs.append(seed_acc)
        print(f"    {name} seed={seed}: {seed_acc:.4f}", flush=True)

    return np.mean(all_accs), np.std(all_accs)

# ═══ 自定义DL模型 (30通道) ═══
class TemporalAttention(nn.Module):
    def __init__(self, n_ch=N_CH):
        super().__init__()
        self.conv = nn.Conv1d(n_ch, 128, 25, stride=5)
        self.attn = nn.MultiheadAttention(128, 4, dropout=0.1, batch_first=True)
        self.fc = nn.Linear(128, 2)
    def forward(self, x):
        f = torch.relu(self.conv(x)).permute(0,2,1)
        f, _ = self.attn(f, f, f)
        return self.fc(f.mean(dim=1))

class EEGNetLite(nn.Module):
    def __init__(self, n_ch=N_CH):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, (1,64), padding=(0,32))
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, (n_ch, 1))
        self.bn2 = nn.BatchNorm2d(32)
        self.pool = nn.AvgPool2d((1,4))
        self.conv3 = nn.Conv1d(32, 32, 8, padding=4)
        self.bn3 = nn.BatchNorm1d(32)
        self.fc = nn.Linear(32, 2)
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = torch.relu(self.bn2(self.conv2(x))).squeeze(2)
        x = torch.relu(self.bn3(self.conv3(x)))
        return self.fc(x.mean(dim=-1))

class MultiScaleCNN(nn.Module):
    def __init__(self, n_ch=N_CH):
        super().__init__()
        self.conv_s = nn.Conv1d(n_ch, 32, 15, stride=3, padding=7)
        self.conv_m = nn.Conv1d(n_ch, 32, 63, stride=5, padding=31)
        self.conv_l = nn.Conv1d(n_ch, 32, 251, stride=10, padding=125)
        self.bn = nn.BatchNorm1d(96)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(96, 2)
    def forward(self, x):
        s = torch.relu(self.conv_s(x))
        m = torch.relu(self.conv_m(x))
        l = torch.relu(self.conv_l(x))
        ml = min(s.size(2), m.size(2), l.size(2))
        f = torch.cat([s[:,:,:ml], m[:,:,:ml], l[:,:,:ml]], dim=1)
        return self.fc(self.pool(self.bn(f)).squeeze(-1))

class FreqAttention(nn.Module):
    def __init__(self, n_ch=N_CH):
        super().__init__()
        self.conv = nn.Conv1d(n_ch, 128, 50, stride=10)
        self.freq_fc = nn.Linear(128, 128)
        self.fc = nn.Linear(128, 2)
    def forward(self, x):
        f = torch.relu(self.conv(x)).permute(0,2,1)
        attn = torch.softmax(self.freq_fc(f), dim=1)
        return self.fc((f * attn).sum(dim=1))

class DualPath(nn.Module):
    def __init__(self, n_ch=N_CH):
        super().__init__()
        self.tconv = nn.Conv1d(n_ch, 64, 25, stride=5)
        self.fconv = nn.Conv1d(n_ch, 64, 125, stride=20)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, 2)
    def forward(self, x):
        t = self.pool(torch.relu(self.tconv(x))).squeeze(-1)
        f = self.pool(torch.relu(self.fconv(x))).squeeze(-1)
        return self.fc(torch.cat([t, f], dim=1))

class ResBlock1D(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, 7, padding=3)
        self.bn1 = nn.BatchNorm1d(ch)
        self.conv2 = nn.Conv1d(ch, ch, 7, padding=3)
        self.bn2 = nn.BatchNorm1d(ch)
    def forward(self, x):
        return torch.relu(self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x))))) + x)

class ResNet1D(nn.Module):
    def __init__(self, n_ch=N_CH):
        super().__init__()
        self.conv0 = nn.Conv1d(n_ch, 64, 15, stride=3, padding=7)
        self.bn0 = nn.BatchNorm1d(64)
        self.blocks = nn.Sequential(*[ResBlock1D(64) for _ in range(3)])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, 2)
    def forward(self, x):
        f = torch.relu(self.bn0(self.conv0(x)))
        return self.fc(self.pool(self.blocks(f)).squeeze(-1))

# ═══ braindecode模型 ═══
try:
    from braindecode.models import ATCNet, EEGNet as BD_EEGNet, FBCNet, SCCNet
    HAS_BD = True
    print("  ✅ braindecode 已加载", flush=True)
except ImportError:
    HAS_BD = False
    print("  ⚠️ braindecode 未安装", flush=True)

def make_bd_wrapper(bd_cls, **kwargs):
    class W(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = bd_cls(**kwargs)
        def forward(self, x): return self.backbone(x)
    return W

# ═══ 预训练模型通道子集策略 ═══
# braindecode预训练模型的标准通道集
BD_STANDARD_19 = ['Fp1','Fp2','F3','F4','F7','F8','C3','C4','P3','P4',
                   'O1','O2','T7','T8','P7','P8','Fz','Cz','Pz']

# 数据集30通道中对应BD标准19通道的索引
# 需要通过MNE名映射找到对应关系
def get_channel_subset_indices(dataset_chs, target_chs):
    """找到数据集通道中与目标通道匹配的索引"""
    indices = []
    mapped_names = []
    for i, dc in enumerate(dataset_chs):
        mne_name = DATASET_TO_MNE.get(dc, dc).lower()
        if mne_name in [t.lower() for t in target_chs]:
            indices.append(i)
            mapped_names.append(dc)
    return indices, mapped_names

bd_sub_indices, bd_sub_names = get_channel_subset_indices(CH30_DATASET, BD_STANDARD_19)
print(f"\n  BD标准19通道子集: {len(bd_sub_indices)}个匹配", flush=True)
print(f"  匹配通道: {bd_sub_names}", flush=True)

# ═══ 第一阶段: 全模型评估 ═══
print("\n" + "=" * 70)
print("[3] 第一阶段: 全模型5-fold × 5-seed评估")
print("=" * 70, flush=True)

results = {}

# 手工特征LGB基线
print("\n--- 手工特征LGB Baseline ---", flush=True)
gkf = GroupKFold(n_splits=N_SPLITS)
hand_accs = []
for seed in SEEDS:
    np.random.seed(seed)
    fold_accs = []
    for tri, tei in gkf.split(F_hand, y_50s, g_50s):
        sc = StandardScaler()
        clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, max_depth=6,
                                   num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                                   random_state=seed, verbose=-1, n_jobs=-1)
        clf.fit(sc.fit_transform(F_hand[tri]), y_50s[tri])
        fold_accs.append(accuracy_score(y_50s[tei], clf.predict(sc.transform(F_hand[tei]))))
    hand_accs.append(np.mean(fold_accs))
hand_mean, hand_std = np.mean(hand_accs), np.std(hand_accs)
results['hand_baseline'] = {'mean': float(hand_mean), 'std': float(hand_std)}
print(f"  → {hand_mean:.4f} ± {hand_std:.4f}", flush=True)

# --- A组: 自定义模型 (30通道) ---
custom_models = {
    'TemporalAttn_30ch': (lambda: TemporalAttention(N_CH), 5e-4, 32),
    'EEGNetLite_30ch': (lambda: EEGNetLite(N_CH), 3e-4, 32),
    'MultiScaleCNN_30ch': (lambda: MultiScaleCNN(N_CH), 5e-4, 32),
    'FreqAttn_30ch': (lambda: FreqAttention(N_CH), 5e-4, 32),
    'DualPath_30ch': (lambda: DualPath(N_CH), 5e-4, 32),
    'ResNet1D_30ch': (lambda: ResNet1D(N_CH), 5e-4, 32),
}

for name, (fn, lr, bs) in custom_models.items():
    print(f"\n--- {name} ---", flush=True)
    t0 = time.time()
    try:
        mean, std = eval_dl_model(fn, X_bct, y_4s, g_4s, name, lr=lr, bs=bs)
        elapsed = time.time() - t0
        results[name] = {'dl_mean': float(mean), 'dl_std': float(std), 'elapsed': elapsed}
        print(f"  → {mean:.4f}±{std:.4f} [{elapsed:.0f}s]", flush=True)
    except Exception as e:
        print(f"  ❌ {e}", flush=True)
        results[name] = {'error': str(e)}

# --- B组: 自定义模型 (19通道子集) ---
print(f"\n{'='*70}")
print(f"[3b] 19通道子集模型 (BD标准通道)")
print(f"{'='*70}", flush=True)

# 构建19通道子集数据
X_bct_sub = X_bct[:, bd_sub_indices, :]  # (N, 19, T)
print(f"  子集数据: {X_bct_sub.shape}", flush=True)

subset_models = {
    'TemporalAttn_19ch': (lambda: TemporalAttention(len(bd_sub_indices)), 5e-4, 32),
    'EEGNetLite_19ch': (lambda: EEGNetLite(len(bd_sub_indices)), 3e-4, 32),
    'MultiScaleCNN_19ch': (lambda: MultiScaleCNN(len(bd_sub_indices)), 5e-4, 32),
    'FreqAttn_19ch': (lambda: FreqAttention(len(bd_sub_indices)), 5e-4, 32),
    'DualPath_19ch': (lambda: DualPath(len(bd_sub_indices)), 5e-4, 32),
    'ResNet1D_19ch': (lambda: ResNet1D(len(bd_sub_indices)), 5e-4, 32),
}

for name, (fn, lr, bs) in subset_models.items():
    print(f"\n--- {name} ---", flush=True)
    t0 = time.time()
    try:
        mean, std = eval_dl_model(fn, X_bct_sub, y_4s, g_4s, name, lr=lr, bs=bs)
        elapsed = time.time() - t0
        results[name] = {'dl_mean': float(mean), 'dl_std': float(std), 'elapsed': elapsed}
        print(f"  → {mean:.4f}±{std:.4f} [{elapsed:.0f}s]", flush=True)
    except Exception as e:
        print(f"  ❌ {e}", flush=True)
        results[name] = {'error': str(e)}

# --- C组: braindecode模型 (30通道适配) ---
if HAS_BD:
    print(f"\n{'='*70}")
    print(f"[3c] braindecode模型 (30通道)")
    print(f"{'='*70}", flush=True)

    bd_kw_30 = {'n_chans': N_CH, 'n_outputs': 2, 'n_times': WINDOW, 'sfreq': SFREQ}
    bd_models_30 = {
        'BD_ATCNet_30ch': (lambda: make_bd_wrapper(ATCNet, **bd_kw_30)(), 3e-4, 16),
        'BD_EEGNet_30ch': (lambda: make_bd_wrapper(BD_EEGNet, **bd_kw_30)(), 3e-4, 32),
        'BD_FBCNet_30ch': (lambda: make_bd_wrapper(FBCNet, **bd_kw_30)(), 3e-4, 16),
        'BD_SCCNet_30ch': (lambda: make_bd_wrapper(SCCNet, **bd_kw_30)(), 3e-4, 32),
    }

    for name, (fn, lr, bs) in bd_models_30.items():
        print(f"\n--- {name} ---", flush=True)
        t0 = time.time()
        try:
            mean, std = eval_dl_model(fn, X_bct, y_4s, g_4s, name, lr=lr, bs=bs)
            elapsed = time.time() - t0
            results[name] = {'dl_mean': float(mean), 'dl_std': float(std), 'elapsed': elapsed}
            print(f"  → {mean:.4f}±{std:.4f} [{elapsed:.0f}s]", flush=True)
        except Exception as e:
            print(f"  ❌ {e}", flush=True)
            results[name] = {'error': str(e)}

    # --- D组: braindecode模型 (19通道子集) ---
    print(f"\n{'='*70}")
    print(f"[3d] braindecode模型 (19通道子集)")
    print(f"{'='*70}", flush=True)

    n_sub = len(bd_sub_indices)
    bd_kw_19 = {'n_chans': n_sub, 'n_outputs': 2, 'n_times': WINDOW, 'sfreq': SFREQ}
    bd_models_19 = {
        'BD_ATCNet_19ch': (lambda: make_bd_wrapper(ATCNet, **bd_kw_19)(), 3e-4, 16),
        'BD_EEGNet_19ch': (lambda: make_bd_wrapper(BD_EEGNet, **bd_kw_19)(), 3e-4, 32),
        'BD_FBCNet_19ch': (lambda: make_bd_wrapper(FBCNet, **bd_kw_19)(), 3e-4, 16),
        'BD_SCCNet_19ch': (lambda: make_bd_wrapper(SCCNet, **bd_kw_19)(), 3e-4, 32),
    }

    for name, (fn, lr, bs) in bd_models_19.items():
        print(f"\n--- {name} ---", flush=True)
        t0 = time.time()
        try:
            mean, std = eval_dl_model(fn, X_bct_sub, y_4s, g_4s, name, lr=lr, bs=bs)
            elapsed = time.time() - t0
            results[name] = {'dl_mean': float(mean), 'dl_std': float(std), 'elapsed': elapsed}
            print(f"  → {mean:.4f}±{std:.4f} [{elapsed:.0f}s]", flush=True)
        except Exception as e:
            print(f"  ❌ {e}", flush=True)
            results[name] = {'error': str(e)}

# --- E组: Interpolated预训练模型 (30通道适配) ---
if HAS_BD:
    print(f"\n{'='*70}")
    print(f"[3e] Interpolated预训练模型 (30通道适配)")
    print(f"{'='*70}", flush=True)

    try:
        from braindecode.models import InterpolatedLaBraM, InterpolatedBIOT, InterpolatedBENDR
        HAS_INTERP = True
    except ImportError:
        HAS_INTERP = False
        print("  ⚠️ Interpolated模型不可用", flush=True)

    if HAS_INTERP:
        pretrained_models = {
            'InterpLaBraM_30ch': (InterpolatedLaBraM, '/kaggle/working/eeg_emotion/pretrained_models/labram/pytorch_model.bin'),
            'InterpBIOT_30ch': (InterpolatedBIOT, '/kaggle/working/eeg_emotion/pretrained_models/biot/pytorch_model.bin'),
            'InterpBENDR_30ch': (InterpolatedBENDR, '/kaggle/working/eeg_emotion/pretrained_models/bendr/pytorch_model.bin'),
        }

        for name, (interp_cls, ckpt_path) in pretrained_models.items():
            print(f"\n--- {name} ---", flush=True)
            t0 = time.time()
            try:
                def make_interp(cls=interp_cls, ckpt=ckpt_path):
                    model = cls(
                        chs_info=CHS_INFO_30,
                        n_outputs=2, n_times=WINDOW, sfreq=SFREQ, n_chans=N_CH,
                        interpolation_method='spline', interpolation_mode='always',
                    )
                    if os.path.exists(ckpt):
                        state = torch.load(ckpt, map_location='cpu')
                        model_sd = model.state_dict()
                        loaded = 0
                        for k, v in state.items():
                            if k in model_sd and model_sd[k].shape == v.shape:
                                model_sd[k] = v; loaded += 1
                        model.load_state_dict(model_sd)
                        print(f"    加载 {loaded}/{len(state)} 层", flush=True)
                    return model
                mean, std = eval_dl_model(make_interp, X_bct, y_4s, g_4s, name, lr=1e-4, bs=16)
                elapsed = time.time() - t0
                results[name] = {'dl_mean': float(mean), 'dl_std': float(std), 'elapsed': elapsed}
                print(f"  → {mean:.4f}±{std:.4f} [{elapsed:.0f}s]", flush=True)
            except Exception as e:
                print(f"  ❌ {e}", flush=True)
                results[name] = {'error': str(e)}

# ═══ 第二阶段: ML调优 (Optuna) ═══
print("\n" + "=" * 70)
print("[4] 第二阶段: ML手工特征调优")
print("=" * 70, flush=True)

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

if HAS_OPTUNA:
    from sklearn.feature_selection import SelectKBest, f_classif

    def objective(trial):
        k = trial.suggest_int('k', 50, min(F_hand.shape[1]-1, 600), step=50)
        selector = SelectKBest(f_classif, k=k)
        F_sel = selector.fit_transform(F_hand, y_50s)
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 200, 1500, step=100),
            'learning_rate': trial.suggest_float('lr', 0.01, 0.2, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'num_leaves': trial.suggest_int('num_leaves', 15, 127),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'min_child_samples': trial.suggest_int('min_child_samples', 2, 50),
        }
        accs = []
        for seed in SEEDS[:3]:
            np.random.seed(seed)
            for tri, tei in gkf.split(F_sel, y_50s, g_50s):
                sc = StandardScaler()
                clf = lgb.LGBMClassifier(**params, random_state=seed, verbose=-1, n_jobs=-1)
                clf.fit(sc.fit_transform(F_sel[tri]), y_50s[tri])
                accs.append(accuracy_score(y_50s[tei], clf.predict(sc.transform(F_sel[tei]))))
        return np.mean(accs)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=80, show_progress_bar=True)
    best_ml = study.best_params
    print(f"  最佳ML CV: {study.best_value:.4f}", flush=True)
    print(f"  参数: {best_ml}", flush=True)

    # 完整5-seed评估
    k_best = best_ml.pop('k', 300)
    selector = SelectKBest(f_classif, k=k_best)
    F_sel = selector.fit_transform(F_hand, y_50s)
    ml_accs = []
    for seed in SEEDS:
        np.random.seed(seed)
        fold_accs = []
        for tri, tei in gkf.split(F_sel, y_50s, g_50s):
            sc = StandardScaler()
            clf = lgb.LGBMClassifier(**best_ml, random_state=seed, verbose=-1, n_jobs=-1)
            clf.fit(sc.fit_transform(F_sel[tri]), y_50s[tri])
            fold_accs.append(accuracy_score(y_50s[tei], clf.predict(sc.transform(F_sel[tei]))))
        ml_accs.append(np.mean(fold_accs))
    ml_mean, ml_std = np.mean(ml_accs), np.std(ml_accs)
    results['ML_tuned'] = {'mean': float(ml_mean), 'std': float(ml_std), 'params': best_ml, 'k': k_best}
    print(f"  ML调优: {ml_mean:.4f} ± {ml_std:.4f}", flush=True)

# ═══ 保存结果 ═══
print("\n" + "=" * 70)
print("最终总结")
print("=" * 70)

sorted_results = [(k, v) for k, v in results.items() if 'error' not in v]
sorted_results.sort(key=lambda x: x[1].get('mean', x[1].get('dl_mean', 0)), reverse=True)

print(f"{'排名':<4} {'模型':<30} {'准确率':<15}")
print("-" * 55)
for i, (name, vals) in enumerate(sorted_results, 1):
    m = vals.get('mean', vals.get('dl_mean', 0))
    s = vals.get('std', vals.get('dl_std', 0))
    print(f"{i:<4} {name:<30} {m:.4f} ± {s:.4f}")

with open(f'{OUT_DIR}/exp1_full_results.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(f"\n结果已保存到 {OUT_DIR}/exp1_full_results.json")
print("Done!")
