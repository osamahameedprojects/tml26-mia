"""
Full LiRA membership inference attack.
Train N shadow ResNet-18 models on random halves of pub.pt, then for each
target sample fit per-sample IN/OUT Gaussians on logit-scaled confidences
and score the priv set by Gaussian log-likelihood ratio.
"""
import os, time, copy, math
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18
import torchvision.transforms as transforms

BASE = Path(__file__).parent
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[info] device={device}", flush=True)

# ---- dataset classes (must match template for unpickling) ----
class TaskDataset(Dataset):
    def __init__(self, transform=None):
        self.ids=[]; self.imgs=[]; self.labels=[]; self.transform=transform
    def __getitem__(self,i):
        img=self.imgs[i]
        if self.transform: img=self.transform(img)
        return self.ids[i], img, self.labels[i]
    def __len__(self): return len(self.ids)
class MembershipDataset(TaskDataset):
    def __init__(self,transform=None):
        super().__init__(transform); self.membership=[]
    def __getitem__(self,i):
        a,b,c=super().__getitem__(i); return a,b,c,self.membership[i]

print("[info] loading data + target model...", flush=True)
pub_ds  = torch.load(BASE/"pub.pt",  weights_only=False)
priv_ds = torch.load(BASE/"priv.pt", weights_only=False)
MEAN=[0.7406,0.5331,0.7059]; STD=[0.1491,0.1864,0.1301]
norm  = transforms.Compose([transforms.Resize(32), transforms.Normalize(MEAN,STD)])
# augmentation for shadow training; eval uses norm only
train_tfm = transforms.Compose([
    transforms.Resize(32),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.Normalize(MEAN, STD),
])
pub_ds.transform  = norm
priv_ds.transform = norm

def make_resnet():
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(3,64,3,1,1,bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(512, 9)
    return m

# Pre-stack pub images as tensors for fast in-memory training
print("[info] preprocessing pub tensor...", flush=True)
pub_imgs_norm = torch.stack([norm(pub_ds.imgs[i]) for i in range(len(pub_ds))])  # for eval
pub_imgs_raw  = [pub_ds.imgs[i] for i in range(len(pub_ds))]                     # for shadow train (apply train_tfm)
pub_labels    = torch.tensor([int(l) for l in pub_ds.labels])
pub_ids       = np.array([int(i) for i in pub_ds.ids])
pub_member    = np.array([int(m) for m in pub_ds.membership])
N_pub = len(pub_ds)
print(f"[info] pub size={N_pub}", flush=True)

# ---- shadow training ----
class IndexedTrainSet(Dataset):
    def __init__(self, indices, raw_imgs, labels, transform):
        self.indices=indices; self.raw=raw_imgs; self.labels=labels; self.tfm=transform
    def __len__(self): return len(self.indices)
    def __getitem__(self,k):
        i=self.indices[k]
        return self.tfm(self.raw[i]), int(self.labels[i])

def train_shadow(in_idx, epochs=20, lr=0.05, bs=256):
    model = make_resnet().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(IndexedTrainSet(in_idx, pub_imgs_raw, pub_labels, train_tfm),
                        batch_size=bs, shuffle=True, num_workers=2, pin_memory=True)
    model.train()
    for ep in range(epochs):
        for x,y in loader:
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
        sched.step()
    return model

@torch.no_grad()
def collect_phi(model, x_all, y_all, bs=1024):
    """Return logit-scaled confidence phi(p_y) for each sample."""
    model.eval()
    out=[]
    for s in range(0, len(x_all), bs):
        e=min(s+bs, len(x_all))
        x=x_all[s:e].to(device,non_blocking=True)
        y=y_all[s:e].to(device,non_blocking=True)
        p = F.softmax(model(x), dim=1)
        py = p.gather(1, y.unsqueeze(1)).squeeze(1).clamp(1e-12, 1-1e-12)
        out.append(torch.log(py/(1-py)).cpu().numpy())
    return np.concatenate(out)

# ---- target model phi on pub and priv ----
target = make_resnet()
target.load_state_dict(torch.load(BASE/"model.pt", map_location="cpu"))
target.to(device).eval()

print("[info] target phi on pub + priv...", flush=True)
priv_imgs_norm = torch.stack([norm(priv_ds.imgs[i]) for i in range(len(priv_ds))])
priv_labels    = torch.tensor([int(l) for l in priv_ds.labels])
priv_ids       = np.array([int(i) for i in priv_ds.ids])

target_phi_pub  = collect_phi(target, pub_imgs_norm,  pub_labels)
target_phi_priv = collect_phi(target, priv_imgs_norm, priv_labels)

# ---- train N shadow models, record per-sample membership matrix and phi ----
N_SHADOWS = 16
SUBSET_FRAC = 0.5      # each shadow trains on a random half of pub
EPOCHS = 20

# in_mat[k, i] == True if shadow k trained on pub sample i
in_mat  = np.zeros((N_SHADOWS, N_pub), dtype=bool)
phi_mat = np.zeros((N_SHADOWS, N_pub), dtype=np.float32)
phi_priv_shadows = np.zeros((N_SHADOWS, len(priv_ds)), dtype=np.float32)  # for priv calibration

rng = np.random.default_rng(0)
t0 = time.time()
for k in range(N_SHADOWS):
    print(f"\n[shadow {k+1}/{N_SHADOWS}] training...", flush=True)
    n_in = int(SUBSET_FRAC * N_pub)
    idx = rng.choice(N_pub, size=n_in, replace=False)
    mask = np.zeros(N_pub, dtype=bool); mask[idx] = True
    in_mat[k] = mask

    m = train_shadow(idx, epochs=EPOCHS)
    phi_mat[k]          = collect_phi(m, pub_imgs_norm,  pub_labels)
    phi_priv_shadows[k] = collect_phi(m, priv_imgs_norm, priv_labels)
    del m
    torch.cuda.empty_cache()
    elapsed = time.time() - t0
    eta = elapsed / (k+1) * (N_SHADOWS - k - 1)
    print(f"[shadow {k+1}/{N_SHADOWS}] done. elapsed={elapsed/60:.1f}min  eta={eta/60:.1f}min", flush=True)

# Save in case we want to retry scoring without retraining
np.savez(BASE/"shadow_artifacts.npz",
         in_mat=in_mat, phi_mat=phi_mat,
         phi_priv_shadows=phi_priv_shadows,
         target_phi_pub=target_phi_pub, target_phi_priv=target_phi_priv)
print("[info] saved shadow_artifacts.npz", flush=True)

# ---- LiRA scoring on pub (validate) ----
def lira_score(target_phi, in_phis_per_sample, out_phis_per_sample):
    """For each sample, fit Gaussian to in/out shadow phis, return logLR."""
    scores = np.empty(len(target_phi), dtype=np.float64)
    for i in range(len(target_phi)):
        ins  = in_phis_per_sample[i]
        outs = out_phis_per_sample[i]
        if len(ins) < 2 or len(outs) < 2:
            scores[i] = target_phi[i]   # fallback
            continue
        mu_i, si = float(ins.mean()),  max(float(ins.std()),  1e-3)
        mu_o, so = float(outs.mean()), max(float(outs.std()), 1e-3)
        x = target_phi[i]
        ll_in  = -0.5*math.log(2*math.pi*si*si) - 0.5*((x-mu_i)/si)**2
        ll_out = -0.5*math.log(2*math.pi*so*so) - 0.5*((x-mu_o)/so)**2
        scores[i] = ll_in - ll_out
    return scores

# For pub: sample i's IN distribution = phi_mat[k, i] over shadows k that trained on i
in_phi_per_pub  = [phi_mat[in_mat[:,i],     i] for i in range(N_pub)]
out_phi_per_pub = [phi_mat[~in_mat[:,i],    i] for i in range(N_pub)]

pub_lira = lira_score(target_phi_pub, in_phi_per_pub, out_phi_per_pub)

def tpr_at_fpr(mem,scores,t=0.05):
    o=np.argsort(-scores); m=mem[o]
    tp=np.cumsum(m==1); fp=np.cumsum(m==0)
    tpr=tp/(mem==1).sum(); fpr=fp/(mem==0).sum()
    i=np.searchsorted(fpr,t); return float(tpr[min(i,len(tpr)-1)])

print("\n=== validation on pub ===")
print(f"  target_phi (no calib): {tpr_at_fpr(pub_member,  target_phi_pub):.4f}")
print(f"  LiRA logLR:            {tpr_at_fpr(pub_member,  pub_lira):.4f}")
print(f"  LiRA + 0.5*phi:        {tpr_at_fpr(pub_member,  pub_lira + 0.5*target_phi_pub):.4f}")

# ---- LiRA scoring on priv ----
# For priv samples we have NO ground-truth membership in shadows,
# so we use ALL shadow phis as the "OUT" distribution per sample, and
# we use the global pub-member phi distribution per class as the "IN"
# (members of the original target are likely concentrated similarly).
# Better trick: treat all shadows uniformly as OUT (since priv samples
# weren't in any shadow's training set), and compare target's phi to
# the OUT distribution. Higher target phi than OUT mean => more likely IN.

# Per-sample OUT stats from shadows (N_shadows samples per priv item)
out_mu  = phi_priv_shadows.mean(axis=0)   # shape: (N_priv,)
out_std = phi_priv_shadows.std(axis=0).clip(1e-3)
priv_z  = (target_phi_priv - out_mu) / out_std   # standardized target phi
print("\npriv z-score range:", priv_z.min(), priv_z.max())

s = priv_z
s = (s - s.min()) / (s.max() - s.min() + 1e-12)
df = pd.DataFrame({"id": priv_ids.astype(int), "score": s})
df.to_csv(BASE/"submission.csv", index=False)
print(f"\nwrote submission.csv  rows={len(df)}")
print(df.head())
print(f"\n[info] total time: {(time.time()-t0)/60:.1f} min", flush=True)
