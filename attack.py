import torch, torch.nn.functional as F, numpy as np, pandas as pd
from pathlib import Path
from torch.utils.data import Dataset
from torchvision.models import resnet18
import torchvision.transforms as transforms

BASE = Path(__file__).parent
PUB_PATH, PRIV_PATH, MODEL_PATH = BASE/"pub.pt", BASE/"priv.pt", BASE/"model.pt"
OUTPUT_CSV = BASE/"submission.csv"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[info] device={device}", flush=True)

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

print("[info] loading data + model...", flush=True)
pub_ds=torch.load(PUB_PATH,weights_only=False)
priv_ds=torch.load(PRIV_PATH,weights_only=False)
MEAN=[0.7406,0.5331,0.7059]; STD=[0.1491,0.1864,0.1301]
tfm=transforms.Compose([transforms.Resize(32), transforms.Normalize(MEAN,STD)])
pub_ds.transform=tfm; priv_ds.transform=tfm

model=resnet18(weights=None)
model.conv1=torch.nn.Conv2d(3,64,3,1,1,bias=False)
model.maxpool=torch.nn.Identity()
model.fc=torch.nn.Linear(512,9)
model.load_state_dict(torch.load(MODEL_PATH,map_location="cpu"))
model.to(device).eval()

# ---------- signals ----------
@torch.no_grad()
def forward_logits(x_aug):
    return model(x_aug)

def logit_margin(logits, y):
    # margin = correct_logit - max_other_logit; higher = more confident
    correct = logits.gather(1, y.unsqueeze(1)).squeeze(1)
    masked = logits.clone()
    masked.scatter_(1, y.unsqueeze(1), float("-inf"))
    runner = masked.max(dim=1).values
    return correct - runner

def phi_logit(probs, y):
    # LiRA-style logit scaling on true class: log(p / (1-p))
    eps = 1e-12
    p = probs.gather(1,y.unsqueeze(1)).squeeze(1).clamp(eps, 1-eps)
    return torch.log(p / (1 - p))

def mod_entropy(probs, y):
    eps=1e-12
    p=probs.clamp(eps,1-eps)
    py=p.gather(1,y.unsqueeze(1)).squeeze(1)
    t1=-(1-py)*torch.log(py)
    mask=torch.ones_like(p); mask.scatter_(1,y.unsqueeze(1),0)
    t2=(-p*torch.log(1-p)*mask).sum(dim=1)
    return t1+t2

GAUSS_NOISE_STD = 0.05  # in normalized image space

@torch.no_grad()
def compute_signals(ds, has_mem=True, bs=512):
    n=len(ds)
    keys=["loss","mentr","phi","margin",
          "loss_h","loss_v","loss_hv",
          "loss_n1","loss_n2","loss_n3"]   # 3 noise replicates
    out={k:[] for k in keys}
    out["ids"]=[]; out["labels"]=[]
    if has_mem: out["mem"]=[]

    for s in range(0,n,bs):
        e=min(s+bs,n)
        imgs,ys=[],[]
        for i in range(s,e):
            img=ds.imgs[i]
            if ds.transform: img=ds.transform(img)
            imgs.append(img); ys.append(int(ds.labels[i]))
            out["ids"].append(int(ds.ids[i])); out["labels"].append(int(ds.labels[i]))
            if has_mem:
                m=ds.membership[i]
                out["mem"].append(int(m) if m is not None else -1)
        x=torch.stack(imgs).to(device); y=torch.tensor(ys,device=device)

        # Clean forward
        lg=forward_logits(x)
        pr=F.softmax(lg,dim=1)
        out["loss"].append(F.cross_entropy(lg,y,reduction="none").cpu().numpy())
        out["mentr"].append(mod_entropy(pr,y).cpu().numpy())
        out["phi"].append(phi_logit(pr,y).cpu().numpy())
        out["margin"].append(logit_margin(lg,y).cpu().numpy())

        # Augmentations: flips
        for tag,xa in [("loss_h", torch.flip(x,dims=[3])),
                       ("loss_v", torch.flip(x,dims=[2])),
                       ("loss_hv",torch.flip(x,dims=[2,3]))]:
            out[tag].append(F.cross_entropy(forward_logits(xa),y,reduction="none").cpu().numpy())

        # Gaussian noise replicates (per-sample calibration)
        for tag in ["loss_n1","loss_n2","loss_n3"]:
            noise = torch.randn_like(x) * GAUSS_NOISE_STD
            out[tag].append(F.cross_entropy(forward_logits(x+noise),y,reduction="none").cpu().numpy())

        if (s//bs)%5==0: print(f"  [{e}/{n}]", flush=True)

    for k in keys: out[k]=np.concatenate(out[k])
    out["ids"]=np.array(out["ids"]); out["labels"]=np.array(out["labels"])
    if has_mem: out["mem"]=np.array(out["mem"])

    # Derived: noise-robustness gaps (members are more robust => smaller gap)
    out["loss_noise_mean"] = (out["loss_n1"]+out["loss_n2"]+out["loss_n3"])/3
    out["noise_gap"]       = out["loss_noise_mean"] - out["loss"]   # bigger gap = non-member
    out["flip_gap"]        = (out["loss_h"]+out["loss_v"]+out["loss_hv"])/3 - out["loss"]
    return out

def tpr_at_fpr(mem,scores,target=0.05):
    order=np.argsort(-scores); m=mem[order]
    tp=np.cumsum(m==1); fp=np.cumsum(m==0)
    npos,nneg=(mem==1).sum(),(mem==0).sum()
    tpr=tp/npos; fpr=fp/nneg
    idx=np.searchsorted(fpr,target)
    return float(tpr[min(idx,len(tpr)-1)])

def rk(x):
    o=np.argsort(x); r=np.empty_like(o,dtype=np.float64); r[o]=np.arange(len(x)); return r

def norm01(s):
    s=np.asarray(s,dtype=np.float64); return (s-s.min())/(s.max()-s.min()+1e-12)

print("\n=== PUBLIC ===", flush=True)
pub=compute_signals(pub_ds,has_mem=True)
mem=pub["mem"]

# higher score = more likely member
candidates = {
    "neg_loss"        : -pub["loss"],
    "neg_mentr"       : -pub["mentr"],
    "phi"             :  pub["phi"],
    "margin"          :  pub["margin"],
    "neg_noise_gap"   : -pub["noise_gap"],   # smaller gap => member
    "neg_flip_gap"    : -pub["flip_gap"],
    "phi_minus_noise" :  pub["phi"] + 0.5*(-pub["noise_gap"]),  # combine, scale heuristic
    "rank_phi+noise"  :  rk(pub["phi"]) + rk(-pub["noise_gap"]),
    "rank_phi+flip"   :  rk(pub["phi"]) + rk(-pub["flip_gap"]),
    "rank_all3"       :  rk(pub["phi"]) + rk(-pub["noise_gap"]) + rk(-pub["flip_gap"]),
}
print("\nTPR@5%FPR:")
results={}
for name,s in candidates.items():
    t=tpr_at_fpr(mem,s); results[name]=t
    print(f"  {name:22s} {t:.4f}")

best=max(results,key=results.get)
print(f"\n>>> best: {best}  ({results[best]:.4f})")

print("\n=== PRIVATE ===", flush=True)
priv=compute_signals(priv_ds,has_mem=False)

if   best=="neg_loss":          final=-priv["loss"]
elif best=="neg_mentr":         final=-priv["mentr"]
elif best=="phi":               final= priv["phi"]
elif best=="margin":            final= priv["margin"]
elif best=="neg_noise_gap":     final=-priv["noise_gap"]
elif best=="neg_flip_gap":      final=-priv["flip_gap"]
elif best=="phi_minus_noise":   final= priv["phi"] + 0.5*(-priv["noise_gap"])
elif best=="rank_phi+noise":    final= rk(priv["phi"]) + rk(-priv["noise_gap"])
elif best=="rank_phi+flip":     final= rk(priv["phi"]) + rk(-priv["flip_gap"])
elif best=="rank_all3":         final= rk(priv["phi"]) + rk(-priv["noise_gap"]) + rk(-priv["flip_gap"])

scores=norm01(final)
df=pd.DataFrame({"id":priv["ids"].astype(int),"score":scores})
df.to_csv(OUTPUT_CSV,index=False)
print(f"\nWrote {OUTPUT_CSV} rows={len(df)} range=[{df.score.min():.3f},{df.score.max():.3f}]")
print(df.head())
