#!/usr/bin/env python
"""
FedTrans-AgriIDS on CICIoT2023 - supplementary experiment script.

Suites (select with --suites, comma separated):
  core      multi-seed binary comparison: centralised and federated (FedAvg, FedProx) feature-token Transformer,
            per-feature-tokenizer FT-Transformer, MLP; per-seed metrics, thresholds chosen on validation data
  classic   HistGradientBoosting, Random Forest, Extra Trees, Logistic Regression over the same seeds and splits
  alpha     Dirichlet concentration sweep (FedAvg and FedProx)
  robust    client dropout and straggler simulation; compressed (FP16 / INT8 / top-k) client updates
  eight     eight-category task: weighted CE, focal loss, square-root sampling, FedAvg, gradient boosting
  dedup     exact-duplicate audit and duplicate-grouped split
  bench     inference throughput and memory (CPU or GPU, as available)
  mappo     MAPPO controller in the fully specified simulator with reference policies and independent PPO
"""
import os, sys, json, time, glob, math, argparse, platform, hashlib, copy
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--suites", default="core")
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--seed0", type=int, default=42)
ap.add_argument("--out", default="results")
ap.add_argument("--quick", action="store_true", help="tiny smoke test")
ap.add_argument("--data", default="")
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--frac", type=float, default=1.0, help="stratified fraction of the training partition used for training")
ap.add_argument("--seedlist", default="", help="explicit comma-separated seeds")
ap.add_argument("--alphas", default="0.1,1.0,10.0")
ap.add_argument("--cfgs", default="")
args, _ = ap.parse_known_args()

import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn import metrics as skm

if args.threads:
    torch.set_num_threads(args.threads)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(args.out, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)


def save(name, obj):
    with open(os.path.join(args.out, name + ".json"), "w") as f:
        json.dump(obj, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# --------------------------------------------------------------------------------------------- data
CATS = ["Benign", "Brute Force", "DDoS", "DoS", "Mirai", "Other", "Recon", "Spoofing", "Web-based"]


def category(l):
    s = l.lower()
    if "benign" in s: return "Benign"
    if s.startswith("ddos"): return "DDoS"
    if s.startswith("dos"): return "DoS"
    if "mirai" in s: return "Mirai"
    if "recon" in s or "vulnerabilityscan" in s: return "Recon"
    if "spoof" in s or "mitm" in s: return "Spoofing"
    if "brute" in s: return "Brute Force"
    if any(k in s for k in ("sql", "xss", "upload")): return "Web-based"
    return "Other"


def find_files():
    roots = [args.data] if args.data else []
    roots += ["/kaggle/input", "data", "../data"]
    out = {}
    for r in roots:
        for nm in ("train", "test", "validation"):
            hit = glob.glob(os.path.join(r, "**", nm + ".csv"), recursive=True)
            if hit and nm not in out:
                out[nm] = hit[0]
    assert len(out) == 3, f"CICIoT2023 files not found: {out}"
    return out


_SAMPLE = {}


def build_sample():
    """Cap every fine-grained label at 5,000 rows per source file (random draw, seed 42) and consolidate to nine categories."""
    if _SAMPLE: return _SAMPLE
    cache = os.path.join(args.out, "sample_cache.pkl")
    if os.path.exists(cache):
        D = pd.read_pickle(cache); parts = None
    else:
        parts = []
    files = find_files() if parts is not None else {}
    for nm, fp in files.items():
        d = pd.read_csv(fp)
        d = d.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), 5000), random_state=42))
        d["_src"] = nm
        parts.append(d)
        log("read", nm, len(d))
    if parts is not None:
        D = pd.concat(parts, ignore_index=True); D.to_pickle(cache)
    if args.quick:
        D = D.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), 300), random_state=1)).reset_index(drop=True)
    D["cat"] = D["label"].map(category)
    feats = [c for c in D.columns if c not in ("label", "_src", "cat")]
    X = D[feats].replace([np.inf, -np.inf], np.nan)
    const = [c for c in feats if X[c].nunique() <= 1]
    feats = [c for c in feats if c not in const]
    _SAMPLE.update(X=X[feats].astype(np.float64).values, feats=feats, const=const,
                   cat=D["cat"].map({c: i for i, c in enumerate(CATS)}).values.astype(np.int64),
                   y=(D["cat"] != "Benign").astype(np.int64).values, src=D["_src"].values, label=D["label"].values,
                   nunique={c: int(X[c].nunique()) for c in X.columns})
    log("sample", D.shape, "features", len(feats), "dropped", const, "category counts", D["cat"].value_counts().to_dict())
    return _SAMPLE


def make_split(seed, groups=None):
    S = build_sample()
    n = len(S["y"])
    idx = np.arange(n)
    if groups is None:
        i_tr, i_te = train_test_split(idx, test_size=0.20, stratify=S["cat"], random_state=seed)
        i_tr, i_va = train_test_split(i_tr, test_size=0.15, stratify=S["cat"][i_tr], random_state=seed)
    else:  # duplicate-grouped: all rows with the same feature vector go to the same partition
        rng = np.random.default_rng(seed)
        ug = np.unique(groups)
        part = rng.choice(3, size=len(ug), p=[0.68, 0.12, 0.20])
        gp = dict(zip(ug, part))
        p = np.array([gp[g] for g in groups])
        i_tr, i_va, i_te = idx[p == 0], idx[p == 1], idx[p == 2]
    if args.frac < 1.0:
        i_tr, _ = train_test_split(i_tr, train_size=args.frac, stratify=S["cat"][i_tr], random_state=seed)
    imp = SimpleImputer(strategy="median").fit(S["X"][i_tr])
    sc = StandardScaler().fit(imp.transform(S["X"][i_tr]))
    f = lambda i: sc.transform(imp.transform(S["X"][i])).astype(np.float32)
    return dict(Xtr=f(i_tr), Xva=f(i_va), Xte=f(i_te), i_tr=i_tr, i_va=i_va, i_te=i_te,
                ytr=S["y"][i_tr], yva=S["y"][i_va], yte=S["y"][i_te],
                ctr=S["cat"][i_tr], cva=S["cat"][i_va], cte=S["cat"][i_te])


# --------------------------------------------------------------------------------------------- models
class FTok(nn.Module):
    """Feature-token Transformer. per_feature=False: shared scalar projection + identity embedding (the proposed model).
    per_feature=True: separate weight and bias per feature (FT-Transformer tokenizer) + identity embedding."""
    def __init__(s, d=42, dm=64, H=4, L=2, nc=2, drop=0.1, per_feature=False):
        super().__init__()
        s.per = per_feature
        if per_feature:
            s.W = nn.Parameter(torch.empty(d, dm).uniform_(-1, 1)); s.b = nn.Parameter(torch.empty(d, dm).uniform_(-1, 1))
        else:
            s.proj = nn.Linear(1, dm)
        s.E = nn.Embedding(d, dm)
        layer = nn.TransformerEncoderLayer(dm, H, 4 * dm, drop, activation="gelu", batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        s.pool = nn.Linear(dm, 1)
        s.head = nn.Sequential(nn.LayerNorm(dm), nn.Linear(dm, dm), nn.GELU(), nn.Dropout(drop), nn.Linear(dm, nc))
        s.register_buffer("ids", torch.arange(d))

    def forward(s, x):
        t = (x.unsqueeze(-1) * s.W + s.b) if s.per else s.proj(x.unsqueeze(-1))
        t = t + s.E(s.ids)
        t = s.enc(t)
        a = torch.softmax(s.pool(t).squeeze(-1), dim=1)
        return s.head((a.unsqueeze(-1) * t).sum(1))


class MLP(nn.Module):
    def __init__(s, d=42, nc=2, drop=0.1):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 256), nn.GELU(), nn.Dropout(drop),
                              nn.Linear(256, 128), nn.GELU(), nn.Dropout(drop), nn.Linear(128, nc))
    def forward(s, x): return s.net(x)


def make_model(kind, nc, d=None):
    d = d or len(build_sample()["feats"])
    if kind == "ftok": return FTok(d, nc=nc)
    if kind == "fttf": return FTok(d, nc=nc, per_feature=True)
    if kind == "mlp": return MLP(d, nc=nc)
    raise ValueError(kind)


def set_params(model, vec):
    """Copy a flat vector into the model parameters (no aliasing of the source vector)."""
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel(); p.copy_(vec[i:i + n].view_as(p)); i += n


def nparams(m): return sum(p.numel() for p in m.parameters())


def class_weights(y, nc):
    cnt = np.bincount(y, minlength=nc).astype(np.float64); cnt[cnt == 0] = 1
    w = 1.0 / cnt
    return torch.tensor(w / w.mean(), dtype=torch.float32, device=DEV)


def loss_fn(logits, y, w, kind="ce", gamma=2.0):
    if kind == "ce":
        return F.cross_entropy(logits, y, weight=w)
    lp = F.log_softmax(logits, 1).gather(1, y[:, None]).squeeze(1)
    return -(w[y] * (1 - lp.exp()) ** gamma * lp).sum() / w[y].sum()


@torch.no_grad()
def predict(model, X, bs=8192):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        out.append(torch.softmax(model(X[i:i + bs]), 1))
    return torch.cat(out).cpu().numpy()


def train_epochs(model, X, y, w, epochs, seed, lr=3e-4, wd=1e-4, bs=256, loss="ce", prox=None, probs=None, clip=1.0, opt=None, steps_frac=1.0):
    """Mini-batch AdamW with gradient clipping; `prox`=(mu, global_vector) adds the FedProx term; `probs` = sampling probabilities."""
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    opt = opt or torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = len(X)
    for ep in range(epochs):
        model.train()
        if probs is None: perm = torch.randperm(n, generator=g, device=DEV)
        else: perm = torch.multinomial(probs, n, replacement=True, generator=g)
        nb = int(math.ceil(n / bs * steps_frac))
        for k in range(nb):
            ix = perm[k * bs:(k + 1) * bs]
            if len(ix) < 2: continue
            l = loss_fn(model(X[ix]), y[ix], w, loss)
            if prox is not None:
                mu, gv = prox
                pv = torch.nn.utils.parameters_to_vector(model.parameters())
                l = l + 0.5 * mu * ((pv - gv) ** 2).sum()
            opt.zero_grad(set_to_none=True); l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
    return model


# --------------------------------------------------------------------------------------------- metrics
def bin_metrics(y, p1, thr=0.5):
    """Attack = positive class (1). p1 = probability of attack."""
    yh = (p1 >= thr).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y, yh, labels=[0, 1]).ravel()
    rec = tp / max(tp + fn, 1); prec = tp / max(tp + fp, 1)
    spec = tn / max(tn + fp, 1)
    bprec = tn / max(tn + fn, 1); bf1 = 2 * bprec * spec / max(bprec + spec, 1e-12)
    return dict(thr=float(thr), acc=(tp + tn) / len(y), prec=prec, rec=rec, f1=2 * prec * rec / max(prec + rec, 1e-12),
                mcc=skm.matthews_corrcoef(y, yh), auc=skm.roc_auc_score(y, p1), ap=skm.average_precision_score(y, p1),
                bacc=(rec + spec) / 2, fpr=fp / max(fp + tn, 1), benign_prec=bprec, benign_rec=spec, benign_f1=bf1,
                brier=float(np.mean((p1 - y) ** 2)), tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))


def val_thresholds(yva, p1va):
    """Operating points chosen on the validation partition only."""
    ben = p1va[yva == 0]
    t_fpr = float(np.quantile(ben, 0.95)) if len(ben) else 0.5          # validation FPR <= 5 %
    fpr, tpr, th = skm.roc_curve(yva, p1va)
    t_you = float(th[np.argmax(tpr - fpr)])                             # Youden J
    return dict(fpr5=min(max(t_fpr, 1e-6), 1.0), youden=min(max(t_you, 1e-6), 1.0))


def full_binary_eval(yva, p1va, yte, p1te):
    r = dict(default=bin_metrics(yte, p1te, 0.5))
    for k, t in val_thresholds(yva, p1va).items():
        r[k] = bin_metrics(yte, p1te, t)
    return r


def thin(a, b, k=300):
    i = np.unique(np.linspace(0, len(a) - 1, k).astype(int)); return [float(x) for x in np.asarray(a)[i]], [float(x) for x in np.asarray(b)[i]]


def curves(y, p):
    fpr, tpr, _ = skm.roc_curve(y, p); pr, rc, _ = skm.precision_recall_curve(y, p)
    return dict(roc=thin(fpr, tpr), pr=thin(rc, pr))


# --------------------------------------------------------------------------------------------- federated
def dirichlet_partition(y, K, alpha, seed, min_size=32):
    rng = np.random.default_rng(seed)
    for _ in range(200):
        parts = [[] for _ in range(K)]
        for c in np.unique(y):
            idx = np.where(y == c)[0]; rng.shuffle(idx)
            p = rng.dirichlet(alpha * np.ones(K))
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)): parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size: break
    return [np.array(p, dtype=np.int64) for p in parts]


def compress(delta, scheme):
    """Return (reconstructed update, uplink bytes) for a flat update vector."""
    n = delta.numel()
    if scheme == "fp32": return delta, 4 * n
    if scheme == "fp16": return delta.half().float(), 2 * n
    if scheme == "int8":
        s = delta.abs().max().clamp_min(1e-12) / 127.0
        return torch.round(delta / s).clamp(-127, 127) * s, n + 4
    if scheme.startswith("topk"):
        frac = float(scheme[4:]); k = max(1, int(frac * n))
        v, i = delta.abs().topk(k); out = torch.zeros_like(delta); out[i] = delta[i]
        return out, 8 * k
    raise ValueError(scheme)


def fed_run(D, seed, alpha=0.5, kind="ftok", nc=2, rounds=10, K=5, E=1, mu=0.0, C=1.0, sigma=0.0, label="bin", select="auc",
            drop_p=0.0, straggle=0, scheme="fp32", loss="ce", keep_curve=False, partition_labels=None):
    torch.manual_seed(seed); np.random.seed(seed)
    ytr = D["ytr"] if label == "bin" else D["ctr"]; yva = D["yva"] if label == "bin" else D["cva"]
    Xtr = torch.tensor(D["Xtr"], device=DEV); Ytr = torch.tensor(ytr, device=DEV)
    Xva = torch.tensor(D["Xva"], device=DEV)
    parts = dirichlet_partition(ytr if partition_labels is None else partition_labels, K, alpha, seed)
    w = class_weights(ytr, nc)
    gm = make_model(kind, nc).to(DEV)
    theta = torch.nn.utils.parameters_to_vector(gm.parameters()).detach().clone()
    rng = np.random.default_rng(seed + 1000)
    best, best_theta, curve, cl_norms, up_bytes = -1, theta.clone(), [], [[] for _ in range(K)], 0
    slow = set(rng.choice(K, straggle, replace=False).tolist()) if straggle else set()
    for r in range(rounds):
        active = [k for k in range(K) if rng.random() >= drop_p] or [int(rng.integers(K))]
        deltas, ns = [], []
        for k in active:
            m = make_model(kind, nc).to(DEV)
            set_params(m, theta)
            idx = torch.tensor(parts[k], device=DEV)
            train_epochs(m, Xtr[idx], Ytr[idx], w, E, seed * 1000 + r * 10 + k, loss=loss,
                         prox=(mu, theta) if mu > 0 else None, steps_frac=0.5 if k in slow else 1.0)
            dlt = torch.nn.utils.parameters_to_vector(m.parameters()).detach() - theta
            nrm = float(dlt.norm()); cl_norms[k].append(nrm)
            dlt = dlt * min(1.0, C / max(nrm, 1e-12))
            if sigma > 0: dlt = dlt + sigma * C * torch.randn_like(dlt)
            dlt, nb = compress(dlt, scheme); up_bytes += nb
            deltas.append(dlt); ns.append(len(parts[k]))
        wts = torch.tensor(ns, dtype=torch.float32, device=DEV); wts = wts / wts.sum()
        theta = theta + sum(wi * di for wi, di in zip(wts, deltas))
        set_params(gm, theta)
        pv = predict(gm, Xva)
        sc = skm.roc_auc_score(yva, pv[:, 1]) if select == "auc" else skm.f1_score(yva, pv.argmax(1), average="macro")
        f1v = skm.f1_score(yva, pv.argmax(1), average="binary" if nc == 2 else "macro")
        curve.append(dict(round=r + 1, val_score=float(sc), val_f1=float(f1v), n_active=len(active)))
        if sc > best: best, best_theta = sc, theta.clone()
    set_params(gm, best_theta)
    n_par = nparams(gm)
    info = dict(client_sizes=[len(p) for p in parts], client_benign_share=[float((D["ytr"][p] == 0).mean()) if len(p) else 0 for p in parts],
                client_norm_mean=[float(np.mean(c)) if c else None for c in cl_norms], client_norm_std=[float(np.std(c)) if c else None for c in cl_norms],
                uplink_MB=up_bytes / 2**20, downlink_MB=n_par * 4 * K * rounds / 2**20, n_params=n_par,
                best_round=int(np.argmax([c["val_score"] for c in curve]) + 1))
    if keep_curve: info["curve"] = curve
    return gm, info


def central_run(D, seed, kind="ftok", nc=2, epochs=10, label="bin", select="auc", loss="ce", sampling=None, keep_curve=False):
    torch.manual_seed(seed); np.random.seed(seed)
    ytr = D["ytr"] if label == "bin" else D["ctr"]; yva = D["yva"] if label == "bin" else D["cva"]
    Xtr = torch.tensor(D["Xtr"], device=DEV); Ytr = torch.tensor(ytr, device=DEV); Xva = torch.tensor(D["Xva"], device=DEV)
    m = make_model(kind, nc).to(DEV)
    if sampling == "sqrt":
        cnt = np.bincount(ytr, minlength=nc).astype(float); pc = np.sqrt(cnt) / cnt
        probs = torch.tensor(pc[ytr], dtype=torch.float32, device=DEV); probs /= probs.sum(); w = torch.ones(nc, device=DEV)
    else:
        probs, w = None, class_weights(ytr, nc)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    best, best_sd, curve = -1, None, []
    t0 = time.time()
    for ep in range(epochs):
        train_epochs(m, Xtr, Ytr, w, 1, seed * 100 + ep, loss=loss, probs=probs, opt=opt)
        pv = predict(m, Xva)
        sc = skm.roc_auc_score(yva, pv[:, 1]) if select == "auc" else skm.f1_score(yva, pv.argmax(1), average="macro")
        curve.append(dict(epoch=ep + 1, val_score=float(sc)))
        if sc > best: best, best_sd = sc, copy.deepcopy(m.state_dict())
    m.load_state_dict(best_sd)
    info = dict(train_s=time.time() - t0, n_params=nparams(m), best_epoch=int(np.argmax([c["val_score"] for c in curve]) + 1))
    if keep_curve: info["curve"] = curve
    return m, info


def evaluate_binary(m, D):
    pva = predict(m, torch.tensor(D["Xva"], device=DEV))[:, 1]
    pte = predict(m, torch.tensor(D["Xte"], device=DEV))[:, 1]
    return pva, pte


# --------------------------------------------------------------------------------------------- suites
def seeds():
    if args.seedlist: return [int(x) for x in args.seedlist.split(",")]
    return [args.seed0 + i for i in range(2 if args.quick else args.seeds)]


def suite_core():
    S = build_sample(); res = []; first = None
    log("param count shared / per-feature / mlp:", nparams(make_model("ftok", 2)), nparams(make_model("fttf", 2)), nparams(make_model("mlp", 2)))
    for sd in seeds():
        D = make_split(sd)
        row = dict(seed=sd, n_train=len(D["ytr"]), n_val=len(D["yva"]), n_test=len(D["yte"]), benign_test=int((D["yte"] == 0).sum()))
        P = {}
        specs = [("central10", dict(kind="ftok", epochs=10)), ("ftt_central10", dict(kind="fttf", epochs=10)), ("mlp_central10", dict(kind="mlp", epochs=10))]
        if sd in (42, 43): specs.append(("central30", dict(kind="ftok", epochs=30)))
        for nm, kw in specs:
            m, info = central_run(D, sd, nc=2, keep_curve=(sd == 42), **kw)
            pva, pte = evaluate_binary(m, D); row[nm] = dict(eval=full_binary_eval(D["yva"], pva, D["yte"], pte), info=info); P[nm] = (pva, pte)
            log(sd, nm, {k: round(v, 4) for k, v in row[nm]["eval"]["default"].items() if k in ("f1", "auc", "mcc", "fpr")}, "train_s", round(info["train_s"], 1))
        for nm, kw in [("fedavg", dict(mu=0.0)), ("fedprox_0.01", dict(mu=0.01))]:
            t0 = time.time(); m, info = fed_run(D, sd, alpha=0.5, keep_curve=(sd == 42), **kw); info["train_s"] = time.time() - t0
            pva, pte = evaluate_binary(m, D); row[nm] = dict(eval=full_binary_eval(D["yva"], pva, D["yte"], pte), info=info); P[nm] = (pva, pte)
            log(sd, nm, {k: round(v, 4) for k, v in row[nm]["eval"]["default"].items() if k in ("f1", "auc", "mcc", "fpr")}, "train_s", round(info["train_s"], 1))
        # McNemar on identical test rows (central10 vs fedavg)
        a = (P["central10"][1] >= .5) == D["yte"]; b = (P["fedavg"][1] >= .5) == D["yte"]
        n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
        row["mcnemar_central_vs_fed"] = dict(central_only_correct=n01, fed_only_correct=n10,
                                              chi2=float((abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1)))
        if sd == 42:
            row["curves"] = {k: curves(D["yte"], v[1]) for k, v in P.items() if k in ("central10", "fedavg")}
            row["test_probs_seed0"] = {k: [round(float(x), 4) for x in v[1]] for k, v in P.items() if k in ("central10", "fedavg")}
            row["yte_seed0"] = D["yte"].tolist()
        res.append(row); save("core", res)
    return res


def suite_full():
    """Full-size training partition (use --frac 1): centralised and FedAvg Transformer, one run each per seed."""
    res = []
    for sd in seeds():
        D = make_split(sd); row = dict(seed=sd, n_train=len(D["ytr"]))
        m, info = central_run(D, sd, nc=2, keep_curve=True); pva, pte = evaluate_binary(m, D)
        row["central10"] = dict(eval=full_binary_eval(D["yva"], pva, D["yte"], pte), info=info)
        row["curves_central"] = curves(D["yte"], pte)
        log(sd, "full central", {k: round(v, 4) for k, v in row["central10"]["eval"]["default"].items() if k in ("f1", "auc", "mcc", "fpr", "acc")}, round(info["train_s"]))
        t0 = time.time(); m, info = fed_run(D, sd, alpha=0.5, keep_curve=True); info["train_s"] = time.time() - t0
        pva, pte2 = evaluate_binary(m, D); row["fedavg"] = dict(eval=full_binary_eval(D["yva"], pva, D["yte"], pte2), info=info)
        row["curves_fed"] = curves(D["yte"], pte2)
        row["probs_central"] = [round(float(x), 4) for x in pte]; row["probs_fed"] = [round(float(x), 4) for x in pte2]; row["yte"] = D["yte"].tolist()
        log(sd, "full fedavg", {k: round(v, 4) for k, v in row["fedavg"]["eval"]["default"].items() if k in ("f1", "auc", "mcc", "fpr", "acc")}, round(info["train_s"]))
        res.append(row); save("full_%d" % sd, res)
    return res


FEDX = {"fedavg": dict(), "fedprox": dict(mu=0.01), "a0.1": dict(alpha=0.1), "a1": dict(alpha=1.0), "a10": dict(alpha=10.0),
        "drop20": dict(drop_p=0.2), "drop40": dict(drop_p=0.4), "strag": dict(straggle=2), "strag_prox": dict(straggle=2, mu=0.01),
        "fp16": dict(scheme="fp16"), "int8": dict(scheme="int8"), "topk0.1": dict(scheme="topk0.1")}


def suite_fedx():
    """Individual federated configurations at the chosen training fraction (use --frac 1 for the full partition)."""
    res = []
    for sd in seeds():
        D = make_split(sd)
        for nm in args.cfgs.split(","):
            kw = dict(FEDX[nm]); kw.setdefault("alpha", 0.5)
            t0 = time.time(); m, info = fed_run(D, sd, keep_curve=True, **kw); info["train_s"] = time.time() - t0
            pva, pte = evaluate_binary(m, D)
            res.append(dict(seed=sd, cfg=nm, eval=full_binary_eval(D["yva"], pva, D["yte"], pte), info=info))
            log(sd, nm, {k: round(v, 4) for k, v in res[-1]["eval"]["default"].items() if k in ("f1", "auc", "mcc", "fpr", "acc")}, info["client_sizes"], round(info["train_s"]))
            save("fedx_" + args.cfgs.replace(",", "_"), res)
    return res


def suite_classic():
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    S = build_sample(); res = []
    for sd in seeds():
        D = make_split(sd); row = dict(seed=sd)
        mk = dict(HistGradientBoosting=lambda: HistGradientBoostingClassifier(random_state=sd),
                  RandomForest=lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=sd),
                  ExtraTrees=lambda: ExtraTreesClassifier(n_estimators=100, n_jobs=-1, random_state=sd),
                  LogisticRegression=lambda: LogisticRegression(max_iter=300, class_weight=None))
        for nm, f in mk.items():
            t0 = time.time(); m = f().fit(D["Xtr"], D["ytr"]); tt = time.time() - t0
            pva, pte = m.predict_proba(D["Xva"])[:, 1], m.predict_proba(D["Xte"])[:, 1]
            row[nm] = dict(eval=full_binary_eval(D["yva"], pva, D["yte"], pte), train_s=tt)
            if sd == args.seed0 and nm in ("HistGradientBoosting", "ExtraTrees"): row.setdefault("curves", {})[nm] = curves(D["yte"], pte)
            log(sd, nm, {k: round(v, 4) for k, v in row[nm]["eval"]["default"].items() if k in ("f1", "auc", "mcc", "fpr")}, round(tt, 1), "s")
        res.append(row); save("classic", res)
    return res


def suite_alpha():
    res = []
    for sd in seeds():
        D = make_split(sd)
        for alpha in [float(a) for a in args.alphas.split(",")]:
            for nm, mu in (("fedavg", 0.0), ("fedprox_0.01", 0.01)):
                m, info = fed_run(D, sd, alpha=alpha, mu=mu, keep_curve=True)
                pva, pte = evaluate_binary(m, D)
                res.append(dict(seed=sd, alpha=alpha, method=nm, eval=full_binary_eval(D["yva"], pva, D["yte"], pte), info=info))
                log(sd, alpha, nm, {k: round(v, 4) for k, v in res[-1]["eval"]["default"].items() if k in ("f1", "auc", "mcc", "fpr")}, info["client_sizes"])
            save("alpha", res)
    return res


def suite_robust():
    res = []
    for sd in seeds():
        D = make_split(sd)
        cfgs = [("drop20", dict(drop_p=0.2)), ("drop40", dict(drop_p=0.4)), ("straggle2_half", dict(straggle=2)),
                ("straggle2_half_prox", dict(straggle=2, mu=0.01)), ("drop20_prox", dict(drop_p=0.2, mu=0.01)),
                ("fp16", dict(scheme="fp16")), ("int8", dict(scheme="int8")), ("topk0.1", dict(scheme="topk0.1"))]
        for nm, kw in cfgs:
            if args.cfgs and nm not in args.cfgs.split(","): continue
            m, info = fed_run(D, sd, alpha=0.5, **kw)
            pva, pte = evaluate_binary(m, D)
            res.append(dict(seed=sd, cfg=nm, eval=full_binary_eval(D["yva"], pva, D["yte"], pte), info=info))
            log(sd, nm, {k: round(v, 4) for k, v in res[-1]["eval"]["default"].items() if k in ("f1", "auc", "mcc", "fpr")}, round(info["uplink_MB"], 2), "MB up")
        save("robust", res)
    return res


def suite_eight():
    from sklearn.ensemble import HistGradientBoostingClassifier
    res = []
    for sd in seeds():
        D = make_split(sd); row = dict(seed=sd)
        for nm, kw in (("ce", dict(loss="ce")), ("focal", dict(loss="focal")), ("sqrt_sampling", dict(loss="ce", sampling="sqrt"))):
            if args.cfgs and nm not in args.cfgs.split(","): continue
            m, info = central_run(D, sd, nc=9, label="cat", select="f1", epochs=10, keep_curve=(sd == 42), **kw)
            pte = predict(m, torch.tensor(D["Xte"], device=DEV))
            row[nm] = dict(rep=skm.classification_report(D["cte"], pte.argmax(1), labels=list(range(9)), target_names=CATS, output_dict=True, zero_division=0),
                           cm=skm.confusion_matrix(D["cte"], pte.argmax(1), labels=list(range(9))).tolist(), info=info,
                           mcc=skm.matthews_corrcoef(D["cte"], pte.argmax(1)), bacc=skm.balanced_accuracy_score(D["cte"], pte.argmax(1)))
            log(sd, nm, "macro-F1", round(row[nm]["rep"]["macro avg"]["f1-score"], 4), "acc", round(row[nm]["rep"]["accuracy"], 4))
        if not args.cfgs or "fedavg_ce" in args.cfgs.split(","):
          m, info = fed_run(D, sd, alpha=0.5, nc=9, label="cat", select="f1")
          pte = predict(m, torch.tensor(D["Xte"], device=DEV))
          row["fedavg_ce"] = dict(rep=skm.classification_report(D["cte"], pte.argmax(1), labels=list(range(9)), target_names=CATS, output_dict=True, zero_division=0),
                                cm=skm.confusion_matrix(D["cte"], pte.argmax(1), labels=list(range(9))).tolist(), info=info,
                                mcc=skm.matthews_corrcoef(D["cte"], pte.argmax(1)), bacc=skm.balanced_accuracy_score(D["cte"], pte.argmax(1)))
        if "fedavg_ce" in row: log(sd, "fedavg9", "macro-F1", round(row["fedavg_ce"]["rep"]["macro avg"]["f1-score"], 4))
        if args.cfgs and "hgb" not in args.cfgs.split(","):
            res.append(row); save("eight_" + args.cfgs.replace(",", "_"), res); continue
        h = HistGradientBoostingClassifier(random_state=sd, class_weight="balanced").fit(D["Xtr"], D["ctr"])
        pt = h.predict(D["Xte"])
        row["hgb_balanced"] = dict(rep=skm.classification_report(D["cte"], pt, labels=list(range(9)), target_names=CATS, output_dict=True, zero_division=0),
                                   cm=skm.confusion_matrix(D["cte"], pt, labels=list(range(9))).tolist(),
                                   mcc=skm.matthews_corrcoef(D["cte"], pt), bacc=skm.balanced_accuracy_score(D["cte"], pt))
        log(sd, "hgb9", "macro-F1", round(row["hgb_balanced"]["rep"]["macro avg"]["f1-score"], 4))
        res.append(row); save("eight_" + (args.cfgs.replace(",", "_") or "all"), res)
    return res


def suite_dedup():
    from sklearn.ensemble import HistGradientBoostingClassifier
    S = build_sample(); X = S["X"]
    h = pd.util.hash_pandas_object(pd.DataFrame(X.astype(np.float32)), index=False).values
    uniq, inv, cnt = np.unique(h, return_inverse=True, return_counts=True)
    audit = dict(n=len(h), n_unique_vectors=int(len(uniq)), rows_in_duplicate_group=int((cnt[inv] > 1).sum()),
                 rate_equals_srate=float(np.mean(X[:, S["feats"].index("Rate")] == X[:, S["feats"].index("Srate")])) if "Rate" in S["feats"] and "Srate" in S["feats"] else None,
                 nunique={c: S["nunique"][c] for c in S["nunique"]})
    # label conflicts inside duplicate groups
    df = pd.DataFrame(dict(h=h, y=S["y"]))
    audit["groups_with_conflicting_binary_label"] = int((df.groupby("h")["y"].nunique() > 1).sum())
    log("audit", {k: v for k, v in audit.items() if k != "nunique"})
    res = dict(audit=audit, runs=[])
    for sd in seeds():
        D = make_split(sd); row = dict(seed=sd)
        htr = set(h[D["i_tr"]].tolist()); in_tr = np.array([x in htr for x in h[D["i_te"]]])
        row["test_rows_with_train_duplicate"] = float(in_tr.mean())
        hgb = HistGradientBoostingClassifier(random_state=sd).fit(D["Xtr"], D["ytr"]); p = hgb.predict_proba(D["Xte"])[:, 1]
        row["default_split_hgb_all"] = bin_metrics(D["yte"], p)
        if (~in_tr).sum() > 100 and len(np.unique(D["yte"][~in_tr])) == 2: row["default_split_hgb_nodup_test"] = bin_metrics(D["yte"][~in_tr], p[~in_tr])
        G = make_split(sd, groups=h)
        row["grouped_sizes"] = [len(G["ytr"]), len(G["yva"]), len(G["yte"]), int((G["yte"] == 0).sum())]
        hgb = HistGradientBoostingClassifier(random_state=sd).fit(G["Xtr"], G["ytr"]); pg = hgb.predict_proba(G["Xte"])[:, 1]
        row["grouped_hgb"] = full_binary_eval(G["yva"], hgb.predict_proba(G["Xva"])[:, 1], G["yte"], pg)["default"]
        m, _ = central_run(G, sd, nc=2); pva, pte = evaluate_binary(m, G); row["grouped_central"] = full_binary_eval(G["yva"], pva, G["yte"], pte)
        m, _ = fed_run(G, sd, alpha=0.5); pva, pte = evaluate_binary(m, G); row["grouped_fedavg"] = full_binary_eval(G["yva"], pva, G["yte"], pte)
        log(sd, "dup", round(row["test_rows_with_train_duplicate"], 3), "hgb grouped F1", round(row["grouped_hgb"]["f1"], 4),
            "central", round(row["grouped_central"]["default"]["f1"], 4), "fed", round(row["grouped_fedavg"]["default"]["f1"], 4))
        res["runs"].append(row); save("dedup", res)
    return res


def cpu_model():
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"): return l.split(":", 1)[1].strip()
    except Exception: pass
    return platform.processor()


def mem_total_gb():
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemTotal"): return round(int(l.split()[1]) / 2**20, 1)
    except Exception: pass
    return None


def suite_bench():
    """Inference throughput and peak memory; every batch size is timed in a fresh process that holds only the model and 5,000 flows."""
    import subprocess
    D = make_split(args.seed0)
    env = dict(device=str(DEV), torch=torch.__version__, python=platform.python_version(), platform=platform.platform(), cpu=cpu_model(),
               cpu_threads=torch.get_num_threads(), cpu_count=os.cpu_count(), ram_gb=mem_total_gb())
    if DEV.type == "cuda":
        pr = torch.cuda.get_device_properties(0); env.update(gpu=pr.name, gpu_mem_gb=round(pr.total_memory / 2**30, 1), cuda=torch.version.cuda)
    npy = os.path.join(args.out, "bench_x.npy"); np.save(npy, D["Xte"][:5000].astype(np.float32))
    child = os.path.join(args.out, "bench_child.py")
    open(child, "w").write("""
import sys, time, json, resource, numpy as np, torch, torch.nn as nn
bs, npy, thr, dev = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
torch.set_num_threads(thr); torch.manual_seed(0)
class FTok(nn.Module):
    def __init__(s, d=42, dm=64, H=4, L=2, nc=2, drop=0.1):
        super().__init__()
        s.proj = nn.Linear(1, dm); s.E = nn.Embedding(d, dm)
        layer = nn.TransformerEncoderLayer(dm, H, 4 * dm, drop, activation="gelu", batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False); s.pool = nn.Linear(dm, 1)
        s.head = nn.Sequential(nn.LayerNorm(dm), nn.Linear(dm, dm), nn.GELU(), nn.Dropout(drop), nn.Linear(dm, nc)); s.register_buffer("ids", torch.arange(d))
    def forward(s, x):
        t = s.proj(x.unsqueeze(-1)) + s.E(s.ids); t = s.enc(t); a = torch.softmax(s.pool(t).squeeze(-1), 1)
        return s.head((a.unsqueeze(-1) * t).sum(1))
m = FTok().to(dev).eval(); X = torch.tensor(np.load(npy)).to(dev)
n = 500 if bs == 1 else 5000
with torch.no_grad():
    for _ in range(3): m(X[:bs])
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        for i in range(0, n, bs): m(X[i:i + bs])
        if dev == "cuda": torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
t = float(np.median(ts))
print(json.dumps(dict(batch=bs, n=n, flows_per_s=n / t, ms_per_flow=1000 * t / n, peak_rss_MB=[int(l.split()[1]) / 1024.0 for l in open("/proc/self/status") if l.startswith("VmHWM")][0],
      gpu_peak_MB=(torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else None))))
""")
    rows = []
    thr = args.threads or torch.get_num_threads()
    base = subprocess.run([sys.executable, "-c", "import resource,torch,numpy;print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0)"], capture_output=True, text=True).stdout.strip()
    for bs in (1, 32, 256, 1024, 5000):
        r = subprocess.run([sys.executable, child, str(bs), npy, str(thr), DEV.type], capture_output=True, text=True)
        rows.append(json.loads(r.stdout.strip().splitlines()[-1])); log("bench", rows[-1])
    from sklearn.ensemble import HistGradientBoostingClassifier
    h = HistGradientBoostingClassifier(random_state=0).fit(D["Xtr"], D["ytr"])
    t0 = time.perf_counter(); h.predict_proba(D["Xte"][:5000]); th = time.perf_counter() - t0
    m = make_model("ftok", 2)
    res = dict(env=env, rows=rows, baseline_python_torch_rss_MB=float(base), hgb_flows_per_s=5000 / th, n_params=nparams(m), size_MB_fp32=nparams(m) * 4 / 2**20)
    save("bench_" + DEV.type, res); return res


# ------------------------------------------------------------------------------------- MAPPO simulator
class GatewayEnv:
    """Five gateways. State per agent: (attack flag u, load l, detector confidence c, t/T).
    u is a two-state Markov chain; l and c are bounded Gaussians conditioned on u; a detector error flips c with prob 0.1.
    Reward per agent: -c_miss*1[u=1,a=0] + c_esc[a]*1[u=1,a>0] - c_iso*1[u=0,a=2] - c_rl*1[u=0,a=1] - c_load*l*1[u=0,a>0]."""
    M, T = 5, 32
    p11, p01 = 0.90, 0.10
    c_miss, c_esc, c_iso, c_rl, c_load = 2.0, (0.0, 0.5, 1.0), 1.5, 0.5, 0.5
    m_max = 3   # safety shield: at most m_max gateways isolated at the same time

    def __init__(s, rng, shield=True): s.rng, s.shield = rng, shield

    def _obs(s):
        u = s.u; r = s.rng
        l = np.clip(np.where(u == 1, r.normal(.6, .2, s.M), r.normal(.3, .15, s.M)), 0, 1)
        c = np.clip(np.where(u == 1, r.normal(.8, .15, s.M), r.normal(.25, .15, s.M)), 0, 1)
        flip = r.random(s.M) < .1; c = np.where(flip, 1 - c, c)
        s.l, s.c = l, c
        return np.stack([u.astype(float), l, c, np.full(s.M, s.t / s.T)], 1).astype(np.float32)

    def reset(s):
        s.t = 0; s.u = (s.rng.random(s.M) < .5).astype(int); return s._obs()

    def step(s, a):
        a = np.array(a).copy(); viol = 0
        if s.shield and (a == 2).sum() > s.m_max:
            ex = np.where(a == 2)[0]; s.rng.shuffle(ex); a[ex[s.m_max:]] = 1; viol = 1
        u, l = s.u, s.l
        r = (-s.c_miss * ((u == 1) & (a == 0)) + np.array(s.c_esc)[a] * ((u == 1) & (a > 0)) - s.c_iso * ((u == 0) & (a == 2))
             - s.c_rl * ((u == 0) & (a == 1)) - s.c_load * l * ((u == 0) & (a > 0)))
        s.t += 1
        s.u = np.where(u == 1, s.rng.random(s.M) < s.p11, s.rng.random(s.M) < s.p01).astype(int)
        return s._obs(), r.astype(np.float32), s.t >= s.T, dict(viol=viol, acts=a)


def run_policy(policy, seed, episodes=30, shield=True):
    rng = np.random.default_rng(seed); env = GatewayEnv(rng, shield); rets, acts, viol = [], np.zeros(3), 0
    for _ in range(episodes):
        o = env.reset(); R = 0
        for _ in range(env.T):
            a = policy(o, rng); o, r, d, inf = env.step(a); R += r.sum(); acts += np.bincount(inf["acts"], minlength=3); viol += inf["viol"]
        rets.append(R)
    return dict(mean=float(np.mean(rets)), std=float(np.std(rets)), acts=(acts / acts.sum()).tolist(), shield_activations=viol / (episodes * env.T))


def mappo_train(seed, episodes=80, centralised=True, shield=True, hidden=64, K_epochs=4, lr_a=3e-4, lr_c=5e-4, gamma=.99, lam=.95, clip=.2, beta=.01, parallel=1):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); M, T = GatewayEnv.M, GatewayEnv.T
    actors = nn.ModuleList([nn.Sequential(nn.Linear(4, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 3)) for _ in range(M)])
    critic = nn.Sequential(nn.Linear(4 * M if centralised else 4, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, M if centralised else 1))
    oa = torch.optim.Adam(actors.parameters(), lr=lr_a); oc = torch.optim.Adam(critic.parameters(), lr=lr_c)
    curve = []
    def V(o):  # o: (T, M, 4) -> (T, M)
        return critic(o.reshape(o.shape[0], -1)) if centralised else critic(o).squeeze(-1)
    for ep in range(episodes):
        env = GatewayEnv(rng, shield); O, A, LP, R = [], [], [], []
        o = env.reset()
        for t in range(T):
            ot = torch.tensor(o)
            with torch.no_grad():
                lg = torch.stack([actors[i](ot[i]) for i in range(M)]); dist = torch.distributions.Categorical(logits=lg); a = dist.sample()
            o2, r, d, _ = env.step(a.numpy()); O.append(ot); A.append(a); LP.append(dist.log_prob(a)); R.append(torch.tensor(r)); o = o2
        O, A, LP, R = torch.stack(O), torch.stack(A), torch.stack(LP), torch.stack(R)
        with torch.no_grad():
            v = V(O); adv = torch.zeros_like(R); last = 0
            for t in reversed(range(T)):
                nv = v[t + 1] if t + 1 < T else torch.zeros(M)
                delta = R[t] + gamma * nv - v[t]; last = delta + gamma * lam * last; adv[t] = last
            ret = adv + v; adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(K_epochs):
            lg = torch.stack([actors[i](O[:, i]) for i in range(M)], 1); dist = torch.distributions.Categorical(logits=lg)
            ratio = (dist.log_prob(A) - LP).exp()
            pl = -(torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)).mean() - beta * dist.entropy().mean()
            oa.zero_grad(); pl.backward(); nn.utils.clip_grad_norm_(actors.parameters(), 1.0); oa.step()
            vl = ((V(O) - ret) ** 2).mean(); oc.zero_grad(); vl.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 1.0); oc.step()
        curve.append(float(R.mean()))
    def pol(o, rng_):
        with torch.no_grad():
            ot = torch.tensor(o); return torch.stack([actors[i](ot[i]).argmax() for i in range(M)]).numpy()
    return pol, curve


def suite_mappo():
    ref = {"random": lambda o, r: r.integers(0, 3, 5), "always_monitor": lambda o, r: np.zeros(5, int), "always_rate_limit": lambda o, r: np.ones(5, int),
           "always_isolate": lambda o, r: np.full(5, 2), "threshold_rule": lambda o, r: np.where(o[:, 2] > .5, 2, 0), "oracle": lambda o, r: np.where(o[:, 0] > .5, 2, 0)}
    res = dict(env=dict(M=5, T=32, p11=.9, p01=.1, c_miss=2.0, c_esc=[0., .5, 1.], c_iso=1.5, c_rl=.5, c_load=.5, m_max=3), runs=[])
    for sd in seeds():
        row = dict(seed=sd, ref={k: run_policy(f, 9000 + sd, 30) for k, f in ref.items()})
        for nm, kw in (("mappo_80", dict(episodes=80)), ("mappo_400", dict(episodes=400)), ("ippo_400", dict(episodes=400, centralised=False))):
            pol, curve = mappo_train(sd, **kw)
            row[nm] = dict(eval=run_policy(pol, 9000 + sd, 30), curve=curve[::max(1, len(curve) // 80)], first10=float(np.mean(curve[:10])), last10=float(np.mean(curve[-10:])))
            log(sd, nm, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row[nm]["eval"].items() if k != "acts"})
        res["runs"].append(row); save("mappo", res)
    return res


if __name__ == "__main__":
    info = dict(torch=torch.__version__, device=str(DEV), cpu=cpu_model(), ram_gb=mem_total_gb(), cores=os.cpu_count(), args=vars(args))
    if DEV.type == "cuda":
        pr = torch.cuda.get_device_properties(0); info.update(gpu=pr.name, gpu_mem_gb=round(pr.total_memory / 2**30, 1), cuda=torch.version.cuda)
    log("env", info); save("env", info)
    for s in args.suites.split(","):
        s = s.strip()
        if not s: continue
        log("=== suite", s); globals()["suite_" + s]()
    log("done")
