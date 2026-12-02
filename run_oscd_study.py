"""
OSCD evaluation study for EcoTwin-XAI.

Trains the full SE-Siamese U-Net plus a baseline and two ablations under ONE
protocol, then reports results on the 10-city OSCD test split.

Protocol (so the test numbers are clean):
  * train on the 11 training cities, validate on cities 7, 8, 12
  * pick the best epoch AND the threshold on the validation scenes only
  * evaluate on the test split ONCE with those frozen choices
  * repeat for several seeds and report mean +/- std

Variants
  full         triple fusion + SE blocks            (the paper's model)
  no_se        triple fusion, no SE blocks          (ablation)
  diff_fusion  |pre-post| only fusion + SE blocks   (ablation)
  baseline     |pre-post| only fusion, no SE        (FC-Siam-diff-style baseline)

Usage:
  pip install torch torchgeo
  python run_oscd_study.py --root ./data --epochs 25 --seeds 42 43 44

NOTE: written without access to your original training code. Dropout rate and
layer placement are set by --dropout (default 0.1): set it to what your
original model used. Because all variants, including "full", are retrained
here, report THESE numbers consistently in the paper.
"""
import argparse, json, os, random, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BANDS = ["B02", "B03", "B04", "B08"]
VAL_IDX = [7, 8, 12]
SIZE = 256


# ----------------------------------------------------------------- data ----
def to_pair(sample):
    img = sample["image"].float()
    if img.ndim == 3:                      # (2*C, H, W) -> (2, C, H, W)
        img = img.reshape(2, -1, *img.shape[-2:])
    mask = sample["mask"].squeeze().long()
    return img, mask


def center_crop(img, mask, size=SIZE):
    _, _, h, w = img.shape
    ph, pw = max(0, size - h), max(0, size - w)
    if ph or pw:
        img = F.pad(img, (0, pw, 0, ph))
        mask = F.pad(mask, (0, pw, 0, ph))
        h, w = img.shape[-2:]
    t, l = (h - size) // 2, (w - size) // 2
    return img[..., t:t + size, l:l + size], mask[t:t + size, l:l + size]


def load_split(root, split):
    from torchgeo.datasets import OSCD
    ds = OSCD(root=root, split=split, bands=BANDS, download=True)
    out = []
    for i in range(len(ds)):
        img, mask = to_pair(ds[i])
        out.append(center_crop(img, mask))
    return out


def stack(items):
    return torch.stack([x for x, _ in items]), torch.stack([m for _, m in items])


# ---------------------------------------------------------------- model ----
class SE(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, max(c // r, 4)), nn.ReLU(True),
                                nn.Linear(max(c // r, 4), c), nn.Sigmoid())

    def forward(self, x):
        w = self.fc(x.mean((2, 3)))
        return x * w[:, :, None, None]


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class Fuse(nn.Module):
    def __init__(self, c, mode):
        super().__init__()
        self.mode = mode
        self.conv = nn.Conv2d(3 * c if mode == "triple" else c, c, 1)

    def forward(self, a, b):
        d = (a - b).abs()
        return self.conv(torch.cat([a, b, d], 1) if self.mode == "triple" else d)


class Net(nn.Module):
    def __init__(self, fusion="triple", use_se=True, p=0.1, ch=(32, 64, 128, 256)):
        super().__init__()
        c1, c2, c3, c4 = ch
        self.e1, self.e2, self.e3, self.eb = block(4, c1), block(c1, c2), block(c2, c3), block(c3, c4)
        self.f1, self.f2, self.f3, self.fb = (Fuse(c, fusion) for c in ch)
        self.d3, self.d2, self.d1 = block(c4 + c3, c3), block(c3 + c2, c2), block(c2 + c1, c1)
        self.se3, self.se2, self.se1 = ((SE(c) if use_se else nn.Identity()) for c in (c3, c2, c1))
        self.drop = nn.Dropout2d(p)
        self.head = nn.Conv2d(c1, 1, 1)

    def encode(self, x):
        s1 = self.e1(x)
        s2 = self.e2(F.max_pool2d(s1, 2))
        s3 = self.e3(F.max_pool2d(s2, 2))
        sb = self.eb(F.max_pool2d(s3, 2))
        return s1, s2, s3, sb

    def forward(self, pair):               # pair: (B, 2, C, H, W)
        a, b = self.encode(pair[:, 0]), self.encode(pair[:, 1])
        f1, f2, f3, fb = self.f1(a[0], b[0]), self.f2(a[1], b[1]), self.f3(a[2], b[2]), self.fb(a[3], b[3])
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.drop(self.se3(self.d3(torch.cat([up(fb), f3], 1))))
        x = self.drop(self.se2(self.d2(torch.cat([up(x), f2], 1))))
        x = self.drop(self.se1(self.d1(torch.cat([up(x), f1], 1))))
        return self.head(x).squeeze(1)


VARIANTS = {
    "full":        dict(fusion="triple", use_se=True),
    "no_se":       dict(fusion="triple", use_se=False),
    "diff_fusion": dict(fusion="diff",   use_se=True),
    "baseline":    dict(fusion="diff",   use_se=False),
}


# ------------------------------------------------------------- training ----
def loss_fn(logits, y, pos_w):
    y = y.float()
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum() + 1.0) / (p.sum() + y.sum() + 1.0)
    return 0.35 * bce + 0.65 * dice


@torch.no_grad()
def predict(model, X, bs=4):
    model.eval()
    return torch.cat([torch.sigmoid(model(X[i:i + bs])) for i in range(0, len(X), bs)])


def counts(prob, y, tau):
    pred = (prob >= tau).long()
    tp = ((pred == 1) & (y == 1)).sum().item()
    fp = ((pred == 1) & (y == 0)).sum().item()
    fn = ((pred == 0) & (y == 1)).sum().item()
    return tp, fp, fn


def metrics(prob, y, tau):
    tp, fp, fn = counts(prob, y, tau)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-12)
    return dict(f1=f1, iou=tp / max(tp + fp + fn, 1), precision=p, recall=r)


def ece(prob, y, bins=15):
    prob, y = prob.flatten(), y.flatten().float()
    edges, e = torch.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob > lo) & (prob <= hi)
        if m.any():
            e += m.float().mean().item() * abs(prob[m].mean().item() - y[m].mean().item())
    return e


def run_one(name, seed, Xtr, Ytr, Xva, Yva, Xte, Yte, args):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = Net(p=args.dropout, **VARIANTS[name])
    n_params = sum(p.numel() for p in model.parameters())
    pos_w = torch.clamp((Ytr == 0).sum() / (Ytr == 1).sum().clamp(min=1), max=4.0).float()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    best_f1, best_state = -1, None
    for ep in range(args.epochs):
        model.train()
        order = torch.randperm(len(Xtr))
        for i in range(0, len(order), 4):
            idx = order[i:i + 4]
            x, y = Xtr[idx].clone(), Ytr[idx].clone()
            if random.random() < 0.5: x, y = x.flip(-1), y.flip(-1)
            if random.random() < 0.5: x, y = x.flip(-2), y.flip(-2)
            opt.zero_grad(); loss_fn(model(x), y, pos_w).backward(); opt.step()
        sched.step()
        f1 = metrics(predict(model, Xva), Yva, 0.5)["f1"]       # epoch chosen on val only
        if f1 > best_f1:
            best_f1, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    pva, pte = predict(model, Xva), predict(model, Xte)
    taus = np.arange(0.10, 0.901, 0.01)
    tau = float(max(taus, key=lambda t: metrics(pva, Yva, t)["f1"]))  # tau chosen on val only
    return dict(variant=name, seed=seed, params=n_params, tau=tau,
                val=metrics(pva, Yva, tau), test=metrics(pte, Yte, tau),
                test_ece=ece(pte, Yte))


# ----------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./data")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    args = ap.parse_args()

    # Fallback to local oscd path if default ./data isn't present
    if not os.path.exists(args.root):
        for candidate in ["./ecotwin-xai/data/oscd100", "../ecotwin-xai/data/oscd100", "./data/oscd100"]:
            if os.path.exists(candidate):
                args.root = candidate
                break

    print(f"Loading OSCD dataset from: {args.root}...", flush=True)
    train_all, test = load_split(args.root, "train"), load_split(args.root, "test")
    tr = [t for i, t in enumerate(train_all) if i not in VAL_IDX]
    va = [t for i, t in enumerate(train_all) if i in VAL_IDX]
    # z-score statistics from training patches only
    Xtr, Ytr = stack(tr)
    mean = Xtr.mean((0, 1, 3, 4), keepdim=True)[0]       # (1, C, 1, 1) broadcast over pair
    std = Xtr.std((0, 1, 3, 4), keepdim=True)[0] + 1e-6
    norm = lambda X: (X - mean) / std
    Xtr, (Xva, Yva), (Xte, Yte) = norm(Xtr), stack(va), stack(test)
    Xva, Xte = norm(Xva), norm(Xte)
    print(f"train {len(tr)}  val {len(va)}  test {len(test)}", flush=True)

    results = []
    for name in args.variants:
        for seed in args.seeds:
            print(f"Running variant: {name}, seed: {seed}...", flush=True)
            r = run_one(name, seed, Xtr, Ytr, Xva, Yva, Xte, Yte, args)
            print(name, seed, f"tau={r['tau']:.2f}", "val F1 %.4f" % r["val"]["f1"],
                  "test F1 %.4f IoU %.4f" % (r["test"]["f1"], r["test"]["iou"]), flush=True)
            results.append(r)
    json.dump(results, open("oscd_study_results.json", "w"), indent=2)

    print("\n% --- LaTeX rows (test split, mean $\\pm$ std over seeds) ---", flush=True)
    for name in args.variants:
        rs = [r for r in results if r["variant"] == name]
        def ms(split, k):
            v = np.array([r[split][k] for r in rs]); return f"{v.mean():.3f}$\\pm${v.std():.3f}"
        print(f"{name.replace('_', ' ')} & {rs[0]['params']/1e6:.2f}\\,M & "
              f"{ms('test','f1')} & {ms('test','iou')} & {ms('test','precision')} & {ms('test','recall')} \\\\", flush=True)


if __name__ == "__main__":
    main()
