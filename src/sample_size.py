"""Milestone 3: is 100 generated / 5,000 real images enough? Sample-size checks for FID, KID, IS and CLIP.

FID fits a Gaussian (mean + 2,048 x 2,048 covariance) to Inception features of each image set.
With N generated images the covariance comes from only N points, so FID is biased upward for
small N. This module measures that bias and the sampling noise directly:

  * real-image floor   FID of N real COCO images against the other 5,000 - N real images.
                       Both sets come from the same distribution, so any FID above 0 is bias.
  * FID / KID vs N     the baseline model scored on random subsets of N generated images.
                       KID is unbiased, so unlike FID it should not drift with N.
  * disjoint sets      the same model on separate sets of 100 captions -> spread of FID at N = 100.
  * paired bootstrap   resample the same captions for two settings -> 95% interval of a difference.
  * Inception Score    each split's IS is at most the number of images in that split.

Every function works on features extracted once (one Inception pass per image), so the
subset and bootstrap computations take seconds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image


# ---------------------------------------------------------------- feature extraction
def inception_networks(device):
    """The exact Inception-v3 networks torchmetrics uses: 2,048-d pool features (FID, KID) and logits (IS)."""
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.inception import InceptionScore

    pool = FrechetInceptionDistance(feature=2048).inception.to(device).eval()
    logits = InceptionScore().inception.to(device).eval()
    return {"pool": pool, "logits": logits}


def load_rgb(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


@torch.no_grad()
def extract_features(paths, nets: dict, device, batch: int = 50) -> dict:
    """Image files -> {network name: float64 tensor (N, dim)}.

    Images go in as uint8 (N, 3, H, W), exactly as FrechetInceptionDistance(normalize=False) receives them,
    so these features reproduce torchmetrics' FID.
    """
    out = {name: [] for name in nets}
    for j in range(0, len(paths), batch):
        x = torch.from_numpy(np.stack([load_rgb(p) for p in paths[j:j + batch]])).permute(0, 3, 1, 2).to(device)
        for name, net in nets.items():
            out[name].append(net(x).double().cpu())
    return {name: torch.cat(v) for name, v in out.items()}


# ---------------------------------------------------------------- FID and KID
def poly_kernel(a, b):
    """Cubic polynomial kernel used by KID: k(x, y) = (x . y / d + 1)^3 (torchmetrics default)."""
    return (a @ b.T / a.shape[1] + 1.0) ** 3


def _gaussian(total, outer, n):
    mu = total / n
    return mu, (outer - n * torch.outer(mu, mu)) / (n - 1)


class Reference:
    """Real-image features with their mean, covariance and kernel sums cached.

    `without(idx)` returns the statistics of the reference with rows idx removed, so real-vs-real
    comparisons never compare an image with itself.
    """

    def __init__(self, feats, chunk: int = 1000):
        self.f = feats
        self.n = len(feats)
        self.total = feats.sum(0)
        self.outer = feats.T @ feats
        self.mu, self.cov = _gaussian(self.total, self.outer, self.n)
        # kernel row sums: k(y_i, all y), computed in chunks (never stores the 5,000 x 5,000 matrix)
        self.krow = torch.cat([poly_kernel(feats[i:i + chunk], feats).sum(1) for i in range(0, self.n, chunk)])
        self.kdiag = ((feats * feats).sum(1) / feats.shape[1] + 1.0) ** 3
        self.ktotal = self.krow.sum()

    def without(self, idx):
        sub = self.f[idx]
        return _gaussian(self.total - sub.sum(0), self.outer - sub.T @ sub, self.n - len(idx))


def fid(x, mu_r, cov_r) -> float:
    """FID between feature rows x (N, d) and a Gaussian (mu_r, cov_r); same formula as torchmetrics.

    tr sqrt(cov_r cov_x) uses the N x N matrix Xc cov_r Xc^T / (N - 1), which has the same non-zero
    eigenvalues as cov_r cov_x. This is exact and much faster than a 2,048 x 2,048 eigendecomposition
    when N < d.
    """
    n, d = x.shape
    mu_x = x.mean(0)
    xc = x - mu_x
    if n <= d:
        m = xc @ cov_r @ xc.T / (n - 1)
        tr_sqrt = torch.linalg.eigvalsh((m + m.T) / 2).clamp(min=0).sqrt().sum()
        tr_x = (xc * xc).sum() / (n - 1)
    else:
        cov_x = xc.T @ xc / (n - 1)
        tr_sqrt = torch.linalg.eigvals(cov_r @ cov_x).sqrt().real.sum()
        tr_x = cov_x.trace()
    return float((mu_x - mu_r).square().sum() + cov_r.trace() + tr_x - 2 * tr_sqrt)


def _mmd2(xx_off, yy_off, xy, m, n):
    """Unbiased MMD^2 from kernel sums (diagonals excluded within each set)."""
    return float(xx_off / (m * (m - 1)) + yy_off / (n * (n - 1)) - 2 * xy / (m * n))


def kid(x, ref: Reference, chunk: int = 1000) -> float:
    """Unbiased KID of generated features x against the whole reference."""
    m = len(x)
    kxx = poly_kernel(x, x)
    xx_off = kxx.sum() - kxx.diagonal().sum()
    xy = sum(poly_kernel(x, ref.f[i:i + chunk]).sum() for i in range(0, ref.n, chunk))
    return _mmd2(xx_off, ref.ktotal - ref.kdiag.sum(), xy, m, ref.n)


def kid_holdout(ref: Reference, idx) -> float:
    """Unbiased KID of reference rows idx against the remaining reference rows."""
    m, n = len(idx), ref.n - len(idx)
    kaa = poly_kernel(ref.f[idx], ref.f[idx]).sum()
    diag_a = ref.kdiag[idx].sum()
    row_a = ref.krow[idx].sum()
    aa_off = kaa - diag_a
    bb_off = ref.ktotal - 2 * row_a + kaa - (ref.kdiag.sum() - diag_a)
    ab = row_a - kaa
    return _mmd2(aa_off, bb_off, ab, m, n)


# ---------------------------------------------------------------- Inception Score
def inception_score(logits, splits: int = 10, shuffles: int = 20, seed: int = 0):
    """torchmetrics' IS formula, averaged over `shuffles` random split assignments.

    torchmetrics shuffles once, so its IS changes between runs (6.47 vs 6.54 for the same M3 images).
    Returns (mean over shuffles, SD over shuffles).
    """
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(shuffles if splits > 1 else 1):
        f = logits[torch.randperm(len(logits), generator=g)]
        p, logp = f.softmax(1), f.log_softmax(1)
        per_split = [(ps * (lps - ps.mean(0, keepdim=True).log())).sum(1).mean().exp()
                     for ps, lps in zip(p.chunk(splits), logp.chunk(splits))]
        vals.append(torch.stack(per_split).mean())
    v = torch.stack(vals)
    return float(v.mean()), float(v.std()) if len(v) > 1 else 0.0


# ---------------------------------------------------------------- experiments
def real_floor(ref: Reference, sizes, repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """FID and KID of N random real images against the other real images (no generated images involved)."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        for r in range(repeats):
            idx = torch.as_tensor(rng.choice(ref.n, n, replace=False), device=ref.f.device)
            mu, cov = ref.without(idx)
            rows.append(dict(source="real", n=n, rep=r, FID=fid(ref.f[idx], mu, cov), KID=1e3 * kid_holdout(ref, idx)))
    return pd.DataFrame(rows)


def generated_vs_n(gen, ref: Reference, sizes, clip=None, repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """FID, KID (and mean CLIP) of random subsets of N generated images against the full reference."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        for r in range(1 if n >= len(gen) else repeats):
            idx = rng.choice(len(gen), n, replace=False)
            sub = gen[torch.as_tensor(idx, device=gen.device)]
            row = dict(source="generated", n=n, rep=r, FID=fid(sub, ref.mu, ref.cov), KID=1e3 * kid(sub, ref))
            if clip is not None:
                row["CLIP"] = float(np.mean(clip[idx]))
            rows.append(row)
    return pd.DataFrame(rows)


def fit_inverse_n(df: pd.DataFrame, metric: str = "FID", min_n: int = 50) -> dict:
    """Least-squares fit metric(N) = a + b / N to the mean at each N; a is the N -> infinity value."""
    m = df[df.n >= min_n].groupby("n")[metric].mean()
    b, a = np.polyfit(1.0 / m.index.to_numpy(float), m.to_numpy(), 1)
    return dict(metric=metric, at_infinity=float(a), slope=float(b), n_used=[int(v) for v in m.index])


def disjoint_sets(gen, logits, clip, ref: Reference, size: int = 100) -> pd.DataFrame:
    """Metrics for consecutive, non-overlapping caption sets of `size` (same model, same settings)."""
    rows = []
    for j in range(len(gen) // size):
        s = slice(j * size, (j + 1) * size)
        rows.append(dict(caption_set=j + 1, prompts=f"{j * size}-{(j + 1) * size - 1}",
                         FID=fid(gen[s], ref.mu, ref.cov), KID=1e3 * kid(gen[s], ref),
                         IS=inception_score(logits[s])[0], CLIP=float(np.mean(clip[s]))))
    return pd.DataFrame(rows)


def paired_bootstrap(feat_a, feat_b, clip_a, clip_b, ref: Reference, n_boot: int = 1000, seed: int = 0) -> dict:
    """Differences b - a in FID and mean CLIP, with 95% intervals from resampling the same captions.

    Both settings use the same captions and seeds, so each bootstrap draw applies one index set to both.
    The interval is difference +/- 1.96 bootstrap SD (resampled FIDs are inflated by duplicate images,
    but both settings are inflated alike, so the SD of the difference is still informative).
    """
    rng = np.random.default_rng(seed)
    n = len(feat_a)
    d_fid = fid(feat_b, ref.mu, ref.cov) - fid(feat_a, ref.mu, ref.cov)
    d_clip = float(np.mean(clip_b) - np.mean(clip_a))
    boot_fid, boot_clip = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        t = torch.as_tensor(idx, device=feat_a.device)
        boot_fid.append(fid(feat_b[t], ref.mu, ref.cov) - fid(feat_a[t], ref.mu, ref.cov))
        boot_clip.append(np.mean(clip_b[idx]) - np.mean(clip_a[idx]))
    sf, sc = float(np.std(boot_fid, ddof=1)), float(np.std(boot_clip, ddof=1))
    return dict(dFID=d_fid, dFID_lo=d_fid - 1.96 * sf, dFID_hi=d_fid + 1.96 * sf, dFID_sd=sf,
                dCLIP=d_clip, dCLIP_lo=d_clip - 1.96 * sc, dCLIP_hi=d_clip + 1.96 * sc, dCLIP_sd=sc,
                clip_wins=int((np.asarray(clip_b) > np.asarray(clip_a)).sum()), n=n)


# ---------------------------------------------------------------- figures
def plot_fid_vs_n(real_df, gen_df, path=None, n_mark: int = 100):
    """FID and KID against set size N: generated baseline vs the real-image floor."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    # Label offsets: generated above its point, real floor below, so the two N = 100 labels do not overlap.
    series = [(gen_df, "SD 1.5 baseline (generated)", "#4C72B0", (6, 6)),
              (real_df, "Real COCO images (floor)", "#DD8452", (6, -13))]
    for ax, metric, ylabel in [(axes[0], "FID", "FID (lower is better)"), (axes[1], "KID", "KID × 10³ (unbiased)")]:
        for df, label, color, offset in series:
            g = df.groupby("n")[metric].agg(["mean", "std"]).fillna(0.0)
            ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", ms=4, capsize=3, color=color, label=label)
            if metric == "FID":
                for n, v in g["mean"].items():
                    if n in (n_mark, g.index.max()):
                        ax.annotate(f"{v:.0f}", (n, v), textcoords="offset points", fontsize=8, color=color,
                                    xytext=offset if n == n_mark else (5, 5))
        ax.axvline(n_mark, color="gray", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_xticks(sorted(set(real_df.n) | set(gen_df.n)))
        ax.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
        ax.tick_params(axis="x", labelsize=8)
        ax.set(xlabel="Images in the evaluated set (N)", ylabel=ylabel)
        ax.grid(alpha=0.25)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[0].legend(fontsize=8)
    axes[0].set_title("FID falls as N grows, even for real images", fontsize=10)
    axes[1].set_title("KID does not drift with N", fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_uncertainty(disjoint_df, paired: dict, labels: dict, path=None):
    """Left: FID of disjoint 100-caption sets. Middle/right: paired differences vs the baseline with 95% intervals."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15]))
    ax = axes[0]
    ax.scatter(disjoint_df.caption_set, disjoint_df.FID, color="#4C72B0", zorder=3)
    lo, hi = disjoint_df.FID.min(), disjoint_df.FID.max()
    ax.axhspan(lo, hi, color="#4C72B0", alpha=0.12)
    for _, r in disjoint_df.iterrows():
        ax.annotate(f"{r.FID:.1f}", (r.caption_set, r.FID), textcoords="offset points", xytext=(6, -3), fontsize=8)
    ax.set(xlabel="Caption set (100 captions each)", ylabel="FID", xticks=disjoint_df.caption_set,
           title=f"Same model, different captions:\nFID {lo:.1f}–{hi:.1f}")
    ax.title.set_fontsize(10)
    ax.margins(x=0.25)
    ax.grid(alpha=0.25)

    names = list(paired)
    for ax, key, xlabel, title in [(axes[1], "dFID", "FID difference vs baseline (w = 7.5)", "Paired FID difference, 95% interval"),
                                   (axes[2], "dCLIP", "CLIP difference vs baseline (w = 7.5)", "Paired CLIP difference, 95% interval")]:
        shown = [n for n in names if key == "dCLIP" or abs(paired[n]["dFID"]) < 100]
        for y, n in enumerate(shown):
            p = paired[n]
            ax.errorbar(p[key], y, xerr=[[p[key] - p[key + "_lo"]], [p[key + "_hi"] - p[key]]],
                        fmt="o", color="#4C72B0", capsize=4)
            fmt = "+.2f" if key == "dCLIP" else "+.1f"   # CLIP bounds such as +0.04 would round to +0.0
            ax.annotate(f"{p[key]:{fmt}} [{p[key + '_lo']:{fmt}}, {p[key + '_hi']:{fmt}}]", (p[key], y),
                        textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(shown)), [labels.get(n, n) for n in shown])
        ax.set_ylim(-0.6, len(shown) - 0.4)
        ax.set_xlabel(xlabel)
        ax.margins(x=0.3)
        ax.grid(alpha=0.25, axis="x")
        hidden = [n for n in names if n not in shown]
        if hidden:
            title += "\nOff scale: " + "; ".join(f"{labels.get(n, n)} {paired[n][key]:+.1f} "
                                                 f"[{paired[n][key + '_lo']:+.1f}, {paired[n][key + '_hi']:+.1f}]" for n in hidden)
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
