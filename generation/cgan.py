"""Challenger: a conditional GAN for 128x72 thumbnails, written from scratch in PyTorch.

    python generation/cgan.py train [--steps 6000] [--batch 64]   # ~70 min on an M5 Pro
    python generation/cgan.py sample --n 16      # grid of samples from the latest checkpoint

It takes the same condition as the SDXL champion, so the two models can be compared head to head:
  - creator          learned embedding (48 creators)
  - perf             lift tercile within the creator: low / mid / high / unknown (Collin's success metric)
  - layout map       5 channels at image resolution: largest-face box mask (Nick's detections),
                     overlaid-text box mask (Nathan's detections) and a coarse 2x4 colour grid (palette layout)

Architecture
  Generator:     z (128) + creator/perf embeddings -> 256x9x16 -> three upsampling conv blocks to 72x128.
                 The layout map, resized, is concatenated to the features at every resolution, so the
                 generator can put faces, text space and colours where the condition says.
  Discriminator: image + layout map (8 channels) -> four strided spectral-norm conv blocks -> sum pooling ->
                 linear score + projection terms <h, embed(creator)> + <h, embed(perf)> (Miyato & Koyama 2018).
  Training:      hinge loss, lazy R1 gradient penalty on D every 16 steps (Mescheder et al. 2018; Karras et al.
                 2020), Adam (0, 0.9), DiffAugment-style translation/flip/colour on real and fake (Zhao et al.
                 2020) since we have only ~13k images, and an exponential moving average of G whose BatchNorm
                 statistics are re-estimated before sampling.
  History:       the first run (nearest-neighbour upsampling, no R1) gave checkerboards; bilinear upsampling
                 fixed those but left rainbow "worm" textures by step 2,000, so R1 was added and training resumed.

Trains on the train split only (Nathan's time-based split), so val/test conditions are unseen.
Checkpoints and sample grids go to generation/cache/cgan/.
"""
from __future__ import annotations

import argparse
import copy
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.nn.utils import spectral_norm as SN

from data import load_table

W, H = 128, 72
Z_DIM = 128
MAP_CH = 5
PERF = {"low": 0, "mid": 1, "high": 2}  # NaN -> 3 (unknown)
OUT = Path(__file__).resolve().parent / "cache" / "cgan"
R1_EVERY = 16


# --- condition ------------------------------------------------------------------------------------
def box_mask(x, y, w, h, size=(H, W)) -> np.ndarray:
    m = np.zeros(size, np.float32)
    if not np.isnan(x):
        x0, y0 = int(round(x * size[1])), int(round(y * size[0]))
        x1, y1 = int(round((x + w) * size[1])), int(round((y + h) * size[0]))
        m[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)] = 1.0
    return m


def color_grid(img: np.ndarray) -> np.ndarray:
    """img HxWx3 uint8 -> 3x2x4 mean colour in [-1, 1]."""
    t = torch.from_numpy(img).permute(2, 0, 1).float()[None] / 127.5 - 1
    return F.adaptive_avg_pool2d(t, (2, 4))[0].numpy()


def layout_map(row, grid: np.ndarray) -> np.ndarray:
    """5xHxW: face mask, text mask, colour grid upsampled (nearest)."""
    face = box_mask(row.face_x, row.face_y, row.face_w, row.face_h)
    text = box_mask(row.text_x, row.text_y, row.text_w, row.text_h)
    col = torch.from_numpy(grid)[None]
    col = F.interpolate(col, size=(H, W), mode="nearest")[0].numpy()
    return np.concatenate([face[None] * 2 - 1, text[None] * 2 - 1, col]).astype(np.float32)


def perf_index(p) -> int:
    return PERF.get(p, 3) if isinstance(p, str) else 3


def load_small(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((W, H), Image.BICUBIC))


def build_dataset():
    """Train-split images at 128x72 plus their conditions, cached as one .npz."""
    cache = OUT / "train_128x72.npz"
    t = load_table()
    creators = sorted(t.creator.unique())
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["imgs"], d["maps"], d["creator"], d["perf"], list(d["creators"])
    tr = t[(t.split == "train") & t.exists].reset_index(drop=True)
    print(f"loading {len(tr)} train images...", flush=True)
    with ThreadPoolExecutor(12) as pool:
        imgs = np.stack(list(pool.map(load_small, tr.path)))
    maps = np.stack([layout_map(r, color_grid(im)) for r, im in zip(tr.itertuples(), imgs)])
    cid = tr.creator.map({c: i for i, c in enumerate(creators)}).to_numpy()
    pid = np.array([perf_index(p) for p in tr.perf])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, imgs=imgs, maps=maps, creator=cid, perf=pid, creators=np.array(creators))
    return imgs, maps, cid, pid, creators


# --- networks -------------------------------------------------------------------------------------
class GBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin + MAP_CH, cout, 3, padding=1)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.b1, self.b2 = nn.BatchNorm2d(cin + MAP_CH), nn.BatchNorm2d(cout)
        self.skip = nn.Conv2d(cin, cout, 1)

    def forward(self, x, m):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)  # nearest gave checkerboards
        mm = F.interpolate(m, size=x.shape[-2:], mode="area")
        h = self.c1(F.relu(self.b1(torch.cat([x, mm], 1))))
        h = self.c2(F.relu(self.b2(h)))
        return h + self.skip(x)


class Generator(nn.Module):
    def __init__(self, n_creators, ch=32):
        super().__init__()
        self.ce, self.pe = nn.Embedding(n_creators, 32), nn.Embedding(4, 8)
        self.fc = nn.Linear(Z_DIM + 40, ch * 4 * 9 * 16)
        self.ch = ch
        self.blocks = nn.ModuleList([GBlock(ch * 4, ch * 4), GBlock(ch * 4, ch * 2), GBlock(ch * 2, ch)])
        self.out = nn.Sequential(nn.BatchNorm2d(ch + MAP_CH), nn.ReLU(), nn.Conv2d(ch + MAP_CH, 3, 3, padding=1))

    def forward(self, z, creator, perf, m):
        h = self.fc(torch.cat([z, self.ce(creator), self.pe(perf)], 1)).view(-1, self.ch * 4, 9, 16)
        for b in self.blocks:
            h = b(h, m)
        return torch.tanh(self.out(torch.cat([h, m], 1)))


class DBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1, self.c2 = SN(nn.Conv2d(cin, cout, 3, padding=1)), SN(nn.Conv2d(cout, cout, 3, padding=1))
        self.skip = SN(nn.Conv2d(cin, cout, 1))

    def forward(self, x):
        h = self.c2(F.leaky_relu(self.c1(F.leaky_relu(x, 0.2)), 0.2))
        return F.avg_pool2d(h + self.skip(x), 2, ceil_mode=True)


class Discriminator(nn.Module):
    def __init__(self, n_creators, ch=32):
        super().__init__()
        self.inp = SN(nn.Conv2d(3 + MAP_CH, ch, 3, padding=1))
        self.blocks = nn.Sequential(DBlock(ch, ch * 2), DBlock(ch * 2, ch * 4), DBlock(ch * 4, ch * 8),
                                    DBlock(ch * 8, ch * 8))
        self.lin = SN(nn.Linear(ch * 8, 1))
        self.ce, self.pe = SN(nn.Embedding(n_creators, ch * 8)), SN(nn.Embedding(4, ch * 8))

    def forward(self, x, creator, perf, m):
        h = self.blocks(self.inp(torch.cat([x, m], 1)))
        h = F.leaky_relu(h, 0.2).sum(dim=(2, 3))
        return self.lin(h).squeeze(1) + (h * (self.ce(creator) + self.pe(perf))).sum(1)


# --- augmentation (applied identically to image and map so the layout stays aligned) ---------------
def augment(x, m):
    xm = torch.cat([x, m], 1)
    if torch.rand(1).item() < 0.5:
        xm = xm.flip(3)
    pad = (8, 8, 5, 5)
    xm = F.pad(xm, pad, mode="replicate")
    i, j = np.random.randint(0, 11), np.random.randint(0, 17)
    xm = xm[:, :, i:i + H, j:j + W]
    x, m = xm[:, :3], xm[:, 3:]
    b = x.shape[0]
    x = x + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.4                       # brightness
    mean = x.mean(1, keepdim=True)
    x = (x - mean) * (torch.rand(b, 1, 1, 1, device=x.device) * 0.6 + 0.7) + mean         # saturation
    return x, m


@torch.no_grad()
def recalibrate_bn(G, maps_t, cid_t, pid_t, dev, batches=32, bs=64):
    """Recompute BatchNorm running statistics for (EMA) weights. Copying the live generator's statistics
    onto the averaged weights washes the samples out, so re-estimate them with the averaged weights."""
    for mod in G.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = None  # cumulative average over the passes below
    G.train()
    for _ in range(batches):
        b = torch.randint(0, len(maps_t), (bs,))
        G(torch.randn(bs, Z_DIM, device=dev), cid_t[b].to(dev), pid_t[b].to(dev), maps_t[b].to(dev))
    G.eval()
    for mod in G.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.momentum = 0.1


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def save_grid(G, fixed, path, n_creators):
    was_training = G.training
    G.eval()
    with torch.no_grad():
        x = G(*fixed).cpu()
    G.train(was_training)
    x = ((x.clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 1).numpy()
    cols = 4
    rows = (len(x) + cols - 1) // cols
    grid = np.zeros((rows * H, cols * W, 3), np.uint8)
    for k, im in enumerate(x):
        grid[(k // cols) * H:(k // cols + 1) * H, (k % cols) * W:(k % cols + 1) * W] = im
    Image.fromarray(grid).resize((cols * W * 2, rows * H * 2), Image.NEAREST).save(path)


def train(args):
    imgs, maps, cid, pid, creators = build_dataset()
    dev = device()
    n = len(imgs)
    print(f"{n} images, {len(creators)} creators, device {dev}", flush=True)
    imgs_t = torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous()  # uint8 on CPU
    maps_t, cid_t, pid_t = torch.from_numpy(maps), torch.from_numpy(cid).long(), torch.from_numpy(pid).long()

    G, D = Generator(len(creators)).to(dev), Discriminator(len(creators)).to(dev)
    G_ema = copy.deepcopy(G).eval()
    oG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.0, 0.9))
    oD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.0, 0.9))
    start = 0
    ck = OUT / "latest.pt"
    if ck.exists() and not args.fresh:
        s = torch.load(ck, map_location=dev, weights_only=False)  # our own checkpoint
        G.load_state_dict(s["G"]), D.load_state_dict(s["D"]), G_ema.load_state_dict(s["G_ema"])
        oG.load_state_dict(s["oG"]), oD.load_state_dict(s["oD"])
        start = s["step"]
        print("resumed at step", start, flush=True)

    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(n, generator=g)[:16]
    fixed = (torch.randn(16, Z_DIM, generator=g).to(dev), cid_t[idx].to(dev), pid_t[idx].to(dev),
             maps_t[idx].to(dev))
    reals = imgs_t[idx].float() / 127.5 - 1
    Image.fromarray(((reals + 1) * 127.5).byte().permute(0, 2, 3, 1).numpy().reshape(4, 4, H, W, 3)
                    .transpose(0, 2, 1, 3, 4).reshape(4 * H, 4 * W, 3)).resize((8 * W, 8 * H), Image.NEAREST
                                                                                ).save(OUT / "reals.png")

    t0 = time.time()
    for step in range(start, args.steps):
        b = torch.randint(0, n, (args.batch,))
        x = (imgs_t[b].to(dev).float() / 127.5 - 1)
        m, c, p = maps_t[b].to(dev), cid_t[b].to(dev), pid_t[b].to(dev)

        # D step: hinge loss on augmented real vs augmented fake
        with torch.no_grad():
            fake = G(torch.randn(args.batch, Z_DIM, device=dev), c, p, m)
        xr, mr = augment(x, m)
        xf, mf = augment(fake, m)
        r1_step = (step % R1_EVERY == 0) and args.r1 > 0
        if r1_step:
            xr = xr.detach().requires_grad_(True)
        d_real = D(xr, c, p, mr)
        lossD = F.relu(1 - d_real).mean() + F.relu(1 + D(xf, c, p, mf)).mean()
        if r1_step:  # lazy R1 penalty (StyleGAN2): smooths D, which removes the rainbow-texture artifacts
            grad, = torch.autograd.grad(d_real.sum(), xr, create_graph=True)
            lossD = lossD + args.r1 / 2 * grad.pow(2).sum(dim=(1, 2, 3)).mean() * R1_EVERY
        oD.zero_grad(set_to_none=True)
        lossD.backward()
        oD.step()

        # G step
        fake = G(torch.randn(args.batch, Z_DIM, device=dev), c, p, m)
        xf, mf = augment(fake, m)
        lossG = -D(xf, c, p, mf).mean()
        oG.zero_grad(set_to_none=True)
        lossG.backward()
        oG.step()

        with torch.no_grad():
            decay = 0.999 if step > 1000 else 0.9
            for pe, pg in zip(G_ema.parameters(), G.parameters()):
                pe.lerp_(pg, 1 - decay)

        if (step + 1) % 200 == 0:
            rate = (step + 1 - start) / (time.time() - t0)
            print(f"step {step + 1} lossD {lossD.item():.3f} lossG {lossG.item():.3f} "
                  f"{rate:.1f} it/s, eta {(args.steps - step - 1) / rate / 60:.0f} min", flush=True)
        if (step + 1) % 1000 == 0 or step + 1 == args.steps:
            recalibrate_bn(G_ema, maps_t, cid_t, pid_t, dev)
            save_grid(G_ema, fixed, OUT / f"samples_{step + 1:06d}.png", len(creators))
            torch.save({"G": G.state_dict(), "D": D.state_dict(), "G_ema": G_ema.state_dict(), "oG": oG.state_dict(),
                        "oD": oD.state_dict(), "step": step + 1, "creators": [str(c) for c in creators]}, ck)


def load_generator(dev=None):
    """EMA generator from the latest checkpoint, plus the creator list (index = embedding id)."""
    dev = dev or device()
    s = torch.load(OUT / "latest.pt", map_location=dev, weights_only=False)  # our own checkpoint
    G = Generator(len(s["creators"])).to(dev)
    G.load_state_dict(s["G_ema"])
    return G.eval(), s["creators"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "sample", "prepare"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint")
    ap.add_argument("--r1", type=float, default=1.0, help="R1 penalty weight (0 = off)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "prepare":
        build_dataset()
    elif args.cmd == "train":
        train(args)
    else:
        G, creators = load_generator()
        imgs, maps, cid, pid, _ = build_dataset()
        idx = np.random.default_rng(1).choice(len(imgs), 16, replace=False)
        dev = device()
        fixed = (torch.randn(16, Z_DIM, device=dev), torch.from_numpy(cid[idx]).long().to(dev),
                 torch.from_numpy(pid[idx]).long().to(dev), torch.from_numpy(maps[idx]).to(dev))
        save_grid(G, fixed, OUT / "sample.png", len(creators))
        print("saved", OUT / "sample.png")


if __name__ == "__main__":
    main()
