"""
Living Canvas: growth, regeneration and part-wise chimeric mutation with a
conditional Neural Cellular Automaton (NCA).

    python src/main.py library --library data/libraries/v1_three.md   # preview the objects  -> library.png
    python src/main.py train --library data/libraries/v1_three.md     # train -> runs/<date>_v1_three/nca.pt
    python src/main.py demo --ckpt runs/<run>/nca.pt                  # grow / mutate / heal -> demo.png
    python src/play.py --ckpt runs/<run>/nca.pt                       # interactive brush playground

Sprites live in data/tiny_dungeon_monsters/ (the full pack, git-ignored). A library is a Markdown
file in data/libraries/ whose list items "- name" are the objects; the object id is the list order.
See README.md for the full usage guide.
"""

import argparse
import random
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# ---------------------------------------------------------------------------
# 1. Config
# ---------------------------------------------------------------------------

def opt(default, text):
    """A Config field with a help text; `main.py train --help` shows it next to the flag."""
    return field(default=default, metadata={"help": text})


@dataclass
class Config:
    size: int = opt(32, "grid height = width (the sprites are drawn natively at 32x32)")
    channels: int = opt(16, "numbers per cell: RGBA + hidden channels")
    hidden: int = opt(128, "width of the update network f_theta")
    embed_dim: int = opt(8, "size of the object embedding c(p)")
    fire_rate: float = opt(0.5, "probability that a cell updates in a step, a_t(p)")
    band: int = opt(1, "cells around an edit that may adapt, the transition band (0 / 1 / 3)")
    use_coords: bool = opt(False, "feed the cell position q(p) = (y, x) to f_theta")
    pool_size: int = opt(1024, "canvases in the sample pool")
    batch_size: int = opt(8, "canvases per training step")
    steps: int = opt(6000, "training steps")
    lr: float = opt(2e-3, "learning rate (AdamW with cosine decay)")
    weight_decay: float = opt(0.01, "AdamW weight decay; 0 = plain Adam")
    min_rollout: int = opt(64, "fewest NCA steps per training sample")
    max_rollout: int = opt(96, "most NCA steps per training sample")
    seed: int = opt(0, "random seed")


# ---------------------------------------------------------------------------
# 2. Object library: all objects in ONE shared, aligned frame
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent          # src/main.py -> src/ -> repo root
SPRITES_DIR = ROOT / "data" / "tiny_dungeon_monsters"  # "64x Tiny Monsters by Pixel-Deck.com" (git-ignored)
RUNS_DIR = ROOT / "runs"                               # default parent folder for training runs (git-ignored)


def read_library(path):
    """Object names of a library file: every Markdown list item "- name", in order (order = object id)."""
    names = [line[2:].strip() for line in Path(path).read_text().splitlines() if line.startswith("- ")]
    assert names, f"no '- name' list items in {path}"
    return names


def make_library(size, names, folder=SPRITES_DIR):
    """Load sprites -> (N, 4, H, W) premultiplied RGBA in [0, 1].

    All sprites must share one aligned frame. They are resized (nearest neighbour)
    to the grid size, and the centre cell must be inside every sprite (growth seed).
    """
    imgs = [Image.open(Path(folder) / f"{n}.png").convert("RGBA").resize((size, size), Image.Resampling.NEAREST)
            for n in names]
    lib = torch.from_numpy(np.stack(imgs).astype(np.float32) / 255).permute(0, 3, 1, 2).contiguous()
    lib[:, :3] *= lib[:, 3:]  # premultiply: transparent pixels must have RGB = 0
    assert (lib[:, 3, size // 2, size // 2] > 0).all(), "the centre cell (growth seed) must be inside every sprite"
    return lib


# ---------------------------------------------------------------------------
# 3. Conditional NCA
#    s_{t+1}(p) = s_t(p) + m(p) a_t(p) f_theta(P[s_t](p), c(p))
# ---------------------------------------------------------------------------

def alive(x, threshold=0.1):
    """A cell is alive if it or one of its 8 neighbours has alpha > threshold."""
    return F.max_pool2d(x[:, 3:4], 3, stride=1, padding=1) > threshold


def coord_grid(b, h, w):
    ys, xs = torch.linspace(-1, 1, h), torch.linspace(-1, 1, w)
    return torch.stack(torch.meshgrid(ys, xs, indexing="ij")).expand(b, -1, -1, -1)


class ConditionalNCA(nn.Module):
    def __init__(self, cfg, n_objects):
        super().__init__()
        self.cfg = cfg
        C = cfg.channels
        self.embed = nn.Embedding(n_objects, cfg.embed_dim)  # object id -> c(p)

        # P[s]: fixed depthwise filters (identity, Sobel x / y, Laplacian) on every channel
        ident = torch.tensor([[0., 0, 0], [0, 1, 0], [0, 0, 0]])
        sobel = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
        lap = torch.tensor([[1., 2, 1], [2, -12, 2], [1, 2, 1]]) / 16
        kernels = torch.stack([ident, sobel, sobel.T, lap])
        self.register_buffer("kernels", kernels.repeat(C, 1, 1)[:, None])  # (4C, 1, 3, 3)

        # f_theta: per-cell MLP written as 1x1 convolutions
        in_dim = 4 * C + cfg.embed_dim + (2 if cfg.use_coords else 0)
        self.f = nn.Sequential(nn.Conv2d(in_dim, cfg.hidden, 1), nn.ReLU(), nn.Conv2d(cfg.hidden, C, 1))
        nn.init.zeros_(self.f[-1].weight)  # start as "do nothing" for stable early training
        nn.init.zeros_(self.f[-1].bias)

    def perceive(self, x):
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="circular"), self.kernels, groups=self.cfg.channels)

    def forward(self, x, ids, mask=None):
        """One step. x: (B,C,H,W) state, ids: (B,H,W) identity map, mask: (B,1,H,W) m(p) or None."""
        m = torch.ones_like(x[:, :1]) if mask is None else mask
        pre_alive = alive(x)

        feats = [self.perceive(x), self.embed(ids).permute(0, 3, 1, 2)]
        if self.cfg.use_coords:
            feats.append(coord_grid(x.shape[0], x.shape[2], x.shape[3]).to(x))
        dx = self.f(torch.cat(feats, 1))

        fire = (torch.rand_like(x[:, :1]) < self.cfg.fire_rate).float()  # a_t(p)
        x = x + dx * fire * m

        life = (pre_alive & alive(x)).float()  # cells die without a living neighbour
        return x * (life * m + (1 - m))        # frozen cells (m = 0) stay untouched


# ---------------------------------------------------------------------------
# 4. Canvas operations: seed, rule-B target, brush, Heal / Mutate edit
# ---------------------------------------------------------------------------

def seed_state(cfg, n=1):
    """Empty canvas with a single living cell in the centre (inside every object)."""
    x = torch.zeros(n, cfg.channels, cfg.size, cfg.size)
    x[:, 3:, cfg.size // 2, cfg.size // 2] = 1.0
    return x


def compose_target(lib, ids):
    """Rule B target: T(p) = pixel of object c(p) at position p. ids: (B,H,W) -> (B,4,H,W)."""
    onehot = F.one_hot(ids, lib.shape[0]).permute(0, 3, 1, 2).float()
    return torch.einsum("bnhw,nchw->bchw", onehot, lib)


def dilate(mask, r):
    """Grow a boolean (H,W) mask by r cells."""
    if r == 0:
        return mask.clone()
    return F.max_pool2d(mask[None, None].float(), 2 * r + 1, stride=1, padding=r)[0, 0] > 0


def flood(start, region):
    """Cells of `region` 8-connected to `start`."""
    filled = start & region
    while True:
        grown = dilate(filled, 1) & region
        if torch.equal(grown, filled):
            return filled
        filled = grown


def brush(size, cy, cx, r):
    """Circular eraser footprint, (H,W) bool. cy, cx, r in cells."""
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2


def random_brush(size):
    r = random.uniform(0.12, 0.3) * size
    return brush(size, random.uniform(0.2, 0.8) * size, random.uniform(0.2, 0.8) * size, r)


def apply_edit(x, ids, erase, lib, band, new_id=None):
    """Erase a region of one canvas and optionally mutate it.

    x: (C,H,W) state, ids: (H,W) identity map, erase: (H,W) bool.
    new_id=None -> Heal, otherwise Mutate with rule B.
    Returns new x, new ids and the update mask m (1,H,W): interior + transition band.
    """
    x, ids = x.clone(), ids.clone()
    x[:, erase] = 0.0
    if new_id is not None:  # rule B: switch identity only where the new object has pixels
        ids[erase & (lib[new_id, 3] > 0)] = new_id

    # growth start: target parts that cannot be reached from surviving cells get one seed each
    need = erase & (compose_target(lib, ids[None])[0, 3] > 0)
    orphans = need & ~flood(need & alive(x[None])[0, 0], need)
    while orphans.any():
        y0, x0 = orphans.nonzero()[0]
        start = torch.zeros_like(orphans)
        start[y0, x0] = True
        comp = flood(start, orphans)
        ys, xs = comp.nonzero(as_tuple=True)
        k = ((ys - ys.float().mean()) ** 2 + (xs - xs.float().mean()) ** 2).argmin()
        x[3:, ys[k], xs[k]] = 1.0  # seed near the component's centroid
        orphans &= ~comp

    return x, ids, dilate(erase, band)[None].float()


# ---------------------------------------------------------------------------
# 5. Training: sample pool + curriculum
#    phase 1: grow / regenerate one object
#    phase 2: conditional growth of all objects
#    phase 3: + chimera episodes (rule B); the pool keeps the mixed states
# ---------------------------------------------------------------------------

def new_run_dir(parent, library):
    """Create <parent>/<YYYY-MM-DD>_<library name>/; append _2, _3, ... if that run already exists."""
    base = f"{date.today().isoformat()}_{Path(library).stem}"
    run, k = Path(parent) / base, 2
    while run.exists():  # never overwrite an earlier run
        run, k = Path(parent) / f"{base}_{k}", k + 1
    run.mkdir(parents=True)
    return run


def train(cfg, library, out_root):
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # ROCm (AMD) builds also report "cuda"
    print(f"training on {torch.cuda.get_device_name() if dev.type == 'cuda' else 'cpu'}")
    names = read_library(library)
    print(f"objects: {names}")
    lib = make_library(cfg.size, names)
    n_obj = lib.shape[0]
    model = ConditionalNCA(cfg, n_obj).to(dev)
    ckpt_path = new_run_dir(out_root, library) / "nca.pt"  # created only after the library loaded fine
    print(f"checkpoint: {ckpt_path}")
    opt = torch.optim.AdamW(model.parameters(), cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps, eta_min=cfg.lr * 0.01)

    pool_x = seed_state(cfg, cfg.pool_size)
    pool_ids = torch.zeros(cfg.pool_size, cfg.size, cfg.size, dtype=torch.long)

    t0 = time.time()
    for step in range(cfg.steps):
        phase = 1 if step < cfg.steps // 4 else 2 if step < cfg.steps // 2 else 3

        idx = torch.randint(cfg.pool_size, (cfg.batch_size,))
        x, ids = pool_x[idx].clone(), pool_ids[idx].clone()

        # sort worst -> best; the worst canvas is replaced by a fresh seed
        with torch.no_grad():
            err = ((x[:, :4] - compose_target(lib, ids)) ** 2).mean((1, 2, 3))
        order = err.argsort(descending=True)
        idx, x, ids = idx[order], x[order], ids[order]
        x[:1] = seed_state(cfg)
        ids[:1] = 0 if phase == 1 else random.randrange(n_obj)

        # the best half gets a random edit: Heal, or in phase 3 also Mutate into another monster
        mask = torch.ones(cfg.batch_size, 1, cfg.size, cfg.size)
        for i in range(cfg.batch_size // 2, cfg.batch_size):
            erase, new_id = random_brush(cfg.size), None
            if phase == 3 and random.random() < 0.5:
                current = ids[i][erase].mode().values.item()  # main identity inside the erased area
                new_id = random.choice([k for k in range(n_obj) if k != current])
            x[i], ids[i], mask[i] = apply_edit(x[i], ids[i], erase, lib, cfg.band, new_id)

        # the pool and the edits stay on the CPU; only the rollout and the loss run on `dev`
        target = compose_target(lib, ids).to(dev)
        x, ids, mask = x.to(dev), ids.to(dev), mask.to(dev)
        for _ in range(random.randint(cfg.min_rollout, cfg.max_rollout)):
            x = model(x, ids, mask)

        # RGBA MSE only where cells may change (whole canvas for unedited samples)
        se = ((x[:, :4] - target) ** 2 * mask).sum((1, 2, 3)) / (4 * mask.sum((1, 2, 3)))
        mse = se.mean()
        # penalise state values outside [-1, 1]; keeps long rollouts from blowing up
        overflow = (x - x.clamp(-1, 1)).abs().sum((1, 2, 3)).mean()
        loss = mse + overflow

        opt.zero_grad()
        loss.backward()
        for p in model.parameters():  # per-tensor gradient normalisation (Growing NCA)
            p.grad /= p.grad.norm() + 1e-8
        opt.step()
        sched.step()

        pool_x[idx], pool_ids[idx] = x.detach().cpu(), ids.cpu()

        if step % 100 == 0 or step == cfg.steps - 1:
            print(f"step {step:5d}  phase {phase}  mse {mse.item():.5f}  overflow {overflow.item():.4f}  "
                  f"lr {sched.get_last_lr()[0]:.1e}  {time.time() - t0:6.0f}s")
        if step % 1000 == 999 or step == cfg.steps - 1:
            torch.save({"cfg": asdict(cfg), "objects": names, "model": model.state_dict()}, ckpt_path)


def load(path):
    ckpt = torch.load(path, map_location="cpu")  # GPU-trained checkpoints also load on CPU-only machines
    cfg = Config(**ckpt["cfg"])
    names = ckpt["objects"]  # same ids as in training, even if the library file changes later
    lib = make_library(cfg.size, names)
    model = ConditionalNCA(cfg, len(names))
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg, lib, names


# ---------------------------------------------------------------------------
# 6. Visualisation
# ---------------------------------------------------------------------------

def to_rgb(rgba):
    """(4,H,W) premultiplied RGBA -> (H,W,3) image over a white background."""
    rgb, a = rgba[:3].clamp(0, 1), rgba[3:4].clamp(0, 1)
    return (1 - a + rgb).clamp(0, 1).permute(1, 2, 0).numpy()


def save_grid(rows, titles, path):
    import matplotlib.pyplot as plt  # only needed for preview figures

    fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=(2 * len(rows[0]), 2.2 * len(rows)), squeeze=False)
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            axes[r, c].imshow(img, interpolation="nearest")
            axes[r, c].axis("off")
    for c, title in enumerate(titles):
        axes[0, c].set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved {path}")


@torch.no_grad()
def demo(ckpt, out):
    """Grow object 0, mutate top -> object 1, bottom -> object 2, then heal the chimera.
    Top row: NCA state, bottom row: rule-B target T(p)."""
    model, cfg, lib, names = load(ckpt)
    S, steps = cfg.size, 2 * cfg.max_rollout  # roll out longer than in training
    x, ids = seed_state(cfg), torch.zeros(1, S, S, dtype=torch.long)
    cols = []

    def snapshot(title):
        cols.append((title, to_rgb(x[0, :4]), to_rgb(compose_target(lib, ids)[0])))

    for _ in range(steps):
        x = model(x, ids)
    snapshot("grown")

    edits = [(f"top -> {names[1]}", brush(S, 0.25 * S, 0.5 * S, 0.22 * S), 1),
             (f"bottom -> {names[2]}", brush(S, 0.82 * S, 0.5 * S, 0.18 * S), 2),
             ("heal left", brush(S, 0.55 * S, 0.25 * S, 0.18 * S), None)]
    for title, erase, new_id in edits:
        x1, ids1, m = apply_edit(x[0], ids[0], erase, lib, cfg.band, new_id)
        x, ids = x1[None], ids1[None]
        snapshot(f"erase: {title}")
        for _ in range(steps):
            x = model(x, ids, m[None])
        snapshot(title)

    save_grid([[c[1] for c in cols], [c[2] for c in cols]], [c[0] for c in cols], out)


# ---------------------------------------------------------------------------
# 7. CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Living Canvas")
    sub = ap.add_subparsers(dest="cmd", required=True)

    lib_help = "library file: Markdown list of sprite names, e.g. data/libraries/v1_three.md"
    fmt = argparse.ArgumentDefaultsHelpFormatter  # --help also prints every default value

    lib_p = sub.add_parser("library", help="save a preview of the object library", formatter_class=fmt)
    lib_p.add_argument("--library", required=True, help=lib_help)
    lib_p.add_argument("--size", type=int, default=Config.size, help="grid size the sprites are resized to")
    lib_p.add_argument("--out", default="library.png", help="output image")

    train_p = sub.add_parser("train", help="train the conditional NCA", formatter_class=fmt)
    train_p.add_argument("--library", required=True, help=lib_help)
    for f in fields(Config):  # one flag per Config field, e.g. batch_size -> --batch-size
        flag, text = "--" + f.name.replace("_", "-"), f.metadata["help"]
        if isinstance(f.default, bool):
            train_p.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default, help=text)
        else:
            train_p.add_argument(flag, type=type(f.default), default=f.default, help=text)
    train_p.add_argument("--out", default=RUNS_DIR,
                         help="parent folder; the checkpoint goes to <out>/<date>_<library>/nca.pt")

    demo_p = sub.add_parser("demo", help="run the grow / mutate / heal scenario", formatter_class=fmt)
    demo_p.add_argument("--ckpt", required=True, help="path to a checkpoint written by `train`")
    demo_p.add_argument("--out", default="demo.png", help="output image")

    args = ap.parse_args()
    if args.cmd == "library":
        names = read_library(args.library)
        save_grid([[to_rgb(o) for o in make_library(args.size, names)]], names, args.out)
    elif args.cmd == "train":
        train(Config(**{k: getattr(args, k) for k in asdict(Config())}), args.library, args.out)
    elif args.cmd == "demo":
        demo(args.ckpt, args.out)


if __name__ == "__main__":
    main()
