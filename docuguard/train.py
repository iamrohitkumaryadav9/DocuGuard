"""Training.

    python -m docuguard.train card              # finds the card's corners
    python -m docuguard.train layout            # finds text, photo and QR on the card
    python -m docuguard.train tamper --seed 0    # the tamper network
"""

from __future__ import annotations

import argparse
import json
import random
import time
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from . import attacks
from .capture import CORNERS, box_quad, capture, project, straighten
from .dataset import _finish, load_manifest, read_image
from .issuer import Record
from .nets import FIND_SIZE, LAYOUT_SIZE, SmallUNet, TamperNet, soft_argmax
from .render import render_card
from .templates import BY_NAME, CARD_H, CARD_W, SEEN, random_template
from .tiles import TILE_H, TILE_W, centres, cut, edit_mask


# --- training tiles in pairs ----------------------------------------------------
def make_pairs(index: int):
    """One card photo, edited in two complementary ways.

    Version A has a random half of its fields edited, version B has the other half. Both then go
    through exactly the same saving steps, so every field appears once edited and once untouched
    under identical conditions. The only thing left to learn is the edit itself.
    """
    cv2.setNumThreads(1)
    gid = 20_000_000 + index
    prng, rng = random.Random(gid), np.random.default_rng(gid)
    t = random_template(prng) if prng.random() < .4 else SEEN[index % len(SEEN)]
    card = render_card(t, Record.random(prng, t.nationality), prng)
    img, H = capture(card.image, rng)
    donor = attacks.make_donor(card, Record.random(prng, t.nationality), rng, prng)
    plan = {}
    for key in attacks.TEXT_KEYS:
        r = prng.random()
        if key in attacks.DIGIT_KEYS and r < .32:
            plan[key] = lambda im, k=key: attacks.digit_copy_move(im, H, card, rng, prng, k)
        elif key in attacks.DIGIT_KEYS and r < .60:
            plan[key] = lambda im, k=key: attacks.digit_edit(im, H, card, rng, prng, k)
        elif r < .82 or getattr(donor[0].record, key) == getattr(card.record, key):
            plan[key] = lambda im, k=key: attacks.field_retype(im, H, card, rng, prng, k)
        else:
            plan[key] = lambda im, k=key: attacks.field_splice(im, H, card, rng, prng, k, donor)
    face = attacks.photo_swap if prng.random() < .4 else attacks.photo_blend
    plan["photo"] = lambda im: face(im, H, card, rng, prng)
    names = list(plan)
    prng.shuffle(names)
    halves = [set(names[::2]), set(names[1::2])]
    quads = {k: project(box_quad(f.box), H) for k, f in card.fields.items()} | {"photo": project(box_quad(t.photo), H)}
    shift = {k: rng.uniform(-1, 1, 2) * [18, 9] for k in quads}
    finish_seed, tiles = int(rng.integers(1 << 40)), []
    for half in halves:
        im, edits = img, []
        for k in names:
            if k in half:
                im, e = plan[k](im)
                edits += e
        final, s = _finish(im, list(quads.values()), finish_seed)
        edits = [np.asarray(e) * s for e in edits]
        for k, q in quads.items():
            for c in centres(q * s, "photo" if k == "photo" else "text"):
                tile, x0, y0 = cut(final, c + shift[k])
                m = edit_mask(edits, x0, y0)
                area = int(m.sum())
                if (k in half) == (area > 60):      # drop tiles where only a neighbour's edit peeks in
                    tiles.append((tile.copy(), cv2.resize(m * 255, (TILE_W // 4, TILE_H // 4), interpolation=cv2.INTER_AREA),
                                  int(k in half)))
    return tiles


def pair_cache(root: Path, cards: int, workers=2):
    base = root / f"pairs_{cards}"
    if not base.with_suffix(".npy").exists():
        labels = []
        with open(base.with_suffix(".x"), "wb") as fx, open(base.with_suffix(".m"), "wb") as fm, \
                get_context("spawn").Pool(workers) as pool:
            for i, tiles in enumerate(pool.imap(make_pairs, range(cards), 8)):
                for x, m, y in tiles:
                    fx.write(np.ascontiguousarray(x).tobytes())
                    fm.write(m.tobytes())
                    labels.append(y)
                if (i + 1) % 1000 == 0:
                    print(f"{i + 1}/{cards} cards cut into tiles", flush=True)
        np.save(base.with_suffix(".npy"), np.array(labels, np.uint8))
    y = np.load(base.with_suffix(".npy"))
    return (np.memmap(base.with_suffix(".x"), np.uint8, "r", shape=(len(y), TILE_H, TILE_W, 3)),
            np.memmap(base.with_suffix(".m"), np.uint8, "r", shape=(len(y), TILE_H // 4, TILE_W // 4)), y)


def val_tiles(root: Path, split="val"):
    """Every tile of every validation photo, cut around the true field positions."""
    X, y, image, attack = [], [], [], []
    for i, r in enumerate(load_manifest(root, split)):
        img = read_image(root / r["file"])
        for kind, q in [("text", f["quad"]) for f in r["fields"].values()] + [("photo", r["photo"])]:
            for c in centres(q, kind):
                tile, x0, y0 = cut(img, c)
                X.append(tile.copy())
                y.append(int(edit_mask(r["edits"], x0, y0).sum() > 60))
                image.append(i)
                attack.append(r["attack"])
    return np.stack(X), np.array(y), np.array(image), np.array(attack)


# --- tamper network ---------------------------------------------------------
def score_tiles(net, X, bs=128):
    net.eval()
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
        return np.concatenate([net(torch.from_numpy(np.array(X[i:i + bs])).permute(0, 3, 1, 2))[0].float().numpy()
                               for i in range(0, len(X), bs)])


def train_tamper(root: Path, out: Path, seed=0, epochs=8, cards=3500, batch=64, residual=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, M, y = pair_cache(root, cards)
    VX, vy, vi, va = val_tiles(root)
    print(f"{len(y)} training tiles, {y.mean():.0%} edited", flush=True)
    net = TamperNet(residual).to(memory_format=torch.channels_last)
    steps = epochs * (len(y) // batch)
    decay = [p for p in net.parameters() if p.ndim > 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 1e-2},
                             {"params": [p for p in net.parameters() if p.ndim <= 1], "weight_decay": 0.}], 3e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps, pct_start=.1)
    best, history, t0 = 0, [], time.time()
    for ep in range(epochs):
        net.train()
        order, run = rng.permutation(len(y)), []
        for i in range(0, len(y) - batch + 1, batch):
            j = np.sort(order[i:i + batch])
            x = torch.from_numpy(X[j]).permute(0, 3, 1, 2).float()
            m = torch.from_numpy(M[j].astype(np.float32) / 255)[:, None]
            if rng.random() < .5:
                x, m = x.flip(3), m.flip(3)
            gain = torch.from_numpy(rng.uniform(.85, 1.15, (batch, 1, 1, 1)).astype(np.float32))
            x = (x * gain).clamp(0, 255).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cpu", torch.bfloat16):   # several times faster on recent CPUs
                s, lm = net(x)
            loss = F.binary_cross_entropy_with_logits(s.float(), torch.from_numpy(y[j].astype(np.float32))) \
                + F.binary_cross_entropy_with_logits(lm.float(), m, pos_weight=torch.tensor(4.))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sch.step()
            run.append(loss.item())
        v = score_tiles(net, VX)
        doc = np.full(vi.max() + 1, -99.)
        np.maximum.at(doc, vi, v)
        lab = np.zeros(len(doc), int)
        lab[vi[vy == 1]] = 1
        auc = roc_auc_score(lab, doc)
        by = {str(a): round(float(roc_auc_score(np.r_[np.zeros((vy == 0).sum()), np.ones(((va == a) & (vy == 1)).sum())],
                                           np.r_[v[vy == 0], v[(va == a) & (vy == 1)]])), 3) for a in sorted(set(va) - {"none"})}
        history.append({"epoch": ep, "loss": float(np.mean(run)), "val_card_auc": float(auc), "val_tile_auc_by_attack": by})
        print(f"epoch {ep} loss {np.mean(run):.3f} card AUC {auc:.4f} {by} {time.time() - t0:.0f}s", flush=True)
        if auc > best:
            best = auc
            torch.save(net.state_dict(), out)
    out.with_suffix(".json").write_text(json.dumps(history, indent=1))


# --- card finder and layout finder ---------------------------------------------
def layout_target(tpl, boxes: list) -> np.ndarray:
    """0 background, 1 field value, 2 photo, 3 QR, at half the input size."""
    w, h = LAYOUT_SIZE[0] // 2, LAYOUT_SIZE[1] // 2
    t = np.zeros((h, w), np.uint8)
    for box, c in [(tpl.photo, 2), (tpl.qr, 3)] + [(b, 1) for b in boxes]:
        x0, y0, x1, y1 = np.round(np.array(box) * [w / CARD_W, h / CARD_H, w / CARD_W, h / CARD_H]).astype(int)
        t[y0:y1 + 1, x0:x1 + 1] = c
    return t


def _random_layout(i):
    """One card with a one-off design: (small photo, corners, straightened card, layout map)."""
    cv2.setNumThreads(1)
    prng, rng = random.Random(5_000_000 + i), np.random.default_rng(5_000_000 + i)
    t = random_template(prng)
    card = render_card(t, Record.random(prng, prng.choice(SEEN).nationality), prng)
    img, H = capture(card.image, rng)
    corners = project(CORNERS, H)
    return (cv2.resize(img, FIND_SIZE, interpolation=cv2.INTER_AREA),
            (corners / [img.shape[1], img.shape[0]]).astype(np.float32),
            straighten(img, corners + rng.normal(0, 4, (4, 2)), LAYOUT_SIZE),
            layout_target(t, [f.box for f in card.fields.values()]))


def random_designs(count):
    """Teaches both finders about cards in general. Without it, the card finder memorised the
    eight training designs and lost the corners of unfamiliar ones."""
    # "spawn" matters: forking after PyTorch has started its threads can hang forever
    with get_context("spawn").Pool(2) as pool:
        out = pool.map(_random_layout, range(count), 16)
    print(f"{count} random designs ready", flush=True)
    return out


def train_card_finder(root: Path, models: Path, epochs=12, real=1200, random_count=3000):
    extra = random_designs(random_count)
    torch.manual_seed(0)
    data = []
    for split in ("train", "val"):
        A, C = ([e[k] for e in extra] if split == "train" else [] for k in (0, 1))
        for r in load_manifest(root, split)[:real]:
            img = read_image(root / r["file"])
            A.append(cv2.resize(img, FIND_SIZE, interpolation=cv2.INTER_AREA))
            C.append(np.array(r["corners"], np.float32) / [img.shape[1], img.shape[0]])
        data += [torch.from_numpy(np.stack(A)), torch.from_numpy(np.stack(C))]
    A, C, vA, vC = data
    net = SmallUNet(4)
    opt, bs = torch.optim.AdamW(net.parameters(), 3e-3), 32
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (len(A) // bs))
    for ep in range(epochs):
        net.train()
        for j in torch.randperm(len(A))[:len(A) // bs * bs].view(-1, bs):
            x = A[j].permute(0, 3, 1, 2).float()
            x = (x * (torch.rand(bs, 3, 1, 1) * .5 + .75)).clamp(0, 255)
            xy, _ = soft_argmax(net(x))
            loss = F.smooth_l1_loss(xy, C[j].float(), beta=.01) * 10
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        net.eval()
        with torch.inference_mode():
            xy = torch.cat([soft_argmax(net(vA[i:i + 32].permute(0, 3, 1, 2)))[0] for i in range(0, len(vA), 32)])
            err = ((xy - vC.float()) * torch.tensor([1280., 960.])).norm(dim=-1)
        print(f"corners epoch {ep}: median error {err.median():.1f} px, 99% {err.quantile(.99):.1f} px", flush=True)
    torch.save(net.state_dict(), models / "card_finder.pt")


def train_layout_finder(root: Path, models: Path, epochs=5, real=1000, random_count=2400):
    extra = [e[2:] for e in random_designs(random_count)]
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    data = []
    for split, more in (("train", extra), ("val", [])):
        pairs = list(more)
        for r in load_manifest(root, split)[:real]:
            corners = np.array(r["corners"], np.float32) + rng.normal(0, 4, (4, 2))
            pairs.append((straighten(read_image(root / r["file"]), corners, LAYOUT_SIZE),
                          layout_target(BY_NAME[r["template"]], [f["box"] for f in r["fields"].values()])))
        data += [torch.from_numpy(np.stack(z)) for z in zip(*pairs)]
    B, T, vB, vT = data
    net = SmallUNet(4, 12)
    bs = 16
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (len(B) // bs))
    for ep in range(epochs):
        net.train()
        for j in torch.randperm(len(B))[:len(B) // bs * bs].view(-1, bs):
            x = B[j].permute(0, 3, 1, 2).float()
            # shuffled colour channels and random shifts push it to learn shapes, not card colours
            x = x[:, torch.randperm(3)] * (torch.rand(bs, 3, 1, 1) * .5 + .75)
            dy, dx = int(rng.integers(-30, 31)) * 2, int(rng.integers(-50, 51)) * 2
            x, t = torch.roll(x, (dy, dx), (2, 3)), torch.roll(T[j].long(), (dy // 2, dx // 2), (1, 2))
            loss = F.cross_entropy(net(x.clamp(0, 255)), t, weight=torch.tensor([1., 3., 1., 1.]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        net.eval()
        with torch.inference_mode():
            pr = torch.cat([net(vB[i:i + 32].permute(0, 3, 1, 2)).argmax(1) for i in range(0, len(vB), 32)])
        iou = [float(((pr == c) & (vT == c)).sum() / ((pr == c) | (vT == c)).sum()) for c in (1, 2, 3)]
        print(f"layout epoch {ep}: IoU text {iou[0]:.3f} photo {iou[1]:.3f} QR {iou[2]:.3f}", flush=True)
    torch.save(net.state_dict(), models / "layout_finder.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["card", "layout", "tamper"])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--cards", type=int, default=3500, help="card photos to cut training tiles from")
    ap.add_argument("--no-residual", action="store_true", help="ablation: RGB only")
    a = ap.parse_args()
    a.models.mkdir(exist_ok=True)
    if a.what == "card":
        train_card_finder(a.data, a.models, a.epochs or 12)
    elif a.what == "layout":
        train_layout_finder(a.data, a.models, a.epochs or 5)
    else:
        tag = f"tamper_seed{a.seed}" + ("_rgb" if a.no_residual else "")
        train_tamper(a.data, a.models / f"{tag}.pt", a.seed, a.epochs or 8, a.cards, residual=not a.no_residual)
