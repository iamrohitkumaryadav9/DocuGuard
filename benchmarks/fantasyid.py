"""Test on FantasyID, a public dataset we did not make (Korshunov et al., IJCB 2025).

    wget https://zenodo.org/records/17063366/files/FantasyID.tgz && tar xzf FantasyID.tgz
    python benchmarks/fantasyid.py --root FantasyID --mode zero-shot
    python benchmarks/fantasyid.py --root FantasyID --mode finetune      # needs a GPU, for example Kaggle

It reads train.csv and test.csv (columns: path, is_attack, attack_type). The test file is used
once, at the end. The threshold comes from validation cards that the network was not trained on.
FantasyID has no DocuGuard QR code, so only the pixel network is tested here.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from docuguard.dataset import read_image  # noqa: E402
from docuguard.metrics import summary, threshold_at_bpcer  # noqa: E402
from docuguard.nets import TamperNet  # noqa: E402
from docuguard.tiles import TILE_H, TILE_W  # noqa: E402


def card_id(path: str) -> str:
    """The same card is photographed by several devices and forged as name-d1 / name-d2."""
    return re.sub(r"-d\d+$", "", Path(path).stem)


def load(root: Path):
    train, test = (pd.read_csv(root / f"{s}.csv") for s in ("train", "test"))
    for d in (train, test):
        d["card"] = d["path"].map(card_id)
        d["is_attack"] = d["is_attack"].astype(int)
        d["attack_type"] = d["attack_type"].fillna("none").astype(str)
    cards = np.array(sorted(train["card"].unique()))
    np.random.default_rng(0).shuffle(cards)
    val = set(cards[:max(1, len(cards) // 5)])
    is_val = train["card"].isin(val)
    shared = set(train["card"]) & set(test["card"])
    if shared:
        print(f"warning: {len(shared)} card names appear in both train.csv and test.csv")
    return train[~is_val].reset_index(drop=True), train[is_val].reset_index(drop=True), test


def grid(img, overlap=.25):
    """Tiles covering the whole picture at full resolution."""
    H, W = img.shape[:2]
    if H < TILE_H or W < TILE_W:
        img = np.pad(img, ((0, max(0, TILE_H - H)), (0, max(0, TILE_W - W)), (0, 0)), mode="reflect")
        H, W = img.shape[:2]
    ys = np.linspace(0, H - TILE_H, max(1, int(np.ceil((H - TILE_H) / (TILE_H * (1 - overlap)))) + 1)).astype(int)
    xs = np.linspace(0, W - TILE_W, max(1, int(np.ceil((W - TILE_W) / (TILE_W * (1 - overlap)))) + 1)).astype(int)
    return np.stack([img[y:y + TILE_H, x:x + TILE_W] for y in ys for x in xs])


def pool(logits, k=3):
    """Picture score: the mean of its most suspicious tiles."""
    return logits.topk(min(k, len(logits))).values.mean()


def predict(net, root, rows, device, bs=128):
    net.eval()
    out = []
    with torch.inference_mode():
        for p in rows["path"]:
            t = torch.from_numpy(grid(read_image(root / p)).transpose(0, 3, 1, 2).copy())
            s = torch.cat([net(t[i:i + bs].to(device))[0] for i in range(0, len(t), bs)])
            out.append(float(pool(s)))
    return np.array(out)


def finetune(net, root, train, val, device, epochs, tiles_per_image=24, images=4, seed=0):
    """Only picture-level labels exist, so the most suspicious tiles of each picture carry the loss."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    y = train["is_attack"].to_numpy()
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-3)
    best, state = -1., None
    for ep in range(epochs):
        net.train()
        n = max((y == 1).sum(), (y == 0).sum())
        order = np.stack([rng.permutation(np.resize(np.flatnonzero(y == c), n)) for c in (0, 1)], 1).ravel()
        losses = []
        for i in range(0, len(order) - images + 1, images):
            tiles, sizes, lab = [], [], []
            for j in order[i:i + images]:
                t = grid(read_image(root / train["path"][j]))
                t = t[rng.permutation(len(t))[:tiles_per_image]]
                tiles.append(t[:, :, ::-1] if rng.random() < .5 else t)
                sizes.append(len(t))
                lab.append(float(y[j]))
            x = torch.from_numpy(np.concatenate(tiles).transpose(0, 3, 1, 2).copy()).to(device)
            s = torch.stack([pool(p) for p in net(x)[0].split(sizes)])
            loss = F.binary_cross_entropy_with_logits(s, torch.tensor(lab, device=device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        auc = roc_auc_score(val["is_attack"], predict(net, root, val, device))
        print(f"epoch {ep}: loss {np.mean(losses):.3f}, validation AUC {auc:.4f}", flush=True)
        if auc > best:
            best, state = auc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return net


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--mode", choices=["zero-shot", "finetune"], default="zero-shot")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--weights", type=Path, default=ROOT / "models/tamper_seed0.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val, test = load(a.root)
    print(f"{len(train)} train, {len(val)} validation, {len(test)} test pictures on {device}")
    net = TamperNet()
    net.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True))
    net.to(device)
    if a.mode == "finetune":
        finetune(net, a.root, train, val, device, a.epochs)
    v = predict(net, a.root, val, device)
    t = threshold_at_bpcer(v[val["is_attack"].to_numpy() == 0], .10)    # the dataset paper also uses 10%
    s, y = predict(net, a.root, test, device), test["is_attack"].to_numpy()
    rep = summary(s[y == 0], s[y == 1], test["attack_type"].to_numpy()[y == 1], t, boot=0)
    rep["mode"], rep["threshold_rule"] = a.mode, "10% BPCER on validation cards"
    print(json.dumps(rep, indent=1))
    a.out.mkdir(exist_ok=True)
    (a.out / f"fantasyid_{a.mode}.json").write_text(json.dumps(rep, indent=1))
    if a.mode == "finetune":
        torch.save(net.cpu().state_dict(), a.out / "tamper_fantasyid.pt")
    return rep


if __name__ == "__main__":
    main()
