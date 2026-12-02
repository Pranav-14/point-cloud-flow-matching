"""A small shape classifier used only for evaluation ("did I get the shape I asked for?").

PointNet-style (Qi et al., CVPR 2017): the same small MLP runs on every point, then max- and
mean-pooling over points gives one vector per cloud, so the point order does not matter.
Each cloud is first centred and scaled to radius 1, so position and size cannot be used;
rotations are learned from the training augmentation.

It is trained once on real augmented clouds, saved, and then reused for every model, so all
models are judged by the same classifier. It must score about 100% on held-out real clouds.
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark_data import ShapeBank


def normalise(x):
    x = x - x.mean(dim=1, keepdim=True)
    return x / x.norm(dim=-1).amax(dim=1).clamp(min=1e-6).view(-1, 1, 1)


class ShapeClassifier(nn.Module):
    def __init__(self, n_classes, width=128):
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(3, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2 * width))
        self.head = nn.Sequential(nn.Linear(4 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, n_classes))

    def forward(self, x):
        x = normalise(x)
        feats = self.point_mlp(torch.cat([x, x.norm(dim=-1, keepdim=True)], dim=-1))  # (x, y, radius) per point
        return self.head(torch.cat([feats.amax(dim=1), feats.mean(dim=1)], dim=-1))


@torch.no_grad()
def predict(clf, x, batch=1024):
    return torch.cat([clf(x[i:i + batch]).argmax(-1) for i in range(0, len(x), batch)])


def train_classifier(bank, aug, steps=3000, batch=256, lr=1e-3, seed=0, device="cpu", log=print):
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed + 100)
    clf = ShapeClassifier(bank.n_classes).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(1, steps + 1):
        x, y = bank.batch(batch, g, **aug)
        loss = F.cross_entropy(clf(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0:
            log(f"  [classifier] step {step} loss {loss.item():.4f}")
    clf.eval()
    test_x, test_y = bank.fixed(256, seed=4321, augment=True, **aug)  # held-out real clouds
    acc = (predict(clf, test_x) == test_y).float().mean().item()
    return clf, acc


def get_classifier(path, names, n_points, aug, device, log=print):
    """Load the saved classifier, or train and save it if it does not exist yet."""
    path = Path(path)
    if path.exists():
        ck = torch.load(path, map_location=device)
        if ck["shapes"] == list(names) and ck["aug"] == {k: list(v) if isinstance(v, tuple) else v for k, v in aug.items()}:
            clf = ShapeClassifier(len(names)).to(device)
            clf.load_state_dict(ck["model"])
            return clf.eval(), ck["real_acc"]
        log(f"  [classifier] {path} was trained for other shapes/augmentation, retraining")
    log(f"  [classifier] training on real clouds -> {path}")
    bank = ShapeBank(names, n_points, device)
    clf, acc = train_classifier(bank, aug, device=device, log=log)
    log(f"  [classifier] accuracy on held-out real clouds: {acc:.4f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": clf.state_dict(), "shapes": list(names), "real_acc": acc,
                "aug": {k: list(v) if isinstance(v, tuple) else v for k, v in aug.items()}}, path)
    return clf, acc
