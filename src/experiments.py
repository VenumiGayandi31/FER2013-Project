"""
src/experiments.py - Task 2: Model Improvement and Ablation Study
=================================================================

Shared pipeline used by notebooks 03-07. It reproduces the Task 1 baseline
(notebooks/02_baseline_cnn.ipynb, src/model.py, src/dataset.py) exactly:

  * same dataset folders (train/train, test/test) and preprocessing
    (Grayscale -> ToTensor -> Normalize(0.5, 0.5))
  * same 80/20 train/validation split: random_split of the train folder with
    torch.Generator().manual_seed(42)  ->  22,967 train / 5,742 validation
  * same BaselineCNN (2 conv layers 32/64, FC 128), Adam lr=0.001, batch 64,
    20 epochs, cross-entropy, best epoch chosen by validation accuracy

Every experiment = the baseline + ONE change (dropout, batch norm, weight
decay or data augmentation). Everything else stays identical, so each
comparison is controlled. The test set is only used once, in notebook 07,
on the finally selected model.
"""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Configuration (identical for every experiment)
# ---------------------------------------------------------------------------
CONFIG = {                   # = Task 1 baseline settings (02_baseline_cnn.ipynb)
    "img_size": 48,          # FER2013 images are 48x48 grayscale
    "batch_size": 64,
    "epochs": 20,            # same training budget for every experiment
    "lr": 1e-3,              # Adam learning rate
    "train_frac": 0.8,       # 80% train / 20% validation, as in Task 1
    "split_seed": 42,        # same seed as Task 1 -> identical validation images
    "num_workers": 0 if os.name == "nt" else 2,   # 0 is safest in Jupyter on Windows
}
NORM_MEAN, NORM_STD = 0.5, 0.5     # Normalize((0.5,), (0.5,)) -> pixels in [-1, 1]

# Output folders (relative to the project root)
RESULTS_DIR = "results/task2"            # one JSON per experiment
FIG_DIR = "results/task2/figures"        # tables (.csv) and graphs (.png) for the report
CKPT_DIR = "models/task2"                # weights of every run (*.pt is git-ignored)
FINAL_DIR = "models/final_model"         # selected model, handed over to Task 3

# Metric used to pick the best epoch inside a run AND the best model overall.
# Validation accuracy, as in Task 1. Macro precision/recall/F1 are reported too.
SELECTION_METRIC = "val_acc"

# ---------------------------------------------------------------------------
# 2. Experiment registry
#    BASE = the baseline. Every experiment is BASE + a small override, so it is
#    always clear exactly what changed.
# ---------------------------------------------------------------------------
BASE = {
    "model_kwargs": {"conv_dropout": 0.0, "fc_dropout": 0.0,
                     "batch_norm": False, "fc_batch_norm": False},
    "aug": "none",
    "weight_decay": 0.0,
}

EXPERIMENTS = {
    "baseline": {},

    # --- Strategy 1: Dropout -------------------------------------------------
    "dropout_fc0.5":          {"model_kwargs": {"fc_dropout": 0.5}},
    "dropout_conv0.25_fc0.5": {"model_kwargs": {"conv_dropout": 0.25, "fc_dropout": 0.5}},
    "dropout_conv0.4_fc0.6":  {"model_kwargs": {"conv_dropout": 0.4, "fc_dropout": 0.6}},

    # --- Strategy 2: Batch normalisation ------------------------------------
    "bn_conv":                {"model_kwargs": {"batch_norm": True}},
    "bn_conv_fc":             {"model_kwargs": {"batch_norm": True, "fc_batch_norm": True}},

    # --- Strategy 3: Weight decay (decoupled, AdamW) ------------------------
    "wd_0.01":                {"weight_decay": 0.01},
    "wd_0.05":                {"weight_decay": 0.05},
    "wd_0.1":                 {"weight_decay": 0.1},

    # --- Strategy 4: Data augmentation (training set only) ------------------
    "aug_flip":               {"aug": "flip"},
    "aug_affine":             {"aug": "affine"},
    "aug_strong":             {"aug": "strong"},
}

STRATEGY_GROUPS = {
    "Dropout":           ["dropout_fc0.5", "dropout_conv0.25_fc0.5", "dropout_conv0.4_fc0.6"],
    "Batch Norm":        ["bn_conv", "bn_conv_fc"],
    "Weight Decay":      ["wd_0.01", "wd_0.05", "wd_0.1"],
    "Data Augmentation": ["aug_flip", "aug_affine", "aug_strong"],
}

# Which settings belong to which strategy (used to build the combined model
# and the leave-one-out ablation in notebook 05).
GROUP_KEYS = {
    "Dropout":           {"model_kwargs": ["conv_dropout", "fc_dropout"]},
    "Batch Norm":        {"model_kwargs": ["batch_norm", "fc_batch_norm"]},
    "Weight Decay":      {"weight_decay": None},
    "Data Augmentation": {"aug": None},
}


def resolve_experiment(override):
    """Return a full experiment spec = BASE with `override` applied."""
    spec = {"model_kwargs": dict(BASE["model_kwargs"]),
            "aug": BASE["aug"], "weight_decay": BASE["weight_decay"]}
    spec["model_kwargs"].update(override.get("model_kwargs", {}))
    for k in ("aug", "weight_decay"):
        if k in override:
            spec[k] = override[k]
    return spec


def merge_groups(chosen, exclude=None):
    """Combine the chosen variant of each strategy into one spec.

    chosen  : dict  group name -> experiment name (e.g. {"Dropout": "dropout_fc0.5", ...})
    exclude : group name to leave OUT (revert to baseline) -> leave-one-out ablation
    """
    override = {"model_kwargs": {}}
    for group, exp_name in chosen.items():
        if group == exclude or exp_name is None:
            continue
        spec = resolve_experiment(EXPERIMENTS[exp_name])
        for field, keys in GROUP_KEYS[group].items():
            if field == "model_kwargs":
                for k in keys:
                    override["model_kwargs"][k] = spec["model_kwargs"][k]
            else:
                override[field] = spec[field]
    return override


# ---------------------------------------------------------------------------
# 3. Reproducibility / device
# ---------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 4. Data
# ---------------------------------------------------------------------------
def find_split_dirs(dataset_path):
    """The DLE download has train/train and test/test (as used in Task 1).
    A plain train/ and test/ layout also works."""
    root = Path(dataset_path)
    out = []
    for split in ("train", "test"):
        nested = root / split / split
        out.append(nested if nested.is_dir() else root / split)
        if not out[-1].is_dir():
            raise FileNotFoundError(f"{split} folder not found under {root}")
    return out


def _load_folder(folder, img_size):
    """Load images in EXACTLY the order torchvision's ImageFolder uses, so the
    indices of Task 1's random_split refer to the same images."""
    from torchvision import datasets
    ds = datasets.ImageFolder(str(folder))          # only used to list files in order
    X = np.empty((len(ds.samples), img_size, img_size), dtype=np.uint8)
    for i, (path, _) in enumerate(ds.samples):
        img = Image.open(path).convert("L")         # = transforms.Grayscale(1)
        if img.size != (img_size, img_size):
            img = img.resize((img_size, img_size), Image.BILINEAR)
        X[i] = np.asarray(img, dtype=np.uint8)
    y = np.asarray(ds.targets, dtype=np.int64)
    return X, y, list(ds.classes)


def load_fer2013(dataset_path, cache_dir="cache", img_size=48):
    """Decode all images once and cache them as a compressed .npz, so later
    notebooks load the whole dataset in a few seconds."""
    cache = Path(cache_dir) / f"fer2013_{img_size}px.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        return (d["X_train"], d["y_train"], d["X_test"], d["y_test"],
                [str(c) for c in d["classes"]])
    train_dir, test_dir = find_split_dirs(dataset_path)
    print(f"Decoding images from {train_dir} and {test_dir} (first run only)...")
    X_tr, y_tr, classes = _load_folder(train_dir, img_size)
    X_te, y_te, classes_te = _load_folder(test_dir, img_size)
    if classes != classes_te:
        raise ValueError(f"Class folders differ: {classes} vs {classes_te}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X_train=X_tr, y_train=y_tr, X_test=X_te,
                        y_test=y_te, classes=np.array(classes))
    print(f"Cached to {cache}")
    return X_tr, y_tr, X_te, y_te, classes


def task1_split_indices(n, cfg=CONFIG):
    """Re-create Task 1's split. torch.utils.data.random_split(ds, [a, b],
    generator=Generator().manual_seed(42)) takes randperm(n) with that
    generator: the first a indices are training, the rest validation."""
    train_size = int(cfg["train_frac"] * n)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(cfg["split_seed"])).numpy()
    return perm[:train_size], perm[train_size:]


def prepare_data(dataset_path, cache_dir="cache", include_test=False, cfg=CONFIG,
                 split_file="results/task2/split_indices.json"):
    """Return a dict with train / validation arrays (and test only if asked).

    Validation = the same 20% of the TRAIN folder that Task 1 used, so all
    Task 2 experiments and the Task 1 baseline are scored on the same images.
    The TEST folder is kept out of model development.
    """
    X_tr, y_tr, X_te, y_te, classes = load_fer2013(dataset_path, cache_dir, cfg["img_size"])
    tr_idx, va_idx = task1_split_indices(len(y_tr), cfg)
    if split_file:
        Path(split_file).parent.mkdir(parents=True, exist_ok=True)
        with open(split_file, "w") as f:
            json.dump({"train_idx": tr_idx.tolist(), "val_idx": va_idx.tolist(),
                       "classes": classes}, f)
    data = {"X_train": X_tr[tr_idx], "y_train": y_tr[tr_idx],
            "X_val": X_tr[va_idx], "y_val": y_tr[va_idx], "classes": classes}
    if include_test:
        data["X_test"], data["y_test"] = X_te, y_te
    return data


def class_distribution(data):
    import pandas as pd
    rows = {}
    for split in ("train", "val", "test"):
        key = f"y_{split}"
        if key in data:
            rows[split] = np.bincount(data[key], minlength=len(data["classes"]))
    df = pd.DataFrame(rows, index=data["classes"])
    for c in list(df.columns):
        df[f"{c} %"] = (100 * df[c] / df[c].sum()).round(1)
    return df


def get_train_transform(aug="none"):
    """Augmentations are applied to TRAINING images only (on the fly).

    none   : no augmentation (baseline)
    flip   : random horizontal flip (faces are roughly left/right symmetric)
    affine : flip + small rotation (+/-10 deg), shift (10%), zoom (0.9-1.1)
    strong : affine + random erasing (simulates occlusion: hands, glasses)
    """
    if aug not in ("none", "flip", "affine", "strong"):
        raise ValueError(f"Unknown augmentation '{aug}'")
    ops = []
    if aug in ("flip", "affine", "strong"):
        ops.append(T.RandomHorizontalFlip(p=0.5))
    if aug in ("affine", "strong"):
        ops.append(T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)))
    ops.append(T.Normalize([NORM_MEAN], [NORM_STD]))
    if aug == "strong":
        ops.append(T.RandomErasing(p=0.5, scale=(0.02, 0.15), value=0))
    return T.Compose(ops)


def get_eval_transform():
    return T.Normalize([NORM_MEAN], [NORM_STD])


class FERDataset(Dataset):
    """In-memory FER2013 dataset. Images stored as uint8 (N,1,48,48)."""

    def __init__(self, X, y, transform=None):
        self.X = torch.from_numpy(np.ascontiguousarray(X)).unsqueeze(1)
        self.y = torch.from_numpy(np.ascontiguousarray(y))
        self.transform = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i].float().div_(255.0)        # -> [0,1] float tensor
        if self.transform is not None:
            x = self.transform(x)
        return x, self.y[i]


def build_loaders(data, aug="none", cfg=CONFIG, seed=42):
    g = torch.Generator()
    g.manual_seed(seed)
    nw = cfg["num_workers"]
    train_ds = FERDataset(data["X_train"], data["y_train"], get_train_transform(aug))
    val_ds = FERDataset(data["X_val"], data["y_val"], get_eval_transform())
    # clean (un-augmented) copy of the training set, used to measure the
    # true train-vs-validation generalisation gap
    train_eval_ds = FERDataset(data["X_train"], data["y_train"], get_eval_transform())
    kw = dict(num_workers=nw, pin_memory=torch.cuda.is_available(),
              persistent_workers=nw > 0)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              generator=g, **kw)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, **kw)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=256, shuffle=False, **kw)
    return train_loader, val_loader, train_eval_loader


# ---------------------------------------------------------------------------
# 5. Model
# ---------------------------------------------------------------------------
class FERCNN(nn.Module):
    """Configurable version of Task 1's BaselineCNN (src/model.py).

    With default arguments it is IDENTICAL to BaselineCNN, layer for layer:

        Conv3x3(1->32)-ReLU-MaxPool -> Conv3x3(32->64)-ReLU-MaxPool
        Flatten(64*12*12 = 9216) -> FC(128) -> ReLU -> FC(7)

    (same parameter names too, so models/baseline_cnn.pth loads into it).

    Switches used by the experiments:
        conv_dropout  : Dropout after each conv block (0 = off)
        fc_dropout    : Dropout before the final classifier (0 = off)
        batch_norm    : BatchNorm2d after every conv layer
        fc_batch_norm : BatchNorm1d after the hidden FC layer
    """

    def __init__(self, num_classes=7, channels=(32, 64), fc_units=128,
                 conv_dropout=0.0, fc_dropout=0.0, batch_norm=False,
                 fc_batch_norm=False, img_size=48):
        super().__init__()
        layers, in_ch = [], 1
        for out_ch in channels:
            layers.append(nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=not batch_norm))
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU())
            in_ch = out_ch
            layers.append(nn.MaxPool2d(2))
            if conv_dropout > 0:
                layers.append(nn.Dropout(conv_dropout))
        self.features = nn.Sequential(*layers)

        spatial = img_size // (2 ** len(channels))
        head = [nn.Flatten(),
                nn.Linear(in_ch * spatial * spatial, fc_units, bias=not fc_batch_norm)]
        if fc_batch_norm:
            head.append(nn.BatchNorm1d(fc_units))
        head.append(nn.ReLU())
        if fc_dropout > 0:
            head.append(nn.Dropout(fc_dropout))
        head.append(nn.Linear(fc_units, num_classes))
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        return self.classifier(self.features(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# 6. Training and evaluation
# ---------------------------------------------------------------------------
def _make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):           # older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def predict(model, loader, device, criterion=None):
    """Return (probabilities, predicted labels, true labels, mean loss)."""
    model.eval()
    probs, ys, total_loss, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x).float()
        if criterion is not None:
            total_loss += criterion(logits, y).item() * y.size(0)
        n += y.size(0)
        probs.append(torch.softmax(logits, 1).cpu())
        ys.append(y.cpu())
    probs = torch.cat(probs).numpy()
    return probs, probs.argmax(1), torch.cat(ys).numpy(), total_loss / max(n, 1)


def compute_metrics(y_true, y_pred, classes):
    labels = list(range(len(classes)))
    p_m, r_m, f_m, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    p_c, r_c, f_c, s_c = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p_m), "macro_recall": float(r_m), "macro_f1": float(f_m),
        "weighted_precision": float(p_w), "weighted_recall": float(r_w), "weighted_f1": float(f_w),
        "per_class": {c: {"precision": float(p_c[i]), "recall": float(r_c[i]),
                          "f1": float(f_c[i]), "support": int(s_c[i])}
                      for i, c in enumerate(classes)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def train_model(model, train_loader, val_loader, device, classes, epochs, lr,
                weight_decay=0.0, verbose=True):
    """Train with AdamW + cross-entropy. Keeps the weights of the epoch with
    the best validation SELECTION_METRIC (same rule for every experiment).

    Note: AdamW with weight_decay=0 is mathematically identical to Adam, so
    the baseline is a plain Adam model; only the weight-decay experiment
    turns decay on.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    use_amp = device.type == "cuda"
    scaler = _make_scaler(use_amp)

    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc",
                            "val_macro_f1", "epoch_time")}
    best_score, best_epoch, best_state = -1.0, 0, None
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            run_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)

        _, vp, vy, vloss = predict(model, val_loader, device, criterion)
        vm = compute_metrics(vy, vp, classes)
        hist["train_loss"].append(run_loss / n)
        hist["train_acc"].append(correct / n)
        hist["val_loss"].append(vloss)
        hist["val_acc"].append(vm["accuracy"])
        hist["val_macro_f1"].append(vm["macro_f1"])
        hist["epoch_time"].append(time.time() - t0)

        score = hist[SELECTION_METRIC][-1]
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"  ep {epoch:2d}/{epochs} | train loss {hist['train_loss'][-1]:.4f} "
                  f"acc {hist['train_acc'][-1]:.4f} | val loss {vloss:.4f} "
                  f"acc {vm['accuracy']:.4f} F1 {vm['macro_f1']:.4f} | "
                  f"{hist['epoch_time'][-1]:.1f}s{'  *' if best_epoch == epoch else ''}")

    model.load_state_dict(best_state)
    return hist, best_epoch, time.time() - t_start


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def run_experiment(name, data, override=None, seeds=(42,), cfg=CONFIG,
                   device=None, results_dir=RESULTS_DIR, ckpt_dir=CKPT_DIR,
                   overwrite=False, verbose=True):
    """Train + evaluate one configuration (optionally over several seeds).

    Results are written to results/task2/<name>.json and weights to
    models/task2/<name>_seed<seed>.pt. If the JSON already exists the run is
    skipped (handy when Colab disconnects) unless overwrite=True.
    """
    results_dir, ckpt_dir = Path(results_dir), Path(ckpt_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"{name}.json"
    if out.exists() and not overwrite:
        print(f"[{name}] already done - loading {out} (pass overwrite=True to retrain)")
        return load_result(name, results_dir)

    if override is None:
        override = EXPERIMENTS[name]
    spec = resolve_experiment(override)
    device = device or get_device()
    classes = data["classes"]
    print(f"\n=== {name} ===\n    spec: {spec}")

    runs = []
    for seed in seeds:
        set_seed(seed)
        model = FERCNN(num_classes=len(classes), img_size=cfg["img_size"], **spec["model_kwargs"])
        tl, vl, tel = build_loaders(data, spec["aug"], cfg, seed)
        hist, best_epoch, train_time = train_model(
            model, tl, vl, device, classes, cfg["epochs"], cfg["lr"],
            spec["weight_decay"], verbose)

        _, vp, vy, _ = predict(model, vl, device)
        val_m = compute_metrics(vy, vp, classes)
        _, tp, ty, _ = predict(model, tel, device)
        train_acc_clean = float(accuracy_score(ty, tp))

        ckpt = ckpt_dir / f"{name}_seed{seed}.pt"
        torch.save(model.state_dict(), ckpt)
        runs.append({
            "seed": seed, "best_epoch": best_epoch, "train_time_s": train_time,
            "history": hist, "val_metrics": val_m,
            "train_acc_clean": train_acc_clean,
            "gen_gap": train_acc_clean - val_m["accuracy"],
            "checkpoint": str(ckpt),
        })
        print(f"    seed {seed}: best epoch {best_epoch} | val acc {val_m['accuracy']:.4f} | "
              f"macro F1 {val_m['macro_f1']:.4f} | train(clean) acc {train_acc_clean:.4f} | "
              f"gap {train_acc_clean - val_m['accuracy']:+.4f}")

    def agg(fn):
        v = np.array([fn(r) for r in runs], dtype=float)
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}

    summary = {
        "name": name, "spec": spec, "config": cfg, "seeds": list(seeds),
        "selection_metric": SELECTION_METRIC,
        "params": count_params(FERCNN(num_classes=len(classes), img_size=cfg["img_size"],
                                      **spec["model_kwargs"])),
        "classes": classes,
        "val_acc": agg(lambda r: r["val_metrics"]["accuracy"]),
        "val_macro_precision": agg(lambda r: r["val_metrics"]["macro_precision"]),
        "val_macro_recall": agg(lambda r: r["val_metrics"]["macro_recall"]),
        "val_macro_f1": agg(lambda r: r["val_metrics"]["macro_f1"]),
        "val_weighted_f1": agg(lambda r: r["val_metrics"]["weighted_f1"]),
        "train_acc_clean": agg(lambda r: r["train_acc_clean"]),
        "gen_gap": agg(lambda r: r["gen_gap"]),
        "best_epoch": agg(lambda r: r["best_epoch"]),
        "train_time_s": agg(lambda r: r["train_time_s"]),
        "per_class_recall": {c: agg(lambda r, c=c: r["val_metrics"]["per_class"][c]["recall"])["mean"]
                             for c in classes},
        "runs": runs,
    }
    with open(out, "w") as f:
        json.dump(_jsonable(summary), f, indent=1)
    print(f"    saved -> {out}")
    return summary


def load_result(name, results_dir=RESULTS_DIR):
    with open(Path(results_dir) / f"{name}.json") as f:
        return json.load(f)


def available_results(results_dir=RESULTS_DIR):
    return sorted(p.stem for p in Path(results_dir).glob("*.json") if p.stem != "split_indices")


# ---------------------------------------------------------------------------
# 7. Tables and plots
# ---------------------------------------------------------------------------
def comparison_table(names, results_dir=RESULTS_DIR, baseline="baseline"):
    """One row per experiment, metrics on the shared validation set."""
    import pandas as pd
    base = load_result(baseline, results_dir) if (Path(results_dir) / f"{baseline}.json").exists() else None
    rows = []
    for n in names:
        r = load_result(n, results_dir)
        multi = len(r["seeds"]) > 1
        row = {
            "Experiment": n,
            "Val Acc": r["val_acc"]["mean"],
            "Macro Precision": r["val_macro_precision"]["mean"],
            "Macro Recall": r["val_macro_recall"]["mean"],
            "Macro F1": r["val_macro_f1"]["mean"],
            "Train Acc (clean)": r["train_acc_clean"]["mean"],
            "Gen. Gap": r["gen_gap"]["mean"],
            "Best Epoch": r["best_epoch"]["mean"],
            "Params": r["params"],
            "Time (min)": r["train_time_s"]["mean"] / 60,
        }
        if multi:
            row["Val Acc std"] = r["val_acc"]["std"]
            row["Macro F1 std"] = r["val_macro_f1"]["std"]
        if base is not None:
            row["Δ Acc vs base"] = r["val_acc"]["mean"] - base["val_acc"]["mean"]
            row["Δ F1 vs base"] = r["val_macro_f1"]["mean"] - base["val_macro_f1"]["mean"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("Experiment")


def style_table(df):
    fmt = {c: "{:.4f}" for c in df.columns if c not in ("Params", "Best Epoch", "Time (min)")}
    fmt.update({"Params": "{:,}", "Best Epoch": "{:.1f}", "Time (min)": "{:.1f}"})
    for c in ("Δ Acc vs base", "Δ F1 vs base", "Gen. Gap"):
        if c in df.columns:
            fmt[c] = "{:+.4f}"
    sty = df.style.format(fmt)
    for c in ("Val Acc", "Macro F1"):
        if c in df.columns:
            sty = sty.highlight_max(subset=[c], color="#c6efce")
    return sty


def plot_history(names, results_dir=RESULTS_DIR, save=None):
    """Train vs validation loss/accuracy curves (first seed of each run)."""
    names = [names] if isinstance(names, str) else names
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    for n in names:
        h = load_result(n, results_dir)["runs"][0]["history"]
        ep = range(1, len(h["val_acc"]) + 1)
        line, = axes[0].plot(ep, h["val_loss"], label=f"{n} (val)")
        axes[0].plot(ep, h["train_loss"], "--", color=line.get_color(), alpha=0.6)
        axes[1].plot(ep, h["val_acc"], color=line.get_color(), label=f"{n} (val)")
        axes[1].plot(ep, h["train_acc"], "--", color=line.get_color(), alpha=0.6)
        axes[2].plot(ep, h["val_macro_f1"], color=line.get_color(), label=n)
    axes[0].set_title("Loss (solid = validation, dashed = train)")
    axes[1].set_title("Accuracy (solid = validation, dashed = train)")
    axes[2].set_title("Validation macro-F1")
    for a in axes:
        a.set_xlabel("Epoch")
        a.grid(alpha=0.3)
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()


def plot_metric_bars(names, results_dir=RESULTS_DIR, save=None,
                     metrics=("val_acc", "val_macro_precision", "val_macro_recall", "val_macro_f1")):
    labels = {"val_acc": "Accuracy", "val_macro_precision": "Macro precision",
              "val_macro_recall": "Macro recall", "val_macro_f1": "Macro F1"}
    res = [load_result(n, results_dir) for n in names]
    x = np.arange(len(names))
    w = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(names)), 4.5))
    for i, m in enumerate(metrics):
        means = [r[m]["mean"] for r in res]
        stds = [r[m]["std"] for r in res]
        ax.bar(x + (i - (len(metrics) - 1) / 2) * w, means, w, yerr=stds if any(stds) else None,
               label=labels[m], capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    lo = min(r[m]["mean"] for r in res for m in metrics)
    ax.set_ylim(max(0, lo - 0.08), None)
    ax.set_ylabel("Validation score")
    ax.legend(ncol=len(metrics), fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()


def plot_gap(names, results_dir=RESULTS_DIR, save=None):
    """Clean train accuracy vs validation accuracy -> overfitting indicator."""
    res = [load_result(n, results_dir) for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(8, 1.2 * len(names)), 4))
    ax.bar(x - 0.2, [r["train_acc_clean"]["mean"] for r in res], 0.4, label="Train acc (clean)")
    ax.bar(x + 0.2, [r["val_acc"]["mean"] for r in res], 0.4, label="Validation acc")
    for i, r in enumerate(res):
        ax.text(i, r["train_acc_clean"]["mean"] + 0.01, f"gap {r['gen_gap']['mean']:+.2f}",
                ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_title("Generalisation gap (train accuracy - validation accuracy)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()


def plot_per_class_recall(names, results_dir=RESULTS_DIR, save=None):
    import seaborn as sns
    import pandas as pd
    df = pd.DataFrame({n: load_result(n, results_dir)["per_class_recall"] for n in names}).T
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(names) + 1.8))
    sns.heatmap(df, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax)
    ax.set_title("Per-class recall on the validation set")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()


def plot_confusion(cm, classes, title="Confusion matrix", normalize=True, save=None):
    import seaborn as sns
    cm = np.asarray(cm, dtype=float)
    shown = cm / cm.sum(1, keepdims=True).clip(min=1) if normalize else cm
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(shown, annot=True, fmt=".2f" if normalize else ".0f", cmap="Blues",
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title + (" (row-normalised)" if normalize else ""))
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()


def show_group(names, title, results_dir=RESULTS_DIR, fig_dir=FIG_DIR):
    """Everything an experiment notebook needs to show for its strategy."""
    from IPython.display import display, Markdown
    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    slug = title.lower().replace(" ", "_")
    display(Markdown(f"### {title}: comparison with baseline (validation set)"))
    df = comparison_table(names, results_dir)
    display(style_table(df))
    df.to_csv(Path(fig_dir) / f"{slug}_table.csv")
    plot_metric_bars(names, results_dir, save=Path(fig_dir) / f"{slug}_bars.png")
    plot_history(names, results_dir, save=Path(fig_dir) / f"{slug}_curves.png")
    plot_gap(names, results_dir, save=Path(fig_dir) / f"{slug}_gap.png")
    plot_per_class_recall(names, results_dir, save=Path(fig_dir) / f"{slug}_per_class.png")
    return df


# ---------------------------------------------------------------------------
# 8. Hand-over to Member 3 (real-time app)
# ---------------------------------------------------------------------------
def export_for_inference(result, out_dir=FINAL_DIR, seed_index=0):
    """Copy the selected model's weights + a config JSON that the webcam app
    needs to rebuild the network and preprocess faces identically."""
    import shutil
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run = result["runs"][seed_index]
    shutil.copy(run["checkpoint"], out_dir / "best_model.pt")
    cfg = {
        "experiment": result["name"],
        "classes": result["classes"],
        "img_size": result["config"]["img_size"],
        "grayscale": True,
        "normalize_mean": NORM_MEAN, "normalize_std": NORM_STD,
        "model_kwargs": result["spec"]["model_kwargs"],
        "val_accuracy": run["val_metrics"]["accuracy"],
        "val_macro_f1": run["val_metrics"]["macro_f1"],
    }
    with open(out_dir / "model_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"Exported to {out_dir}/best_model.pt and {out_dir}/model_config.json")
    return cfg


def load_model_for_inference(model_dir=FINAL_DIR, device=None):
    """For Member 3:  model, cfg = load_model_for_inference('models/final_model')"""
    device = device or get_device()
    with open(Path(model_dir) / "model_config.json") as f:
        cfg = json.load(f)
    model = FERCNN(num_classes=len(cfg["classes"]), img_size=cfg["img_size"], **cfg["model_kwargs"])
    model.load_state_dict(torch.load(Path(model_dir) / "best_model.pt", map_location=device))
    return model.to(device).eval(), cfg


def preprocess_face(gray_face, cfg):
    """gray_face: 2-D uint8 numpy array (a cropped face from OpenCV).
    Returns a (1,1,48,48) tensor preprocessed exactly like training data."""
    img = Image.fromarray(gray_face).resize((cfg["img_size"], cfg["img_size"]), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    x = (x - cfg["normalize_mean"]) / cfg["normalize_std"]
    return x.unsqueeze(0).unsqueeze(0)
