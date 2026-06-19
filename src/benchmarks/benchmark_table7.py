#!/usr/bin/env python3
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SIGNAL_NAMES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_split(root, split):
    split_dir = Path(root) / split
    suffix = "train" if split == "train" else "test"
    signals = []
    for name in SIGNAL_NAMES:
        file_name = split_dir / "Inertial Signals" / f"{name}_{suffix}.txt"
        signals.append(np.loadtxt(file_name, dtype=np.float32))
    x = np.stack(signals, axis=-1)
    y = np.loadtxt(split_dir / f"y_{suffix}.txt", dtype=np.int64) - 1
    return x, y


def load_feature_split(root, split):
    split_dir = Path(root) / split
    suffix = "train" if split == "train" else "test"
    x = np.loadtxt(split_dir / f"X_{suffix}.txt", dtype=np.float32)
    y = np.loadtxt(split_dir / f"y_{suffix}.txt", dtype=np.int64) - 1
    return x, y


def standardize(train_x, test_x):
    mean = train_x.mean(axis=(0, 1), keepdims=True)
    std = train_x.std(axis=(0, 1), keepdims=True)
    std[std < 1e-6] = 1.0
    return (train_x - mean) / std, (test_x - mean) / std


def standardize_features(train_x, test_x):
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (train_x - mean) / std, (test_x - mean) / std


def stratified_val_indices(y, val_fraction, seed):
    rng = np.random.default_rng(seed)
    train_idx = []
    val_idx = []
    for cls in sorted(np.unique(y)):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_fraction)))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return np.asarray(train_idx), np.asarray(val_idx)


def macro_f1_score(y_true, y_pred, num_classes):
    scores = []
    for cls in range(num_classes):
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        scores.append(f1)
    return float(np.mean(scores))


def evaluate(model, loader, device, num_classes):
    model.eval()
    preds = []
    labels = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            preds.append(torch.argmax(logits, dim=1).cpu().numpy())
            labels.append(yb.numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(labels)
    acc = float(np.mean(y_pred == y_true))
    f1 = macro_f1_score(y_true, y_pred, num_classes)
    return acc, f1


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


class LinearSVM(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.fc(x.flatten(1))


class SimpleLSTM(nn.Module):
    def __init__(self, input_size=9, hidden_size=64, num_layers=1, num_classes=6, dropout=0.5):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)


def svm_loss(logits, y, model, weight_decay):
    correct = logits.gather(1, y.view(-1, 1))
    margins = torch.clamp(logits - correct + 1.0, min=0.0)
    margins.scatter_(1, y.view(-1, 1), 0.0)
    hinge = margins.sum(dim=1).mean()
    l2 = sum(torch.sum(p * p) for p in model.parameters())
    return hinge + 0.5 * weight_decay * l2


def train_model(name, model, train_loader, val_loader, test_loader, device, args):
    is_svm = name == "svm"
    criterion = None if is_svm else nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0 if is_svm else args.weight_decay)
    model.to(device)

    best_state = copy.deepcopy(model.state_dict())
    best_val_f1 = -math.inf
    best_epoch = 0
    stale = 0
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = svm_loss(logits, yb, model, args.svm_weight_decay) if is_svm else criterion(logits, yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        val_acc, val_f1 = evaluate(model, val_loader, device, args.num_classes)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1

        if epoch == 1 or epoch % args.log_every == 0 or stale == args.patience:
            elapsed = time.time() - started
            print(
                f"{name}: epoch={epoch:03d} loss={np.mean(losses):.4f} "
                f"val_acc={val_acc * 100:.2f}% val_macro_f1={val_f1 * 100:.2f}% "
                f"best_epoch={best_epoch} elapsed={elapsed:.1f}s",
                flush=True,
            )

        if stale >= args.patience:
            break

    model.load_state_dict(best_state)
    test_acc, test_f1 = evaluate(model, test_loader, device, args.num_classes)
    return {
        "accuracy_percent": round(test_acc * 100, 2),
        "macro_f1_percent": round(test_f1 * 100, 2),
        "params": count_params(model),
        "best_epoch": best_epoch,
        "epochs_ran": epoch,
    }


def build_deepconvlstm(models_dir):
    sys.path.insert(0, str(models_dir))
    from deepconvlstm import DeepConvLSTM

    config = {
        "nb_conv_blocks": 2,
        "nb_filters": 64,
        "dilation": 1,
        "batch_norm": 0,
        "filter_width": 5,
        "nb_layers_lstm": 1,
        "drop_prob": 0.5,
        "nb_units_lstm": 128,
        "filter_scaling_factor": 1,
    }
    return DeepConvLSTM((1, 1, 128, 9), 6, 1, config)


def build_tinyhar(models_dir):
    # The local TinyHAR source imports einops but does not use it in the
    # selected architecture path. Keep the original source untouched.
    if "einops" not in sys.modules:
        try:
            __import__("einops")
        except ModuleNotFoundError:
            import types

            einops_mod = types.ModuleType("einops")
            layers_mod = types.ModuleType("einops.layers")
            torch_layers_mod = types.ModuleType("einops.layers.torch")

            def rearrange(*_args, **_kwargs):
                raise RuntimeError("einops.rearrange is unavailable in this environment")

            class Rearrange(nn.Module):
                def __init__(self, *_args, **_kwargs):
                    super().__init__()
                    raise RuntimeError("einops.layers.torch.Rearrange is unavailable in this environment")

            einops_mod.rearrange = rearrange
            torch_layers_mod.Rearrange = Rearrange
            sys.modules["einops"] = einops_mod
            sys.modules["einops.layers"] = layers_mod
            sys.modules["einops.layers.torch"] = torch_layers_mod

    sys.path.insert(0, str(models_dir))
    from TinyHAR import TinyHAR_Model

    return TinyHAR_Model(
        (1, 1, 128, 9),
        6,
        filter_num=20,
        cross_channel_interaction_type="attn",
        cross_channel_aggregation_type="FC",
        temporal_info_interaction_type="lstm",
        temporal_info_aggregation_type="tnaive",
    )


def make_loaders(train_x, train_y, test_x, test_y, name, args):
    train_idx, val_idx = stratified_val_indices(train_y, args.val_fraction, args.seed)
    if name in {"deepconvlstm", "tinyhar"}:
        x_train = torch.tensor(train_x[train_idx][:, None, :, :], dtype=torch.float32)
        x_val = torch.tensor(train_x[val_idx][:, None, :, :], dtype=torch.float32)
        x_test = torch.tensor(test_x[:, None, :, :], dtype=torch.float32)
    elif name == "svm":
        x_train = torch.tensor(train_x[train_idx].reshape(len(train_idx), -1), dtype=torch.float32)
        x_val = torch.tensor(train_x[val_idx].reshape(len(val_idx), -1), dtype=torch.float32)
        x_test = torch.tensor(test_x.reshape(len(test_x), -1), dtype=torch.float32)
    else:
        x_train = torch.tensor(train_x[train_idx], dtype=torch.float32)
        x_val = torch.tensor(train_x[val_idx], dtype=torch.float32)
        x_test = torch.tensor(test_x, dtype=torch.float32)

    y_train = torch.tensor(train_y[train_idx], dtype=torch.long)
    y_val = torch.tensor(train_y[val_idx], dtype=torch.long)
    y_test = torch.tensor(test_y, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=args.batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/UCI HAR Dataset")
    parser.add_argument(
        "--models-dir",
        default="external/TinierHAR-main/TinierHAR-main/models",
        help="Path to external model definitions needed for TinyHAR/DeepConvLSTM baselines.",
    )
    parser.add_argument("--out", default="outputs/baselines/uci_har_table7_results.json")
    parser.add_argument("--models", nargs="+", default=["svm", "lstm", "deepconvlstm", "tinyhar"])
    parser.add_argument("--svm-input", choices=["features", "raw"], default="features")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--svm-weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-classes", type=int, default=6)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)

    train_x, train_y = load_split(args.data_root, "train")
    test_x, test_y = load_split(args.data_root, "test")
    train_x, test_x = standardize(train_x, test_x)
    print(f"train={train_x.shape} test={test_x.shape}", flush=True)

    svm_train_x, svm_test_x = train_x, test_x
    if args.svm_input == "features":
        svm_train_x, svm_train_y = load_feature_split(args.data_root, "train")
        svm_test_x, svm_test_y = load_feature_split(args.data_root, "test")
        if not (np.array_equal(svm_train_y, train_y) and np.array_equal(svm_test_y, test_y)):
            raise RuntimeError("feature labels do not match inertial-signal labels")
        svm_train_x, svm_test_x = standardize_features(svm_train_x, svm_test_x)
        print(f"svm_features train={svm_train_x.shape} test={svm_test_x.shape}", flush=True)
    svm_input_dim = int(np.prod(svm_train_x.shape[1:]))

    builders = {
        "svm": lambda: LinearSVM(svm_input_dim, args.num_classes),
        "lstm": lambda: SimpleLSTM(input_size=9, hidden_size=64, num_layers=1, num_classes=args.num_classes),
        "deepconvlstm": lambda: build_deepconvlstm(Path(args.models_dir)),
        "tinyhar": lambda: build_tinyhar(Path(args.models_dir)),
    }

    results = {}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            results = json.load(f)

    for name in args.models:
        if name not in builders:
            raise ValueError(f"unknown model: {name}")
        print(f"=== {name} ===", flush=True)
        model = builders[name]()
        if name == "svm":
            train_loader, val_loader, test_loader = make_loaders(svm_train_x, train_y, svm_test_x, test_y, name, args)
        else:
            train_loader, val_loader, test_loader = make_loaders(train_x, train_y, test_x, test_y, name, args)
        result = train_model(name, model, train_loader, val_loader, test_loader, device, args)
        results[name] = result
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"RESULT {name} {result}", flush=True)

    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
