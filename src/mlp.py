"""Task 4: MLP intrusion detector and a hand-written PyTorch training loop."""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config as C
from .metrics import pr_auc
from .seed import set_seed


class MLP(nn.Module):
    """Fully connected network: [Linear -> ReLU -> Dropout] x len(hidden) -> Linear(1).

    The output is one logit per flow; sigmoid(logit) is the attack score.
    """

    def __init__(self, n_features: int, hidden=(128, 64), dropout: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = []
        d_in = n_features
        for d_out in hidden:
            layers += [nn.Linear(d_in, d_out), nn.ReLU(), nn.Dropout(dropout)]
            d_in = d_out
        layers.append(nn.Linear(d_in, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_pos_weight(y_train: np.ndarray, mode: str = "neg_over_pos") -> float:
    """Weight of the positive (attack) class in BCEWithLogitsLoss.

        loss = -[ pos_weight * y * log(sigmoid(z)) + (1 - y) * log(1 - sigmoid(z)) ]

    "neg_over_pos": pos_weight = n_negative / n_positive, counted on TRAIN only,
    so that both classes contribute the same total weight to the loss.
    """
    n_pos = float(np.sum(y_train == 1))
    n_neg = float(np.sum(y_train == 0))
    if mode == "neg_over_pos":
        return n_neg / n_pos
    if mode == "sqrt_neg_over_pos":
        return float(np.sqrt(n_neg / n_pos))
    if mode == "none":
        return 1.0
    raise ValueError(mode)


@torch.no_grad()
def predict_logits(model: nn.Module, X, batch_size: int = 65_536) -> torch.Tensor:
    model.eval()
    X = torch.as_tensor(X)
    return torch.cat([model(X[i:i + batch_size]) for i in range(0, len(X), batch_size)])


def predict_scores(model: nn.Module, X) -> np.ndarray:
    """Attack probability for every row."""
    return torch.sigmoid(predict_logits(model, X)).numpy()


def train_mlp(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
              cfg: dict, seed: int, verbose: bool = True):
    """Train with Adam + weight decay; early stopping on VALIDATION PR-AUC.

    Returns (model with the best weights, per-epoch history, info dict).
    The test set is never passed to this function.
    """
    set_seed(seed)
    torch.set_num_threads(C.N_THREADS)
    Xtr = torch.from_numpy(X_train)
    ytr = torch.from_numpy(y_train.astype(np.float32))
    Xva = torch.from_numpy(X_val)
    yva = torch.from_numpy(y_val.astype(np.float32))

    model = MLP(Xtr.shape[1], cfg["hidden"], cfg["dropout"])
    pos_weight = compute_pos_weight(y_train, cfg["pos_weight"])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                                 weight_decay=cfg["weight_decay"])
    shuffle_gen = torch.Generator().manual_seed(seed)

    n, bs = len(Xtr), cfg["batch_size"]
    best_score, best_epoch, best_state, bad_epochs = -np.inf, 0, None, 0
    history = []
    t_start = time.perf_counter()
    for epoch in range(1, cfg["max_epochs"] + 1):
        # ---- one pass over the training data --------------------------------
        model.train()
        perm = torch.randperm(n, generator=shuffle_gen)
        loss_sum = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(Xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(idx)
        train_loss = loss_sum / n

        # ---- validation: loss and PR-AUC ------------------------------------
        val_logits = predict_logits(model, Xva)
        val_loss = criterion(val_logits, yva).item()
        val_pr_auc = pr_auc(y_val, torch.sigmoid(val_logits).numpy())
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_pr_auc": val_pr_auc,
                        "elapsed_s": round(time.perf_counter() - t_start, 1)})

        # ---- early stopping on validation PR-AUC ----------------------------
        improved = val_pr_auc > best_score + cfg["min_delta"]
        if improved:
            best_score, best_epoch, bad_epochs = val_pr_auc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())   # keep best checkpoint
        else:
            bad_epochs += 1
        if verbose:
            print(f"seed {seed} | epoch {epoch:2d} | train loss {train_loss:.5f} | "
                  f"val loss {val_loss:.5f} | val PR-AUC {val_pr_auc:.6f}"
                  f"{'  *best' if improved else ''}")
        if bad_epochs >= cfg["patience"]:
            if verbose:
                print(f"seed {seed} | early stop: no improvement for {cfg['patience']} epochs")
            break

    train_seconds = time.perf_counter() - t_start
    model.load_state_dict(best_state)                     # restore best weights
    info = {"seed": seed, "best_epoch": best_epoch, "epochs_run": epoch,
            "best_val_pr_auc": best_score, "pos_weight": pos_weight,
            "train_seconds": train_seconds, "n_params": count_parameters(model)}
    return model, pd.DataFrame(history), info


def save_checkpoint(model: MLP, cfg: dict, info: dict, path: Path) -> None:
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "info": info,
                "n_features": model.net[0].in_features}, path)


def load_checkpoint(path: Path) -> tuple[MLP, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = MLP(ckpt["n_features"], ckpt["cfg"]["hidden"], ckpt["cfg"]["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
