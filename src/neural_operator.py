"""
NeuralOperator (FNO) Digital Twin training, Physics-Informed Sobolev (H1) loss,
input/output normalization, and U-Net / L2-FNO ablation baselines.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from neuralop.models import FNO
    HAS_NEURALOP = True
except ImportError:
    HAS_NEURALOP = False


class UNetBaseline(nn.Module):
    """Lightweight 2D U-Net baseline for operator-learning ablation."""

    def __init__(self, in_channels: int = 7, out_channels: int = 4, base: int = 24):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, base, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(base, base, 3, padding=1),
            nn.GELU(),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base, base * 2, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(base * 2, base * 2, 3, padding=1),
            nn.GELU(),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(base * 3, base, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(base, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.enc1(x)
        h2 = self.enc2(h1)
        h2_up = F.interpolate(h2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        return self.dec1(torch.cat([h1, h2_up], dim=1))


def sobolev_physics_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    phi_mask: torch.Tensor,
    lam_h1: float = 0.40,
    lam_mask: float = 0.55,
) -> torch.Tensor:
    """Composite L2 + H1 Sobolev spatial gradient + solid-interior masked loss."""
    l2 = torch.mean((pred - target) ** 2)
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    h1 = 0.5 * (torch.mean((dx_p - dx_t) ** 2) + torch.mean((dy_p - dy_t) ** 2))
    w_solid = torch.mean(((pred - target) * phi_mask) ** 2)
    return l2 + lam_h1 * h1 + lam_mask * w_solid


def build_fno_model(
    in_channels: int = 7,
    out_channels: int = 4,
    n_modes: tuple[int, int] = (12, 12),
    hidden_channels: int = 32,
    n_layers: int = 4,
) -> nn.Module:
    """Instantiate neuralop.models.FNO with upgraded spectral capacity."""
    if not HAS_NEURALOP:
        raise ImportError("neuralop (neuraloperator >= 2.0.0) is required to build the FNO model.")
    return FNO(
        n_modes=n_modes,
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=hidden_channels,
        n_layers=n_layers,
        projection_channel_ratio=2,
    )


def compute_field_metrics(Y_true: np.ndarray, Y_pred: np.ndarray) -> list[dict]:
    """Compute Rel. L2 (%), RMSE, MAE, and R^2 per output physical field."""
    field_names = [
        ("Temperature T", "K"),
        ("Thermal Gradient |grad T|", "1e5 K/m"),
        ("von Mises Stress sigma_vM", "MPa"),
        ("Distortion |u|", "um"),
    ]
    rows = []
    for ch, (fname, unit) in enumerate(field_names):
        yt = Y_true[:, ch]
        yp = Y_pred[:, ch]
        rel_l2 = float(np.linalg.norm(yp - yt) / (np.linalg.norm(yt) + 1e-12) * 100.0)
        rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
        mae = float(np.mean(np.abs(yp - yt)))
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2) + 1e-12)
        r2 = 1.0 - ss_res / ss_tot
        rows.append({
            "Physical Field": fname,
            "Unit": unit,
            "Rel. L2 Error (%)": round(rel_l2, 2),
            "RMSE": round(rmse, 3),
            "MAE": round(mae, 3),
            "R2": round(r2, 5),
        })
    return rows


def train_operator_model(
    model: nn.Module,
    X_all: np.ndarray,
    Y_all: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    epochs: int = 180,
    batch_size: int = 24,
    lr: float = 6e-3,
    lam_h1: float = 0.40,
    lam_mask: float = 0.55,
) -> dict:
    """Train surrogate with standardized input/output normalization and cosine LR decay."""
    X_mean = X_all[train_idx].mean(axis=(0, 2, 3), keepdims=True)
    X_std = X_all[train_idx].std(axis=(0, 2, 3), keepdims=True) + 1e-6
    Y_mean = Y_all[train_idx].mean(axis=(0, 2, 3), keepdims=True)
    Y_std = Y_all[train_idx].std(axis=(0, 2, 3), keepdims=True) + 1e-6

    Xn_tr = torch.tensor((X_all[train_idx] - X_mean) / X_std, dtype=torch.float32)
    Yn_tr = torch.tensor((Y_all[train_idx] - Y_mean) / Y_std, dtype=torch.float32)
    Xn_va = torch.tensor((X_all[val_idx] - X_mean) / X_std, dtype=torch.float32)
    Yn_va = torch.tensor((Y_all[val_idx] - Y_mean) / Y_std, dtype=torch.float32)
    phi_tr = torch.tensor(X_all[train_idx, 2:3], dtype=torch.float32)
    phi_va = torch.tensor(X_all[val_idx, 2:3], dtype=torch.float32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    train_hist, val_hist = [], []
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xn_tr))
        ep_loss = 0.0
        for b0 in range(0, len(Xn_tr), batch_size):
            bidx = perm[b0 : b0 + batch_size]
            optimizer.zero_grad()
            pred = model(Xn_tr[bidx])
            loss = sobolev_physics_loss(pred, Yn_tr[bidx], phi_tr[bidx], lam_h1=lam_h1, lam_mask=lam_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item()) * len(bidx)
        scheduler.step()
        train_hist.append(ep_loss / len(Xn_tr))

        model.eval()
        with torch.no_grad():
            pv = model(Xn_va)
            vloss = float(sobolev_physics_loss(pv, Yn_va, phi_va, lam_h1=lam_h1, lam_mask=lam_mask).item())
        val_hist.append(vloss)

    elapsed = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        _ = model(Xn_va[:1])
        t_inf0 = time.perf_counter()
        for _ in range(50):
            _ = model(Xn_va[:1])
        single_ms = (time.perf_counter() - t_inf0) / 50.0 * 1e3

        Xn_all = torch.tensor((X_all - X_mean) / X_std, dtype=torch.float32)
        t_b0 = time.perf_counter()
        Y_pred_norm = model(Xn_all).numpy()
        batch_ms = (time.perf_counter() - t_b0) / len(X_all) * 1e3

    Y_pred = Y_pred_norm * Y_std + Y_mean
    Y_pred[:, 1:] = np.maximum(Y_pred[:, 1:], 0.0)

    return {
        "model": model,
        "train_hist": train_hist,
        "val_hist": val_hist,
        "train_time_s": elapsed,
        "single_ms": single_ms,
        "batch_ms": batch_ms,
        "Y_pred": Y_pred,
        "X_mean": X_mean,
        "X_std": X_std,
        "Y_mean": Y_mean,
        "Y_std": Y_std,
        "val_metrics": compute_field_metrics(Y_all[val_idx], Y_pred[val_idx]),
    }
