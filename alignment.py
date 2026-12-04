"""
Cross-model MLP weight alignment (SVD Procrustes rotation, correlation scaling,
PCA subspace projection, ridge regression) and low-rank input/output adapters.
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ProcrustesAlignment:
    rotation: torch.Tensor      # (d_out, d_in): maps x_in (N, d_in) -> x_in @ rotation.T
    variance_scale: float       # matches Frobenius norm: ||X_out||_F / ||X_in @ rotation.T||_F
    correlation_scale: float    # damped least-squares scale: variance_scale * cosine_similarity
    cosine_similarity: float    # alignment cosine between rotated X_in and X_out


def fit_procrustes(X_in: torch.Tensor, X_out: torch.Tensor) -> ProcrustesAlignment:
    """
    Fits an origin-preserving semi-orthogonal Procrustes rotation via SVD,
    returning both variance-matching scale and correlation-damped scale.
    """
    device = X_out.device
    dtype = X_out.dtype

    Xin = X_in.detach().cpu().to(torch.float64)
    Xout = X_out.detach().cpu().to(torch.float64)

    U, S, Vh = torch.linalg.svd(Xout.T @ Xin, full_matrices=False)
    R = U @ Vh  # (d_out, d_in)

    proj_norm = torch.linalg.norm(Xin @ R.T, ord="fro").item()
    out_norm = torch.linalg.norm(Xout, ord="fro").item()
    inner = S.sum().item()

    variance_scale = out_norm / max(proj_norm, 1e-12)
    correlation_scale = inner / max(proj_norm * proj_norm, 1e-12)
    cosine_sim = inner / max(proj_norm * out_norm, 1e-12)

    return ProcrustesAlignment(
        rotation=R.to(device=device, dtype=dtype),
        variance_scale=float(variance_scale),
        correlation_scale=float(correlation_scale),
        cosine_similarity=float(cosine_sim),
    )


@torch.no_grad()
def align_mlp_weights(
    donor_layer,
    host_layer,
    U_donor: torch.Tensor,     # (N, d_donor) normalized inputs entering donor MLP
    U_host: torch.Tensor,      # (N, d_host) normalized inputs entering host MLP
    dZ_host: torch.Tensor,     # (N, d_host) outputs leaving native host MLP
    method: str = "ridge",
    pca_rank: int = 256,
    ridge_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """
    Rotates and reshapes `donor_layer`'s MLP weights directly into `host_layer`'s exact
    tensor shapes (`gate_proj`, `up_proj`, `down_proj`, `post_attention_layernorm`),
    baking all rotations and scales into the matrices with zero runtime overhead.

    Supported `method` values:
      - 'variance_scale':    SVD rotation + variance-matching output scale (Plato's Key style)
      - 'correlation_scale': SVD rotation + output damped by cosine similarity
      - 'pca_subspace':      correlation_scale restricted to host's top-`pca_rank` PCA directions
      - 'ridge':             ridge regression onto host's top PCA directions
    """
    dev = host_layer.mlp.down_proj.weight.device
    out_dt = host_layer.mlp.down_proj.weight.dtype
    dt = torch.float32

    ff_host = host_layer.mlp.intermediate_size
    d_host = host_layer.mlp.hidden_size

    gamma_d = donor_layer.post_attention_layernorm.weight.detach().to(dev, dt)
    Wg_d = donor_layer.mlp.gate_proj.weight.detach().to(dev, dt)
    Wu_d = donor_layer.mlp.up_proj.weight.detach().to(dev, dt)
    Wd_d = donor_layer.mlp.down_proj.weight.detach().to(dev, dt)

    # 1. Keep the strongest `ff_host` donor neurons ranked by output contribution
    X_d = U_donor.to(dev, dt) * gamma_d.unsqueeze(0)
    H_d = F.silu(X_d @ Wg_d.T) * (X_d @ Wu_d.T)
    neuron_scores = torch.sqrt(H_d.pow(2).mean(dim=0) + 1e-12) * torch.linalg.norm(Wd_d, dim=0)
    top_idx = torch.topk(neuron_scores, k=ff_host, largest=True).indices.sort().values

    Wg_sub = Wg_d[top_idx]
    Wu_sub = Wu_d[top_idx]
    Wd_sub = Wd_d[:, top_idx]

    U_h = U_host.to(dev, dt)
    U_a = U_donor.to(dev, dt)
    Y_h = dZ_host.to(dev, dt)

    # 2. Align input matrices (`gate_proj` and `up_proj`)
    in_align = fit_procrustes(U_h, U_a)
    if method == "ridge":
        sub_r = max(pca_rank, 384)
        Cov_h = (U_h.T @ U_h).cpu().to(torch.float64)
        Cross_ha = (U_h.T @ U_a).cpu().to(torch.float64)
        evals_u, V_u = torch.linalg.eigh(Cov_h)
        evals_u = evals_u.clamp(min=0.0)
        lam_in_sq = float(evals_u[-min(sub_r, len(evals_u))].item())
        M_in_ridge = (Cross_ha.T @ V_u * (1.0 / (evals_u + max(lam_in_sq, 1e-6))).unsqueeze(0)) @ V_u.T
        M_in = 0.65 * M_in_ridge.to(dev, dt) + 0.35 * (in_align.variance_scale * in_align.rotation)
        norm_restore = (torch.linalg.norm(U_a, ord="fro") / torch.linalg.norm(U_h @ M_in.T, ord="fro")).item()
        in_transform = (norm_restore * gamma_d).unsqueeze(1) * M_in
    else:
        in_transform = (in_align.variance_scale * gamma_d).unsqueeze(1) * in_align.rotation

    Wg_new = Wg_sub @ in_transform
    Wu_new = Wu_sub @ in_transform

    # 3. Pass host inputs through rotated donor gates and align `down_proj`
    H_driven = F.silu(U_h @ Wg_new.T) * (U_h @ Wu_new.T)
    dZ_driven = H_driven @ Wd_sub.T

    if method in ("variance_scale", "correlation_scale"):
        out_align = fit_procrustes(dZ_driven, Y_h)
        scale = out_align.variance_scale if method == "variance_scale" else out_align.correlation_scale
        Wd_new = scale * (out_align.rotation @ Wd_sub)

    elif method == "pca_subspace":
        out_align = fit_procrustes(dZ_driven, Y_h)
        _, evecs_y = torch.linalg.eigh((Y_h.T @ Y_h).cpu().to(torch.float64))
        P_pca = evecs_y[:, -pca_rank:].to(dev, dt)
        pca_proj = P_pca @ P_pca.T
        M_out = pca_proj @ (out_align.correlation_scale * out_align.rotation)
        Wd_new = M_out @ Wd_sub

    elif method == "ridge":
        sub_r = max(pca_rank, 384)
        _, evecs_y = torch.linalg.eigh((Y_h.T @ Y_h).cpu().to(torch.float64))
        P_pca = evecs_y[:, -sub_r:].to(dev, dt)
        Y_clean = (Y_h @ P_pca) @ P_pca.T

        Cov_x = (dZ_driven.T @ dZ_driven).cpu().to(torch.float64)
        Cross_xy = (dZ_driven.T @ Y_clean).cpu().to(torch.float64)
        evals_x, V_x = torch.linalg.eigh(Cov_x)
        evals_x = evals_x.clamp(min=0.0)
        lam_out_sq = float(evals_x[-min(sub_r // 2, len(evals_x))].item()) * (ridge_scale ** 2)
        M_out = (Cross_xy.T @ V_x * (1.0 / (evals_x + max(lam_out_sq, 1e-6))).unsqueeze(0)) @ V_x.T
        Wd_new = M_out.to(dev, dt) @ Wd_sub

    else:
        raise ValueError(f"Unknown alignment method: {method}")

    return {
        "norm_weight": torch.ones(d_host, device=dev, dtype=out_dt),
        "gate_weight": Wg_new.to(out_dt),
        "up_weight": Wu_new.to(out_dt),
        "down_weight": Wd_new.to(out_dt),
    }


class LowRankMLPAdapter(nn.Module):
    """
    Wraps a frozen transplanted MLP with lightweight rank-r input, output,
    and residual-bypass adapters (~3% of MLP parameter count at rank=64).
    """

    def __init__(self, frozen_mlp: nn.Module, d_model: int = 2048, rank: int = 64, seed: int = 42):
        super().__init__()
        self.frozen_mlp = frozen_mlp
        for p in self.frozen_mlp.parameters():
            p.requires_grad_(False)

        dev = frozen_mlp.down_proj.weight.device
        dt = frozen_mlp.down_proj.weight.dtype
        gen = torch.Generator(device="cpu").manual_seed(seed)
        std = 1.0 / math.sqrt(d_model)

        self.in_down = nn.Parameter((torch.randn(rank, d_model, generator=gen) * std).to(dev, dt))
        self.in_up = nn.Parameter(torch.zeros(d_model, rank, device=dev, dtype=dt))

        self.out_down = nn.Parameter((torch.randn(rank, d_model, generator=gen) * std).to(dev, dt))
        self.out_up = nn.Parameter(torch.zeros(d_model, rank, device=dev, dtype=dt))

        self.bypass_down = nn.Parameter((torch.randn(rank, d_model, generator=gen) * std).to(dev, dt))
        self.bypass_up = nn.Parameter(torch.zeros(d_model, rank, device=dev, dtype=dt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_adapted = x + (x @ self.in_down.T) @ self.in_up.T
        y = self.frozen_mlp(x_adapted)
        y_adapted = y + (y @ self.out_down.T) @ self.out_up.T
        y_bypass = (x @ self.bypass_down.T) @ self.bypass_up.T
        return y_adapted + y_bypass

    def adapter_parameters(self) -> list[nn.Parameter]:
        return [self.in_down, self.in_up, self.out_down, self.out_up, self.bypass_down, self.bypass_up]
