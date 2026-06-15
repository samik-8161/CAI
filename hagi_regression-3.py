"""
HAGI++ Regression: predict next-frame gaze direction from head motion history.

Adapted from HAGI++'s DiffusionTransformerGazeGenerator, with the diffusion
machinery removed:
  - No diffusion timestep / DiffusionEmbedding
  - "noisy_gaze" input replaced by a learned query embedding
  - Direct regression output instead of noise prediction
  - Loss: 1 - cos(theta) between predicted and target gaze unit vectors

Input:  X (B, input_len, 9)  -- flattened relative head rotation matrices
Output: pred (B, input_len, 3) -- predicted gaze xyz at every timestep;
        only the LAST timestep is used for loss/eval (next-frame prediction).
Target: Y (B, output_len, 3), output_len == 1 -- next-frame gaze xyz.

Usage:
    python hagi_regression.py --data preprocessed/dataset_in30_out1_hz30.npz \
                               --folds preprocessed/fold_indices_in30_out1_hz30.npz \
                               --fold 0 --epochs 20
"""

import argparse
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ─────────────────────────────────────────────
# Model components (adapted from diff_models.py)
# ─────────────────────────────────────────────

def fourier_encode(x, freqs):
    """
    Fourier-encode a feature tensor (from HAGI++'s fourier_encode).
    x: (..., D) -> returns (..., D + D*freqs*2)
    """
    *batch_axes, x_dim = x.shape
    coeffs = 2.0 ** torch.arange(freqs, device=x.device, dtype=x.dtype)
    scaled = (x[..., None] * coeffs).reshape((*batch_axes, x_dim * freqs))
    return torch.cat(
        [
            x,
            torch.sin(torch.cat([scaled, scaled + torch.pi / 2.0], dim=-1)),
        ],
        dim=-1,
    )


def zero_module(module):
    for p in module.parameters():
        p.detach().zero_()
    return module


class StylizationBlock(nn.Module):
    """FiLM-style conditioning block (unchanged from HAGI++)."""
    def __init__(self, latent_dim, time_embed_dim, dropout):
        super().__init__()
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embed_dim, 2 * latent_dim),
        )
        self.norm = nn.LayerNorm(latent_dim)
        self.out_layers = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(nn.Linear(latent_dim, latent_dim)),
        )

    def forward(self, h, emb):
        emb_out = self.emb_layers(emb).unsqueeze(1)
        scale, shift = torch.chunk(emb_out, 2, dim=2)
        h = self.norm(h) * (1 + scale) + shift
        h = self.out_layers(h)
        return h


class RegressionTransformerDecoderLayer(nn.Module):
    """
    Same as DiffusionTransformerDecoderLayer, but with the diffusion-embedding
    addition removed (no diffusion timestep in regression).
    """
    def __init__(self, hidden_dim, motion_hidden_dim, nheads, dropout, film_dim):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(hidden_dim, nheads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.cross_attn_head = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=nheads,
            dropout=dropout,
            batch_first=True,
            kdim=motion_hidden_dim,
            vdim=motion_hidden_dim
        )
        self.norm_query = nn.LayerNorm(hidden_dim)
        self.norm_motion = nn.LayerNorm(motion_hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.Dropout(dropout)
        )
        self.norm4 = nn.LayerNorm(hidden_dim)

        self.film = StylizationBlock(hidden_dim, film_dim, dropout)

    def forward(self, x, motion, film_context=None):
        # Self-attention
        x2 = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + x2

        # Cross-attention to head motion
        x2 = self.cross_attn_head(
            self.norm_query(x),
            self.norm_motion(motion),
            self.norm_motion(motion)
        )[0]
        x = x + x2

        # Feedforward
        x2 = self.ffn(self.norm4(x))
        x = x + x2

        # FiLM conditioning
        if film_context is not None:
            x = x + self.film(x, film_context)

        return x


class HAGIRegressionModel(nn.Module):
    """
    Predicts gaze direction (xyz) from head-motion history (relative rotations).

    Architecture mirrors DiffusionTransformerGazeGenerator with:
      - "noisy_gaze" replaced by a learned query embedding (no diffusion target)
      - DiffusionEmbedding removed entirely
      - Direct gaze_dim-dim output via linear projection (no zero-init,
        since this is regression not residual noise prediction)
    """
    def __init__(self, motion_dim=9, gaze_dim=3, hidden_dim=64, layers=2, nheads=4, dropout=0.1, fourier_freqs=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gaze_dim = gaze_dim
        self.motion_dim = motion_dim
        self.fourier_freqs = fourier_freqs
        encoded_motion_dim = motion_dim + motion_dim * fourier_freqs * 2  # matches HAGI++ fourier_encode

        # Learned query embedding, replaces "noisy_gaze" input
        self.query_embed = nn.Parameter(torch.randn(1, 1, gaze_dim) * 0.02)
        self.noise_proj = nn.Sequential(
            nn.Linear(gaze_dim, hidden_dim),
            nn.GELU()
        )

        # Head motion projection (input is fourier-encoded head motion)
        self.head_proj = nn.Sequential(
            nn.Linear(encoded_motion_dim, hidden_dim),
            nn.GELU()
        )
        motion_hidden_dim = hidden_dim  # only head, no wrists

        # FiLM context from mean-pooled (fourier-encoded) head motion
        self.film_context_proj = nn.Linear(encoded_motion_dim, hidden_dim)

        self.layers = nn.ModuleList([
            RegressionTransformerDecoderLayer(
                hidden_dim=hidden_dim,
                motion_hidden_dim=motion_hidden_dim,
                nheads=nheads,
                dropout=dropout,
                film_dim=hidden_dim
            ) for _ in range(layers)
        ])

        self.output_proj = nn.Linear(hidden_dim, gaze_dim)

    def positional_encoding(self, seq_len, dim, device):
        position = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32, device=device) *
            -(math.log(10000.0) / dim)
        )
        pe = torch.zeros(seq_len, dim, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(self, head):
        """
        head: (B, L, motion_dim) -- relative head rotation matrices, flattened
        returns: (B, L, gaze_dim) -- predicted gaze direction at every timestep
                 (use [:, -1, :] for next-frame prediction)
        """
        B, L, _ = head.shape
        device = head.device

        # Learned query, broadcast across batch and sequence
        noisy = self.query_embed.expand(B, L, -1)  # (B, L, gaze_dim)
        noisy = self.noise_proj(noisy)  # (B, L, H)

        pos_enc = self.positional_encoding(L, self.hidden_dim, device)
        noisy = noisy + pos_enc

        head_encoded = fourier_encode(head, self.fourier_freqs)  # (B, L, encoded_motion_dim)

        head_proj = self.head_proj(head_encoded) + pos_enc  # (B, L, H)
        motion = head_proj  # (B, L, motion_hidden_dim)

        film_context = self.film_context_proj(head_encoded.mean(dim=1))  # (B, H)

        x = noisy
        for layer in self.layers:
            x = layer(x, motion, film_context)

        x = self.output_proj(x)  # (B, L, gaze_dim)
        return x


# ─────────────────────────────────────────────
# Loss: 1 - cos(theta)
# ─────────────────────────────────────────────

def cosine_loss(pred, target, eps=1e-8):
    """
    pred, target: (B, 3) -- not necessarily unit norm.
    Returns mean(1 - cos(theta)) where theta is the angle between pred and target.
    """
    pred_n = pred / (pred.norm(dim=-1, keepdim=True) + eps)
    target_n = target / (target.norm(dim=-1, keepdim=True) + eps)
    cos_theta = (pred_n * target_n).sum(dim=-1).clamp(-1.0, 1.0)
    return (1.0 - cos_theta).mean()


def angular_error_deg(pred, target, eps=1e-8):
    """Returns per-sample angular error in degrees, shape (B,)."""
    pred_n = pred / (pred.norm(dim=-1, keepdim=True) + eps)
    target_n = target / (target.norm(dim=-1, keepdim=True) + eps)
    cos_theta = (pred_n * target_n).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cos_theta))


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

class GazeDataset(Dataset):
    def __init__(self, X, Y, indices):
        # X: (N, input_len, 9), Y: (N, output_len, 3)
        self.X = X[indices]
        self.Y = Y[indices]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.Y[idx, 0])  # Y: (3,) -- output_len=1


# ─────────────────────────────────────────────
# Train / eval loop
# ─────────────────────────────────────────────

def evaluate(model, loader, device, meta_fixation=None, meta_valid_fix=None, indices=None):
    model.eval()
    all_errors = []
    with torch.no_grad():
        for X, Y in loader:
            X, Y = X.to(device), Y.to(device)
            pred = model(X)[:, -1, :]  # last timestep
            err = angular_error_deg(pred, Y)
            all_errors.append(err.cpu().numpy())
    all_errors = np.concatenate(all_errors)

    print(f"  Mean Angular Error : {all_errors.mean():.4f}°")
    print(f"  Median             : {np.median(all_errors):.4f}°")
    print(f"  Std                : {all_errors.std():.4f}°")
    print(f"  Samples            : {len(all_errors)}")

    if meta_fixation is not None and indices is not None:
        fix = meta_fixation[indices]
        print(f"\n  Fixation samples (n={fix.sum()}): mean={all_errors[fix].mean():.4f}°")
        print(f"  Non-fixation samples (n={(~fix).sum()}): mean={all_errors[~fix].mean():.4f}°")

    return all_errors


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data = np.load(args.data)
    X, Y = data['X'], data['Y']
    fixation = data['fixation']
    print(f"X: {X.shape}, Y: {Y.shape}")

    folds = np.load(args.folds)
    train_idx = folds[f'train_fold_{args.fold}']
    test_idx = folds[f'test_fold_{args.fold}']
    print(f"Train: {len(train_idx)}, Test: {len(test_idx)}")

    train_ds = GazeDataset(X, Y, train_idx)
    test_ds = GazeDataset(X, Y, test_idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    motion_dim = X.shape[-1]  # 9
    gaze_dim = Y.shape[-1]    # 3

    model = HAGIRegressionModel(
        motion_dim=motion_dim, gaze_dim=gaze_dim,
        hidden_dim=args.hidden_dim, layers=args.layers, nheads=args.nheads, dropout=args.dropout,
        fourier_freqs=args.fourier_freqs
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("\n===== Training =====")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for X_batch, Y_batch in pbar:
            X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
            pred = model(X_batch)[:, -1, :]
            loss = cosine_loss(pred, Y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(X_batch)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / len(train_ds)
        print(f"Epoch {epoch+1}/{args.epochs} - train loss (1-cos): {avg_loss:.6f}")

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            print(f"\n--- Eval after epoch {epoch+1} ---")
            evaluate(model, test_loader, device, meta_fixation=fixation, indices=test_idx)
            print()

    # Save model
    torch.save(model.state_dict(), args.out_model)
    print(f"\nModel saved to {args.out_model}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to dataset .npz")
    parser.add_argument("--folds", required=True, help="Path to fold_indices .npz")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--nheads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--fourier_freqs", type=int, default=3)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--out_model", default="hagi_regression_model.pt")
    args = parser.parse_args()
    main(args)
