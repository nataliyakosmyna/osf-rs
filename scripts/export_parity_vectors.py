#!/usr/bin/env python3
"""Export parity test vectors for Rust unit tests.

Downloads OSF weights from HuggingFace, generates a deterministic PSG signal,
runs it through the Python model, and saves reference outputs.

Usage:
    python scripts/export_parity_vectors.py
    python scripts/export_parity_vectors.py --output tests/vectors/parity.safetensors
"""

import argparse
import json
import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import save_file
from typing import Optional
from einops import rearrange
import os


class ViT(nn.Module):
    """Minimal reproduction of OSF ViT-Base CLS token model."""

    def __init__(self, num_leads, seq_len, patch_size, lead_wise, patch_size_ch,
                 width=768, depth=12, mlp_dim=3072, heads=12, dim_head=64):
        super().__init__()
        self.lead_wise = lead_wise
        self.width = width
        self.depth = depth

        num_patches_time = seq_len // patch_size
        if lead_wise == 0:
            self.to_patch_embedding = nn.Conv1d(num_leads, width, kernel_size=patch_size,
                                                stride=patch_size, bias=False)
            n_max = num_patches_time
        else:
            self.to_patch_embedding = nn.Conv2d(1, width, kernel_size=(patch_size_ch, patch_size),
                                                stride=(patch_size_ch, patch_size), bias=False)
            lr = num_leads // patch_size_ch
            n_max = lr * num_patches_time
            self.lead_emb = nn.Embedding(lr, width)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.pos_embedding = nn.Parameter(torch.zeros(1, n_max + 1, width))
        self.dropout = nn.Dropout(0.0)

        for i in range(depth):
            self.add_module(f'block{i}_attn_norm', nn.LayerNorm(width))
            self.add_module(f'block{i}_attn_to_qkv', nn.Linear(width, dim_head * heads * 3, bias=True))
            self.add_module(f'block{i}_attn_to_out', nn.Sequential(
                nn.Linear(dim_head * heads, width), nn.Dropout(0.0)))
            self.add_module(f'block{i}_ff_norm', nn.LayerNorm(width))
            self.add_module(f'block{i}_ff_net', nn.Sequential(
                nn.Linear(width, mlp_dim), nn.GELU(), nn.Dropout(0.0),
                nn.Linear(mlp_dim, width), nn.Dropout(0.0)))

        self.norm = nn.LayerNorm(width)
        self.heads = heads
        self.dim_head = dim_head

    def forward_encoding(self, series):
        if self.lead_wise == 0:
            x = self.to_patch_embedding(series)
            x = rearrange(x, 'b c n -> b n c')
        else:
            x = self.to_patch_embedding(series.unsqueeze(1))
            x = rearrange(x, 'b c lr nt -> b (lr nt) c')

        b = x.size(0)
        cls_tok = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls_tok, x], dim=1)
        x = x + self.pos_embedding[:, :x.size(1), :]
        x = self.dropout(x)

        for i in range(self.depth):
            normed = getattr(self, f'block{i}_attn_norm')(x)
            qkv = getattr(self, f'block{i}_attn_to_qkv')(normed).chunk(3, dim=-1)
            q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
            attn = (torch.matmul(q, k.transpose(-1, -2)) * (self.dim_head ** -0.5)).softmax(dim=-1)
            out = rearrange(torch.matmul(attn, v), 'b h n d -> b n (h d)')
            x = x + getattr(self, f'block{i}_attn_to_out')(out)
            x = x + getattr(self, f'block{i}_ff_net')(getattr(self, f'block{i}_ff_norm')(x))

        x = self.norm(x)
        return x[:, 0], x[:, 1:]


def load_osf_from_hf():
    """Download from HuggingFace and load into our ViT."""
    from huggingface_hub import hf_hub_download

    pth_path = hf_hub_download(repo_id="yang-ai-lab/OSF-Base", filename="osf_backbone.pth")
    payload = torch.load(pth_path, map_location="cpu", weights_only=False)
    meta = payload["metadata"]
    sd = payload["state_dict"]

    model = ViT(
        num_leads=meta["num_leads"], seq_len=meta["seq_len"],
        patch_size=meta["patch_size_time"], lead_wise=meta["lead_wise"],
        patch_size_ch=meta["patch_size_ch"], width=meta["width"], depth=meta["depth"],
    )

    new_sd = {}
    for k, v in sd.items():
        if k in ('cls_token', 'pos_embedding', 'to_patch_embedding.weight',
                 'lead_emb.weight', 'norm.weight', 'norm.bias'):
            new_sd[k] = v
            continue
        for i in range(12):
            p = f'block{i}'
            mappings = {
                f'{p}.attn.norm.weight': f'{p}_attn_norm.weight',
                f'{p}.attn.norm.bias': f'{p}_attn_norm.bias',
                f'{p}.attn.fn.to_qkv.weight': f'{p}_attn_to_qkv.weight',
                f'{p}.attn.fn.to_qkv.bias': f'{p}_attn_to_qkv.bias',
                f'{p}.attn.fn.to_out.0.weight': f'{p}_attn_to_out.0.weight',
                f'{p}.attn.fn.to_out.0.bias': f'{p}_attn_to_out.0.bias',
                f'{p}.ff.norm.weight': f'{p}_ff_norm.weight',
                f'{p}.ff.norm.bias': f'{p}_ff_norm.bias',
                f'{p}.ff.fn.net.0.weight': f'{p}_ff_net.0.weight',
                f'{p}.ff.fn.net.0.bias': f'{p}_ff_net.0.bias',
                f'{p}.ff.fn.net.3.weight': f'{p}_ff_net.3.weight',
                f'{p}.ff.fn.net.3.bias': f'{p}_ff_net.3.bias',
            }
            if k in mappings:
                new_sd[mappings[k]] = v
                break

    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    assert not missing, f"Missing keys: {missing}"
    return model, meta


def generate_deterministic_signal(n_channels=12, n_samples=1920, seed=42):
    rng = np.random.RandomState(seed)
    return rng.randn(n_channels, n_samples).astype(np.float32) * 0.01


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="tests/vectors/parity.safetensors")
    args = parser.parse_args()

    print("Loading OSF model from HuggingFace ...")
    model, meta = load_osf_from_hf()
    model.eval()

    signal_np = generate_deterministic_signal()
    signal = torch.from_numpy(signal_np).unsqueeze(0)

    with torch.no_grad():
        cls_emb, patch_embs = model.forward_encoding(signal)

    print(f"  Input:   {list(signal.shape)}")
    print(f"  CLS:     {list(cls_emb.shape)}  mean={cls_emb.mean().item():.6f}  std={cls_emb.std().item():.6f}")
    print(f"  Patches: {list(patch_embs.shape)}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    save_file({
        "input_signal": signal.squeeze(0),
        "cls_emb": cls_emb.squeeze(0),
        "patch_embs": patch_embs.squeeze(0),
    }, args.output)
    print(f"  Saved → {args.output}")


if __name__ == "__main__":
    main()
