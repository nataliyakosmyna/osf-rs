#!/usr/bin/env python3
"""Export OSF backbone weights from .pth to .safetensors format.

Usage:
    python scripts/export_safetensors.py \
        --input ../OSF-Base/osf_backbone.pth \
        --output data/osf_backbone.safetensors

The output safetensors file contains all backbone weights in float32,
plus a metadata JSON string with the model config.
"""

import argparse
import json
import torch
from safetensors.torch import save_file


def main():
    parser = argparse.ArgumentParser(description="Export OSF .pth → .safetensors")
    parser.add_argument("--input", required=True, help="Path to osf_backbone.pth")
    parser.add_argument("--output", required=True, help="Output .safetensors path")
    args = parser.parse_args()

    payload = torch.load(args.input, map_location="cpu", weights_only=False)
    meta = payload["metadata"]
    sd = payload["state_dict"]

    print(f"Metadata: {json.dumps(meta, indent=2)}")
    print(f"Weights:  {len(sd)} tensors")

    # Convert all tensors to float32
    tensors = {}
    for k, v in sd.items():
        tensors[k] = v.float().contiguous()
        print(f"  {k:60s} {list(v.shape)}")

    # Store metadata as JSON in safetensors metadata dict
    metadata = {"config": json.dumps(meta)}

    save_file(tensors, args.output, metadata=metadata)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
