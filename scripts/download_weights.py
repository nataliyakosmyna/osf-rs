#!/usr/bin/env python3
"""Download OSF weights from HuggingFace and convert to safetensors.

Usage:
    python scripts/download_weights.py
    python scripts/download_weights.py --output data/osf_backbone.safetensors
"""

import argparse
import json
import os

def main():
    parser = argparse.ArgumentParser(description="Download OSF weights from HuggingFace")
    parser.add_argument("--repo", default="yang-ai-lab/OSF-Base")
    parser.add_argument("--filename", default="osf_backbone.pth")
    parser.add_argument("--output", default="data/osf_backbone.safetensors")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download
    import torch
    from safetensors.torch import save_file

    print(f"Downloading {args.filename} from {args.repo} ...")
    pth_path = hf_hub_download(repo_id=args.repo, filename=args.filename)
    print(f"  Cached at: {pth_path}")

    payload = torch.load(pth_path, map_location="cpu", weights_only=False)
    meta = payload["metadata"]
    sd = payload["state_dict"]

    print(f"  Metadata: {json.dumps(meta)}")
    print(f"  Weights:  {len(sd)} tensors")

    tensors = {k: v.float().contiguous() for k, v in sd.items()}

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    save_file(tensors, args.output, metadata={"config": json.dumps(meta)})
    print(f"  Saved → {args.output}")

if __name__ == "__main__":
    main()
