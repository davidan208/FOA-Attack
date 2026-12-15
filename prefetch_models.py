#!/usr/bin/env python3
"""Make sure the three surrogate encoders are in the Hugging Face cache (download them once if not).

    python prefetch_models.py            # exit 0: all three are available offline

Called by run_all.sh and run_m_mix.sh before any attack, so that the GPUs do not each try to download
~7 GB at the same time. Uses HF_ENDPOINT if it is set.
"""
import os
import sys

MODELS = ["openai/clip-vit-base-patch16", "openai/clip-vit-base-patch32", "laion/CLIP-ViT-G-14-laion2B-s12B-b42K"]
PROCESSORS = ["openai/clip-vit-base-patch16", "openai/clip-vit-base-patch32"]


def main():
    from transformers import CLIPModel, CLIPProcessor
    from transformers.utils import logging
    logging.set_verbosity_error()
    missing = []
    for repo in MODELS:
        try:
            CLIPModel.from_pretrained(repo, local_files_only=True)
        except Exception:
            missing.append(repo)
    for repo in PROCESSORS:
        try:
            CLIPProcessor.from_pretrained(repo, local_files_only=True)
        except Exception:
            missing.append(repo)
    if not missing:
        print("models: all three encoders are in the cache")
        return 0
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    print(f"models: downloading {sorted(set(missing))} from {endpoint} (about 7 GB in total, once)", flush=True)
    try:
        for repo in dict.fromkeys(missing):
            CLIPModel.from_pretrained(repo)
            if repo in PROCESSORS:
                CLIPProcessor.from_pretrained(repo)
            print(f"  ok {repo}", flush=True)
    except Exception as exc:
        print(f"models: download from {endpoint} failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
