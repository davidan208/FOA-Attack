#!/usr/bin/env bash
# Sourced by run_all.sh and run_m_mix.sh: get the encoders once, then keep every attack offline.
if [ "${HF_HUB_OFFLINE:-0}" != 1 ]; then
    if ! .venv/bin/python prefetch_models.py; then
        echo "models: cannot download the encoders. Either"
        echo "  - set HF_ENDPOINT to a Hugging Face mirror you can reach and run the same command again, or"
        echo "  - copy them from a machine that has them (it needs about 7 GB):"
        echo "      rsync -av ~/.cache/huggingface/hub/models--openai--clip-vit-base-patch16 \\"
        echo "                ~/.cache/huggingface/hub/models--openai--clip-vit-base-patch32 \\"
        echo "                ~/.cache/huggingface/hub/models--laion--CLIP-ViT-G-14-laion2B-s12B-b42K \\"
        echo "                <user>@<this server>:~/.cache/huggingface/hub/"
        exit 1
    fi
    export HF_HUB_OFFLINE=1
fi
