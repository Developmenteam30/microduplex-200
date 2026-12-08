"""Published Mimi codec contract used as a research reference.

Figures come from the Moshi paper and Hugging Face file metadata.
They describe the teacher codec. They are not a student design.
"""

from __future__ import annotations


MIMI_CONTRACT = {
    "sample_rate_hz": 24000,
    "frame_rate_hz": 12.5,
    "frame_samples": 1920,
    "codebooks": 8,
    "codebook_size": 2048,
    "bitrate_kbps": 1.1,
    "latent_dimension": 512,
    "streaming_frame_latency_ms": 80,
    "published_parameter_count": 96_200_000,
    "sources": [
        "https://arxiv.org/html/2410.00037",
        "https://huggingface.co/kyutai/mimi",
    ],
}

# Bundled with both published dialogue checkpoints. Not the same blob as kyutai/mimi model.safetensors.
BUNDLED_MIMI_FILE = {
    "filename": "tokenizer-e351c8d8-checkpoint125.safetensors",
    "bytes": 384644900,
    "git_oid": "c8d5e4cd18a5c1ce05bb89d81144a46cf1b9076c",
    "lfs_oid": "09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50",
    "repos": [
        "kyutai/moshiko-pytorch-bf16",
        "JoshTalksAI/Human-1",
        "VoiceArena/Human-1",
    ],
}

HUB_MIMI_FILE = {
    "repo": "kyutai/mimi",
    "filename": "model.safetensors",
    "bytes": 384649828,
    "lfs_oid": "bac7e85083dcded655d24eaadde7e6eea34c0da1b35fa2d284e641bd2b942a5e",
    "same_blob_as_bundled_tokenizer": False,
}
