"""Teacher compatibility facts that can be checked without downloading weights."""

from __future__ import annotations

from research.codec.mimi import BUNDLED_MIMI_FILE


MOSHI_TEXT_TOKENIZER = {
    "filename": "tokenizer_spm_32k_3.model",
    "bytes": 552778,
    "lfs_oid": "78d4336533ddc26f9acf7250d7fb83492152196c6ea4212c841df76933f18d2d",
    "language_target": "english",
}

HUMAN1_TEXT_TOKENIZER = {
    "filename": "tokenizer_hindi.model",
    "bytes": 1080022,
    "lfs_oid": "a05524805f181f74520be13b407cb00bcea3872398bcd0058d75e40c6bfc13c2",
    "language_target": "hindi",
}


def distillation_compatibility() -> dict:
    """State which teacher interfaces match. This is not a quality result."""
    same_codec = len(set(BUNDLED_MIMI_FILE["repos"])) >= 2
    return {
        "audio_codec_files_identical": same_codec,
        "audio_codec_evidence": (
            "tokenizer-e351c8d8-checkpoint125.safetensors has the same size, git oid, and LFS oid "
            "on kyutai/moshiko-pytorch-bf16, JoshTalksAI/Human-1, and VoiceArena/Human-1."
        ),
        "text_tokenizers_interchangeable": MOSHI_TEXT_TOKENIZER["lfs_oid"] == HUMAN1_TEXT_TOKENIZER["lfs_oid"],
        "text_tokenizer_evidence": "The SentencePiece files have different names, sizes, and LFS oids.",
        "text_embeddings_shared": False,
        "text_embedding_evidence": (
            "The Human-1 model card says text_emb, depformer.emb.0, and text_linear were reinitialised "
            "for the Hindi tokenizer."
        ),
        "channel_convention_aligned": False,
        "channel_convention_evidence": (
            "moshi-finetune says the left channel is Moshi and the second channel is the user. "
            "The Human-1 research page describes examples with the user on the left and the model on the right."
        ),
        "hinglish_target_available": None,
        "student_may_use_different_audio_representation": True,
        "student_representation_note": (
            "Teacher audio codes can supervise a student only through an explicit alignment. "
            "A different codec, sample rate, or codebook layout is not a drop-in target."
        ),
    }
