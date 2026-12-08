"""Deployment options to study later. None is selected."""

RUNTIME_OPTIONS = (
    {
        "platform": "android",
        "candidates": ["kotlin_native", "litert", "onnx_runtime_mobile", "custom_native"],
        "selected": None,
    },
    {
        "platform": "ios",
        "candidates": ["swift", "coreml", "mlx", "metal"],
        "selected": None,
    },
)

OPEN_RUNTIME_QUESTIONS = (
    "streaming_operator_support",
    "causal_attention_support",
    "audio_buffering",
    "concurrent_input_output",
    "quantized_inference",
    "resident_memory",
)
