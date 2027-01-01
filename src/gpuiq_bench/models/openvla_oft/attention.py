"""Pin the OFT fork by content. Stock 4.40.1 shares its version number."""

import hashlib
from pathlib import Path

REVISION = "bc339d9ad707454c0c115970db43c260067c61ab"
LLAMA_SHA = "3aac24cec583a6ef5f60b6ec634a8bd3c8377784c5c63c8cc14cb6790554c52e"


def verify_attention(source):
    actual = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    if actual != LLAMA_SHA:
        raise RuntimeError(f"Unverified Llama implementation {actual}. Require OFT {REVISION}")
    return {"llama_sha256": actual, "oft_transformers_revision": REVISION, "attention": "sdpa"}


def check_layers(model, expected):
    layers = model.language_model.model.layers
    if not len(layers) or any(type(layer.self_attn) is not expected for layer in layers):
        raise RuntimeError("Expected OFT bidirectional LlamaSdpaAttention in every layer")
