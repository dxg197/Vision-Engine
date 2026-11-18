"""PE-GADTRN Vision Engine — compact, locally trainable visual inspection on the v43 PE-GADTRN.

    model       the published PE-GADTRN image model (v43 presets s/m), generalised resolution
    baselines   matched compact CNNs (v43 cnn_w64 / cnn_w96)
    anomaly     PatchCore-style memory detector + self-supervised defect segmenter
    fewshot     closed-form (ridge, sufficient-statistics) readout; prototype comparison arm
    export      torch-free NumPy deployment with rotation/BN folding + parity check
    ant         Ant Farm perception packet + zero-init colony adapter
    footprint   parameters, bytes, MACs, latency — total-system accounting

Copyright (c) 2026 Generative Genius LLC. Patent pending.
"""
from importlib import import_module as _import_module

__version__ = "0.1.0"

# Public names are resolved lazily (PEP 562) so torch-free submodules (spatial, evidence) can be
# imported without torch installed. `from vision_engine import build_model` works exactly as before.
_LAZY = {
    "PEGADTRNVision": "model", "PEGADTRNConfig": "model", "PRESETS": "model", "build_model": "model",
    "make_config": "model", "count_params": "model", "tokens_to_map": "model",
    "CompactCNN": "baselines", "build_baseline": "baselines",
    "FusedSparseGivens": "rotations", "LegacySparseGivens": "rotations", "rotation_matrix": "rotations",
    "orthogonality_error": "rotations",
}
__all__ = sorted(_LAZY) + ["__version__"]


def __getattr__(name):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(f".{mod}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
