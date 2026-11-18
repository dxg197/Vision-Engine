"""GG Spatial core (handoff work package P1): classical, deterministic 3D registration.

    ingest        PLY / PCD / XYZ readers; declared units -> meters; size, symlink, finite checks
    features      voxel downsample, PCA normals, outlier flags, FPFH-33 (NumPy + scipy cKDTree)
    geometry      SE(3) validity (a reflection is refused), Kabsch/Umeyama with scale fixed at 1, RRE/RTE
    registration  mutual matching, RANSAC, ICP point-to-point + point-to-plane, evaluation, abstention
    result        gg-spatial-result/1 records, schema + semantic validation, write
    signing       record_hash chain + Ed25519 signatures, exactly as vision_engine/evidence.py
    pipeline      register_clouds / compare_reference one-call operations
    cli           python3 -m vision_engine.spatial register|compare|validate|keygen

No learned weights, no torch, no GPU. Contract and limits: docs/SPATIAL_CORE.md.
"""
from ._version import __version__
from .geometry import TransformError, kabsch, rre_deg, rte_m, validate_transform
from .ingest import Cloud, IngestError, cloud_from_array, load_cloud
from .pipeline import compare_reference, register_clouds
from .registration import RegistrationParams, register
from .result import ResultError, validate_result, write_result
from .signing import GENESIS, canonical_bytes, record_hash, sign_result, verify_result

__all__ = ["__version__", "TransformError", "kabsch", "rre_deg", "rte_m", "validate_transform", "Cloud",
           "IngestError", "cloud_from_array", "load_cloud", "compare_reference", "register_clouds",
           "RegistrationParams", "register", "ResultError", "validate_result", "write_result", "GENESIS",
           "record_hash", "canonical_bytes", "sign_result", "verify_result"]
