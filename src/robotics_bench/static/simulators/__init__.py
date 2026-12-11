"""Static benchmark simulator adapters."""

import hashlib


def observation_sha256(observation: dict, *, include_dtype: bool = False) -> str:
    """Compute a deterministic SHA-256 digest over array entries in an observation dict."""
    digest = hashlib.sha256()
    for key, value in observation.items():
        if not hasattr(value, "tobytes"):
            continue
        digest.update(key.encode())
        if include_dtype:
            digest.update(str(value.dtype).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()
