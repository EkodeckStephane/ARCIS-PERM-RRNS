# Test harness: exact keyed_permutation function extracted from frozen protocol.py.
# Not a replacement for the repository protocol module.
import hashlib
import hmac

def keyed_permutation(
    size: int,
    key: bytes,
    sequence: int | None = None,
) -> list[int]:
    """Return a keyed Gray permutation with exact cyclic session balancing.

    ``key`` is the mapping subkey. A secret base rotation and a secret fixed
    orientation are derived from it. The authenticated session sequence then
    advances the rotation by one position modulo ``size``. Consequently, for
    every fixed Gray symbol, any ``size`` consecutive session sequences visit
    every cluster exactly once while Gray locality is preserved in every
    individual session.
    """
    if size < 2 or size & (size - 1):
        raise ValueError("Codebook size must be a power of two")
    sequence = 0 if sequence is None else int(sequence)
    if sequence < 0:
        raise ValueError("sequence must be non-negative")

    base_digest = hmac.new(key, b"mapping-base", hashlib.sha256).digest()
    base_shift = int.from_bytes(base_digest[:8], "big") % size
    shift = (base_shift + sequence) % size
    orientation = hmac.new(key, b"mapping-orientation", hashlib.sha256).digest()
    reverse = bool(orientation[0] & 1)

    permutation = [0] * size
    for position in range(size):
        gray_symbol = position ^ (position >> 1)
        oriented = -position if reverse else position
        permutation[gray_symbol] = (shift + oriented) % size
    return permutation
