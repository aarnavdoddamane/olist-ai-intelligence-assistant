"""Private, content-addressed local embedding cache for the advanced MCP server.

The cache stores vectors and validation metadata, not documentary text, SQL,
seller records, questions or answers. The current authorized knowledge
passages always supply source text and citations. JSON is deliberately used
instead of executable serialization. The checksum detects accidental damage;
this is not a trusted signature against a malicious local cache editor.

The cache is optional: unavailable metadata/storage does not require a
different embedding model or cause stale vectors to be silently reused.
"""

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

import requests

import semantic_retrieval as semantic


CACHE_VERSION = 1
CACHE_PATH = Path.home() / ".olist_ai_cache" / "semantic_index_v1.json"
MAX_CACHE_BYTES = 16 * 1024 * 1024
MODEL_LIST_URL = "http://127.0.0.1:11434/api/tags"
MODEL_CHECK_TIMEOUT = 5


def canonical_bytes(value):
    """Stable representation for content fingerprints (ordered lists stay ordered)."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def fingerprint(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def embedding_model_digest():
    """Identify the exact installed Ollama model tag, without loading the model.

    No remote endpoint, redirects or proxy configuration are permitted.
    An unavailable or ambiguous digest disables cache reuse for this search.
    """
    try:
        # Keep the existing embedding model restriction; a model change still
        # updates the digest and source fingerprint.
        with requests.Session() as session:
            session.trust_env = False
            response = session.get(MODEL_LIST_URL, timeout=MODEL_CHECK_TIMEOUT,
                                   allow_redirects=False)
            response.raise_for_status()
            payload = response.json()
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return None
        matches = [
            model for model in models
            if isinstance(model, dict)
            and semantic.EMBEDDING_MODEL in (model.get("name"), model.get("model"))
        ]
        if len(matches) != 1:
            return None
        digest = matches[0].get("digest")
        if not isinstance(digest, str):
            return None
        # Ollama normally uses 64 hexadecimal characters.
        match = re.fullmatch(r"(?:sha256:)?([a-fA-F0-9]{64})", digest)
        return match.group(1).lower() if match else None
    except (requests.RequestException, OSError, ValueError, TypeError):
        return None


def cache_identity(passages):
    """Fingerprint current parsed corpus, model, dimensions and implementation.

    Hash the entire ordered list of current validated passage objects.
    Changed text, source locations, titles, chunking or ordering invalidate it.
    Hash the existing embedding implementation so prefix/options changes are
    detected without duplicating those settings here.
    """
    digest = embedding_model_digest()
    if digest is None:
        return None
    try:
        implementation = hashlib.sha256(
            Path(semantic.__file__).read_bytes()
        ).hexdigest()
        return {
            "cache_version": CACHE_VERSION,
            "embedding_model": semantic.EMBEDDING_MODEL,
            "embedding_model_digest": digest,
            "embedding_dimensions": semantic.EMBEDDING_DIMENSIONS,
            "embedding_implementation_sha256": implementation,
            "passages_sha256": fingerprint(passages),
            "passage_count": len(passages),
        }
    except (OSError, ValueError, TypeError, RecursionError):
        return None


def validate_vectors(vectors, count):
    """Require the exact vector count, shape, finite numeric values and unit norm."""
    if not isinstance(vectors, list) or len(vectors) != count:
        raise ValueError("Invalid cached embedding count.")
    for vector in vectors:
        if not isinstance(vector, list) or len(vector) != semantic.EMBEDDING_DIMENSIONS:
            raise ValueError("Invalid cached embedding dimensions.")
        if any(type(value) not in (int, float) or not math.isfinite(value)
               for value in vector):
            raise ValueError("Invalid cached embedding numeric value.")
        try:
            norm_squared = math.fsum(value * value for value in vector)
        except (OverflowError, ValueError) as error:
            raise ValueError("Invalid cached embedding norm.") from error
        if not math.isfinite(norm_squared) or abs(norm_squared - 1.0) > 1e-5:
            raise ValueError("Cached embedding is not a unit vector.")
    return vectors


def attach_current_passages(passages, vectors):
    """Never use source metadata/text supplied by the cache."""
    validate_vectors(vectors, len(passages))
    return [
        {"passage": passage, "embedding": vector}
        for passage, vector in zip(passages, vectors)
    ]


def extract_vectors(index, passages):
    """Validate embedding builder output and the exact passage ordering."""
    if not isinstance(index, list) or len(index) != len(passages):
        raise ValueError("Invalid semantic index shape.")
    vectors = []
    for item, passage in zip(index, passages):
        if (not isinstance(item, dict) or item.get("passage") != passage
                or "embedding" not in item):
            raise ValueError("Index entries do not match current passages.")
        vectors.append(item["embedding"])
    return validate_vectors(vectors, len(passages))


def cache_path_allowed(path):
    # The production caller uses the fixed private path above. Refuse symlink
    # targets instead of reading or writing through them.
    return not path.is_symlink() and not path.parent.is_symlink()


def read_disk_cache(path, identity, passages):
    """Validate all disk contents before trusting any embedding.

    Return (index or None, miss reason). A cache miss/corrupt file is not a
    failure of the actual read-only retrieval engine.
    """
    try:
        if not cache_path_allowed(path):
            return None, "unsafe_cache_path"
        with path.open("rb") as stream:
            raw = stream.read(MAX_CACHE_BYTES + 1)
        if len(raw) > MAX_CACHE_BYTES:
            return None, "oversized_cache"
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict) or set(payload) != {
            "identity", "vectors", "vectors_sha256"
        }:
            return None, "invalid_cache_format"
        if payload["identity"] != identity:
            return None, "stale_identity"
        vectors = validate_vectors(payload["vectors"], len(passages))
        if fingerprint(vectors) != payload["vectors_sha256"]:
            return None, "vector_checksum_mismatch"
        return attach_current_passages(passages, vectors), "disk_hit"
    except FileNotFoundError:
        return None, "missing_cache"
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return None, "unreadable_or_invalid_cache"


def write_disk_cache(path, identity, vectors):
    """Atomically replace a private cache; a failed write leaves retrieval usable.

    Temporary files live beside the target so os.replace is a same-volume
    atomic replacement. No raw documents or query strings are written.
    """
    temporary = None
    try:
        if not cache_path_allowed(path):
            return False
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not cache_path_allowed(path):
            return False
        payload = {
            "identity": identity,
            "vectors": vectors,
            "vectors_sha256": fingerprint(vectors),
        }
        encoded = canonical_bytes(payload)
        if len(encoded) > MAX_CACHE_BYTES:
            return False
        with tempfile.NamedTemporaryFile(mode="wb", prefix=".semantic-",
                                         suffix=".tmp", dir=path.parent,
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        return True
    except (OSError, ValueError, TypeError, OverflowError):
        return False
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def get_cached_index(passages, *, previous_index=None, previous_identity=None,
                     builder=None, report=False, cache_path=None):
    """Load/reuse or build a validated semantic index for the current corpus.

    Return (index, identity, status). Call on each advanced document search
    after reloading the authorized document catalogue. In-process reuse and
    cross-process disk reuse require matching source/model identities.
    If no trustworthy identity is available, compute fresh vectors without
    saving or retaining an identity for reuse. Concurrent model changes
    during a known-identity build reject that build rather than save it.

    cache_path is a Python-only testing seam, NOT an exposed MCP argument.
    """
    if not isinstance(passages, list) or not passages:
        raise ValueError("No current knowledge passages to index.")
    if builder is None:
        builder = semantic.build_semantic_index
    path = CACHE_PATH if cache_path is None else Path(cache_path)
    identity = cache_identity(passages)

    def announce(status, reason=None):
        if report:
            print(f"[EMBEDDING CACHE] {status}"
                  + (f" ({reason})" if reason else ""))

    if identity is None:
        announce("uncached", "model or implementation identity unavailable")
        fresh = builder(passages=passages, report=report)
        return attach_current_passages(passages, extract_vectors(fresh, passages)), None, "uncached"

    if previous_identity == identity and previous_index is not None:
        try:
            vector_list = extract_vectors(previous_index, passages)
            index = attach_current_passages(passages, vector_list)
            announce("memory_hit")
            return index, identity, "memory_hit"
        except (ValueError, TypeError, OverflowError):
            announce("memory_miss", "inconsistent in-process index")

    index, reason = read_disk_cache(path, identity, passages)
    if index is not None:
        announce("disk_hit")
        return index, identity, "disk_hit"

    announce("cache_miss", reason)
    fresh = builder(passages=passages, report=report)
    vectors = extract_vectors(fresh, passages)
    # Detect a model tag change during a multi-batch index build.
    if embedding_model_digest() != identity["embedding_model_digest"]:
        raise RuntimeError("Embedding model changed or could not be revalidated during indexing.")
    index = attach_current_passages(passages, vectors)
    saved = write_disk_cache(path, identity, vectors)
    status = "rebuilt_and_saved" if saved else "rebuilt_not_saved"
    announce(status)
    return index, identity, status
