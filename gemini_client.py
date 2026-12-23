"""Google Gemini API client wrapper with caching, retry, and key sanitization.

v2.1 changes (security & robustness pass, 2026-05-17):
  - Client cache is now LRU-bounded (max 16 keys) and keyed by SHA-256 hash
    of the API key. The raw key never lives in a dict key, only inside the
    Client object. Prevents unbounded memory growth and reduces key
    retention surface area for memory dumps.
  - `redact_secret(text)` strips Google API keys (AIza... 35 chars) AND any
    accidentally-embedded x-goog-api-key/Authorization headers before
    surfacing exception messages to UI / logs.
  - `is_transient_error()` now inspects `google.genai.errors.APIError.code`
    when available (correct gRPC status), falling back to string matching
    with WORD-BOUNDARY checks (so "500x500" in a prompt cannot trip us).
  - Quota / RESOURCE_EXHAUSTED 429s are now classified as permanent so we
    don't waste credits retrying them.
  - `get_api_key()` strips surrounding quotes (common .env mistake:
    `GEMINI_API_KEY="AIza..."`).
  - `retry_with_backoff` adds jitter (avoids thundering-herd retries) and
    redacts exception text before printing.
"""

import collections
import hashlib
import logging
import os
import random
import re
import threading
import time

try:
    from .shared.auth import check_key, typed_key
except ImportError:
    from shared.auth import check_key, typed_key

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Secret redaction (used by every error path so keys can never leak to UI)
# ---------------------------------------------------------------------------

# Google API keys are AIza + 35 url-safe chars.
_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{35}")
# Header echoes ("x-goog-api-key: AIza...", "Authorization: Bearer ya29...")
_HEADER_KEY_RE = re.compile(
    r"(?i)(x-goog-api-key|authorization|api[-_]key)\s*[:=]\s*[\"']?([^\s\"'&]+)"
)


def redact_secret(text: str) -> str:
    """Strip Google API keys and common auth headers from any text.

    Use on EVERY string that might come from an exception or HTTP response
    body before logging or raising it to the UI.
    """
    if not text:
        return text
    s = str(text)
    s = _GOOGLE_KEY_RE.sub("AIza...REDACTED", s)
    s = _HEADER_KEY_RE.sub(r"\1: REDACTED", s)
    return s


# ---------------------------------------------------------------------------
# Bounded client cache (LRU over hashed key)
# ---------------------------------------------------------------------------

_CLIENT_CACHE_SIZE = 64
_client_cache = collections.OrderedDict()
_client_cache_lock = threading.Lock()


def _build_client(api_key: str, timeout_ms: int):
    from google import genai
    # v1beta carries the Interactions API, Live and the -latest aliases; google-genai 3.x
    # defaults to v1. Proxies come from HTTPS_PROXY / HTTP_PROXY in the environment.
    http_options = {
        "timeout": timeout_ms, "api_version": "v1beta",
        # retry_with_backoff does the retrying. The Interactions API would add up to 4 of its own to each try,
        # also with attempts=1, unless the status list names one the API never returns.
        "retry_options": {"attempts": 1, "http_status_codes": [418]},
    }
    return genai.Client(api_key=api_key, http_options=http_options)


# Google recommends at least 300 s for 4K and 8K images; full songs take minutes too.
MEDIA_TIMEOUT_MS = 600_000


def get_client(api_key, timeout_ms=180000):
    """Return a cached google.genai Client for the given API key.

    The cache is bounded (64 entries) and indexed by a SHA-256 hash of the key
    plus the timeout, so rotating keys across many workflows can't OOM the
    worker and the raw key isn't held in a dict key.
    """
    if not api_key:
        raise ValueError("get_client() called with empty API key")
    cache_key = (hashlib.sha256(api_key.encode("utf-8")).hexdigest(), int(timeout_ms))
    with _client_cache_lock:
        client = _client_cache.get(cache_key)
        if client is not None:
            _client_cache.move_to_end(cache_key)
            return client
    client = _build_client(api_key, int(timeout_ms))
    with _client_cache_lock:
        _client_cache[cache_key] = client
        while len(_client_cache) > _CLIENT_CACHE_SIZE:
            _client_cache.popitem(last=False)
    return client


def clear_client_cache():
    """Eject all cached clients (useful for tests or after key rotation)."""
    with _client_cache_lock:
        _client_cache.clear()


def get_api_key(api_key_input=""):
    """Resolve API key from input or GEMINI_API_KEY env, with quote stripping.

    Users commonly write `GEMINI_API_KEY="AIza..."` in .env files; the
    quotes become part of the string and break auth. We strip whitespace
    AND surrounding quote characters.
    """
    key = typed_key(api_key_input)
    if not key:
        key = os.environ.get("GEMINI_API_KEY", "").strip()
    # Strip wrapping single/double quotes (.env mistake).
    if key and len(key) >= 2 and key[0] == key[-1] and key[0] in ('"', "'"):
        key = key[1:-1].strip()
    if not key:
        raise ValueError(
            "Gemini API key required. Set GEMINI_API_KEY env var or enter in node."
        )
    return check_key(key, "Gemini")


# ---------------------------------------------------------------------------
# Error classification (typed checks, not substring soup)
# ---------------------------------------------------------------------------

# gRPC canonical names that Gemini SDK surfaces in errors
_TRANSIENT_GRPC = {"UNAVAILABLE", "DEADLINE_EXCEEDED", "INTERNAL", "ABORTED"}
_PERMANENT_QUOTA_TOKENS = ("quota", "exhausted", "billing", "exceeded your current")

# Status codes we treat as transient by default
_TRANSIENT_CODES = {429, 500, 502, 503, 504}


def is_transient_error(e):
    """Decide if an error is worth retrying.

    Strategy (in order):
      1. If it's a google.genai.errors.APIError, use the typed `.code`.
      2. If it's a 429 with "quota"/"exhausted" in the body → NOT transient
         (retrying a quota-exhaustion just burns credits).
      3. Otherwise fall back to whole-token substring match (no false trip
         on "500x500" inside a prompt).
    """
    try:
        from google.genai import errors as gerrors
        if isinstance(e, gerrors.APIError):
            code = getattr(e, "code", None)
            body = redact_secret(str(getattr(e, "response_json", "") or ""))
            # 429 quota exhaustion is permanent — don't retry
            if code == 429 and any(t in body.lower() for t in _PERMANENT_QUOTA_TOKENS):
                return False
            if code in _TRANSIENT_CODES:
                return True
            # gRPC code names sometimes leak into message
            if any(g in str(e) for g in _TRANSIENT_GRPC):
                return True
            return False
    except Exception:
        pass

    # Fallback: word-boundary search so prompts containing "500" don't trip
    err_str = str(e)
    for code in (429, 500, 502, 503, 504):
        if re.search(rf"\b{code}\b", err_str):
            # Even in fallback mode, treat quota 429 as permanent
            if code == 429 and any(t in err_str.lower() for t in _PERMANENT_QUOTA_TOKENS):
                return False
            return True
    return any(g in err_str for g in _TRANSIENT_GRPC)


def retry_with_backoff(fn, retries=3, base_delay=5.0, max_delay=60.0):
    """Execute fn with jittered exponential backoff on transient errors.

    Jitter prevents the thundering-herd problem when many workers retry at
    the same time. All exception text is redacted before logging.
    """
    last_exc = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            last_exc = e
            if is_transient_error(e) and attempt < retries - 1:
                # Jittered exp backoff: base * 2^attempt * random(0.8, 1.2)
                delay = min(base_delay * (2 ** attempt), max_delay)
                delay *= random.uniform(0.8, 1.2)
                safe_msg = redact_secret(str(e))[:200]
                logger.warning(
                    "[Gemini] transient API error (%s), retrying in %.1fs (%d/%d)",
                    safe_msg, delay, attempt + 1, retries,
                )
                # Keep stdout breadcrumb for users who don't see log handlers
                print(
                    f"[Gemini] transient API error ({safe_msg}), retrying in "
                    f"{delay:.1f}s... ({attempt + 1}/{retries})"
                )
                time.sleep(delay)
            else:
                raise
    # Should not be reachable (loop either returns or raises) but defensive:
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("retry_with_backoff: no attempts made (retries=%d)" % retries)


# ---------------------------------------------------------------------------
# Lyria/Veo model-name sanitization (prevents URL path injection)
# ---------------------------------------------------------------------------

_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# Models Google has shut down, kept in the lists so saved workflows still load.
SHUT_DOWN_MODELS = {
    "veo-3.1-generate-preview": "gemini-omni-1.2-flash",
    "veo-3.1-fast-generate-preview": "gemini-omni-1.2-flash",
    "veo-3.1-lite-generate-preview": "gemini-omni-1.2-flash",
    "imagen-4.0-ultra-generate-001": "gemini-nano-banana-3",
    "imagen-4.0-generate-001": "gemini-nano-banana-3",
    "imagen-4.0-fast-generate-001": "gemini-nano-banana-3",
}


def check_model_available(model_id: str) -> str:
    """Return model_id, or raise naming the replacement if Google shut it down."""
    replacement = SHUT_DOWN_MODELS.get(model_id)
    if replacement:
        raise ValueError(f"{model_id} has been shut down by Google. Use {replacement} instead.")
    return model_id


def sanitize_model_id(model_id: str) -> str:
    """Validate a model ID is safe to interpolate into an API URL path.

    Gemini/Imagen/Veo/Lyria model IDs only ever contain alphanumerics,
    dot, hyphen, underscore. Anything else (including `/`, `?`, `#`, `:`,
    `..`) means a malicious or buggy `custom_model` is trying to escape the
    `/models/` path. Reject hard rather than silently rewriting.
    """
    if not model_id or not _MODEL_ID_RE.match(model_id):
        raise ValueError(
            f"Invalid model ID {model_id!r}. Model IDs must match "
            r"^[A-Za-z0-9._-]+$ (no slashes, no path traversal)."
        )
    return model_id


def resolve_model(model: str, custom_model: str = "") -> str:
    """custom_model if non-empty, else model; always validated with sanitize_model_id."""
    custom = custom_model.strip() if custom_model else ""
    return sanitize_model_id(custom or model)


# ---------------------------------------------------------------------------
# Interactions API audio helpers (Lyria, Gemini 3.8 TTS)
# ---------------------------------------------------------------------------

def wav_bytes_to_audio(wav_bytes: bytes) -> dict:
    """Decode WAV bytes into a ComfyUI AUDIO dict ({"waveform": [1, C, T], "sample_rate"})."""
    import io
    import soundfile as sf
    import torch

    samples, sample_rate = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    return {"waveform": torch.from_numpy(samples.T.copy()).unsqueeze(0), "sample_rate": sample_rate}


def interactions_audio(client, label: str, timeout=None, wav=True, **request) -> dict:
    """Run client.interactions.create(**request) and return the generated audio as a
    ComfyUI AUDIO dict. wav=False omits response_format and takes the model's
    default encoding (Lyria 3 Clip returns MP3)."""
    import base64

    if wav:
        request["response_format"] = {"type": "audio"}
    interaction = retry_with_backoff(lambda: client.interactions.create(timeout=timeout, **request))
    audio = getattr(interaction, "output_audio", None)
    if audio is None or not audio.data:
        raise RuntimeError(f"{label} returned no audio.")
    return wav_bytes_to_audio(base64.b64decode(audio.data))


# ---------------------------------------------------------------------------
# Model lists
# ---------------------------------------------------------------------------

# All model IDs below are verified against Google's Developer API (models.list).
# Use the "Gemini List Available Models" node to see what's accessible for YOUR key.

TEXT_MODELS = [
    # --- Latest aliases (auto-updated by Google) ---
    "gemini-pro-latest",
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
    # --- Gemini 4 ---
    "gemini-4-argon",       # routed to gemini-4-carbon since 2026-12-15
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-helium",
    # --- Gemini 3 (stable) ---
    "gemini-3.8-flash",
    "gemini-3.7-flash",     # routed to gemini-3.8-flash
    "gemini-3.6-flash",
    "gemini-3.5-flash",     # routed to gemini-3.6-flash
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    # --- Gemini 3 Previews ---
    "gemini-3-flash-preview",
    "gemini-3.1-pro-preview",
    "gemini-3.1-pro-preview-customtools",
    # --- Gemini 2.5 (pro routes to gemini-3.8-flash and flash to gemini-3.5-flash-lite since 2026-12-01) ---
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    # --- TTS variants ---
    "gemini-2.5-flash-preview-tts",
    "gemini-2.5-pro-preview-tts",
    "gemini-3.1-flash-tts-preview",
    # --- Specialized ---
    "gemini-robotics-er-2-preview",
    "deep-research-pro-preview-12-2025",
    "deep-research-preview-04-2026",
    "deep-research-max-preview-04-2026",
    "nano-banana-pro-preview",
    # --- Lyria (music) ---
    "lyria-4",
    "lyria-3.5",
    "lyria-3-clip-preview",
    "lyria-3-pro-preview",
    # --- Gemma (open models) ---
    "gemma-3-1b-it",
    "gemma-3-4b-it",
    "gemma-3-12b-it",
    "gemma-3-27b-it",
    "gemma-3n-e2b-it",
    "gemma-3n-e4b-it",
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
]

# Image generation via generate_content (native multimodal output)
IMAGE_MODELS = [
    "gemini-nano-banana-2.1",       # Nano Banana 2.1 (1K / 2K / 4K, no 512)
    "gemini-nano-banana-3",         # Nano Banana 3 (1K / 2K / 4K / 8K, no 512)
    "gemini-3.1-flash-image",       # Nano Banana 2 (deprecated, no shutdown date)
    "gemini-3.1-flash-lite-image",  # Nano Banana 2 Lite (1K only)
    "gemini-3-pro-image",           # Nano Banana Pro
    "gemini-2.5-flash-image",       # Nano Banana (shutdown 2027-03-15)
]

# Imagen uses generate_images (predict) endpoint — different API path.
# All Imagen 4 models were shut down on 2026-08-17 (use gemini-nano-banana-3).
IMAGEN_MODELS = [
    "imagen-4.0-ultra-generate-001",
    "imagen-4.0-generate-001",
    "imagen-4.0-fast-generate-001",
]

# Imagen aspect ratios (documented Imagen API set)
IMAGEN_ASPECT_RATIOS = ["1:1", "3:4", "4:3", "9:16", "16:9"]

# TTS models. The 2.5 and 3.1 models use generate_content with an audio
# response modality; the 3.8 models are served by the Interactions API only.
# The 2.5 and 3.1-preview models shut down on 2027-01-30.
TTS_MODELS = [
    "gemini-2.5-flash-preview-tts",
    "gemini-2.5-pro-preview-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
]
INTERACTIONS_TTS_MODELS = ("gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts")

# Speech-to-text model (generate_content with audio_transcription_config)
TRANSCRIBE_MODELS = ["gemini-3.5-transcribe", "gemini-transcribe-1"]

# Embedding models
EMBEDDING_MODELS = [
    "gemini-embedding-2",
    "gemini-embedding-2-preview",  # routed to gemini-embedding-2
    "gemini-embedding-001",
]

# AQA (Attributed Question Answering) — uses generateAnswer endpoint
AQA_MODELS = [
    "aqa",
]

# Native audio / Live models — use bidiGenerateContent (websocket streaming)
# Listed but no dedicated node yet (live streaming requires special handling)
NATIVE_AUDIO_MODELS = [
    "gemini-2.5-flash-native-audio-latest",
    "gemini-2.5-flash-native-audio-preview-12-2025",  # shutdown 2027-03-31, replacement gemini-3.8-live
    "gemini-2.5-flash-native-audio-preview-09-2025",
    "gemini-3.1-flash-live-preview",
    "gemini-3.8-live",
    "gemini-3.8-live-extended-thinking",
]

# Veo video generation. Veo 3.1 was shut down on 2026-10-22 in favour of Gemini Omni Flash.
VEO_MODELS = [
    "veo-3.1-generate-preview",
    "veo-3.1-fast-generate-preview",
    "veo-3.1-lite-generate-preview",
]

# Gemini Omni video generation/editing (Interactions API)
OMNI_MODELS = ["gemini-omni-1.2-flash", "gemini-omni-1.1-flash"]  # 1.1 routes to 1.2 since 2026-12-10
OMNI_RESOLUTIONS = ["720p", "360p", "1080p", "4k"]

# Lyria music models (Interactions API)
LYRIA_MODELS = [
    "lyria-3.5",
    "lyria-4",
    "lyria-3-pro-preview",
    "lyria-3-clip-preview",
]

# Veo supports these aspect ratios
VEO_ASPECT_RATIOS = ["16:9", "9:16"]
VEO_RESOLUTIONS = ["AUTO", "720p", "1080p", "4k"]

# Pre-built voices for Gemini TTS
TTS_VOICES = [
    "Zephyr", "Puck", "Charon", "Kore", "Fenrir",
    "Leda", "Orus", "Aoede", "Callirrhoe", "Autonoe",
    "Enceladus", "Iapetus", "Umbriel", "Algieba", "Despina",
    "Erinome", "Algenib", "Rasalgethi", "Laomedeia", "Achernar",
    "Alnilam", "Schedar", "Gacrux", "Pulcherrima", "Achird",
    "Zubenelgenubi", "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat",
]

ALL_MODELS = (TEXT_MODELS + IMAGE_MODELS + IMAGEN_MODELS + TTS_MODELS + EMBEDDING_MODELS
              + VEO_MODELS + LYRIA_MODELS + OMNI_MODELS + TRANSCRIBE_MODELS)

ASPECT_RATIOS = [
    "AUTO", "1:1", "2:3", "3:2", "3:4", "4:3",
    "4:5", "5:4", "9:16", "16:9", "21:9",
    "1:4", "4:1", "1:8", "8:1",
]

# THINKING_LEVELS: the google-genai SDK enum is
#   ThinkingLevel.MINIMAL / LOW / MEDIUM / HIGH (+ THINKING_LEVEL_UNSPECIFIED).
# v2.0 used "NORMAL" which the API rejects, and "NONE" was a UI sentinel for
# "don't set thinking_config at all". v2.1 keeps NONE as the sentinel but
# replaces NORMAL with the actual SDK values MINIMAL/MEDIUM.
THINKING_LEVELS = ["NONE", "MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"]

IMAGE_SIZES = ["AUTO", "1K", "2K", "4K", "512", "8K"]

# Safety filter levels accepted by the Imagen `predict` endpoint.
# Developer API typically only honors block_low_and_above on free tier, but
# we expose all valid enum values; the API surfaces a clear error if the
# level isn't accepted for the current model/account.
IMAGEN_SAFETY_LEVELS = [
    "block_low_and_above",
    "block_medium_and_above",
    "block_only_high",
    "block_none",
]
