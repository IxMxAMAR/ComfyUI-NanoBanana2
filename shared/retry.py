"""Download helper for provider result files: Google hosts over https only, size-capped."""

import os
import random
import time
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests
from requests.exceptions import RequestException as ReqRequestException

from .errors import APITransientError, APIPermanentError


_DEFAULT_SESSION = requests.Session()

DEFAULT_MAX_BYTES = 256 * 1024 * 1024   # 256 MiB
DEFAULT_DOWNLOAD_TIMEOUT = 60.0
MAX_REDIRECTS = 5

_GOOGLE_HOSTS = ("googleapis.com", "googleusercontent.com")


def check_google_https(url: str) -> str:
    """Return url if it is an https URL on a Google API/content host, else raise."""
    u = urlparse(url)
    host = (u.hostname or "").lower()
    if (
        u.scheme != "https"
        or "\\" in u.netloc
        or "@" in u.netloc
        or u.port not in (None, 443)
        or not any(host == d or host.endswith("." + d) for d in _GOOGLE_HOSTS)
    ):
        raise APIPermanentError("download", 400, "Refusing to download from a non-Google or non-https URL.")
    return url


def stream_to_file(
    url: str,
    file_path: str,
    *,
    retries: int = 3,
    timeout: float = DEFAULT_DOWNLOAD_TIMEOUT,
    chunk_size: int = 8192,
    max_bytes: int = DEFAULT_MAX_BYTES,
    session: Optional[requests.Session] = None,
) -> int:
    """Stream a Google-hosted https URL to disk with retry and a size cap.

    Redirects are followed manually (at most MAX_REDIRECTS) and every hop must
    pass check_google_https. Returns the number of bytes written; removes any
    partial file on failure.
    """
    last_error: Optional[Exception] = None
    requester = session or _DEFAULT_SESSION

    for attempt in range(retries + 1):
        try:
            target = check_google_https(url)
            for _ in range(MAX_REDIRECTS + 1):
                response = requester.get(target, stream=True, timeout=timeout, allow_redirects=False)
                if not response.is_redirect:
                    break
                location = response.headers.get("Location", "")
                response.close()
                target = check_google_https(urljoin(target, location))
            else:
                raise APIPermanentError("download", 310, "Too many redirects.")

            with response:
                response.raise_for_status()
                total = 0
                with open(file_path, "wb") as fh:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > max_bytes:
                            raise APIPermanentError(
                                "download", 413,
                                f"Response exceeded max_bytes={max_bytes}",
                            )
                        fh.write(chunk)
                return total

        except APIPermanentError:
            if os.path.exists(file_path):
                os.unlink(file_path)
            raise
        except ReqRequestException as exc:
            last_error = exc
            if os.path.exists(file_path):
                os.unlink(file_path)
            if attempt < retries:
                time.sleep((2.0 * (2 ** attempt)) * random.uniform(0.8, 1.2))

    raise APITransientError(
        "download", 0,
        f"stream_to_file failed after {retries + 1} attempts: {last_error}",
    )
