"""Tests for shared/retry.py: Google-only https downloads, redirect checks, size cap."""

from unittest.mock import MagicMock

import pytest

from shared.errors import APIPermanentError
from shared.retry import check_google_https, stream_to_file


def _response(chunks=(b"x",), status=200, location=None):
    resp = MagicMock()
    resp.status_code = status
    resp.is_redirect = location is not None
    resp.headers = {"Location": location} if location else {}
    resp.iter_content.return_value = iter(chunks)
    resp.__enter__.return_value = resp
    return resp


class TestCheckGoogleHttps:
    @pytest.mark.parametrize("url", [
        "https://generativelanguage.googleapis.com/v1beta/files/abc:download?alt=media",
        "https://storage.googleapis.com/bucket/v.mp4",
        "https://lh3.googleusercontent.com/v.mp4",
    ])
    def test_accepts_google_https(self, url):
        assert check_google_https(url) == url

    @pytest.mark.parametrize("url", [
        "http://generativelanguage.googleapis.com/v1beta/files/abc",
        "https://example.com/v.mp4",
        "https://evilgoogleapis.com/v.mp4",
        "https://googleapis.com.evil.com/v.mp4",
        "https://evil.com\\@storage.googleapis.com/v.mp4",
        "https://user@storage.googleapis.com/v.mp4",
        "https://storage.googleapis.com:8443/v.mp4",
        "https://127.0.0.1/v.mp4",
        "file:///etc/passwd",
    ])
    def test_rejects_everything_else(self, url):
        with pytest.raises(APIPermanentError):
            check_google_https(url)


class TestStreamToFile:
    def test_writes_file(self, tmp_path):
        session = MagicMock()
        session.get.return_value = _response([b"abc", b"def"])
        out = tmp_path / "v.mp4"
        n = stream_to_file("https://storage.googleapis.com/v.mp4", str(out), retries=0, session=session)
        assert n == 6 and out.read_bytes() == b"abcdef"
        assert session.get.call_args.kwargs["allow_redirects"] is False

    def test_size_cap_removes_partial_file(self, tmp_path):
        session = MagicMock()
        session.get.return_value = _response([b"x" * 100])
        out = tmp_path / "v.mp4"
        with pytest.raises(APIPermanentError):
            stream_to_file("https://storage.googleapis.com/v.mp4", str(out),
                           retries=0, max_bytes=10, session=session)
        assert not out.exists()

    def test_rejects_non_google_url_without_request(self, tmp_path):
        session = MagicMock()
        with pytest.raises(APIPermanentError):
            stream_to_file("https://example.com/v.mp4", str(tmp_path / "v.mp4"), session=session)
        session.get.assert_not_called()

    def test_redirect_to_non_google_host_is_refused(self, tmp_path):
        session = MagicMock()
        session.get.return_value = _response(location="http://169.254.169.254/latest/meta-data")
        with pytest.raises(APIPermanentError):
            stream_to_file("https://storage.googleapis.com/v.mp4", str(tmp_path / "v.mp4"), session=session)
        assert session.get.call_count == 1

    def test_redirect_within_google_is_followed(self, tmp_path):
        session = MagicMock()
        session.get.side_effect = [
            _response(location="https://lh3.googleusercontent.com/real.mp4"),
            _response([b"ok"]),
        ]
        out = tmp_path / "v.mp4"
        stream_to_file("https://storage.googleapis.com/v.mp4", str(out), retries=0, session=session)
        assert out.read_bytes() == b"ok"

    def test_redirect_loop_is_capped(self, tmp_path):
        session = MagicMock()
        session.get.side_effect = lambda *a, **k: _response(location="https://storage.googleapis.com/again")
        with pytest.raises(APIPermanentError):
            stream_to_file("https://storage.googleapis.com/v.mp4", str(tmp_path / "v.mp4"), session=session)
        assert session.get.call_count == 6
