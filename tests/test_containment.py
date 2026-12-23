"""File containment, API key node, client factory and model-id validation."""

import copy
import json
import os
import pickle
import sys
from importlib import import_module
from types import SimpleNamespace

import folder_paths
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))
_pkg = import_module("ComfyUI-NanoBanana2")
extra = import_module("ComfyUI-NanoBanana2.extra_nodes")
client_mod = import_module("ComfyUI-NanoBanana2.gemini_client")
auth = import_module("ComfyUI-NanoBanana2.shared.auth")

NODES = _pkg.NODE_CLASS_MAPPINGS
get_api_key = client_mod.get_api_key
typed_key, check_key = auth.typed_key, auth.check_key


def _in_dir(kind, name="f.txt", data=b"hi"):
    path = os.path.join(getattr(folder_paths, f"get_{kind}_directory")(), name)
    with open(path, "wb") as f:
        f.write(data)
    return path


# ---------------------------------------------------------------------------
# _contained_path / FilesUpload
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["input", "output", "temp"])
def test_contained_path_accepts_comfy_folders(kind):
    path = _in_dir(kind)
    assert extra._contained_path(path) == os.path.realpath(path)


def test_contained_path_rejects_outside(tmp_path):
    outside = tmp_path / "secret.txt"
    outside.write_text("x")
    with pytest.raises(ValueError, match="input, output or temp folder"):
        extra._contained_path(str(outside))


def test_contained_path_rejects_traversal():
    traversal = os.path.join(folder_paths.get_input_directory(), "..", "..", "etc", "passwd")
    with pytest.raises(ValueError):
        extra._contained_path(traversal)


def test_contained_path_rejects_symlink_escape(tmp_path):
    target = tmp_path / "secret.txt"
    target.write_text("x")
    link = os.path.join(folder_paths.get_input_directory(), "link.txt")
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    try:
        with pytest.raises(ValueError):
            extra._contained_path(link)
    finally:
        os.unlink(link)


def test_files_upload_sends_resolved_path(monkeypatch):
    uploaded = []
    files = SimpleNamespace(upload=lambda file, config: uploaded.append(file) or SimpleNamespace(uri="u", name="n"))
    monkeypatch.setattr(extra, "get_client", lambda key: SimpleNamespace(files=files))
    path = _in_dir("input", "doc.pdf")
    assert NODES["NanoBanana_FilesUpload"]().upload("key", path) == ("u", "n")
    assert uploaded == [os.path.realpath(path)]
    uploaded.clear()
    NODES["NanoBanana_FilesUpload"]().upload("key", "doc.pdf")
    assert uploaded == [os.path.realpath(path)]


def test_files_upload_rejects_outside_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(extra, "get_client", lambda key: pytest.fail("client must not be built"))
    outside = tmp_path / "a.txt"
    outside.write_text("x")
    node = NODES["NanoBanana_FilesUpload"]()
    for p in (str(outside), str(tmp_path / "missing.txt")):
        with pytest.raises(ValueError, match="must be inside"):
            node.upload("key", p)


@pytest.mark.parametrize("share", [r"\\198.51.100.9\share", "//198.51.100.9/share", r"\\198.51.100.9\share [input]"])
def test_files_upload_never_resolves_a_bare_share(monkeypatch, share):
    # os.path.isabs returns False for a bare share on Python 3.10
    monkeypatch.setattr(os.path, "isabs", lambda path: False)
    monkeypatch.setattr(folder_paths, "get_annotated_filepath", lambda name: pytest.fail("share was looked up"))
    with pytest.raises(ValueError, match="must be inside"):
        NODES["NanoBanana_FilesUpload"]().upload("key", share)


@pytest.mark.parametrize("name", ["missing.txt", ""])
def test_files_upload_reports_missing_file_inside_input(monkeypatch, name):
    monkeypatch.setattr(extra, "get_client", lambda key: pytest.fail("client must not be built"))
    with pytest.raises(ValueError, match="file not found"):
        NODES["NanoBanana_FilesUpload"]().upload("key", name)


# ---------------------------------------------------------------------------
# EmbedSave subdirectory
# ---------------------------------------------------------------------------

def test_embed_save_stays_in_output():
    out = NODES["NanoBanana_EmbedSave"]().save(json.dumps([0.1, 0.2]), "v", subdirectory="embeddings")
    root = os.path.realpath(folder_paths.get_output_directory())
    assert os.path.commonpath([os.path.realpath(out[0]), root]) == root


@pytest.mark.parametrize("sub", ["..", "."])
def test_embed_save_rejects_dot_subdirectories(sub):
    with pytest.raises(ValueError):
        NODES["NanoBanana_EmbedSave"]().save(json.dumps([0.1]), "v", subdirectory=sub)


def test_embed_save_rejects_symlinked_subdirectory(tmp_path):
    link = os.path.join(folder_paths.get_output_directory(), "escape")
    try:
        os.symlink(tmp_path, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    try:
        with pytest.raises(ValueError, match="inside the output directory"):
            NODES["NanoBanana_EmbedSave"]().save(json.dumps([0.1]), "v", subdirectory="escape")
        assert not list(tmp_path.iterdir())
    finally:
        os.unlink(link)


# ---------------------------------------------------------------------------
# API key node never reads the environment
# ---------------------------------------------------------------------------

def test_api_key_node_ignores_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFromEnv")
    node = NODES["NanoBanana_APIKey"]()
    assert node.provide_key("") == ("",)
    (key,) = node.provide_key("  AIzaTyped ")
    assert get_api_key(key) == "AIzaTyped"
    assert typed_key(node.provide_key(key)[0]) == "AIzaTyped"


def test_format_strings_and_copies_do_not_reach_the_key():
    """Format Text nodes evaluate "{a._api_key}" on whatever is linked to them."""
    key = auth.ApiKey("hidden-value")
    for template in ("{a._api_key}", "{a.__dict__}", "{a.__dict__[_api_key]}"):
        with pytest.raises(AttributeError):
            template.format(a=key)
    with pytest.raises(TypeError):
        vars(key)
    assert typed_key(copy.copy(key)) == typed_key(copy.deepcopy([key])[0]) == "hidden-value"
    assert b"hidden-value" not in pickle.dumps(key)
    with pytest.raises(ValueError, match="directly"):
        check_key(str(key), "Test")


def test_linked_api_key_never_shows_up_as_text():
    """A workflow can link the key node into any text input."""
    (key,) = NODES["NanoBanana_APIKey"]().provide_key("AIzaTyped")
    seen = [str(key), repr(key), f"{key}", "%s" % key, key + "x", key.strip(), json.dumps({"k": key}), key.encode().decode()]
    assert not any("AIza" in s for s in seen)


@pytest.mark.parametrize("bad", ["AIza\nX", "AIza\rX", "AIza\x00X", "AIzaé"])
def test_malformed_key_is_rejected_without_showing_it(bad):
    with pytest.raises(ValueError) as e:
        get_api_key(bad)
    assert "AIza" not in str(e.value)


def test_consumers_still_fall_back_to_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFromEnv")
    assert client_mod.get_api_key("") == "AIzaFromEnv"


# ---------------------------------------------------------------------------
# Client factory
# ---------------------------------------------------------------------------

def test_client_uses_v1beta_and_caches_by_hash(monkeypatch):
    built = []
    monkeypatch.setattr(client_mod, "_build_client", lambda key, timeout: built.append((key, timeout)) or object())
    client_mod.clear_client_cache()
    a = client_mod.get_client("AIzaOne")
    assert client_mod.get_client("AIzaOne") is a
    assert client_mod.get_client("AIzaTwo") is not a
    assert len(built) == 2
    assert all("AIza" not in str(k) for k in client_mod._client_cache)
    client_mod.clear_client_cache()


def test_build_client_sets_api_version_and_timeout(monkeypatch):
    from google import genai
    seen = {}
    monkeypatch.setattr(genai, "Client", lambda **kw: seen.update(kw) or object())
    client_mod._build_client("AIzaKey", 1234)
    assert seen["http_options"].pop("retry_options")["attempts"] == 1
    assert seen["http_options"] == {"timeout": 1234, "api_version": "v1beta"}


def test_no_proxy_plumbing_left():
    assert not hasattr(client_mod, "proxies_for_requests")
    assert "NanoBanana_NetworkRoute" not in NODES
    for cls in NODES.values():
        inputs = cls.INPUT_TYPES()
        for section in ("required", "optional"):
            assert "network" not in inputs.get(section, {})


# ---------------------------------------------------------------------------
# Model ids
# ---------------------------------------------------------------------------

def test_resolve_model_validates_both_sources():
    assert client_mod.resolve_model("gemini-3.8-flash", "") == "gemini-3.8-flash"
    assert client_mod.resolve_model("gemini-3.8-flash", " my-model.1 ") == "my-model.1"
    for bad in ("../x", "a/b", "a:b", "a b", "a?b=1"):
        with pytest.raises(ValueError):
            client_mod.resolve_model("gemini-3.8-flash", bad)


def test_text_node_rejects_bad_custom_model(monkeypatch):
    monkeypatch.setattr(extra, "get_client", lambda key: pytest.fail("client must not be built"))
    with pytest.raises(ValueError, match="Invalid model ID"):
        NODES["NanoBanana_TextGenCode"]().generate("key", "gemini-3.8-flash", "hi", custom_model="models/x:predict")


def test_check_model_available():
    assert client_mod.check_model_available("gemini-3.8-flash") == "gemini-3.8-flash"
    with pytest.raises(ValueError, match="gemini-nano-banana-3"):
        client_mod.check_model_available("imagen-4.0-generate-001")


def test_contained_path_never_resolves_unc(monkeypatch):
    seen = []
    realpath = os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda p, *a, **k: seen.append(str(p)) or realpath(p, *a, **k))
    for value in (r"\\attacker.invalid\share\x.png", "//attacker.invalid/share/x.png"):
        with pytest.raises(ValueError, match="input, output or temp folder"):
            extra._contained_path(value)
    assert not any("attacker" in p for p in seen)
