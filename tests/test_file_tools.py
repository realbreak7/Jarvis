"""Unit tests for read-only local file tools (no network/GPU)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from file_tools import (
    FileToolsConfig,
    FileToolError,
    QUERY_MAX_LEN,
    files_list_handler,
    files_read_handler,
    files_search_handler,
    resolve_allowed_path,
)
from inference_backend import ToolCall
from tool_registry import default_registry, validate_tool_arguments


def _cfg(root: Path, vault: Path | None = None) -> FileToolsConfig:
    return FileToolsConfig(roots=(root.resolve(),), vault_root=vault.resolve() if vault else None)


class ResolveAllowedPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = _cfg(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_rejects_traversal(self) -> None:
        with self.assertRaises(FileToolError) as ctx:
            resolve_allowed_path(self.config, "../etc/passwd", must_be_file=True)
        self.assertEqual(ctx.exception.code, "path_not_allowed")

    def test_rejects_absolute_ref(self) -> None:
        with self.assertRaises(FileToolError):
            resolve_allowed_path(self.config, "/etc/passwd", must_be_file=True)

    def test_valid_relative_file(self) -> None:
        rel = self.root / "docs" / "state.md"
        rel.parent.mkdir(parents=True, exist_ok=True)
        rel.write_text("# ok", encoding="utf-8")
        path, clean, _idx = resolve_allowed_path(
            self.config, "docs/state.md", must_be_file=True
        )
        self.assertTrue(path.is_file())
        self.assertEqual(clean, "docs/state.md")

    def test_vault_redirect(self) -> None:
        vault = self.root / "vault"
        vault.mkdir()
        note = vault / "Notes" / "x.md"
        note.parent.mkdir(parents=True)
        note.write_text("body", encoding="utf-8")
        cfg = _cfg(self.root, vault=vault)
        with self.assertRaises(FileToolError) as ctx:
            resolve_allowed_path(cfg, "vault/Notes/x.md", must_be_file=True)
        self.assertEqual(ctx.exception.code, "vault_redirect")

    @unittest.skipUnless(hasattr(os, "symlink"), "no symlink support")
    def test_symlink_escape_rejected(self) -> None:
        secret = Path("/etc/passwd")
        if not secret.is_file():
            self.skipTest("/etc/passwd missing")
        link = self.root / "link"
        try:
            os.symlink(secret, link)
        except OSError:
            self.skipTest("cannot create symlink to /etc/passwd")
        with self.assertRaises(FileToolError) as ctx:
            resolve_allowed_path(self.config, "link", must_be_file=True)
        self.assertEqual(ctx.exception.code, "path_not_allowed")

    def test_denies_env_file(self) -> None:
        path = self.root / ".env"
        path.write_text("SECRET=1", encoding="utf-8")
        with self.assertRaises(FileToolError) as ctx:
            resolve_allowed_path(self.config, ".env", must_be_file=True)
        self.assertEqual(ctx.exception.code, "path_not_allowed")

    def test_denies_ssh_segment(self) -> None:
        nested = self.root / "foo" / ".ssh" / "config"
        nested.parent.mkdir(parents=True)
        nested.write_text("host x", encoding="utf-8")
        with self.assertRaises(FileToolError):
            resolve_allowed_path(self.config, "foo/.ssh/config", must_be_file=True)


class FilesListTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.handler = files_list_handler(_cfg(self.root))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_lists_three_files(self) -> None:
        for name in ("a.txt", "b.txt", "c.txt"):
            (self.root / name).write_text(name, encoding="utf-8")
        out = json.loads(self.handler({"path": "."}))
        self.assertEqual(out["status"], "ok")
        self.assertTrue(out["untrusted"])
        names = [e["name"] for e in out["entries"]]
        self.assertEqual(names, ["a.txt", "b.txt", "c.txt"])

    def test_limit_truncates(self) -> None:
        for idx in range(3):
            (self.root / f"f{idx}.txt").write_text("x", encoding="utf-8")
        out = json.loads(self.handler({"path": ".", "limit": 1}))
        self.assertTrue(out["truncated"])
        self.assertEqual(len(out["entries"]), 1)

    def test_not_a_directory(self) -> None:
        file_path = self.root / "solo.txt"
        file_path.write_text("x", encoding="utf-8")
        out = json.loads(self.handler({"path": "solo.txt"}))
        self.assertEqual(out["status"], "error")
        self.assertEqual(out["code"], "not_a_directory")

    def test_glob_filter(self) -> None:
        (self.root / "a.py").write_text("pass", encoding="utf-8")
        (self.root / "b.md").write_text("pass", encoding="utf-8")
        out = json.loads(self.handler({"path": ".", "glob": "*.py"}))
        names = [e["name"] for e in out["entries"]]
        self.assertEqual(names, ["a.py"])


class FilesReadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.handler = files_read_handler(_cfg(self.root))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_reads_utf8(self) -> None:
        (self.root / "hello.txt").write_text("Hallo Welt", encoding="utf-8")
        out = json.loads(self.handler({"path": "hello.txt"}))
        self.assertEqual(out["status"], "ok")
        self.assertTrue(out["untrusted"])
        self.assertEqual(out["content"], "Hallo Welt")

    def test_rejects_binary_extension(self) -> None:
        (self.root / "model.gguf").write_bytes(b"\x00" * 8)
        out = json.loads(self.handler({"path": "model.gguf"}))
        self.assertEqual(out["code"], "type_not_allowed")

    def test_truncates_large_read_window(self) -> None:
        data = "x" * 200
        (self.root / "big.txt").write_text(data, encoding="utf-8")
        out = json.loads(self.handler({"path": "big.txt", "limit_bytes": 50}))
        self.assertTrue(out["truncated"])
        self.assertIn("gekürzt", out["content"])

    def test_missing_file(self) -> None:
        out = json.loads(self.handler({"path": "missing.txt"}))
        self.assertEqual(out["status"], "error")
        self.assertIn(out["code"], ("not_found", "not_a_file"))


class FilesSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.handler = files_search_handler(_cfg(self.root))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_name_match_only(self) -> None:
        (self.root / "ContextBuilder.py").write_text("class Other:", encoding="utf-8")
        out = json.loads(
            self.handler(
                {"path": ".", "query": "ContextBuilder", "match_name_only": True}
            )
        )
        self.assertEqual(out["status"], "ok")
        self.assertEqual(len(out["matches"]), 1)
        self.assertEqual(out["matches"][0]["match"], "name")

    def test_content_match_line(self) -> None:
        src = self.root / "context_builder.py"
        src.write_text("line1\nclass ContextBuilder:\nline3\n", encoding="utf-8")
        out = json.loads(self.handler({"path": ".", "query": "ContextBuilder"}))
        self.assertEqual(out["matches"][0]["line"], 2)
        self.assertIn("ContextBuilder", out["matches"][0]["snippet"])

    def test_max_files_truncated(self) -> None:
        for idx in range(5):
            (self.root / f"n{idx}.txt").write_text("needle", encoding="utf-8")
        out = json.loads(
            self.handler({"path": ".", "query": "needle", "max_files": 2, "max_matches": 50})
        )
        self.assertTrue(out["truncated"])
        self.assertLessEqual(out["scanned_files"], 2)

    def test_long_query_rejected_by_handler(self) -> None:
        long_q = "x" * (QUERY_MAX_LEN + 1)
        with self.assertRaises(ValueError):
            self.handler({"path": ".", "query": long_q})


class FileToolsRegistryTests(unittest.TestCase):
    def test_tools_registered_with_explicit_roots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = default_registry(file_roots=_cfg(root))
            names = {tool.name for tool in (registry.get(n) for n in ("files_list", "files_read", "files_search")) if tool}
            self.assertEqual(names, {"files_list", "files_read", "files_search"})

    def test_validate_rejects_extra_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            registry = default_registry(file_roots=_cfg(Path(directory)))
            tool = registry.get("files_read")
            assert tool is not None
            with self.assertRaises(ValueError):
                validate_tool_arguments(
                    tool.parameters, {"path": "x.txt", "evil": True}
                )

    def test_default_env_never_mounts_slash(self) -> None:
        cfg = FileToolsConfig.from_env()
        for root in cfg.roots:
            self.assertNotEqual(root, Path("/"))


if __name__ == "__main__":
    unittest.main()