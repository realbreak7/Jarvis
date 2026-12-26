"""Read-only local file tools under JARVIS_FILE_ROOTS (no shell, no writes)."""

from __future__ import annotations

import fnmatch
import json
import os
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

READ_HARD_MAX_BYTES = 512 * 1024
READ_DEFAULT_LIMIT_BYTES = 512 * 1024
LIST_DEFAULT_LIMIT = 50
LIST_MAX_LIMIT = 200
SEARCH_DEFAULT_MAX_FILES = 30
SEARCH_MAX_FILES = 100
SEARCH_DEFAULT_MAX_MATCHES = 20
SEARCH_MAX_MATCHES = 50
QUERY_MAX_LEN = 200

_TEXT_EXTENSIONS = frozenset(
    {
        ".md",
        ".txt",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".toml",
        ".py",
        ".sh",
        ".js",
        ".ts",
        ".css",
        ".html",
        ".log",
        ".csv",
        ".ini",
        ".cfg",
        ".rst",
        ".xml",
    }
)

_BINARY_EXTENSIONS = frozenset(
    {
        ".gguf",
        ".bin",
        ".so",
        ".exe",
        ".dll",
        ".jar",
        ".zip",
        ".7z",
        ".tar",
        ".gz",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".mp3",
        ".mp4",
        ".wasm",
        ".pyc",
        ".pdf",
    }
)

_DENIED_DIR_NAMES = frozenset({".ssh", ".gnupg"})
_DENIED_BASENAMES = frozenset({".env", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"})
_DENIED_BASENAME_PREFIXES = (".env.",)
_DENIED_BASENAME_PATTERNS = (
    re.compile(r"^credentials", re.I),
    re.compile(r"\.pem$", re.I),
    re.compile(r"\.key$", re.I),
)

_SYSTEM_PREFIXES = (Path("/etc"), Path("/usr"), Path("/proc"), Path("/sys"), Path("/dev"))


class FileToolError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class FileToolsConfig:
    roots: tuple[Path, ...]
    vault_root: Path | None = None

    @classmethod
    def from_env(cls) -> FileToolsConfig:
        raw = (os.environ.get("JARVIS_FILE_ROOTS") or "").strip()
        if raw:
            candidates = [part.strip() for part in raw.split(":") if part.strip()]
        else:
            home = Path.home()
            doc = home / "Documents"
            if not doc.is_dir() and (home / "Dokumente").is_dir():
                doc = home / "Dokumente"
            candidates = [str(doc), str(home / "Downloads")]
        roots: list[Path] = []
        seen: set[str] = set()
        for item in candidates:
            try:
                path = Path(item).expanduser().resolve()
            except OSError:
                continue
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            if path.is_dir() and _root_path_allowed(path):
                roots.append(path)
        return cls(roots=tuple(roots))

    def with_vault_root(self, root: Path | str) -> FileToolsConfig:
        try:
            vault = Path(root).expanduser().resolve()
        except OSError:
            return self
        return replace(self, vault_root=vault)


def _root_path_allowed(path: Path) -> bool:
    """Never allow filesystem root or obvious system trees as configured roots."""
    if path == Path("/"):
        return False
    for prefix in _SYSTEM_PREFIXES:
        try:
            if path.is_relative_to(prefix):
                return False
        except (ValueError, OSError):
            pass
    return True


def _payload(data: dict[str, Any], *, untrusted: bool = True) -> str:
    out = dict(data)
    out.setdefault("untrusted", untrusted)
    return json.dumps(out, ensure_ascii=False)


def _error(code: str, message: str) -> str:
    return _payload({"status": "error", "code": code, "message": message})


def _normalize_ref(ref: str) -> str:
    raw = str(ref or "").strip().replace("\\", "/")
    if not raw or raw == ".":
        return "."
    if raw.startswith("/"):
        raise FileToolError("path_not_allowed", "Pfad muss relativ zu erlaubten Wurzeln sein.")
    parts = Path(raw).parts
    if not parts or ".." in parts or any(p == "" for p in parts):
        raise FileToolError("path_not_allowed", "Ungültiger relativer Pfad.")
    return str(Path(*parts)).replace("\\", "/")


def _basename_denied(name: str) -> bool:
    lower = name.lower()
    if lower in _DENIED_BASENAMES or name in _DENIED_BASENAMES:
        return True
    if lower.startswith(_DENIED_BASENAME_PREFIXES) or lower.endswith(".env"):
        return True
    for pattern in _DENIED_BASENAME_PATTERNS:
        if pattern.search(name):
            return True
    return False


def _segment_denied(part: str) -> bool:
    if part in _DENIED_DIR_NAMES or _basename_denied(part):
        return True
    return False


def _path_policy_denied(resolved: Path) -> str | None:
    for part in resolved.parts:
        if _segment_denied(part):
            return "secret_or_denied_segment"
    suffix = resolved.suffix.lower()
    return None


def _hardlink_denied(path: Path, roots: tuple[Path, ...]) -> bool:
    """Refuse a second name for a denied file. The alias itself can look ordinary."""
    try:
        if not path.is_file():
            return False
        info = path.stat()
    except OSError:
        return False
    if info.st_nlink <= 1:
        return False
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [name for name in dirnames if not _segment_denied(name)]
            for name in filenames:
                if not _basename_denied(name):
                    continue
                try:
                    other = os.stat(Path(dirpath) / name, follow_symlinks=False)
                except OSError:
                    continue
                if other.st_ino == info.st_ino and other.st_dev == info.st_dev:
                    return True
    return False


def _extension_allowed_for_read(path: Path) -> bool:
    suffix = path.suffix.lower()
    if suffix in _BINARY_EXTENSIONS:
        return False
    if suffix in _TEXT_EXTENSIONS:
        return True
    if not suffix:
        return False
    return False


def _is_under_vault(candidate: Path, vault_root: Path | None) -> bool:
    if vault_root is None:
        return False
    try:
        vault = vault_root.resolve()
        cand = candidate.resolve()
    except OSError:
        return False
    return cand == vault or vault in cand.parents


def _relative_to_root(candidate: Path, root: Path) -> bool:
    try:
        root_r = root.resolve()
        cand_r = candidate.resolve()
    except OSError:
        return False
    return cand_r == root_r or root_r in cand_r.parents


def _walk_with_symlink_check(root: Path, ref: Path) -> Path:
    """Build root/ref and ensure no symlink escapes allowed root."""
    current = root
    for part in ref.parts:
        current = current / part
        if current.is_symlink():
            try:
                resolved = current.resolve()
            except OSError as exc:
                raise FileToolError("path_not_allowed", str(exc)) from exc
            if not _relative_to_root(resolved, root):
                raise FileToolError("path_not_allowed", "Symlink zeigt außerhalb erlaubter Wurzeln.")
            current = resolved
    try:
        return (root / ref).resolve()
    except OSError as exc:
        raise FileToolError("not_found", str(exc)) from exc


def resolve_allowed_path(
    config: FileToolsConfig,
    ref: str,
    *,
    must_be_dir: bool = False,
    must_be_file: bool = False,
) -> tuple[Path, str, int]:
    """Return (absolute path, normalized ref, root_index)."""
    if not config.roots:
        raise FileToolError("path_not_allowed", "Keine erlaubten Dateiwurzeln konfiguriert.")
    clean = _normalize_ref(ref)
    rel = Path() if clean == "." else Path(clean)
    last_error: FileToolError | None = None
    for index, root in enumerate(config.roots):
        try:
            candidate = _walk_with_symlink_check(root, rel)
        except FileToolError as exc:
            last_error = exc
            continue
        if not _relative_to_root(candidate, root):
            last_error = FileToolError("path_not_allowed", "Pfad liegt außerhalb erlaubter Wurzeln.")
            continue
        denied = _path_policy_denied(candidate)
        if denied or _hardlink_denied(candidate, config.roots):
            raise FileToolError("path_not_allowed", "Pfad ist aus Sicherheitsgründen gesperrt.")
        if _is_under_vault(candidate, config.vault_root):
            raise FileToolError(
                "vault_redirect",
                "Vault-Pfade über memory_list / memory_read / memory_search — nicht files_*.",
            )
        if must_be_dir and not candidate.is_dir():
            raise FileToolError("not_a_directory", "Erwartet ein Verzeichnis.")
        if must_be_file and not candidate.is_file():
            raise FileToolError("not_a_file", "Erwartet eine Datei.")
        return candidate, clean, index
    if last_error:
        raise last_error
    raise FileToolError("path_not_allowed", "Pfad liegt außerhalb erlaubter Wurzeln.")


def _read_file_text(path: Path, *, offset: int, limit: int) -> tuple[str, int, bool]:
    if not _extension_allowed_for_read(path):
        raise FileToolError("type_not_allowed", "Dateityp für files_read nicht erlaubt.")
    size = path.stat().st_size
    offset = max(0, min(offset, size))
    limit = max(1, min(limit, READ_HARD_MAX_BYTES))
    truncated = offset + limit < size
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags)
    try:
        with os.fdopen(fd, "rb", closefd=True) as handle:
            fd = -1
            handle.seek(offset)
            raw = handle.read(limit)
    finally:
        if fd >= 0:
            os.close(fd)
    content = raw.decode("utf-8", errors="replace")
    if truncated:
        content = content + "\n…[gekürzt]"
    return content, size, truncated


def _mtime_iso(path: Path) -> str:
    ts = path.stat().st_mtime
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


def files_list_handler(config: FileToolsConfig) -> Callable[[dict[str, Any]], str]:
    def handler(args: dict[str, Any]) -> str:
        path_arg = str(args.get("path") or "").strip() or "."
        glob_pat = str(args.get("glob") or "").strip()
        limit = int(args.get("limit") or LIST_DEFAULT_LIMIT)
        limit = max(1, min(limit, LIST_MAX_LIMIT))
        try:
            directory, clean, root_index = resolve_allowed_path(
                config, path_arg, must_be_dir=True
            )
        except FileToolError as exc:
            return _error(exc.code, exc.message)
        entries: list[dict[str, Any]] = []
        truncated = False
        try:
            with os.scandir(directory) as scan:
                names = sorted((entry.name for entry in scan), key=str.lower)
        except OSError as exc:
            return _error("io_error", str(exc))
        for name in names:
            if glob_pat and not fnmatch.fnmatch(name, glob_pat):
                continue
            child = directory / name
            try:
                if child.is_symlink():
                    resolved = child.resolve()
                    if not any(_relative_to_root(resolved, r) for r in config.roots):
                        continue
                    child = resolved
                if _segment_denied(name) or _basename_denied(name):
                    continue
                if child.is_dir():
                    entry_type = "directory"
                    size = None
                elif child.is_file():
                    entry_type = "file"
                    size = child.stat().st_size
                else:
                    continue
                entries.append(
                    {
                        "name": name,
                        "type": entry_type,
                        "size": size,
                        "mtime": _mtime_iso(child),
                    }
                )
            except OSError:
                continue
            if len(entries) >= limit:
                truncated = True
                break
        return _payload(
            {
                "status": "ok",
                "path": clean,
                "root_index": root_index,
                "entries": entries,
                "truncated": truncated,
            }
        )

    return handler


def files_read_handler(config: FileToolsConfig) -> Callable[[dict[str, Any]], str]:
    def handler(args: dict[str, Any]) -> str:
        path_arg = str(args.get("path") or "").strip()
        if not path_arg:
            return _error("path_not_allowed", "path ist erforderlich.")
        offset = int(args.get("offset_bytes") or 0)
        limit = int(args.get("limit_bytes") or READ_DEFAULT_LIMIT_BYTES)
        limit = max(1, min(limit, READ_HARD_MAX_BYTES))
        try:
            file_path, clean, root_index = resolve_allowed_path(
                config, path_arg, must_be_file=True
            )
        except FileToolError as exc:
            return _error(exc.code, exc.message)
        if not file_path.exists():
            return _error("not_found", "Datei nicht gefunden.")
        try:
            content, size, truncated = _read_file_text(
                file_path, offset=offset, limit=limit
            )
        except FileToolError as exc:
            return _error(exc.code, exc.message)
        except OSError as exc:
            return _error("io_error", str(exc))
        return _payload(
            {
                "status": "ok",
                "path": clean,
                "root_index": root_index,
                "encoding": "utf-8",
                "size": size,
                "offset_bytes": max(0, offset),
                "content": content,
                "truncated": truncated,
            }
        )

    return handler


def files_search_handler(config: FileToolsConfig) -> Callable[[dict[str, Any]], str]:
    def handler(args: dict[str, Any]) -> str:
        path_arg = str(args.get("path") or "").strip() or "."
        query = str(args.get("query") or "")
        if len(query) > QUERY_MAX_LEN:
            raise ValueError(f"query darf höchstens {QUERY_MAX_LEN} Zeichen haben.")
        query = query.strip()
        if not query:
            return _error("invalid_query", "query ist erforderlich.")
        match_name_only = bool(args.get("match_name_only") or False)
        glob_pat = str(args.get("glob") or "*").strip() or "*"
        max_files = int(args.get("max_files") or SEARCH_DEFAULT_MAX_FILES)
        max_files = max(1, min(max_files, SEARCH_MAX_FILES))
        max_matches = int(args.get("max_matches") or SEARCH_DEFAULT_MAX_MATCHES)
        max_matches = max(1, min(max_matches, SEARCH_MAX_MATCHES))
        try:
            base_dir, clean, root_index = resolve_allowed_path(
                config, path_arg, must_be_dir=True
            )
        except FileToolError as exc:
            return _error(exc.code, exc.message)
        matches: list[dict[str, Any]] = []
        scanned = 0
        truncated = False
        stack: list[Path] = [base_dir]
        query_lower = query.lower()

        while stack and scanned < max_files and len(matches) < max_matches:
            current = stack.pop()
            try:
                with os.scandir(current) as scan:
                    children = sorted(scan, key=lambda e: e.name.lower())
            except OSError:
                continue
            for entry in children:
                if scanned >= max_files or len(matches) >= max_matches:
                    truncated = True
                    break
                name = entry.name
                if _segment_denied(name) or _basename_denied(name):
                    continue
                try:
                    if entry.is_symlink():
                        resolved = Path(entry.path).resolve()
                        if not any(_relative_to_root(resolved, r) for r in config.roots):
                            continue
                        child_path = resolved
                    elif entry.is_dir():
                        stack.append(Path(entry.path))
                        continue
                    elif entry.is_file():
                        child_path = Path(entry.path)
                    else:
                        continue
                except OSError:
                    continue
                if _path_policy_denied(child_path) or _hardlink_denied(child_path, config.roots):
                    continue
                if _is_under_vault(child_path, config.vault_root):
                    continue
                rel_file = str(child_path.relative_to(config.roots[root_index])).replace(
                    "\\", "/"
                )
                if not fnmatch.fnmatch(name, glob_pat):
                    continue
                scanned += 1
                name_hit = query_lower in name.lower()
                if name_hit:
                    matches.append(
                        {
                            "path": rel_file,
                            "line": None,
                            "snippet": name,
                            "match": "name",
                        }
                    )
                    if len(matches) >= max_matches:
                        truncated = True
                        break
                    continue
                if match_name_only:
                    continue
                if not _extension_allowed_for_read(child_path):
                    continue
                try:
                    size = child_path.stat().st_size
                    if size > READ_HARD_MAX_BYTES:
                        continue
                    text = child_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for line_no, line in enumerate(text.splitlines(), start=1):
                    if query_lower in line.lower():
                        snippet = line.strip()
                        if len(snippet) > 240:
                            snippet = snippet[:240] + "…"
                        matches.append(
                            {
                                "path": rel_file,
                                "line": line_no,
                                "snippet": snippet,
                                "match": "content",
                            }
                        )
                        if len(matches) >= max_matches:
                            truncated = True
                            break
                if len(matches) >= max_matches:
                    break
            if truncated:
                break
        if scanned >= max_files and stack:
            truncated = True
        return _payload(
            {
                "status": "ok",
                "path": clean,
                "root_index": root_index,
                "query": query,
                "matches": matches,
                "scanned_files": scanned,
                "truncated": truncated,
            }
        )

    return handler