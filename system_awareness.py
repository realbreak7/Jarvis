"""Local inventory of applications, files, and the current desktop."""

from __future__ import annotations

import os
import re
import sqlite3
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_building_roots = False
_SKIP_DIR_NAMES = {
    ".ssh",
    ".gnupg",
    ".cache",
    ".local",
    ".mozilla",
    ".config",
    "node_modules",
    "__pycache__",
    "vendor",
    ".venv",
    ".git",
}
_SECRET_MARKERS = ("password", "passwd", "secret", "credential", "api_key", "apikey", "token")
_STOP = {
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer",
    "und", "oder", "mit", "von", "zu", "im", "in", "auf", "für", "fuer", "mir", "mein",
    "meine", "meinen", "bitte", "welche", "welcher", "welches", "ist", "sind", "war",
    "verfügbar", "verfuegbar", "installiert", "anwendung", "anwendungen", "programm",
    "programme", "öffnet", "oeffnet", "öffne", "oeffne", "finde", "finden", "suche",
    "suchen", "wo", "gibt", "es", "nur", "mit", "dem", "was", "wirklich", "zeigt",
    "antworte", "inventarliste", "kann", "ich", "du", "pdf", "pdfs",
    "sie", "ihn", "ihr", "ihm", "dann", "jetzt", "dort",
}
_KIND_HINTS = {"projekt", "projektordner", "ordner", "folder", "project", "datei", "pdf", "dokument"}


def search_terms(query: str) -> list[str]:
    words = re.findall(r"[a-z0-9äöüß]+", (query or "").lower())
    return [word for word in words if len(word) > 1 and word not in _STOP]


def _hay_tokens(*parts: str) -> set[str]:
    blob = " ".join(parts).lower().replace(".desktop", " ")
    return {token for token in re.findall(r"[a-z0-9äöüß]+", blob) if token}


def token_matches(query: str, *parts: str) -> bool:
    """Match whole name tokens. Short queries must not match a longer different word."""
    terms = search_terms(query)
    if not terms:
        return False
    hay = _hay_tokens(*parts)
    for term in terms:
        if term in hay:
            continue
        if len(term) >= 5 and any(token.startswith(term) for token in hay):
            continue
        return False
    return True


def state_dir() -> Path:
    root = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "jarvis"
    override = (os.getenv("JARVIS_AWARENESS_DIR") or "").strip()
    return Path(override) if override else root


def db_path() -> Path:
    return state_dir() / "awareness.sqlite"


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS apps (
            desktop_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            exec TEXT,
            path TEXT NOT NULL,
            mime TEXT,
            mtime REAL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS apps_fts USING fts5(desktop_id, name, exec, mime);
        CREATE TABLE IF NOT EXISTS files (
            path TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            kind TEXT NOT NULL,
            suffix TEXT,
            mtime REAL,
            project TEXT
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(path, name, kind, suffix, project);
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
        """
    )
    return db


def _desktop_dirs() -> list[Path]:
    home = Path.home()
    dirs = [
        Path("/usr/share/applications"),
        Path("/usr/local/share/applications"),
        home / ".local/share/applications",
    ]
    extra = (os.getenv("XDG_DATA_DIRS") or "").split(":")
    for item in extra:
        if item:
            dirs.append(Path(item) / "applications")
    seen: list[Path] = []
    for path in dirs:
        if path.is_dir() and path not in seen:
            seen.append(path)
    return seen


def _parse_desktop(path: Path) -> dict[str, str] | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    in_entry = False
    data: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            in_entry = line == "[Desktop Entry]"
            continue
        if not in_entry or "=" not in line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        data[key.strip()] = value.strip()
    if data.get("Type", "Application") != "Application":
        return None
    if data.get("NoDisplay", "").lower() == "true" or data.get("Hidden", "").lower() == "true":
        return None
    name = data.get("Name") or data.get("Name[de]") or path.stem
    return {
        "desktop_id": path.name,
        "name": name,
        "exec": data.get("Exec", ""),
        "path": str(path),
        "mime": data.get("MimeType", ""),
        "mtime": str(path.stat().st_mtime),
    }


def refresh_applications(*, force: bool = False) -> int:
    stamp = "|".join(f"{path}:{path.stat().st_mtime_ns}" for path in _desktop_dirs())
    with _LOCK:
        db = _connect()
        try:
            previous = db.execute("SELECT value FROM meta WHERE key='apps_stamp'").fetchone()
            if not force and previous and previous["value"] == stamp:
                count = db.execute("SELECT COUNT(*) AS n FROM apps").fetchone()["n"]
                return int(count)
            rows = []
            seen_ids: set[str] = set()
            for directory in _desktop_dirs():
                for path in directory.glob("*.desktop"):
                    parsed = _parse_desktop(path)
                    if parsed and parsed["desktop_id"] not in seen_ids:
                        seen_ids.add(parsed["desktop_id"])
                        rows.append(parsed)
            db.execute("DELETE FROM apps")
            db.execute("DELETE FROM apps_fts")
            for row in rows:
                db.execute(
                    "INSERT INTO apps(desktop_id, name, exec, path, mime, mtime) VALUES (?,?,?,?,?,?)",
                    (row["desktop_id"], row["name"], row["exec"], row["path"], row["mime"], float(row["mtime"])),
                )
                db.execute(
                    "INSERT INTO apps_fts(desktop_id, name, exec, mime) VALUES (?,?,?,?)",
                    (row["desktop_id"], row["name"], row["exec"], row["mime"]),
                )
            db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('apps_stamp', ?)", (stamp,))
            db.commit()
            return len(rows)
        finally:
            db.close()


def find_applications(query: str = "", limit: int = 12) -> list[dict[str, Any]]:
    refresh_applications()
    needle = " ".join((query or "").split())
    with _LOCK:
        db = _connect()
        try:
            terms = search_terms(needle)
            if not needle or not terms:
                rows = db.execute(
                    "SELECT desktop_id, name, exec, path, mime FROM apps ORDER BY name LIMIT ?",
                    (limit,),
                ).fetchall()
                return [dict(row) for row in rows]
            match = " AND ".join(f'"{part}"*' for part in terms)
            rows = db.execute(
                "SELECT a.desktop_id, a.name, a.exec, a.path, a.mime "
                "FROM apps_fts f JOIN apps a ON a.desktop_id = f.desktop_id "
                "WHERE apps_fts MATCH ? LIMIT ?",
                (match, max(limit * 4, limit)),
            ).fetchall()
            hits = [
                dict(row)
                for row in rows
                if token_matches(" ".join(terms), row["name"], row["desktop_id"])
            ]
            if not hits:
                rows = db.execute(
                    "SELECT desktop_id, name, exec, path, mime FROM apps ORDER BY name"
                ).fetchall()
                hits = [
                    dict(row)
                    for row in rows
                    if token_matches(" ".join(terms), row["name"], row["desktop_id"])
                ]
            return hits[:limit]
        finally:
            db.close()


def application_installed(query: str) -> bool:
    return bool(find_applications(query, limit=1))


def default_application(mime: str) -> dict[str, Any] | None:
    mime = (mime or "").strip()
    if not mime:
        return None
    desktop_id = ""
    try:
        desktop_id = subprocess.check_output(
            ["xdg-mime", "query", "default", mime],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        desktop_id = ""
    if not desktop_id:
        return None
    refresh_applications()
    with _LOCK:
        db = _connect()
        try:
            row = db.execute(
                "SELECT desktop_id, name, exec, path, mime FROM apps WHERE desktop_id=?",
                (desktop_id,),
            ).fetchone()
        finally:
            db.close()
    if row:
        return dict(row)
    for directory in _desktop_dirs():
        path = directory / desktop_id
        if path.is_file():
            parsed = _parse_desktop(path)
            if parsed:
                return parsed
            name = path.stem
            try:
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("Name="):
                        name = line.split("=", 1)[1].strip() or name
                        break
            except OSError:
                pass
            return {"desktop_id": desktop_id, "name": name, "exec": "", "path": str(path), "mime": mime}
    return {"desktop_id": desktop_id, "name": desktop_id, "exec": "", "path": "", "mime": mime}


def _configured_roots() -> list[Path]:
    roots: list[Path] = []
    configured = (os.getenv("JARVIS_INDEX_ROOTS") or "").strip()
    if configured:
        for item in configured.split(":"):
            path = Path(item).expanduser()
            if path.is_dir():
                roots.append(path.resolve())
    return roots


def index_roots() -> list[Path]:
    global _building_roots
    _building_roots = True
    try:
        return _index_roots()
    finally:
        _building_roots = False


def _index_roots() -> list[Path]:
    home = Path.home()
    roots: list[Path] = []
    for name in ("Desktop", "Schreibtisch", "Documents", "Dokumente", "Downloads"):
        path = home / name
        if path.is_dir():
            roots.append(path)
    roots.extend(_configured_roots())
    project = Path(__file__).resolve().parent
    if project.is_dir():
        roots.append(project)
    unique: list[Path] = []
    for path in roots:
        resolved = path.resolve()
        if resolved not in unique and _safe_path(resolved):
            unique.append(resolved)
    return unique


def _safe_path(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    home = Path.home().resolve()
    project = Path(__file__).resolve().parent
    allowed = resolved == home or home in resolved.parents or resolved == project or project in resolved.parents
    if not allowed and not _building_roots:
        for root in index_roots():
            resolved_root = root.resolve()
            if resolved == resolved_root or resolved_root in resolved.parents:
                allowed = True
                break
    if not allowed:
        return False
    parts = {part.lower() for part in resolved.parts}
    if parts & {".ssh", ".gnupg"}:
        return False
    lowered = str(resolved).lower()
    return not any(marker in lowered for marker in _SECRET_MARKERS)


def _project_for(path: Path) -> str:
    for parent in (path, *path.parents):
        if (parent / ".git").exists() or (parent / "AGENTS.md").is_file():
            return str(parent)
    return ""


def refresh_files(*, force: bool = False) -> int:
    roots = index_roots()
    stamp = "|".join(f"{path}:{path.stat().st_mtime_ns}" for path in roots)
    with _LOCK:
        db = _connect()
        try:
            previous = db.execute("SELECT value FROM meta WHERE key='files_stamp'").fetchone()
            indexed = db.execute("SELECT value FROM meta WHERE key='files_indexed_at'").fetchone()
            fresh = indexed and (time.time() - float(indexed["value"])) < 600
            if not force and previous and previous["value"] == stamp and fresh:
                return int(db.execute("SELECT COUNT(*) AS n FROM files").fetchone()["n"])
        finally:
            db.close()
    rows: list[tuple[str, str, str, str, float, str]] = []
    seen_paths: set[str] = set()
    scanned = 0
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                name for name in dirnames if not name.startswith(".") and name not in _SKIP_DIR_NAMES
            ]
            current = Path(dirpath)
            if not _safe_path(current):
                dirnames[:] = []
                continue
            entries = [current]
            entries.extend(current / name for name in filenames if not name.startswith("."))
            for path in entries:
                scanned += 1
                if scanned > 25000:
                    break
                if not _safe_path(path):
                    continue
                key = str(path)
                if key in seen_paths:
                    continue
                seen_paths.add(key)
                try:
                    stat = path.stat()
                except OSError:
                    continue
                kind = "dir" if path.is_dir() else "file"
                rows.append(
                    (
                        str(path),
                        path.name,
                        kind,
                        path.suffix.lower(),
                        float(stat.st_mtime),
                        _project_for(path if path.is_dir() else path.parent),
                    )
                )
            if scanned > 25000:
                break
    with _LOCK:
        db = _connect()
        try:
            db.execute("DELETE FROM files")
            db.execute("DELETE FROM files_fts")
            db.executemany(
                "INSERT INTO files(path, name, kind, suffix, mtime, project) VALUES (?,?,?,?,?,?)",
                rows,
            )
            db.executemany(
                "INSERT INTO files_fts(path, name, kind, suffix, project) VALUES (?,?,?,?,?)",
                [(row[0], row[1], row[2], row[3], row[5]) for row in rows],
            )
            db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('files_stamp', ?)", (stamp,))
            db.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('files_indexed_at', ?)",
                (str(time.time()),),
            )
            db.commit()
            return len(rows)
        finally:
            db.close()


def find_files(query: str, limit: int = 8) -> list[dict[str, Any]]:
    refresh_files()
    needle = " ".join((query or "").split())
    if not needle:
        return []
    terms = search_terms(needle)
    hints = {word for word in re.findall(r"[a-z0-9äöüß]+", needle.lower()) if word in _KIND_HINTS}
    match_terms = [term for term in terms if term not in _KIND_HINTS]
    if not match_terms:
        match_terms = terms
    if not match_terms:
        return []
    with _LOCK:
        db = _connect()
        try:
            match = " OR ".join(f'"{word}"*' for word in match_terms)
            suffix_clause = " AND f.suffix = '.pdf'" if "pdf" in hints else ""
            rows = db.execute(
                "SELECT f.path, f.name, f.kind, f.suffix, f.mtime, f.project "
                "FROM files_fts x JOIN files f ON f.path = x.path "
                "WHERE files_fts MATCH ?" + suffix_clause + " LIMIT ?",
                (match, max(limit * 8, 24)),
            ).fetchall()
            if not rows:
                like = f"%{match_terms[0]}%"
                rows = db.execute(
                    "SELECT path, name, kind, suffix, mtime, project FROM files "
                    "WHERE name LIKE ? OR path LIKE ? LIMIT ?",
                    (like, like, max(limit * 4, 16)),
                ).fetchall()
        finally:
            db.close()
    scored: list[tuple[int, float, dict[str, Any]]] = []
    for row in rows:
        item = dict(row)
        hay = _hay_tokens(str(item.get("name") or ""), str(item.get("path") or ""), str(item.get("project") or ""))
        matched = 0
        for term in match_terms:
            if term in hay or (len(term) >= 5 and any(token.startswith(term) for token in hay)):
                matched += 1
        if matched == 0:
            continue
        score = matched * 4
        name = str(item.get("name") or "").lower()
        if name in match_terms or Path(name).stem in match_terms:
            score += 6
        if "pdf" in hints and item.get("suffix") == ".pdf":
            score += 5
        elif "pdf" in hints:
            continue
        if hints & {"projekt", "projektordner", "ordner", "folder", "project"} and item.get("kind") == "dir":
            score += 4
        item["score"] = score
        scored.append((score, float(item.get("mtime") or 0), item))
    scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    return [item for _score, _mtime, item in scored[:limit]]


def desktop_snapshot() -> dict[str, Any]:
    from desktop_session import active_window, list_windows

    windows = list_windows(30)
    active = active_window()
    running: list[str] = []
    try:
        output = subprocess.check_output(["ps", "-eo", "comm="], text=True, timeout=2)
        running = sorted({line.strip() for line in output.splitlines() if line.strip()})[:40]
    except (OSError, subprocess.SubprocessError):
        running = []
    return {
        "ok": True,
        "active_window": None if not active else {"title": active.get("title"), "app": active.get("app")},
        "open_windows": [
            {"title": window.get("title"), "app": window.get("app")}
            for window in windows
            if window.get("title")
        ],
        "running": running,
        "capabilities": {
            "kwin": True,
            "inventory": True,
            "file_index": True,
        },
        "observed_at": time.time(),
    }


def awareness_context(prompt: str) -> str:
    """Short retrieved system facts for the current request."""
    text = (prompt or "").lower()
    lines: list[str] = []
    if any(word in text for word in ("app", "programm", "install", "vscode", "code", "pdf", "öffne", "oeffne", "start")):
        hits = find_applications(prompt, limit=5)
        if hits:
            lines.append("Installierte Treffer: " + "; ".join(f"{item['name']} ({item['desktop_id']})" for item in hits))
        if "pdf" in text:
            default = default_application("application/pdf")
            if default:
                lines.append(f"PDF-Standard: {default.get('name')} ({default.get('desktop_id')})")
    if any(word in text for word in ("datei", "ordner", "projekt", "pdf", "wo ist", "finde", "öffne", "oeffne")):
        files = find_files(prompt, limit=4)
        if files:
            lines.append("Dateien: " + "; ".join(item["path"] for item in files))
    if any(word in text for word in ("fenster", "aktiv", "gerade", "bildschirm")):
        snap = desktop_snapshot()
        active = snap.get("active_window") or {}
        if active.get("title"):
            lines.append(f"Aktives Fenster: {active.get('title')}")
    if not lines:
        return ""
    return "Systemwissen (geprüft, keine Vermutung):\n" + "\n".join(lines)
