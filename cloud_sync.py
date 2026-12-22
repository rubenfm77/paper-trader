"""
Cloud state sync — keeps paper-trading state in a GitHub branch so history survives
when your computer is off and Streamlit Cloud sleeps / redeploys.
=====================================================================================

How it works
------------
- The GitHub Actions workflow (`.github/workflows/worker.yml`) runs `python worker.py --cloud-once`
  every few minutes. It pulls state from the `data` branch, checks SL/TP, runs a due Auto-Pilot
  cycle, then pushes the updated state files back to the `data` branch in one commit.
- The Streamlit app pulls the same state files on start-up and periodically (public branch =
  no credentials needed to READ). If a `GITHUB_TOKEN` (fine-grained PAT with Contents: read/write
  on this repo) is configured, every change made in the app (manual trades, settings, manual
  cycles) is pushed back automatically → full two-way sync. Without a token the app is read-only.
- The data branch only ever contains state files (CSV/JSON), never code or secrets.

Design notes
------------
- `mark_dirty(name)` is called by the app's save helpers; `flush()` pushes dirty files in ONE
  commit using the Git Data API (blobs → tree → commit → update ref). On a non-fast-forward
  conflict it re-pulls/merges (CSV histories are union-merged) and retries.
- `pull()` is cheap: raw.githubusercontent.com with ETag / If-None-Match, so unchanged files
  return 304 and are ignored. CSV history files are union-merged when local has unsynced edits.
"""

from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

DEFAULT_REPO = "rubenfm77/paper-trader"
DEFAULT_BRANCH = "data"
DEFAULT_PULL_INTERVAL = 45.0     # seconds between automatic pulls in the UI
DEFAULT_FLUSH_INTERVAL = 90.0    # min seconds between throttled pushes (live tick)

# State files stored on the data branch
SYNC_FILES = [
    "positions.csv",
    "closed_trades.csv",
    "equity_history.csv",
    "trades.csv",
    "portfolio.csv",
    "auto_state.json",
    "worker_heartbeat.json",
]
HISTORY_FILES = ("closed_trades.csv", "equity_history.csv", "trades.csv", "portfolio.csv")
MERGE_KEYS = {
    "closed_trades.csv": ["symbol", "side", "entry_date", "exit_date", "exit_reason", "exit_price"],
    "equity_history.csv": ["timestamp"],
    "portfolio.csv": ["date"],
    "trades.csv": None,
}
SORT_COL = {
    "closed_trades.csv": "exit_date",
    "equity_history.csv": "timestamp",
    "portfolio.csv": "date",
    "trades.csv": "date",
}

DIRTY_FILE = os.path.join(DATA_DIR, ".sync_dirty.json")
LOCK_FILE = os.path.join(DATA_DIR, "engine.lock")

_lock = threading.RLock()
_config: dict = {}
_source = "local"
_last_pull = 0.0
_last_pull_ok = False
_remote_exists = False
_last_error = ""
_last_push = 0.0
_last_push_ok = None
_last_push_error = ""
_pull_interval = DEFAULT_PULL_INTERVAL
_etags: dict = {}


# ─── Configuration ──────────────────────────────────────────────────────

def configure(token: Optional[str] = None, repo: Optional[str] = None,
              branch: Optional[str] = None, source: Optional[str] = None,
              disabled: Optional[bool] = None, pull_interval: Optional[float] = None):
    """Override config (values from Streamlit secrets / callers). None = leave unchanged."""
    global _source, _pull_interval
    with _lock:
        if token is not None:
            _config["token"] = str(token).strip()
        if repo is not None:
            _config["repo"] = str(repo).strip().strip("/")
        if branch is not None:
            _config["branch"] = str(branch).strip()
        if disabled is not None:
            _config["disabled"] = bool(disabled)
        if source:
            _source = str(source)
        if pull_interval is not None:
            _pull_interval = float(pull_interval)


def _cfg() -> dict:
    with _lock:
        token = _config.get("token") or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
        repo = _config.get("repo") or os.environ.get("GITHUB_REPO") or DEFAULT_REPO
        branch = _config.get("branch") or os.environ.get("GITHUB_DATA_BRANCH") or DEFAULT_BRANCH
        disabled = bool(_config.get("disabled")) or os.environ.get("SYNC_DISABLED", "").strip().lower() in (
            "1", "true", "yes", "on")
        return {
            "token": str(token).strip(),
            "repo": str(repo).strip().strip("/"),
            "branch": str(branch).strip() or DEFAULT_BRANCH,
            "disabled": disabled,
        }


def has_token() -> bool:
    return bool(_cfg()["token"])


def is_read_only() -> bool:
    """True when shared cloud state exists but this process cannot write to it (no token)."""
    return bool(_remote_exists and not has_token())


def status() -> dict:
    with _lock:
        cfg = _cfg()
        return {
            "repo": cfg["repo"], "branch": cfg["branch"],
            "has_token": bool(cfg["token"]), "disabled": cfg["disabled"],
            "remote_exists": _remote_exists, "read_only": bool(_remote_exists and not cfg["token"]),
            "last_pull_ok": _last_pull_ok, "last_error": _last_error,
            "last_push_ok": _last_push_ok, "last_push_error": _last_push_error,
            "source": _source, "pull_interval": _pull_interval,
        }


# ─── Small helpers ──────────────────────────────────────────────────────

def _utcnow_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _parse_ts(value) -> Optional[float]:
    """ISO timestamp (aware or legacy naive local) -> POSIX epoch seconds."""
    try:
        s = str(value or "").strip()
        if not s:
            return None
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.astimezone()
        return dt.timestamp()
    except Exception:
        return None


def _data_path(name: str) -> str:
    return os.path.join(DATA_DIR, name)


def _atomic_write_bytes(path: str, raw: bytes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(raw)
    os.replace(tmp, path)


def _atomic_write_json(path: str, obj):
    _atomic_write_bytes(path, json.dumps(obj, indent=2, default=str).encode("utf-8"))


# ─── Dirty tracking ─────────────────────────────────────────────────────

def _load_dirty() -> set:
    try:
        with open(DIRTY_FILE, "r", encoding="utf-8") as f:
            return set(json.load(f))
    except Exception:
        return set()


def _save_dirty(dirty: set):
    try:
        if dirty:
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(DIRTY_FILE, "w", encoding="utf-8") as f:
                json.dump(sorted(dirty), f)
        elif os.path.exists(DIRTY_FILE):
            os.remove(DIRTY_FILE)
    except Exception:
        pass


def mark_dirty(filepath_or_name):
    """Remember that a synced state file has local unsynced changes."""
    try:
        name = os.path.basename(str(filepath_or_name))
        if name not in SYNC_FILES:
            return
        with _lock:
            dirty = _load_dirty()
            dirty.add(name)
            _save_dirty(dirty)
    except Exception:
        pass


def clear_dirty():
    with _lock:
        _save_dirty(set())


def dirty_files() -> set:
    with _lock:
        return _load_dirty()


# ─── DataFrame merge helpers ────────────────────────────────────────────

def _read_csv_text(text: str) -> pd.DataFrame:
    if not text or not text.strip():
        return pd.DataFrame()
    try:
        return pd.read_csv(io.StringIO(text))
    except Exception:
        return pd.DataFrame()


def _read_local_csv(path: str) -> pd.DataFrame:
    try:
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return pd.DataFrame()
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    try:
        return bool(a.fillna("").astype(str).equals(b.fillna("").astype(str)))
    except Exception:
        return False


def _normalize_merge_frame(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Normalize key columns before merging (fixes legacy mixed-timezone equity timestamps)."""
    if df is None or df.empty:
        return df
    if name == "equity_history.csv" and "timestamp" in df.columns:
        try:
            out = df.copy()
            ts = pd.to_datetime(out["timestamp"], errors="coerce", utc=True, format="mixed")
            keep = ts.notna()
            out = out[keep].copy()
            ts = ts[keep]
            if out.empty:
                return out
            out["timestamp"] = ts.dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
            if "date" in out.columns:
                out["date"] = ts.dt.strftime("%Y-%m-%d")
            return out
        except Exception:
            return df
    return df


def _merge_frames(name: str, remote_df: pd.DataFrame, local_df: pd.DataFrame) -> pd.DataFrame:
    """Union-merge a CSV history file (local rows win on key conflicts, sorted chronologically)."""
    remote_df = _normalize_merge_frame(name, remote_df)
    local_df = _normalize_merge_frame(name, local_df)
    if remote_df is None or remote_df.empty:
        return local_df if local_df is not None else pd.DataFrame()
    if local_df is None or local_df.empty:
        return remote_df
    combined = pd.concat([remote_df, local_df], ignore_index=True)
    keys = MERGE_KEYS.get(name)
    try:
        if keys and all(k in combined.columns for k in keys):
            combined = combined.drop_duplicates(subset=keys, keep="last")
        else:
            combined = combined.drop_duplicates(keep="last")
    except Exception:
        pass
    sort_col = SORT_COL.get(name)
    if sort_col and sort_col in combined.columns:
        try:
            combined = combined.sort_values(sort_col, kind="stable")
        except Exception:
            pass
    return combined.reset_index(drop=True)


def _csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# ─── Pull ───────────────────────────────────────────────────────────────

def _raw_url(cfg: dict, name: str) -> str:
    return f"https://raw.githubusercontent.com/{cfg['repo']}/{cfg['branch']}/{name}"


def _fetch_remote(cfg: dict, name: str, use_etag: bool = True):
    """Return (bytes|None, status). status 304 = unchanged, 404 = missing, 0 = network error."""
    key = (cfg["repo"], cfg["branch"], name)
    headers = {"Cache-Control": "no-cache", "User-Agent": "paper-trader-sync/1.0"}
    if cfg["token"]:
        headers["Authorization"] = f"Bearer {cfg['token']}"
    etag = _etags.get(key) if use_etag else None
    if etag:
        headers["If-None-Match"] = etag
    try:
        r = requests.get(_raw_url(cfg, name), headers=headers, timeout=15)
    except Exception:
        return None, 0
    if r.status_code == 304:
        return None, 304
    if r.status_code == 200:
        if r.headers.get("ETag"):
            _etags[key] = r.headers["ETag"]
        return r.content, 200
    return None, r.status_code


def _apply_remote(name: str, content: bytes, dirty: set) -> bool:
    """Apply one downloaded state file locally. Returns True when local state changed."""
    path = _data_path(name)
    text = content.decode("utf-8", errors="replace")
    is_dirty = name in dirty

    if name.endswith(".csv"):
        remote_df = _read_csv_text(text)
        local_df = _read_local_csv(path)
        if name in HISTORY_FILES and is_dirty:
            new_df = _merge_frames(name, remote_df, local_df)
        elif is_dirty:
            # Local unsynced change to a non-history file (e.g. positions opened in app) — keep local.
            return False
        else:
            new_df = remote_df
        if _frames_equal(new_df, local_df):
            return False
        try:
            _atomic_write_bytes(path, _csv_bytes(new_df))
            return True
        except Exception:
            return False

    # JSON files
    try:
        remote = json.loads(text)
    except Exception:
        return False
    if not isinstance(remote, dict):
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            local = json.load(f)
        if not isinstance(local, dict):
            local = {}
    except Exception:
        local = {}

    if name == "worker_heartbeat.json":
        r_ts, l_ts = _parse_ts(remote.get("at")), _parse_ts(local.get("at"))
        if is_dirty and l_ts is not None and (r_ts is None or l_ts >= r_ts):
            return False
        if local == remote:
            return False
        try:
            _atomic_write_json(path, remote)
            return True
        except Exception:
            return False

    # auto_state.json
    if is_dirty and local:
        base = dict(local)
        r_ts, l_ts = _parse_ts(remote.get("last_run")), _parse_ts(base.get("last_run"))
        if r_ts is not None and (l_ts is None or r_ts > l_ts):
            base["last_run"] = remote.get("last_run")
            base["last_report"] = remote.get("last_report")
    else:
        base = dict(remote)
    if base == local:
        return False
    try:
        _atomic_write_json(path, base)
        return True
    except Exception:
        return False


def pull(force: bool = False, merge: bool = True) -> dict:
    """Download shared state from the data branch into local `data/`.

    Safe to call often: unchanged files return HTTP 304 (ETag) and are skipped.
    Local dirty files are never overwritten; CSV histories are union-merged.
    """
    global _last_pull, _last_pull_ok, _remote_exists, _last_error
    cfg = _cfg()
    if cfg["disabled"] or "/" not in cfg["repo"]:
        return {"ok": False, "disabled": True, "reason": "disabled", "changed": [], "remote_exists": _remote_exists}
    with _lock:
        changed = []
        any_ok = False
        any_error = False
        try:
            dirty = _load_dirty()
        except Exception:
            dirty = set()
        for name in SYNC_FILES:
            content, code = _fetch_remote(cfg, name, use_etag=not force)
            if code == 304:
                any_ok = True
                continue
            if code == 404:
                continue
            if code == 200 and content is not None:
                any_ok = True
                try:
                    if _apply_remote(name, content, dirty):
                        changed.append(name)
                except Exception:
                    pass
            elif code == 0:
                any_error = True
                continue
            else:
                any_error = True
                _last_error = f"HTTP {code} fetching {name}"
        _last_pull = time.time()
        if any_ok:
            _remote_exists = True
            _last_pull_ok = True
            _last_error = ""
        elif any_error:
            _last_pull_ok = False
            if not _last_error:
                _last_error = "network error contacting GitHub"
        else:
            # branch or files do not exist yet
            _remote_exists = False
            _last_pull_ok = False
        return {"ok": any_ok, "changed": changed, "remote_exists": _remote_exists, "error": _last_error}


def pull_if_due(min_interval: Optional[float] = None, force: bool = False) -> dict:
    interval = _pull_interval if min_interval is None else float(min_interval)
    if force or (time.time() - _last_pull) >= interval:
        return pull(force=force)
    return {"ok": _last_pull_ok, "changed": [], "remote_exists": _remote_exists, "skipped": True}


# ─── Push (Git Data API) ────────────────────────────────────────────────

def _gh(cfg: dict, method: str, path: str, **kw):
    url = f"https://api.github.com/repos/{cfg['repo']}/{path}"
    headers = {
        "Authorization": f"Bearer {cfg['token']}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "paper-trader-sync/1.0",
    }
    return requests.request(method, url, headers=headers, timeout=25, **kw)


def _push_files(cfg: dict, names: list, message: str) -> dict:
    entries = []
    for name in names:
        path = _data_path(name)
        try:
            with open(path, "rb") as f:
                raw = f.read()
        except Exception:
            continue
        blob = _gh(cfg, "POST", "git/blobs", json={
            "content": base64.b64encode(raw).decode("ascii"), "encoding": "base64"})
        if blob.status_code not in (200, 201):
            return {"ok": False, "error": f"blob {blob.status_code}: {blob.text[:160]}"}
        entries.append({"path": name, "mode": "100644", "type": "blob", "sha": blob.json()["sha"]})
    if not entries:
        return {"ok": True, "sha": None, "empty": True}

    ref = _gh(cfg, "GET", f"git/ref/heads/{cfg['branch']}")
    if ref.status_code == 200:
        head_sha = ref.json()["object"]["sha"]
        parent_commit = _gh(cfg, "GET", f"git/commits/{head_sha}")
        tree_body = {"tree": entries}
        if parent_commit.status_code == 200:
            tree_body["base_tree"] = parent_commit.json()["tree"]["sha"]
        tree = _gh(cfg, "POST", "git/trees", json=tree_body)
        if tree.status_code not in (200, 201):
            return {"ok": False, "error": f"tree {tree.status_code}: {tree.text[:160]}"}
        commit = _gh(cfg, "POST", "git/commits", json={
            "message": message, "tree": tree.json()["sha"], "parents": [head_sha]})
        if commit.status_code not in (200, 201):
            return {"ok": False, "error": f"commit {commit.status_code}: {commit.text[:160]}"}
        new_sha = commit.json()["sha"]
        upd = _gh(cfg, "PATCH", f"git/refs/heads/{cfg['branch']}", json={"sha": new_sha, "force": False})
        if upd.status_code in (409, 422):
            return {"conflict": True}
        if upd.status_code not in (200, 201):
            return {"ok": False, "error": f"ref update {upd.status_code}: {upd.text[:160]}"}
        return {"ok": True, "sha": new_sha}

    if ref.status_code == 404:
        # Branch does not exist yet — create it as an orphan branch containing only state files.
        tree = _gh(cfg, "POST", "git/trees", json={"tree": entries})
        if tree.status_code not in (200, 201):
            return {"ok": False, "error": f"tree {tree.status_code}: {tree.text[:160]}"}
        commit = _gh(cfg, "POST", "git/commits", json={
            "message": message, "tree": tree.json()["sha"], "parents": []})
        if commit.status_code not in (200, 201):
            return {"ok": False, "error": f"commit {commit.status_code}: {commit.text[:160]}"}
        new_sha = commit.json()["sha"]
        created = _gh(cfg, "POST", "git/refs", json={
            "ref": f"refs/heads/{cfg['branch']}", "sha": new_sha})
        if created.status_code == 422:
            return {"conflict": True}
        if created.status_code not in (200, 201):
            return {"ok": False, "error": f"ref create {created.status_code}: {created.text[:160]}"}
        return {"ok": True, "sha": new_sha}

    return {"ok": False, "error": f"ref {ref.status_code}: {ref.text[:160]}"}


def flush(force: bool = False, message: Optional[str] = None, _retries: int = 3) -> dict:
    """Push locally changed state files to the data branch in one commit.

    Returns {"ok": bool, "pushed": [files], "sha": ..., "reason": ...}.
    No-op without a token (read-only mode).
    """
    global _last_push, _last_push_ok, _last_push_error, _last_pull, _last_pull_ok
    cfg = _cfg()
    if cfg["disabled"]:
        return {"ok": False, "reason": "disabled", "pushed": []}
    if "/" not in cfg["repo"]:
        return {"ok": False, "reason": "bad-repo", "pushed": []}
    if not cfg["token"]:
        return {"ok": False, "reason": "no-token", "pushed": []}
    with _lock:
        dirty = _load_dirty()
        names = [n for n in SYNC_FILES
                 if (force or n in dirty) and os.path.exists(_data_path(n))]
        if not names:
            return {"ok": True, "pushed": [], "sha": None}
        msg = message or f"data: {_source} sync — {_utcnow_str()}"
        last_err = ""
        for attempt in range(max(1, _retries)):
            try:
                res = _push_files(cfg, names, msg)
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                break
            if res.get("conflict"):
                # Remote moved ahead (worker or another session pushed). Re-pull/merge and retry.
                _etags.clear()
                try:
                    pull(force=True, merge=True)
                except Exception:
                    pass
                continue
            if res.get("ok"):
                remaining = _load_dirty() - set(names)
                _save_dirty(remaining)
                _last_push = time.time()
                _last_push_ok = True
                _last_push_error = ""
                _last_pull = time.time()
                _last_pull_ok = True
                _remote_exists = True
                return {"ok": True, "pushed": names, "sha": res.get("sha")}
            last_err = res.get("error") or "unknown push error"
            break
        _last_push = time.time()
        _last_push_ok = False
        _last_push_error = last_err or "push conflict — will retry"
        return {"ok": False, "pushed": [], "error": _last_push_error}


def flush_throttled(min_interval: Optional[float] = None) -> dict:
    """Push only if something is dirty and at least min_interval seconds passed since the last push."""
    interval = DEFAULT_FLUSH_INTERVAL if min_interval is None else float(min_interval)
    if not _load_dirty():
        return {"ok": True, "pushed": [], "skipped": True}
    if (time.time() - _last_push) < interval:
        return {"ok": True, "pushed": [], "skipped": True}
    return flush()
