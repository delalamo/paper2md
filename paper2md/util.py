"""Shared helpers: HTTP with on-disk cache and per-host throttling, hashing, text normalisation."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import unicodedata
import warnings
from pathlib import Path
from urllib.parse import urlparse

warnings.filterwarnings("ignore", message=".*OpenSSL.*")
import requests  # noqa: E402

PKG = Path(__file__).resolve().parent
# Everything regenerable (HTTP/LLM caches, local model environments and weights) lives here.
HOME = Path(os.environ.get("PAPER2MD_HOME") or Path.home() / ".cache" / "paper2md")
CACHE = HOME / "cache"
UA = "paper2md/0.1 (scientific paper to Markdown converter)"

# Minimum seconds between requests to one host (polite use of free APIs).
_HOST_GAP = {
    "export.arxiv.org": 3.1,
    "arxiv.org": 1.0,
    "dblp.org": 1.2,
    "api.crossref.org": 0.35,
    "api.openalex.org": 0.15,
    "api.biorxiv.org": 0.5,
    "api.semanticscholar.org": 1.5,
}
_HOST_CONC = {"api.crossref.org": 1, "api.semanticscholar.org": 1, "export.arxiv.org": 1}
_host_sem: dict[str, threading.Semaphore] = {}
_host_lock: dict[str, threading.Lock] = {}
_host_last: dict[str, float] = {}
_glock = threading.Lock()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _throttle(host: str) -> None:
    gap = _HOST_GAP.get(host, 0.0)
    if not gap:
        return
    with _glock:
        lock = _host_lock.setdefault(host, threading.Lock())
    with lock:
        wait = _host_last.get(host, 0) + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _host_last[host] = time.time()


DEAD_HOSTS: dict[str, str] = {}   # host → reason (quota exhausted for this run)


def _auth(host: str, params: dict | None, headers: dict) -> dict | None:
    """Optional free API keys; requests stay keyless when the variable is unset."""
    if host == "api.openalex.org" and os.environ.get("OPENALEX_API_KEY"):
        params = dict(params or {}, api_key=os.environ["OPENALEX_API_KEY"])
    if host == "api.semanticscholar.org" and os.environ.get("S2_API_KEY"):
        headers["x-api-key"] = os.environ["S2_API_KEY"]
    return params


def http_get(url: str, params: dict | None = None, *, binary: bool = False, ttl_days: float = 30,
             retries: int = 3) -> tuple[bytes, dict]:
    """GET with a content-addressed disk cache. Returns (body, info). file:// URLs read local files."""
    if url.startswith("file://"):
        from urllib.parse import unquote
        fp = Path(unquote(urlparse(url).path))
        if not fp.is_file():
            return b"", {"url": url, "status": 404, "fetched": time.time(), "content_type": "", "sha256": ""}
        body = fp.read_bytes()
        return body, {"url": url, "status": 200, "fetched": time.time(), "content_type": "", "sha256": sha256_bytes(body)}
    key = sha256_bytes(json.dumps([url, params or {}], sort_keys=True).encode())
    d = CACHE / "http" / key[:2]
    body_p, meta_p = d / key, d / (key + ".json")
    if body_p.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        if time.time() - meta["fetched"] < ttl_days * 86400:
            return body_p.read_bytes(), meta
    host = urlparse(url).netloc
    if host in DEAD_HOSTS:
        raise RuntimeError(f"{host} unavailable: {DEAD_HOSTS[host]}")
    headers = {"User-Agent": UA}
    send_params = _auth(host, params, headers)
    last_err = None
    with _glock:
        sem = _host_sem.setdefault(host, threading.Semaphore(_HOST_CONC.get(host, 8)))
    for attempt in range(retries + 2):
        _throttle(host)
        try:
            with sem:
                r = requests.get(url, params=send_params, headers=headers, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                last_err = f"HTTP {r.status_code}"
                ra = r.headers.get("retry-after")
                if r.status_code == 429 and ra and ra.isdigit() and float(ra) > 120:
                    DEAD_HOSTS[host] = f"quota exhausted (Retry-After {ra}s)"
                    raise RuntimeError(f"{host}: {DEAD_HOSTS[host]}")
                time.sleep(min(30.0, float(ra)) if ra and ra.isdigit() else min(30, 2 ** attempt * 3))
                continue
            meta = {"url": r.url, "status": r.status_code, "fetched": time.time(),
                    "content_type": r.headers.get("content-type", ""), "sha256": sha256_bytes(r.content)}
            if r.status_code == 200:
                d.mkdir(parents=True, exist_ok=True)
                body_p.write_bytes(r.content)
                meta_p.write_text(json.dumps(meta))
            return r.content, meta
        except requests.RequestException as e:  # network hiccup
            last_err = str(e)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"GET failed {url}: {last_err}")


def get_json(url: str, params: dict | None = None, **kw):
    body, meta = http_get(url, params, **kw)
    if meta["status"] != 200:
        return None
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return None


def norm_title(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"<[^>]+>", " ", s)          # stray markup
    s = re.sub(r"\$[^$]*\$", " ", s)         # inline math
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def norm_name(s: str) -> str:
    return norm_title(s).replace(" ", "")


def ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def env_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY")
    if not k:
        raise RuntimeError("OPENROUTER_API_KEY is not set (get one at https://openrouter.ai/keys)")
    return k


def post_json(url: str, payload, params: dict | None = None, ttl_days: float = 30, retries: int = 4):
    """POST with the same disk cache (used for Semantic Scholar batch lookups)."""
    key = sha256_bytes(json.dumps([url, params or {}, payload], sort_keys=True).encode())
    p = CACHE / "http" / key[:2] / (key + ".post.json")
    if p.exists() and time.time() - p.stat().st_mtime < ttl_days * 86400:
        return json.loads(p.read_text())
    host = urlparse(url).netloc
    if host in DEAD_HOSTS:
        return None
    headers = {"User-Agent": UA}
    params = _auth(host, params, headers)
    for attempt in range(retries):
        _throttle(host)
        try:
            r = requests.post(url, json=payload, params=params, headers=headers, timeout=90)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(5 * 2 ** attempt)
            continue
        if r.status_code != 200:
            return None
        out = r.json()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out))
        return out
    return None


# ---------------------------------------------------------------- source locators
def bs_loc(tag, base: str = "html") -> dict:
    """Locator for a BeautifulSoup element: XPath-like path plus the nearest id."""
    parts, el, near_id = [], tag, None
    while el is not None and getattr(el, "name", None) and el.name != "[document]":
        if near_id is None and el.get("id"):
            near_id = el["id"]
        parent = el.parent
        if parent is not None:
            same = [c for c in parent.find_all(el.name, recursive=False)]
            idx = next((i for i, c in enumerate(same, 1) if c is el), 1)
            parts.append(f"{el.name}[{idx}]" if len(same) > 1 else el.name)
        else:
            parts.append(el.name)
        el = parent
    loc = {"kind": base, "xpath": "/" + "/".join(reversed(parts))}
    if near_id:
        loc["id"] = near_id
    return loc


def xml_loc(el) -> dict:
    """Locator for an lxml element (JATS)."""
    loc = {"kind": "xml", "xpath": el.getroottree().getpath(el)}
    eid = el.get("id")
    if eid:
        loc["id"] = eid
    return loc
