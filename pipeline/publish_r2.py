"""
SkySensor Precip V2 — Atomic R2 Publisher (via least-privilege Worker upload endpoint)
1. Uploads all 33 immutable PNGs to runs/<run_id>/frame_00..32.png
2. ONLY AFTER all 33 PNGs succeed, atomically publishes latest/manifest.json
3. Triggers server-side expiration of old runs/ older than --retain-hours (default 3 h)

Requires ONLY 2 scoped secrets (PRECIP_UPLOAD_URL, PRECIP_UPLOAD_TOKEN) with zero global Cloudflare permissions.
Supports --dry-run for 100% local validation.
"""
import argparse
import email.utils
import http.client
import json
import os
import random
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone


def _parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    val = header_val.strip()
    try:
        return max(0.0, min(30.0, float(val)))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, min(30.0, (dt - datetime.now(timezone.utc)).total_seconds()))
    except Exception:
        return None


def http_req(url: str, method: str, token: str, data: bytes, content_type: str, max_retries: int = 3):
    """HTTP PUT/POST with up to 3 retries on transient network/SSL/timeout, HTTP 429, and HTTP 5xx."""
    last_err = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": content_type,
                "User-Agent": "SkySensor-Precip-Publisher/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode("utf-8", "ignore")
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code != 429 and not (500 <= e.code <= 599):
                raise
            if attempt >= max_retries:
                raise
            ra = _parse_retry_after(e.headers.get("Retry-After") if e.headers else None)
            delay = ra if ra is not None else (1.5 * (2 ** attempt) + random.uniform(0.0, 0.5))
            print(f"[RETRY] {method} HTTP {e.code} on {url} (attempt {attempt + 1}/{max_retries}, wait {delay:.1f}s)", file=sys.stderr)
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, socket.timeout, ssl.SSLError, http.client.HTTPException, ConnectionError, OSError) as e:
            last_err = e
            if attempt >= max_retries:
                raise
            delay = 1.5 * (2 ** attempt) + random.uniform(0.0, 0.5)
            print(f"[RETRY] {method} {type(e).__name__} on {url} (attempt {attempt + 1}/{max_retries}, wait {delay:.1f}s)", file=sys.stderr)
            time.sleep(delay)
    raise last_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--retain-hours", type=float, default=3.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    manifest_path = os.path.join(args.src_dir, "latest", "manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    run_id = manifest["run_id"]
    frames = manifest["frames"]
    assert len(frames) == 33, f"Expected 33 frames, got {len(frames)}"
    prev_epoch = -1
    for idx, fr in enumerate(frames):
        fp = os.path.join(args.src_dir, fr["path"].replace("/", os.sep))
        if not os.path.isfile(fp) or os.path.getsize(fp) < 100:
            raise RuntimeError(f"Missing or corrupt frame: {fp}")
        with open(fp, "rb") as f:
            sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            raise RuntimeError(f"Invalid PNG signature in {fp}")
        ep = int(fr["epoch_ms"])
        if ep <= prev_epoch:
            raise RuntimeError(f"Non-monotonic frame timestamp at idx={idx}: {ep} <= {prev_epoch}")
        prev_epoch = ep

    if args.dry_run:
        print(f"[publish_r2] DRY-RUN OK: run={run_id}, 33 PNGs verified ({manifest['total_bytes']/1024:.1f} KB).")
        return

    base = os.environ["PRECIP_UPLOAD_URL"].rstrip("/")
    token = os.environ["PRECIP_UPLOAD_TOKEN"]

    # 1. Upload all 33 immutable PNGs first
    for fr in frames:
        key = fr["path"]
        fp = os.path.join(args.src_dir, key.replace("/", os.sep))
        with open(fp, "rb") as f:
            raw = f.read()
        status, _ = http_req(f"{base}/internal/r2/{key}", "PUT", token, raw, "image/png")
        if status != 200:
            raise RuntimeError(f"Failed uploading {key}: HTTP {status}")

    # 2. Atomically publish latest/manifest.json ONLY after all 33 frames succeeded
    m_bytes = json.dumps(manifest, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    try:
        status, resp = http_req(f"{base}/internal/r2/latest/manifest.json", "PUT", token, m_bytes, "application/json")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", "ignore")
        raise RuntimeError(f"Failed publishing manifest.json: HTTP {e.code} {err_body}") from e
    if status != 200:
        raise RuntimeError(f"Failed publishing manifest.json: HTTP {status} {resp}")
    print(f"[publish_r2] Atomically published run {run_id} (33 PNGs + latest/manifest.json)")

    # 3. Post-publish read-back integrity & freshness verification (prevents silent false-green runs)
    def verify_get(url: str, method: str = "GET"):
        req = urllib.request.Request(url, method=method, headers={"User-Agent": "SkySensor-Precip-Verifier/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()

    m_status, _, m_raw = verify_get(f"{base}/precip-v2/latest/manifest.json?cb={int(time.time())}")
    if m_status != 200:
        raise RuntimeError(f"Post-publish manifest read-back failed: HTTP {m_status}")
    live_m = json.loads(m_raw.decode("utf-8"))
    if live_m.get("run_id") != run_id or live_m.get("generated_at_utc") != manifest["generated_at_utc"]:
        raise RuntimeError(
            f"Post-publish manifest mismatch: expected {run_id}/{manifest['generated_at_utc']}, "
            f"got {live_m.get('run_id')}/{live_m.get('generated_at_utc')}"
        )
    for check_idx in (0, 8, 32):
        fr_path = frames[check_idx]["path"]
        f_status, f_ct, _ = verify_get(f"{base}/precip-v2/{fr_path}", method="HEAD")
        if f_status != 200 or "image/png" not in f_ct:
            raise RuntimeError(f"Post-publish frame check failed for {fr_path}: HTTP {f_status} ({f_ct})")

    try:
        h_status, _, h_raw = verify_get(f"{base}/precip-v2/health")
        print(f"[publish_r2] Post-publish health HTTP {h_status}: {h_raw.decode('utf-8', 'ignore')[:300]}")
    except urllib.error.HTTPError as he:
        print(f"[publish_r2] WARN: Post-publish health HTTP {he.code}: {he.read().decode('utf-8', 'ignore')[:300]}", file=sys.stderr)

    # 4. Expire old runs older than retain_hours
    prune_body = json.dumps({"keep_run_id": run_id, "retain_hours": args.retain_hours}).encode("utf-8")
    status, resp = http_req(f"{base}/internal/prune", "POST", token, prune_body, "application/json")
    print(f"[publish_r2] Prune HTTP {status}: {resp}")


if __name__ == "__main__":
    main()
