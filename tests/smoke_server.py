"""WebサーバーのHTTPスモークテスト（サーバーを起動して実際に叩く）。"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "http://127.0.0.1:8767"


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return r.status, r.read(), r.headers.get("Content-Type", "")


def post(path, obj):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def main():
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "server.py"), "--port", "8767", "--no-open"],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(50):
            try:
                get("/api/state")
                break
            except Exception:
                time.sleep(0.1)
        status, body, ctype = get("/")
        assert status == 200 and b"NN" in body, "index html"
        print("GET / ->", status, ctype, len(body), "bytes")

        status, body, _ = get("/api/state")
        state = json.loads(body)
        assert "running" in state and "best" in state
        print("GET /api/state ->", state["message"], "experiments:", state["experiments"])

        status, body, _ = get("/api/history")
        before = len(json.loads(body)["rows"])
        print("GET /api/history ->", before, "rows (before)")

        status, body, ctype = get("/api/notebook")
        nb = json.loads(body)
        assert nb["nbformat"] == 4 and len(nb["cells"]) >= 8
        print("GET /api/notebook ->", len(nb["cells"]), "cells")

        status, body, ctype = get("/api/report")
        assert b"NN" in body
        print("GET /api/report ->", len(body), "bytes")

        status, res = post("/api/run", {"kind": "baseline"})
        assert res.get("ok"), res
        for _ in range(300):
            _, b, _ = get("/api/state")
            s = json.loads(b)
            if not s["running"]:
                break
            time.sleep(0.1)
        assert not s["running"] and "エラー" not in s["message"], s
        print("POST /api/run baseline ->", s["message"])

        _, b, _ = get("/api/history")
        after = len(json.loads(b)["rows"])
        assert after > before, (before, after)
        print("GET /api/history ->", after, "rows (after): OK")
        print("SMOKE TEST PASSED")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
