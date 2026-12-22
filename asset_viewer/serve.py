#!/usr/bin/env python3
"""The asset viewer: every asset in the game, with feedback and a way to take things out.

    python3 village/asset_viewer/serve.py

- What's in the game comes from the game itself: "Rescan" runs the built game with
  VILLAGE_ASSETS (the catalogue, into data/) and VILLAGE_SHOTS (pictures, into shots/).
- Taking something out adds its id to game/removed.txt, which the game reads as it starts.
- Feedback is kept in feedback.json, here.

Standard library only. Listens on this computer alone.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
VILLAGE = HERE.parent
GAME = VILLAGE / "target" / "release" / "village_game"
REMOVED = VILLAGE / "game" / "removed.txt"
FEEDBACK = HERE / "feedback.json"
DATA, SHOTS, THUMBS = HERE / "data", HERE / "shots", HERE / "thumbs"
PORT = int(os.environ.get("PORT", "8791"))

TYPES = {".html": "text/html; charset=utf-8", ".json": "application/json", ".bin": "application/octet-stream",
         ".wav": "audio/wav", ".jpg": "image/jpeg", ".png": "image/png"}
VERDICTS = {"", "keep", "change"}

# Pictures that aren't one of the game's plain views: name -> (view, extra settings)
SPECIAL = {
    "night_house": ("house", {"VILLAGE_TIME": "night"}),
    "night_oak": ("oak", {"VILLAGE_TIME": "night"}),
    "night_glen": ("glen", {"VILLAGE_TIME": "night"}),
    "sunset_glen": ("glen", {"VILLAGE_TIME": "sunset"}),
    "sunset_oak": ("oak", {"VILLAGE_TIME": "sunset"}),
    "pixels_gate": ("gate", {"VILLAGE_STYLE": "pixels"}),
    "dots_gate": ("gate", {"VILLAGE_STYLE": "dots"}),
    "ui_shop": ("hermit", {"VILLAGE_SHOP": "1"}),
}

lock = threading.Lock()
scan = {"running": False, "step": "", "error": ""}


# ---------------------------------------------------------------- files

def write(path, data):
    """Replace a file in one go, so nothing ever reads half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def line_id(line):
    return line.split("#", 1)[0].strip()


def removed_lines():
    return REMOVED.read_text().splitlines() if REMOVED.exists() else []


def set_removed(aid, out):
    """Add or drop one id, leaving every other line (comments too) as it is."""
    lines = removed_lines()
    if out and aid not in map(line_id, lines):
        if not lines:
            lines = ["# Taken out of the game: one id per line (see asset_viewer). Read as the game starts."]
        lines.append(aid)
    elif not out:
        lines = [l for l in lines if line_id(l) != aid]
    write(REMOVED, ("\n".join(lines) + "\n").encode())


def load_feedback():
    return json.loads(FEEDBACK.read_text()) if FEEDBACK.exists() else {}


def catalogue():
    p = DATA / "assets.json"
    return json.loads(p.read_text())["assets"] if p.exists() else []


def state():
    p = DATA / "assets.json"
    return {
        "removed": [i for i in map(line_id, removed_lines()) if i],
        "feedback": load_feedback(),
        "scanned": p.stat().st_mtime if p.exists() else 0,
        "shots": {f.stem: int(f.stat().st_mtime) for f in SHOTS.glob("*.jpg")},
        "thumbs": [f.stem for f in THUMBS.glob("*.png")],
        "scan": dict(scan),
    }


# ---------------------------------------------------------------- scanning the game

def run_game(env, timeout):
    r = subprocess.run([str(GAME)], cwd=VILLAGE, env={**os.environ, **env}, timeout=timeout,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode:
        raise RuntimeError("the game stopped with an error:\n" + "\n".join(r.stdout.splitlines()[-8:]))


def scan_assets():
    fresh = Path(tempfile.mkdtemp(dir=HERE, prefix=".scan_"))
    try:
        run_game({"VILLAGE_ASSETS": str(fresh)}, 600)
        json.loads((fresh / "assets.json").read_text())
        with lock:
            shutil.rmtree(DATA, ignore_errors=True)
            fresh.rename(DATA)
            shutil.rmtree(THUMBS, ignore_errors=True)
    finally:
        shutil.rmtree(fresh, ignore_errors=True)


def scan_shots():
    names = {v for a in catalogue() for v in a["views"]}
    runs = {}
    for n in sorted(names):
        view, extra = SPECIAL.get(n, (n, {}))
        runs.setdefault(tuple(sorted(extra.items())), []).append((n, view))
    SHOTS.mkdir(exist_ok=True)
    done = []

    def take(run):
        extra, wanted = {"VILLAGE_STYLE": "clean", **dict(run[0])}, run[1]
        with tempfile.TemporaryDirectory() as tmp:
            def png_of(view):
                return Path(tmp) / ("%s_%s.png" % (view, extra["VILLAGE_STYLE"]))
            # now and then the game quits before its last picture has reached the disk: ask again for those
            for _ in range(3):
                left = [v for _, v in wanted if not png_of(v).exists()]
                if left:
                    run_game({"VILLAGE_SHOTS": tmp, "VILLAGE_VIEWS": ",".join(left), **extra}, 600)
            for name, view in wanted:
                png = png_of(view)
                if not png.exists():
                    print("no picture of", name)
                    continue
                jpg = Path(tmp) / (name + ".jpg")
                subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "82", "-Z", "1400", str(png), "--out", str(jpg)],
                               check=True, stdout=subprocess.DEVNULL)
                write(SHOTS / jpg.name, jpg.read_bytes())
        done.append(run)
        scan["step"] = "Taking pictures (%d of %d done)" % (len(done), len(runs))

    # each run has to grow the whole world first; two at once is quicker without hogging the machine
    scan["step"] = "Taking pictures"
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(take, runs.items()))


def rescan():
    try:
        if not GAME.exists():
            raise RuntimeError("the game hasn't been built yet: open the Farm app once, then rescan")
        scan["step"] = "Listing everything in the game"
        scan_assets()
        scan_shots()
    except Exception as e:  # shown on the page
        scan["error"] = str(e)
        print("rescan:", e, file=sys.stderr)
    finally:
        scan.update(running=False, step="")


def start_rescan():
    with lock:
        if scan["running"]:
            return
        scan.update(running=True, step="Starting", error="")
    threading.Thread(target=rescan, daemon=True).start()


# ---------------------------------------------------------------- the web side

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body, kind="application/json", cache="no-store"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def ours(self):
        """Only this page may talk to us, not some other site open in the browser."""
        hosts = {"localhost:%d" % PORT, "127.0.0.1:%d" % PORT}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or urlsplit(origin).netloc in hosts)

    def do_GET(self):
        if not self.ours():
            return self.reply(403, {"error": "not from here"})
        path = urlsplit(self.path).path
        if path == "/":
            return self.reply(200, (HERE / "index.html").read_bytes(), TYPES[".html"])
        if path == "/api/state":
            with lock:
                return self.reply(200, state())
        m = re.fullmatch(r"/(data|shots|thumbs)/(\w+\.(?:json|bin|wav|jpg|png))", path)
        f = HERE / m[1] / m[2] if m else None
        if not f or not f.is_file():
            return self.reply(404, {"error": "no such file"})
        self.reply(200, f.read_bytes(), TYPES[f.suffix], "no-store" if f.suffix == ".json" else "max-age=31536000")

    def do_POST(self):
        if not self.ours():
            return self.reply(403, {"error": "not from here"})
        path = urlsplit(self.path).path
        size = int(self.headers.get("Content-Length") or 0)
        if size > 4_000_000:
            return self.reply(413, {"error": "too big"})
        raw = self.rfile.read(size)
        kind = (self.headers.get("Content-Type") or "").split(";")[0]
        assets = {a["id"]: a for a in catalogue()}

        m = re.fullmatch(r"/api/thumb/(\w+)", path)
        if m:
            if kind != "image/png" or m[1] not in assets or not raw.startswith(b"\x89PNG"):
                return self.reply(400, {"error": "not a picture of an asset"})
            write(THUMBS / (m[1] + ".png"), raw)
            return self.reply(200, {})

        if kind != "application/json":
            return self.reply(415, {"error": "JSON only"})
        try:
            body = json.loads(raw)
            assert isinstance(body, dict)
        except (ValueError, AssertionError):
            return self.reply(400, {"error": "bad JSON"})

        if path == "/api/rescan":
            start_rescan()
        elif path in ("/api/removed", "/api/feedback"):
            a = assets.get(body.get("id"))
            if not a:
                return self.reply(404, {"error": "no such asset"})
            with lock:
                if path == "/api/removed":
                    if not isinstance(body.get("removed"), bool) or not a["removable"]:
                        return self.reply(400, {"error": "that can't be taken out"})
                    set_removed(a["id"], body["removed"])
                else:
                    error = self.feedback(a, body)
                    if error:
                        return self.reply(400, {"error": error})
        else:
            return self.reply(404, {"error": "no such thing"})
        with lock:
            self.reply(200, state())

    def feedback(self, asset, body):
        allf = load_feedback()
        f = allf.setdefault(asset["id"], {"verdict": "", "notes": []})
        if "verdict" in body:
            if body["verdict"] not in VERDICTS:
                return "unknown verdict"
            f["verdict"] = body["verdict"]
        elif "note" in body:
            text, part = body["note"], body.get("part") or ""
            if not isinstance(text, str) or not text.strip() or not isinstance(part, str):
                return "empty note"
            f["notes"].append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "part": part[:200], "text": text.strip()[:10000]})
        elif "delete" in body:
            f["notes"] = [n for n in f["notes"] if [n["at"], n["text"]] != body["delete"]]
        else:
            return "nothing to save"
        if not f["verdict"] and not f["notes"]:
            del allf[asset["id"]]
        write(FEEDBACK, (json.dumps(allf, indent=2, ensure_ascii=False) + "\n").encode())


def main():
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        sys.exit("Port %d is taken. The viewer may already be open at http://127.0.0.1:%d\n(or pick another: PORT=8800 python3 serve.py)" % (PORT, PORT))
    if not (DATA / "assets.json").exists():
        start_rescan()
    url = "http://127.0.0.1:%d" % PORT
    print("Asset viewer: %s   (Ctrl-C stops it)" % url)
    if "--no-open" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
