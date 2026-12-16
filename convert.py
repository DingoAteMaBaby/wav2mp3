"""Download WAV files, encode them as 320 kbps MP3, tag them and upload them.

The job list arrives encrypted (AES-256-GCM, 12-byte nonce first, base64) in
the dispatch payload; the key is a repository secret. Nothing from the list is
ever printed: logs only show item numbers and outcomes.

Job list (decrypted JSON):
    {"items": [{"url": "...wav", "path": "folder/name.mp3",
                "tags": {"title": "", "artist": "", "album": "", "genre": "",
                         "date": "", "lyrics": "", "comment": ""},
                "extra": {"KEY": "value"}, "cover": "https://...jpg"}]}
"""
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from mutagen.id3 import (APIC, COMM, ID3, TALB, TCON, TDRC, TIT2, TPE1,
                         TXXX, USLT)

FRAMES = {"title": TIT2, "artist": TPE1, "album": TALB, "genre": TCON, "date": TDRC}


def fetch(url, path, magic):
    with urllib.request.urlopen(url, timeout=600) as res, open(path, "wb") as fh:
        while True:
            chunk = res.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    with open(path, "rb") as fh:
        if magic and not fh.read(12).startswith(magic):
            raise IOError("unexpected file type")


def safe(path):
    parts = [re.sub(r'[\\:*?"<>|\x00-\x1f]', "_", p).strip(" .") or "_" for p in path.split("/")]
    return "/".join(parts)


def tag(mp3, item, work):
    t = item.get("tags") or {}
    id3 = ID3()
    for key, frame in FRAMES.items():
        if t.get(key):
            id3.add(frame(encoding=3, text=str(t[key])))
    if t.get("lyrics"):
        id3.add(USLT(encoding=3, lang="und", desc="", text=t["lyrics"]))
    if t.get("comment"):
        id3.add(COMM(encoding=3, lang="und", desc="", text=t["comment"]))
    for k, v in (item.get("extra") or {}).items():
        id3.add(TXXX(encoding=3, desc=str(k), text=str(v)))
    if item.get("cover"):
        img = os.path.join(work, "cover")
        try:
            fetch(item["cover"], img, None)
            with open(img, "rb") as fh:
                data = fh.read()
            mime = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
            id3.add(APIC(encoding=3, mime=mime, type=3, desc="", data=data))
        except Exception:
            print("  cover skipped")
    id3.save(mp3, v2_version=3)


def run(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode:
        raise RuntimeError("%s exited %d" % (cmd[0], res.returncode))


def one(item, work, conf, remote):
    wav = os.path.join(work, "in.wav")
    mp3 = os.path.join(work, "out.mp3")
    fetch(item["url"], wav, b"RIFF")
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-vn",
         "-codec:a", "libmp3lame", "-b:a", "320k", mp3])
    tag(mp3, item, work)
    dest = remote.rstrip("/") + "/" + safe(item["path"])
    if remote.endswith(":"):
        dest = remote + safe(item["path"])
    run(["rclone", "--config", conf, "copyto", mp3, dest])


def main():
    key = base64.b64decode(os.environ["PAYLOAD_KEY"])
    blob = base64.b64decode(os.environ["PAYLOAD"])
    items = json.loads(AESGCM(key).decrypt(blob[:12], blob[12:], None))["items"]
    remote = os.environ.get("REMOTE") or "drive:"
    work = tempfile.mkdtemp()
    conf = os.path.join(work, "rclone.conf")
    with open(conf, "w") as fh:
        fh.write(os.environ["RCLONE_CONF"])
    done = 0
    for n, item in enumerate(items, 1):
        try:
            one(item, work, conf, remote)
            done += 1
            print("item %d/%d: done" % (n, len(items)))
        except Exception as exc:
            print("item %d/%d: failed (%s)" % (n, len(items), type(exc).__name__))
    print("%d of %d uploaded" % (done, len(items)))
    sys.exit(0 if done == len(items) else 1)


if __name__ == "__main__":
    main()
