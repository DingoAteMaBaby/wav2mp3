"""Download WAV files, encode them as 320 kbps MP3 and tag them.

The job list arrives encrypted (AES-256-GCM, 12-byte nonce first, base64) in
the dispatch payload; the key is a repository secret. Nothing from the list is
ever printed: logs only show item numbers and outcomes.

Job list (decrypted JSON):
    {"items": [{"url": "...wav", "path": "folder/name.mp3",
                "frames": {"TIT2": "title", "TPE1": "artist", ...},
                "lyrics": "", "comment": "", "lang": "eng",
                "extra": {"KEY": "value"}, "cover": "https://...jpg"}]}

`frames` takes any ID3 text frame by its id. With "clean": true the song is
cleaned first (clean.py), and "format": "wav" then gives a 24-bit WAV back.

The results go into ./out, encrypted with the same key: N.bin per file and
index.bin, a list of {"file": "N.bin", "path": ...}. The workflow keeps that
folder as a short-lived artifact for the receiving side to fetch. A cleaned
song's entry also has "cleaned": true and its numbers; one that could not be
cleaned is listed with "error" and no file.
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
from mutagen.id3 import APIC, COMM, ID3, TXXX, USLT, Frames

from clean import clean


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
    id3 = ID3()
    lang = (item.get("lang") or "und")[:3]
    for fid, text in (item.get("frames") or {}).items():
        if text and fid in Frames and fid.startswith("T") and fid != "TXXX":
            id3.add(Frames[fid](encoding=3, text=str(text)))
    if item.get("lyrics"):
        id3.add(USLT(encoding=3, lang=lang, desc="", text=item["lyrics"]))
    if item.get("comment"):
        id3.add(COMM(encoding=3, lang=lang, desc="", text=item["comment"]))
    for k, v in (item.get("extra") or {}).items():
        id3.add(TXXX(encoding=3, desc=str(k), text=str(v)))
    if item.get("cover"):
        img = os.path.join(work, "cover")
        try:
            fetch(item["cover"], img, None)
            with open(img, "rb") as fh:
                data = fh.read()
            mime = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
            id3.add(APIC(encoding=3, mime=mime, type=3, desc="Cover", data=data))
        except Exception:
            print("  cover skipped")
    id3.save(mp3, v2_version=3)


def run(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode:
        raise RuntimeError("%s exited %d" % (cmd[0], res.returncode))


def seal(aes, data):
    nonce = os.urandom(12)
    return nonce + aes.encrypt(nonce, data, None)


def one(item, work):
    wav = os.path.join(work, "in.wav")
    mp3 = os.path.join(work, "out.mp3")
    fetch(item["url"], wav, b"RIFF")
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-vn",
         "-codec:a", "libmp3lame", "-b:a", "320k", mp3])
    tag(mp3, item, work)
    return mp3


def one_clean(item, work):
    wav = os.path.join(work, "in.wav")
    kind = "wav" if item.get("format") == "wav" else "mp3"
    out = os.path.join(work, "clean." + kind)
    fetch(item["url"], wav, b"RIFF")
    numbers = clean(wav, out)
    if kind == "mp3":
        # the length changed with the silence gone
        tag(out, {**item, "frames": {**(item.get("frames") or {}), "TLEN": str(round(numbers["seconds"] * 1000))}}, work)
    return out, {"clean": True, "cleaned": True, "format": kind, "numbers": numbers}


def main():
    key = base64.b64decode(os.environ["PAYLOAD_KEY"])
    blob = base64.b64decode(os.environ["PAYLOAD"])
    items = json.loads(AESGCM(key).decrypt(blob[:12], blob[12:], None))["items"]
    aes = AESGCM(key)
    work = tempfile.mkdtemp()
    os.makedirs("out", exist_ok=True)
    index, done = [], 0
    for n, item in enumerate(items, 1):
        try:
            made, more = one_clean(item, work) if item.get("clean") else (one(item, work), {})
            with open(made, "rb") as fh:
                data = fh.read()
            with open(os.path.join("out", "%d.bin" % n), "wb") as fh:
                fh.write(seal(aes, data))
            index.append({"file": "%d.bin" % n, "path": safe(item["path"]), "id": item.get("id", ""), **more})
            done += 1
            print("item %d/%d: done" % (n, len(items)))
        except Exception as exc:
            print("item %d/%d: failed (%s)" % (n, len(items), type(exc).__name__))
            if item.get("clean"):
                index.append({"file": "", "path": safe(str(item.get("path") or "")), "id": item.get("id", ""),
                              "clean": True, "error": type(exc).__name__})
    with open(os.path.join("out", "index.bin"), "wb") as fh:
        fh.write(seal(aes, json.dumps(index).encode()))
    print("%d of %d encoded" % (done, len(items)))
    sys.exit(0 if done == len(items) else 1)


if __name__ == "__main__":
    main()
