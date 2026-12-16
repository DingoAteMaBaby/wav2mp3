"""Download WAV files, encode them as 320 kbps MP3, tag them and upload them.

The job list arrives encrypted (AES-256-GCM, 12-byte nonce first, base64) in
the dispatch payload; the key is a repository secret. Nothing from the list is
ever printed: logs only show item numbers and outcomes.

Job list (decrypted JSON):
    {"items": [{"url": "...wav", "path": "folder/name.mp3",
                "frames": {"TIT2": "title", "TPE1": "artist", ...},
                "lyrics": "", "comment": "", "lang": "eng",
                "extra": {"KEY": "value"}, "cover": "https://...jpg"}]}

`frames` takes any ID3 text frame by its id. A file already at `path` is
never overwritten: the new one becomes "name (2).mp3", "name (3).mp3"...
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
    return res.stdout


TAKEN = {}                               # folder -> names already there


def free_name(conf, folder, name):
    if folder not in TAKEN:
        try:
            TAKEN[folder] = set(run(["rclone", "--config", conf, "lsf", "--files-only", folder]).splitlines())
        except RuntimeError:
            TAKEN[folder] = set()          # no folder yet
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    pick, n = name, 1
    while pick in TAKEN[folder]:
        n += 1
        pick = "%s (%d)%s" % (stem, n, "." + ext if ext else "")
    TAKEN[folder].add(pick)
    return pick


def one(item, work, conf, remote):
    wav = os.path.join(work, "in.wav")
    mp3 = os.path.join(work, "out.mp3")
    fetch(item["url"], wav, b"RIFF")
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-vn",
         "-codec:a", "libmp3lame", "-b:a", "320k", mp3])
    tag(mp3, item, work)
    base = remote if remote.endswith(":") else remote.rstrip("/") + "/"
    folder, _, name = safe(item["path"]).rpartition("/")
    folder = base + folder
    run(["rclone", "--config", conf, "copyto", mp3, folder.rstrip("/") + "/" + free_name(conf, folder, name)])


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
