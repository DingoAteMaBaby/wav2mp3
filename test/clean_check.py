"""clean.py and convert.py's cleaned items, on made-up sounds a few seconds long.

    python test/clean_check.py [path of ffmpeg]
"""
import base64
import contextlib
import io
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import wave

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FF = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("FFMPEG", "ffmpeg")
os.environ["FFMPEG"] = FF
os.environ["PATH"] = os.path.dirname(FF) + os.pathsep + os.environ["PATH"]      # convert.py calls it by name
import clean as cl          # noqa: E402
import convert              # noqa: E402

SR = 48000
rng = np.random.default_rng(7)
db = lambda x: 20 * math.log10(max(float(x), 1e-12))
amp = lambda d: 10 ** (d / 20)
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("%s %s%s" % ("PASS" if ok else "FAIL", name, "" if ok else "  [%s]" % (detail,)))


def tone(sec, level, hz=440.0, sr=SR):
    return amp(level) * np.sin(2 * np.pi * hz * np.arange(int(sec * sr)) / sr)


def music(sec, level, sr=SR):
    """Something like a song: a few notes, noise, and a beat."""
    t = np.arange(int(sec * sr)) / sr
    y = sum(np.sin(2 * np.pi * f * t + f) / k for k, f in enumerate((55, 220, 331, 990, 3000), 1))
    y = y * (0.6 + 0.4 * np.sin(2 * np.pi * 2 * t)) + 0.1 * rng.standard_normal(len(t))
    return y / np.abs(y).max() * amp(level)


def write(path, y, sr=SR, ch=2, bits=16):
    y = np.asarray(y)
    if y.ndim == 1:
        y = np.stack([y] * ch, 1)
    x = np.clip(np.round(y * (2 ** (bits - 1) - 1)), -2 ** (bits - 1), 2 ** (bits - 1) - 1).astype("<i4")
    raw = x.astype("<i2").tobytes() if bits == 16 else x.reshape(-1, 1).view("u1").reshape(-1, 4)[:, :3].tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(y.shape[1]); w.setsampwidth(bits // 8); w.setframerate(sr); w.writeframes(raw)


def read(path):
    raw = subprocess.run([FF, "-v", "error", "-i", path, "-f", "f64le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True).stdout
    return np.frombuffer(raw, "<f8").reshape(-1, 2)


def about(path):
    return subprocess.run([FF, "-hide_banner", "-i", path], capture_output=True, text=True, errors="replace").stderr


def loud(path):
    """Loudness and true peak of a file, asked for apart from clean.py."""
    s = subprocess.run([FF, "-hide_banner", "-nostats", "-i", path, "-af", "ebur128=peak=true:framelog=quiet", "-f", "null", "-"],
                       capture_output=True, text=True, errors="replace").stderr
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", s)[-1]), float(re.findall(r"Peak:\s+(-?[\d.]+) dBFS", s)[-1])


def sounds(work):
    p = lambda n: os.path.join(work, n)
    z = lambda sec: np.zeros(int(sec * SR))

    # ---- silence at both ends
    write(p("a.wav"), np.concatenate([z(2), music(5, -8), z(3)]))
    r = cl.clean(p("a.wav"), p("a2.wav"))
    y, (i, tp) = read(p("a2.wav")), loud(p("a2.wav"))
    check("silence: cut at both ends, a short lead-in and tail kept", abs(r["cut"]["start"] - 1.8) < 0.11 and abs(r["cut"]["end"] - 2.0) < 0.11 and
          abs(len(y) / SR - 6.2) < 0.11, (r, len(y) / SR))
    first = np.argmax(np.abs(y[:, 0]) > 0.001) / SR
    check("silence: the song starts 0.2 s in", 0.15 < first < 0.25, first)
    check("level: -14 LUFS, peak -1 dB at most", abs(i + 14) <= 0.3 and tp <= -1.0, (i, tp))
    check("level: the numbers it gives are the measured ones", abs(r["after"]["lufs"] - i) <= 0.2 and abs(r["after"]["peak"] - tp) <= 0.2, (r, i, tp))
    check("format: 48 kHz stereo 24-bit WAV", re.search(r"pcm_s24le.*48000 Hz.*(stereo|2 channels)", about(p("a2.wav"))), about(p("a2.wav"))[-300:])

    # ---- nothing to cut: a song that starts and ends at once keeps every sample
    write(p("b.wav"), music(5, -12))
    r = cl.clean(p("b.wav"), p("b2.wav"))
    check("no silence: not one sample cut", len(read(p("b2.wav"))) == 5 * SR and r["cut"] == {"start": 0.0, "end": 0.0}, r)

    # ---- a quiet intro, then the song
    write(p("c.wav"), np.concatenate([z(1), tone(2, -52, 300), music(6, -6)]), bits=24)
    r = cl.clean(p("c.wav"), p("c2.wav"))
    y = read(p("c2.wav"))
    lead = y[int(0.4 * SR):int(2.0 * SR), 0]
    check("quiet intro: kept whole", abs(r["cut"]["start"] - 0.8) < 0.11 and abs(len(y) / SR - 8.2) < 0.05, (r, len(y) / SR))
    x = read(p("c.wav"))
    rms = lambda v: db(np.sqrt(np.mean(v ** 2)))
    gain = rms(y[int(3.2 * SR):int(8 * SR), 0]) - rms(x[int(4 * SR):int(8.8 * SR), 0])
    check("quiet intro: as loud against the song as it was", abs(db(np.abs(lead).max()) - (-52 + gain)) < 0.1, (db(np.abs(lead).max()), gain))

    # ---- a fade-out into silence
    n = int(5 * SR)
    fade = music(5, -6) * 10 ** (np.linspace(0, -80, n) / 20)
    write(p("d.wav"), np.concatenate([music(4, -6), fade, z(4)]), bits=24)
    r = cl.clean(p("d.wav"), p("d2.wav"))
    kept = len(read(p("d2.wav"))) / SR
    # -66 dB is met about 4 s into the fade of 16 dB a second
    check("fade-out: runs down to nothing before the cut", 8.3 < kept < 9.5 and r["cut"]["start"] == 0 and r["cut"]["end"] > 3.4, (r, kept))
    y = np.abs(read(p("d2.wav"))[:, 0])
    check("fade-out: no step at the end", db(y[-2400:].max()) < -66, db(y[-2400:].max()))

    # ---- a constant offset
    write(p("e.wav"), music(5, -14) + 0.1)
    r = cl.clean(p("e.wav"), p("e2.wav"))
    y = read(p("e2.wav"))
    check("offset: gone", abs(y[SR:].mean()) < 0.0005, y[SR:].mean())
    ref = np.abs(y[SR:2 * SR]).max()
    check("offset: no thump at the start", np.abs(y[:2400]).max() < 1.2 * ref and abs(y[0]).max() < ref, (np.abs(y[:2400]).max(), ref))
    # the same music with and without an offset must start the same
    y0 = music(3, -20)
    write(p("e5.wav"), y0, bits=24)
    write(p("e6.wav"), y0 + 0.1, bits=24)
    cl.clean(p("e5.wav"), p("e7.wav"))
    cl.clean(p("e6.wav"), p("e8.wav"))
    apart = np.abs(read(p("e7.wav"))[:4800, 0] - read(p("e8.wav"))[:4800, 0]).max()
    check("offset: the first tenth of a second is as it is without one", apart < 0.005, apart)
    # the same with silence that has no offset before it: that must not thump either
    write(p("e3.wav"), np.concatenate([z(2), music(4, -14) + 0.05, z(2)]))
    r = cl.clean(p("e3.wav"), p("e4.wav"))
    check("offset only under the music: the silence is still cut", r["cut"]["start"] > 1.7 and r["cut"]["end"] > 0.7, r)

    # ---- rumble
    write(p("f.wav"), tone(5, -12, 12) + tone(5, -18, 45) + tone(5, -18, 1000))
    cl.clean(p("f.wav"), p("f2.wav"))
    y = read(p("f2.wav"))[SR:4 * SR, 0]
    sp = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    at = lambda hz: db(sp[hz * 3 - 6:hz * 3 + 7].max())
    check("rumble: 12 Hz down over 20 dB, 45 Hz untouched", at(12) - at(1000) < 6 - 20 and abs(at(45) - at(1000)) < 0.3, (at(12) - at(1000), at(45) - at(1000)))

    # ---- too loud: turned down, only turned down
    hot = np.clip(music(6, 6), -1, 1)
    write(p("g.wav"), hot)
    r = cl.clean(p("g.wav"), p("g2.wav"))
    i, tp = loud(p("g2.wav"))
    check("loud song: turned down to -14", r["before"]["lufs"] > -8 and abs(i + 14) <= 0.3 and tp <= -1.0, (r, i, tp))
    y = read(p("g2.wav"))

    def one_gain(src, out):
        """How far the result is from the source times one number, past 60 Hz."""
        a, b = np.fft.rfft(src[:len(out)]), np.fft.rfft(out)
        lo = 60 * len(out) // SR
        k = np.vdot(a[lo:], b[lo:]).real / np.vdot(a[lo:], a[lo:]).real
        # the filter only turns phases down there: compare strengths
        return db(np.linalg.norm(np.abs(b[lo:]) - abs(k) * np.abs(a[lo:])) / np.linalg.norm(b[lo:]))
    check("loud song: the dynamics are not touched", one_gain(hot, y[:, 0]) < -30, one_gain(hot, y[:, 0]))

    # ---- quiet with sharp peaks: -14 would clip, so it stays quieter
    y0 = music(6, -30)
    for k in range(1, 6):
        y0[k * SR:k * SR + 480] += amp(-3) * np.sin(2 * np.pi * 800 * np.arange(480) / SR) * np.hanning(480)
    write(p("h.wav"), y0, bits=24)
    r = cl.clean(p("h.wav"), p("h2.wav"))
    i, tp = loud(p("h2.wav"))
    check("sharp peaks: left quieter than -14 instead of squashed", i < -15 and -1.3 < tp <= -1.0, (r, i, tp))
    check("sharp peaks: the dynamics are not touched", one_gain(y0, read(p("h2.wav"))[:, 0]) < -30, one_gain(y0, read(p("h2.wav"))[:, 0]))

    # ---- a steady tone (no loudness range at all: loudnorm alone would compress it)
    write(p("i.wav"), tone(5, -30))
    r = cl.clean(p("i.wav"), p("i2.wav"))
    check("steady tone: brought up to -14", abs(loud(p("i2.wav"))[0] + 14) <= 0.3, r)

    # ---- MP3: the peak is checked after encoding
    y0 = music(6, -1) + 0.5 * rng.standard_normal(6 * SR) * (np.arange(6 * SR) % 12000 < 600)
    write(p("j.wav"), np.clip(y0 * 0.5, -1, 1))
    r = cl.clean(p("j.wav"), p("j2.mp3"))
    i, tp = loud(p("j2.mp3"))
    check("MP3: 320 kbps 48 kHz, peak still -1 dB at most", tp <= -1.0 and re.search(r"mp3.*48000 Hz.*320 kb/s", about(p("j2.mp3"))), (r, i, tp))

    # an MP3 that comes out louder at the peaks than what it was made from: turned down once more
    y0 = music(6, -30)
    for k in range(1, 6):
        y0[k * SR:k * SR + 100] += 0.6 * np.sin(2 * np.pi * 12000 * np.arange(100) / SR)
    write(p("j3.wav"), y0, bits=24)
    try:
        cl.clean(p("j3.wav"), p("j4.mp3"))
        tp = loud(p("j4.mp3"))[1]
    except RuntimeError as exc:
        tp = exc
    check("MP3: peaks the encoder raised are brought down again", isinstance(tp, float) and -1.4 < tp <= -1.0, tp)

    # ---- 44.1 kHz mono
    write(p("k.wav"), np.concatenate([np.zeros(44100), music(4, -10, 44100)]), sr=44100, ch=1)
    r = cl.clean(p("k.wav"), p("k2.wav"))
    check("44.1 kHz mono: comes out 48 kHz stereo, same length", re.search(r"48000 Hz.*(stereo|2 channels)", about(p("k2.wav"))) and
          abs(len(read(p("k2.wav"))) / SR - 4.2) < 0.05 and abs(loud(p("k2.wav"))[0] + 14) <= 0.3, (r, about(p("k2.wav"))[-200:]))

    # ---- a gap in the middle is part of the song
    write(p("m.wav"), np.concatenate([music(3, -8), z(2), music(3, -8)]))
    check("a break in the middle stays", len(read(p("m2.wav"))) == 8 * SR if cl.clean(p("m.wav"), p("m2.wav")) else False)

    # ---- nothing in it
    write(p("n.wav"), z(3))
    try:
        cl.clean(p("n.wav"), p("n2.wav"))
        check("silence only: refused", False)
    except ValueError:
        check("silence only: refused", not os.path.exists(p("n2.wav")))

    # ---- cleaned twice: nothing left to do
    r = cl.clean(p("a2.wav"), p("a3.wav"))
    check("already clean: left as it is", abs(r["after"]["lufs"] - r["before"]["lufs"]) <= 0.1 and r["cut"] == {"start": 0.0, "end": 0.0}, r)


def jobs(work):
    """convert.py from the sealed list to the sealed results."""
    from mutagen.id3 import ID3
    os.chdir(work)
    link = lambda n: pathlib.Path(work, n).as_uri()
    key = os.urandom(32)
    aes = AESGCM(key)
    sid = "11111111-0000-4000-8000-000000000001"
    items = [
        {"id": sid, "url": link("a.wav"), "path": "WS/Secret name.mp3", "frames": {"TIT2": "Secret name", "TLEN": "10000"}, "extra": {"SONG_ID": sid}},
        {"id": sid + ".clean", "clean": True, "url": link("a.wav"), "path": "WS/Secret name (Clean).mp3", "format": "mp3",
         "frames": {"TIT2": "Secret name (Clean)"}, "extra": {"SONG_CLEAN_OF": sid}},
        {"id": sid + ".clean", "clean": True, "url": link("a.wav"), "path": "WS/Secret name (Clean).wav", "format": "wav", "frames": {}},
        {"id": "x.clean", "clean": True, "url": link("n.wav"), "path": "WS/Secret empty (Clean).mp3", "format": "mp3"},
        {"id": "y", "url": link("nope.wav"), "path": "WS/Secret gone.mp3"},
    ]
    os.environ["PAYLOAD_KEY"] = base64.b64encode(key).decode()
    nonce = os.urandom(12)
    os.environ["PAYLOAD"] = base64.b64encode(nonce + aes.encrypt(nonce, json.dumps({"items": items}).encode(), None)).decode()
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        try:
            convert.main()
            code = 0
        except SystemExit as exc:
            code = exc.code
    get = lambda n: (lambda b: aes.decrypt(b[:12], b[12:], None))(open(os.path.join("out", n), "rb").read())
    index = json.loads(get("index.bin"))
    plain = index[0]
    check("job: a song not to be cleaned is listed as before", plain == {"file": "1.bin", "path": "WS/Secret name.mp3", "id": sid}, plain)
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", "a.wav", "-vn", "-codec:a", "libmp3lame", "-b:a", "320k", "old.mp3"], check=True)
    convert.tag("old.mp3", items[0], work)
    check("job: and is the same file, byte for byte", get("1.bin") == open("old.mp3", "rb").read())
    mp3, wav = index[1], index[2]
    check("job: a cleaned song says so, with its numbers", mp3.get("cleaned") is True and abs(mp3["numbers"]["after"]["lufs"] + 14) <= 0.1 and
          mp3["numbers"]["cut"]["start"] == 1.8 and get(mp3["file"])[:3] == b"ID3", mp3)
    open("got.mp3", "wb").write(get(mp3["file"]))
    tags = ID3("got.mp3")
    check("job: tagged as a clean copy, not as the song, with its new length", tags.get("TXXX:SONG_CLEAN_OF") and not tags.get("TXXX:SONG_ID") and
          5900 < int(str(tags["TLEN"])) < 6500, tags.pprint())
    check("job: a cleaned WAV comes back as a WAV", wav["cleaned"] is True and wav["format"] == "wav" and get(wav["file"])[:4] == b"RIFF", wav)
    check("job: one that cannot be cleaned is listed with why, and no file", index[3] == {"file": "", "path": "WS/Secret empty (Clean).mp3", "id": "x.clean",
          "clean": True, "error": "ValueError"} and len(index) == 4, index[3:])
    check("job: the log has counts only", "Secret" not in said.getvalue() and sid not in said.getvalue() and "3 of 5 encoded" in said.getvalue() and code == 1, said.getvalue())


if __name__ == "__main__":
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        sounds(tmp)
        jobs(tmp)
        os.chdir(here)
    print("%d passed, %d failed" % (sum(results), len(results) - sum(results)))
    sys.exit(0 if all(results) else 1)
