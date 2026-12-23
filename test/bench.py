"""Make a test song whose separate instruments are known, and compare the tracks
that come back with them.

Everything is generated here: General MIDI instruments through FluidSynth and a
computer voice through espeak-ng.
"""
import json
import os
import subprocess
import sys

import mido
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import split  # noqa: E402

SF2 = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
SR, SECS, BEAT = 44100, 240, 0.5
CHORDS = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62)]
# name -> (stem it belongs to, General MIDI program, gain, from s, to s)
PARTS = {"drums": ("drums", None, 1.0, 0, SECS), "bass": ("bass", 33, 1.0, 0, SECS), "guitar": ("guitar", 25, .8, 0, SECS),
         "piano": ("piano", 0, .7, 0, SECS), "strings": ("other", 48, .35, 0, 20), "marimba": ("other", 12, .5, 20, 40),
         "flute": ("other", 73, .4, 40, 60), "trumpet": ("other", 56, .4, 60, 80), "organ": ("other", 16, .35, 60, 100),
         "harp": ("other", 46, .5, 100, 120), "cello": ("other", 42, .4, 120, 150), "synth": ("other", 81, .3, 150, 180),
         "clarinet": ("other", 71, .4, 180, 210), "vibraphone": ("other", 11, .5, 200, SECS)}


def play(name, prog, a, b, where):
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    ch = 9 if prog is None else 0
    tr.append(mido.MetaMessage("set_tempo", tempo=500000))
    if prog is not None:
        tr.append(mido.Message("program_change", program=prog, channel=ch))
    ev = []
    rng = np.random.default_rng(len(name))
    for beat in range(int(a / BEAT), int(b / BEAT)):
        c = CHORDS[(beat // 4) % 4]
        if name == "drums":
            notes = [(36, 0, .2)] * (beat % 2 == 0) + [(38, 0, .2)] * (beat % 2 == 1) + [(42, 0, .1), (42, .5, .1)]
        elif name == "bass":
            notes = [(c[0] - 24, 0, .45), (c[0] - 24, .5, .45)]
        elif name in ("guitar", "strings"):
            notes = [(n, 0, 3.8 if name == "strings" else 1.8) for n in c] if beat % (4 if name == "strings" else 2) == 0 else []
        elif name == "piano":
            notes = [(c[beat % 3] + 12, 0, .9), (c[(beat + 1) % 3] + 12, .5, .4)]
        else:
            notes = [(int(rng.choice(c)) + 12, k / 2, .45) for k in range(2)]
        for n, off, ln in notes:
            ev += [(beat + off, "note_on", n), (beat + off + ln, "note_off", n)]
    now = 0
    for at, kind, n in sorted(ev, key=lambda e: (e[0], e[1] == "note_on")):
        tick = int(at * 480)
        tr.append(mido.Message(kind, note=n, velocity=90, channel=ch, time=tick - now))
        now = tick
    mid.save(where + ".mid")
    subprocess.run(["fluidsynth", "-ni", "-q", "-g", "0.6", "-r", str(SR), "-F", where + ".wav", SF2, where + ".mid"],
                   check=True, capture_output=True)
    return fit(sf.read(where + ".wav", always_2d=True)[0])


def fit(y):
    y = y[:SR * SECS]
    y = np.repeat(y, 2, 1) if y.shape[1] == 1 else y
    return np.pad(y, ((0, SR * SECS - len(y)), (0, 0)))


def song(work):
    stems = {k: np.zeros((SR * SECS, 2)) for k in ["vocals", "drums", "bass", "guitar", "piano", "other"]}
    for name, (stem, prog, gain, a, b) in PARTS.items():
        y = play(name, prog, a, b, os.path.join(work, name))
        stems[stem] += gain * 0.12 * y / (np.sqrt(np.mean(y[a * SR:b * SR] ** 2)) + 1e-9)
    text = "Check the name, check the dose, wash your hands and stay close. " * 30
    subprocess.run(["espeak-ng", "-s", "120", "-p", "60", "-w", work + "/v.wav", text], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", work + "/v.wav", "-ar", str(SR), work + "/v2.wav"], check=True)
    v = fit(sf.read(work + "/v2.wav", always_2d=True)[0])
    stems["vocals"] += 0.14 * v / (np.sqrt(np.mean(v[np.abs(v).max(1) > .01] ** 2)) + 1e-9)
    peak = np.abs(sum(stems.values())).max() / .95
    stems = {k: v / peak for k, v in stems.items()}
    sf.write(work + "/in.wav", sum(stems.values()), SR, subtype="PCM_16")
    return stems


def sdr(ref, path):
    est = fit(sf.read(path, always_2d=True)[0])
    return round(float(10 * np.log10(np.sum(ref ** 2) / (np.sum((ref - est) ** 2) + 1e-12))), 2)


def main(what):
    """song: write the test song and a sealed job for it. check: compare ./out with it."""
    import base64
    work = os.path.abspath("bench")
    os.makedirs(work, exist_ok=True)
    true = song(work)
    aes = split.keyed()
    if what == "song":
        job = {"id": "test", "url": "file://" + work + "/in.wav", "path": "Test/Song", "mode": "instruments", "format": "wav"}
        with open(os.environ["GITHUB_ENV"], "a") as fh:
            fh.write("PAYLOAD=%s\n" % base64.b64encode(split.seal(aes, json.dumps(job).encode())).decode())
        return
    index = json.loads(split.get(aes, "out/index.bin"))
    back, res, mine = {v: k for k, v in split.NAMES.items()}, {}, {}
    for name, (stem, _p, gain, a, b) in PARTS.items():
        if stem == "other":
            mine[name] = (a, b)
    for t in index["tracks"]:
        with open(work + "/t.wav", "wb") as fh:
            fh.write(split.get(aes, "out/" + t["file"]))
        k = back.get(t["name"])
        if k:
            res[t["name"]] = sdr(true[k], work + "/t.wav")
        else:
            est, ref = fit(sf.read(work + "/t.wav", always_2d=True)[0]), true["other"]
            for name, (a, b) in mine.items():
                r, e = ref[a * SR:b * SR], est[a * SR:b * SR]
                v = round(float(10 * np.log10(np.sum(r ** 2) / (np.sum((r - e) ** 2) + 1e-12))), 1)
                if v > 2:
                    res[t["name"] + " as " + name] = v
        if k == "vocals":
            inst = sf.read(work + "/in.wav", always_2d=True)[0] - fit(sf.read(work + "/t.wav", always_2d=True)[0])
            sf.write(work + "/i.wav", inst, SR)
            res["Instrumental"] = sdr(sum(v for n, v in true.items() if n != "vocals"), work + "/i.wav")
    print("error:", index["error"] or "none", "| tracks:", ", ".join(t["name"] for t in index["tracks"]))
    print("dB:", json.dumps(res))
    for x in index["heard"].get("In this song", []):
        print("heard:", x["name"], x["score"], x["spans"])
    sys.exit(0 if len(index["tracks"]) >= 6 and min(res.values()) > 2 else 1)


if __name__ == "__main__":
    main(sys.argv[1])
