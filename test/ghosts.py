"""Which instruments the split names that are not in the song: real pop and rock
arrangements (MIDI of Slakh2100, CC BY, fetched for the test and never kept),
played one instrument at a time, so that what is in there is known.

    python test/ghosts.py make N     ./band: 30 s of song N, each instrument apart
    python test/ghosts.py hear       every track the models give, against the truth
"""
import json
import os
import subprocess
import sys
import urllib.request
import numpy as np
import soundfile as sf
SR, LONG = 44100, 30


def make(n):
    import io, tarfile
    import pretty_midi
    url = "https://huggingface.co/datasets/projectlosangeles/Slakh2100/resolve/main/slakh2100_redux-mix_midis_only.tar.gz"
    data = urllib.request.urlopen(url, timeout=120).read()
    songs = []
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        names = sorted(m.name for m in tar.getmembers() if m.isfile() and m.name.lower().endswith(".mid"))
        names = [x for x in names if "/test/" in x] or names
        print(len(names), names[0])
        for name in names[n::20]:
            pm = pretty_midi.PrettyMIDI(io.BytesIO(tar.extractfile(name).read()))
            if len({i.program for i in pm.instruments if not i.is_drum}) >= 5:
                break
    # the 30 s in which the most different instruments play
    end = int(pm.get_end_time())
    at = max(range(0, max(1, end - LONG), 5), key=lambda a: len({(i.program, i.is_drum) for i in pm.instruments if any(a <= x.start < a + LONG for x in i.notes)}))
    os.makedirs("band", exist_ok=True)
    fonts = ["/usr/share/sounds/sf2/FluidR3_GM.sf2", "/usr/share/sounds/sf3/MuseScore_General_Lite.sf3", "/usr/share/sounds/sf3/MuseScore_General.sf3"]
    font = [f for f in fonts if os.path.exists(f)][n % 2 if sum(map(os.path.exists, fonts)) > 1 else 0]
    print(os.path.basename(font))
    rng, info, mix = np.random.default_rng(n), [], 0
    for k, i in enumerate(pm.instruments):
        one = pretty_midi.PrettyMIDI()
        i.notes = [pretty_midi.Note(x.velocity, x.pitch, x.start - at, min(x.end - at, LONG)) for x in i.notes if at <= x.start < at + LONG]
        i.control_changes = [c for c in i.control_changes if c.number in (1, 11, 64) and 0 <= c.time - at < LONG]
        for c in i.control_changes:
            c.time -= at
        i.pitch_bends = []
        if len(i.notes) < 4:
            continue
        one.instruments.append(i)
        one.write("one.mid")
        subprocess.run(["fluidsynth", "-ni", "-g", "0.6", "-r", str(SR), "-F", "one.wav", font, "one.mid"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        y, _ = sf.read("one.wav", always_2d=True, dtype="float32")
        y = np.pad(y, ((0, max(0, LONG * SR - len(y))), (0, 0)))[:LONG * SR]
        rms = np.sqrt(np.mean(y ** 2)) + 1e-9
        y = y * (0.05 * 10 ** (rng.uniform(-9, 0) / 20) * (1.6 if i.is_drum or 32 <= i.program < 40 else 1) / rms)
        sf.write("band/%d.wav" % k, y, SR, subtype="FLOAT")
        info.append({"file": "%d.wav" % k, "program": int(i.program), "drum": bool(i.is_drum), "name": "Drums" if i.is_drum else pretty_midi.program_to_instrument_name(i.program)})
        mix = mix + y
    json.dump(info, open("band/info.json", "w"))
    print([x["name"] for x in info])


def hear():
    sys.path.insert(0, ".")
    import split
    from models import Model
    info = json.load(open("band/info.json"))
    true = [sf.read("band/" + x["file"], always_2d=True, dtype="float32")[0] for x in info]
    song = sum(true)
    g = .9 / max(1, np.abs(song).max())
    true, song = [t * g for t in true], song * g
    loud = split.level(song)
    six, many = Model("six"), Model("many")
    got = {}
    for a in range(0, LONG, 10):                    # as the machines do it: ten seconds, with some around
        lo, hi = split.around(a * SR, (a + 10) * SR, len(song))
        st = six.window(song[lo:hi], list(split.NAMES))
        for s, v in many.window(st["other"] + split.QUIET * st["drums"], split.MANY).items():
            st[s] = v / split.QUIET if s in split.KIT else v
        for k, v in st.items():
            got.setdefault(k, []).append(v[a * SR - lo:a * SR - lo + 10 * SR])
    got = {k: np.concatenate(v) for k, v in got.items()}
    names = [k for k in got if k not in split.NAMES]
    mono = np.array([got[k].mean(1) for k in names])
    T = np.array([t.mean(1) for t in true])
    size = lambda v: float(np.sqrt((v ** 2).sum()) + 1e-9)
    out = {"loud": loud, "names": names, "sums": (mono @ mono.T).round(3).tolist(),
           "levels": {k: [round(split.level(v[i * SR:i * SR + SR]), 6) for i in range(LONG)] for k, v in got.items()},
           "true": [{**x, "db": round(20 * np.log10(split.level(t) / loud), 1)} for x, t in zip(info, true)],
           "match": {k: [round(float(v.mean(1) @ t) / size(v.mean(1)) / size(t), 3) for t in T] for k, v in got.items()}}
    print("RES " + json.dumps(out))
    print("in it:", [x["name"] for x in info])
    print("named:", [name for name, _ in split.choose(out["levels"], loud, names, out["sums"])])


if __name__ == "__main__":
    make(int(sys.argv[2])) if sys.argv[1] == "make" else hear()
