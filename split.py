"""Split a song into tracks and name its instruments, on several machines.

    python split.py plan      fetch the WAV, cut it into parts     -> ./parts
    python split.py part N    separate part N, name what it holds  -> ./piece
    python split.py join      put the tracks together              -> ./out

The job arrives encrypted like convert.py's (same key, same sealing), and
everything passed from one step to the next is sealed the same way:
    {"id": "...", "url": "https://...wav", "path": "folder/song title",
     "mode": "instrumental" | "voices" | "instruments", "format": "mp3" | "wav"}

./out gets N.bin per track and index.bin:
    {"id", "path", "mode", "format", "error", "tracks": [{"file", "name"}], "heard": {...}}
Nothing about the song is printed: logs only show steps and seconds.

BS-Roformer SW gives the six main tracks, and three more models look for the
voices with it: each leaves other traces of the voice behind. The instrumental
is the song minus its voices, so nothing of the music is lost. For "instruments", MVSep Mega 53 then takes apart what is
left ("other"), which works much better than giving it the song; a little of the
drums with it helps it tell winds and brass apart, and gives the pieces of the
drum kit. It hears far more instruments than there are, so `choose` keeps the
ones that stand out, a family at a time, and the rest stays together.
"""
import base64
import io
import json
import logging
import math
import os
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from convert import fetch, run, safe, seal

NAMES = {"vocals": "Voices", "drums": "Drums", "bass": "Bass", "guitar": "Guitar", "piano": "Piano", "other": "Other instruments"}
# What the second model looks for: a family, then its members.
FAMILIES = {
    "Strings": ("strings", {"violin": "Violin", "viola": "Viola", "cello": "Cello", "double-bass": "Double bass"}),
    "Winds": ("wind", {"flute": "Flute", "clarinet": "Clarinet", "oboe": "Oboe", "bassoon": "Bassoon",
                       "saxophone": "Saxophone", "harmonica": "Harmonica"}),
    "Brass": ("brass", {"trumpet": "Trumpet", "trombone": "Trombone", "french-horn": "French horn", "tuba": "Tuba"}),
    "Percussion": ("percussion", {"marimba": "Marimba or xylophone", "glockenspiel": "Glockenspiel", "bells": "Bells",
                                  "congas": "Congas", "tambourine": "Tambourine", "timpani": "Timpani",
                                  "triangle": "Triangle", "wind-chimes": "Wind chimes"}),
    "Drums": (None, {"kick": "Kick", "snare": "Snare", "toms": "Toms", "hh": "Hi-hat"}),
    "": (None, {"synth": "Synth", "organ": "Organ", "accordion": "Accordion", "harpsichord": "Harpsichord",
                "digital-piano": "Electric piano", "harp": "Harp", "banjo": "Banjo", "dobro": "Dobro",
                "mandolin": "Mandolin", "sitar": "Sitar", "ukulele": "Ukulele"}),
}
MANY = [s for top, some in FAMILIES.values() for s in ([top] if top else []) + list(some)]
SR = 44100
PART, MAX_PARTS = 10, 18       # least seconds of song per machine; machines per song (GitHub allows 20)
EDGE, FADE = 1.5, 1            # seconds of song around a part; of cross-fade between two
HEARD = -28                    # dB under the song's level: quieter than this is not there
CLEAR = -16                    # the same for an instrument to get a track of its own
QUIET = .3                     # how much of the drums the second model gets
SAME = .5                      # two tracks this alike are one instrument heard twice
KIT = tuple(FAMILIES["Drums"][1])


def keyed():
    return AESGCM(base64.b64decode(os.environ["PAYLOAD_KEY"]))


def unseal(aes, blob):
    return aes.decrypt(blob[:12], blob[12:], None)


def put(aes, path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(seal(aes, data))


def get(aes, path):
    with open(path, "rb") as fh:
        return unseal(aes, fh.read())


def flac(y):
    buf = io.BytesIO()
    sf.write(buf, y, SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def level(y):
    return float(np.sqrt(np.mean(y ** 2) + 1e-12))


def cut(length):
    """[(from, to)] in samples: equal parts that cover the song."""
    n = min(MAX_PARTS, max(1, math.ceil(length / SR / PART)))
    at = [SR * round(i * math.ceil(length / SR) / n) for i in range(n)] + [length]   # whole seconds, for the levels
    return list(zip(at, at[1:]))


def around(a, b, length):
    return max(0, a - int(EDGE * SR)), min(length, b + int(EDGE * SR))


def glue(pieces, spans, length):
    """The parts back in one piece, cross-faded where they meet."""
    y = np.zeros((length, 2), np.float32)
    half = FADE * SR // 2
    for (a, b), p in zip(spans, pieces):
        lo, hi = around(a, b, length)
        t = np.arange(lo, hi)
        w = np.ones(hi - lo, np.float32)
        if a > 0:
            w *= np.clip((t - (a - half)) / (2 * half), 0, 1)
        if b < length:
            w *= np.clip(((b + half) - t) / (2 * half), 0, 1)
        y[lo:hi] += p[:hi - lo] * w[:, None]
    return y


def read_job():
    return json.loads(unseal(keyed(), base64.b64decode(os.environ["PAYLOAD"])))


def plan():
    aes, job = keyed(), read_job()
    if job["mode"] not in ("instrumental", "voices", "instruments"):
        raise ValueError("unknown mode")
    work = tempfile.mkdtemp()
    wav = os.path.join(work, "in.wav")
    fetch(job["url"], wav, b"RIFF")
    y, sr = sf.read(wav, always_2d=True, dtype="float32")
    if sr != SR:
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-ar", str(SR), wav + ".wav"])
        y, sr = sf.read(wav + ".wav", always_2d=True, dtype="float32")
    y = np.repeat(y, 2, 1) if y.shape[1] == 1 else y[:, :2]
    spans = cut(len(y))
    info = {k: job.get(k) for k in ("id", "path", "mode", "format")}
    info.update(length=len(y), spans=spans, loud=level(y))
    put(aes, "parts/job.bin", json.dumps(info).encode())
    for n, (a, b) in enumerate(spans):
        lo, hi = around(a, b, len(y))
        put(aes, "parts/%d.bin" % n, flac(y[lo:hi]))
    print("%d parts" % len(spans))
    with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a") as fh:
        fh.write("parts=%s\n" % json.dumps(list(range(len(spans)))))


def part(n):
    start, aes = time.time(), keyed()
    info = json.loads(get(aes, "parts/job.bin"))
    y, _ = sf.read(io.BytesIO(get(aes, "parts/%d.bin" % n)), always_2d=True, dtype="float32")
    from models import FAST, VOICES, Model, together
    everything = info["mode"] == "instruments"
    stems = Model("six").window(y, list(NAMES) if everything else ["vocals"])
    voices = [stems["vocals"]]
    # With the instruments to do as well, the slowest of them is left out: five minutes a song at most.
    for which in [v for v in VOICES if v != "xe" or not everything]:
        voices.append(Model(which).window(y, ["vocals"])["vocals"])
        print("%s done after %d s" % (which, time.time() - start))
    stems["vocals"] = together(voices)
    if everything:                                # what is left once the better voice and the four others are out
        stems["other"] = y - sum(v for k, v in stems.items() if k != "other")
    print("voices done after %d s%s" % (time.time() - start, "" if FAST else " (slower processor)"))
    if everything:
        many = Model("many")
        for s, v in many.window(stems["other"] + QUIET * stems["drums"], MANY).items():
            stems[s] = v / QUIET if s in KIT else v
        print("second model done after %d s" % (time.time() - start))
    a, b = info["spans"][n]
    lo, _hi = around(a, b, info["length"])
    levels = {k: [round(level(v[at:at + SR]), 6) for at in range(a - lo, b - lo, SR)] for k, v in stems.items()}
    names = [k for k in stems if k not in NAMES]
    mono = np.array([stems[k][a - lo:b - lo].mean(1) for k in names], np.float32).reshape(len(names), b - a)
    alike = {"names": names, "sums": (mono @ mono.T).round(4).tolist()}
    # what nobody would hear is left out: the tracks have to travel
    stems = {k: v for k, v in stems.items() if k in NAMES or max(levels[k]) > info["loud"] * 10 ** ((HEARD - 12) / 20)}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("levels.json", json.dumps(levels))
        zf.writestr("alike.json", json.dumps(alike))
        for k, v in stems.items():
            zf.writestr(k, flac(np.clip(v, -1, 1)))
    put(aes, "piece/%d.bin" % n, buf.getvalue())
    print("ready after %d s" % (time.time() - start))


def choose(levels, loud, names, sums):
    """[(shown name, tracks to add up)] of what is worth a track of its own.

    `levels` is {track: one level per second of the song}; `sums` the products
    of every two tracks of `names`. Strings, winds, brass and percussion get one
    track each: their members bleed into one another, and a sax heard as sax,
    clarinet and oboe is one sax. From the loudest down, what is nearly the same
    sound as a track already kept is left out. On 20 arrangements with known
    instruments (test/ghosts.py) this named 4 that were not there, against
    65 for one track per instrument heard."""
    sums = np.asarray(sums, np.float64)
    at = {k: i for i, k in enumerate(names)}

    def shared(a, b):
        return float(sums[np.ix_([at[k] for k in a], [at[k] for k in b])].sum())

    def best(ks):
        v = sorted((math.sqrt(sum(x * x for x in now)) for now in zip(*(levels[k] for k in ks))), reverse=True)[:5]
        return 20 * math.log10(max(sum(v) / max(len(v), 1), 1e-9) / loud)
    some = []
    for family, (top, members) in FAMILIES.items():
        if family == "Drums":
            continue
        if not top:
            some += [(name, [k]) for k, name in members.items()]
            continue
        each = list(members)
        most = max(each, key=lambda k: shared([k], [k]))
        one = shared([most], [most]) >= .6 * sum(shared([k], [k]) for k in each)
        # Strings are fullest as the sum of their members, the others as the family's own track.
        if top != "strings" and shared([top], [top]) >= .4 * shared(each, each):
            each = [top]
        elif top != "strings" and one:
            each = [most]
        some.append((family + (" (mostly %s)" % members[most].lower() if one else ""), each))
    out = [("Drums - " + name, [k]) for k, name in FAMILIES["Drums"][1].items() if best([k]) >= HEARD]
    kept = []
    for name, ks in sorted((x for x in some if best(x[1]) >= CLEAR), key=lambda x: -shared(x[1], x[1])):
        if all(shared(ks, k) < SAME * math.sqrt(shared(ks, ks) * shared(k, k)) for k in kept):
            kept.append(ks)
            out.append((name, ks))
    return out


def when(levels, loud):
    """[[from, to]] in seconds: where a track can be heard. Gaps under 3 s are bridged."""
    spans = []
    for at, v in enumerate(levels):
        if v > 0 and 20 * math.log10(v / loud) >= HEARD:
            if spans and at - spans[-1][1] < 3:
                spans[-1][1] = at + 1
            else:
                spans.append([at, at + 1])
    return [s for s in spans if s[1] - s[0] >= 2]


class Failed(Exception):
    pass


def join():
    aes, start = keyed(), time.time()
    index = {"id": "", "path": "Untitled", "mode": "", "format": "mp3", "error": "", "tracks": [], "heard": {}}
    try:
        cut_up = os.path.exists("parts/job.bin")
        info = json.loads(get(aes, "parts/job.bin")) if cut_up else read_job()
        index.update(id=info.get("id") or "", path=safe(info["path"]), mode=info["mode"],
                     format="wav" if info.get("format") == "wav" else "mp3")
        if not cut_up:
            raise Failed("the song could not be fetched or opened")
        spans, length, loud = info["spans"], info["length"], info["loud"]
        if not all(os.path.exists("piece/%d.bin" % n) for n in range(len(spans))):
            raise Failed("a machine did not finish its part")
        zips = [zipfile.ZipFile(io.BytesIO(get(aes, "piece/%d.bin" % n))) for n in range(len(spans))]
        blobs = [{k: z.read(k) for k in z.namelist()} for z in zips]
        load = lambda data: sf.read(io.BytesIO(data), always_2d=True, dtype="float32")[0]
        none = lambda n: np.zeros((around(*spans[n], length)[1] - around(*spans[n], length)[0], 2), np.float32)
        whole = lambda k: (glue([load(get(aes, "parts/%d.bin" % n)) for n in range(len(spans))], spans, length) if k == "song" else
                           glue([load(b[k]) if k in b else none(n) for n, b in enumerate(blobs)], spans, length))
        if info["mode"] == "instruments":
            each = [json.loads(b["levels.json"]) for b in blobs]
            levels = {k: [x for e in each for x in e[k]] for k in each[0]}
            like = [json.loads(b["alike.json"]) for b in blobs]
            found = choose(levels, loud, like[0]["names"], sum(np.array(x["sums"]) for x in like))
            apart = [k for _name, ks in found for k in ks if k not in KIT]
            # Added up, the tracks (but for the pieces of the drums) are the song again.
            tracks = [(NAMES[k], [k], []) for k in NAMES if k != "other"] + [(name, ks, []) for name, ks in found]
            tracks.append(("Everything else" if apart else NAMES["other"], ["other"], apart))
            level_of = lambda ks: [math.sqrt(sum(x * x for x in now)) for now in zip(*(levels[k] for k in ks))]
            index["heard"] = {"In this song": sorted(
                ({"name": name, "score": round(sum(x * x for k in ks for x in levels[k]) / loud ** 2, 3), "spans": when(level_of(ks), loud)}
                 for name, ks in found if when(level_of(ks), loud)), key=lambda x: -x["score"])}
        elif info["mode"] == "voices":
            tracks = [("Voices", ["vocals"], [])]
        else:
            tracks = [("Instrumental", ["song"], ["vocals"])]
        work = tempfile.mkdtemp()

        def one(job):
            n, (name, plus, less) = job
            y = sum(whole(k) for k in plus)
            for k in less:
                y = y - whole(k)
            if level(y) < 1e-4:                  # nothing in it
                return None
            # A WAV travels as FLAC, about half the size; the PC makes it a WAV again.
            path = os.path.join(work, "%d.%s" % (n, "wav" if index["format"] == "mp3" else "flac"))
            sf.write(path, np.clip(y, -1, 1), SR, subtype="PCM_16")
            if index["format"] == "mp3":
                run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vn", "-codec:a", "libmp3lame", "-b:a", "320k", path + ".mp3"])
                path += ".mp3"
            with open(path, "rb") as fh:
                put(aes, "out/%d.bin" % n, fh.read())
            return {"file": "%d.bin" % n, "name": name}
        with ThreadPoolExecutor(4) as pool:
            index["tracks"] = [t for t in pool.map(one, enumerate(tracks, 1)) if t]
        print("joined after %d s" % (time.time() - start))
    except Exception as exc:
        index["error"], index["tracks"] = str(exc) if isinstance(exc, Failed) else type(exc).__name__, []
        print("failed (%s)" % index["error"])
    put(aes, "out/index.bin", json.dumps(index).encode())
    return 1 if index["error"] else 0


if __name__ == "__main__":
    what = sys.argv[1]
    sys.exit(plan() if what == "plan" else join() if what == "join" else part(int(sys.argv[2])))
