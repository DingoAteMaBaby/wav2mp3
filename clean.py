"""Clean a finished song: gentle, with ffmpeg only.

    clean("in.wav", "out.wav")      24-bit WAV, 48 kHz stereo
    clean("in.wav", "out.mp3")      320 kbps MP3

What it does, and nothing else:
  - takes out what sits below hearing: a constant offset (DC) and rumble under
    about 25 Hz. The bass from 35 Hz up is left as it was;
  - cuts dead silence at both ends, keeping a short lead-in and tail. Only what
    would still be under -66 dB in the finished song counts as silence, so a
    quiet intro or a fade-out stays;
  - brings the level to -14 LUFS with one volume change for the whole song, and
    its true peak to -1 dBTP at most. When -14 would go over that, the song is
    left quieter: nothing is ever squashed.

There is no noise removal, on purpose. On a finished mix a denoiser takes the
air, the reverb tails and part of the cymbals with the noise, and there is
little steady noise in one to begin with.

Returns {"before": {"lufs", "peak"}, "after": {"lufs", "peak"},
"cut": {"start", "end"}, "seconds"}. Nothing is printed.
"""
import math
import os
import re
import subprocess

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
RATE = 48000
LUFS, PEAK = -14.0, -1.0
AIM = PEAK - 0.1                # a hair under: the meter reads in tenths
SILENCE = -66.0                 # dB, heard at the finished level
LEAD, TAIL = 0.2, 1.0           # seconds of quiet left before and after
EVEN = "aresample=%d:filter_size=64:cutoff=0.97,aformat=sample_fmts=dblp:channel_layouts=stereo" % RATE
# 4th order (24 dB per octave), so it is out of the way by 35 Hz
RUMBLE = "highpass=f=22:t=q:w=0.5412,highpass=f=22:t=q:w=1.3066"


def _ffmpeg(args):
    res = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-nostats", "-y"] + args,
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode:
        raise RuntimeError("ffmpeg exited %d" % res.returncode)
    return res.stderr


def _measure(path, chain, head=()):
    """Run the song through the filters into nothing -> what ffmpeg says of it."""
    return _ffmpeg(list(head) + ["-i", path, "-map", "0:a:0", "-af", ",".join(chain), "-f", "null", "-"])


# The meter of the loudness standard (BS.1770). loudnorm has one too, but it
# reads up to 0.2 off this one and takes six times as long.
LOUD = "ebur128=peak=true:framelog=quiet"


def _loudness(said):
    lufs = float(re.findall(r"\bI:\s+(\S+) LUFS", said)[-1])
    peak = float(re.findall(r"\bPeak:\s+(\S+) dBFS", said)[-1])
    if not math.isfinite(lufs) or not math.isfinite(peak) or lufs <= -70:
        raise ValueError("nothing to hear in it")
    return lufs, peak


def _offsets(said):
    return [float(x) for x in re.findall(r"DC offset:\s*(-?[\d.]+(?:e-?\d+)?)", said)[:2]]


def _look(path):
    """-> (loudness, true peak, seconds, [offset left, right]) as it came."""
    said = _measure(path, [EVEN, "astats=measure_perchannel=DC_offset:measure_overall=Number_of_samples", LOUD])
    count = int(float(re.findall(r"Number of samples:\s*([\d.]+)", said)[-1]))
    return (*_loudness(said), count / RATE, _offsets(said))


def _level_out(path, offsets):
    """The filter that takes a constant offset out, when there is one from the
    first sample on. The rumble filter would do it alone, but with a thump at
    the start of the song."""
    if max(abs(x) for x in offsets) < 0.001:
        return []
    first = _offsets(_measure(path, [EVEN, "astats=measure_perchannel=DC_offset:measure_overall=none"], ["-t", "0.05"]))
    if any(abs(a - b) > 0.25 * abs(b) + 0.001 for a, b in zip(first, offsets)):
        return []
    return ["aeval=" + "|".join("val(%d)-(%.9f)" % (n, x) for n, x in enumerate(offsets)) + ":c=same"]


def _ends(said, seconds):
    """-> (from, to): the song with its dead silence cut."""
    quiet = [(float(a), float(b)) for a, b in
             re.findall(r"silence_start: (-?[\d.e-]+).*?silence_end: (-?[\d.e-]+)", said, re.S)]
    start, end = 0.0, seconds
    if quiet and quiet[0][0] <= 0.01:
        start = max(0.0, quiet[0][1] - LEAD)
    if quiet and quiet[-1][1] >= seconds - 0.01:
        end = min(seconds, quiet[-1][0] + TAIL)
    return (start, end) if end > start else (0.0, seconds)


def clean(src, dst):
    lufs, peak, seconds, offsets = _look(src)
    base = [EVEN] + _level_out(src, offsets) + [RUMBLE]
    # Measured again without the rumble: it can count for a lot of the level.
    heard = SILENCE - min(max(LUFS - lufs, -12.0), 24.0)
    said = _measure(src, base + ["silencedetect=noise=%.2fdB:d=0.25" % heard, LOUD])
    lufs2, peak2 = _loudness(said)
    start, end = _ends(said, seconds)
    cut = []
    if start > 0 or end < seconds:
        cut = ["atrim=start=%.6f:end=%.6f" % (start, end), "asetpts=PTS-STARTPTS"]
        # The cuts are in near silence; the short fades only keep them from clicking.
        if start > 0:
            cut.append("afade=t=in:d=0.02")
        if end < seconds:
            cut.append("afade=t=out:st=%.6f:d=0.1" % max(0.0, end - start - 0.1))
    # Two passes and one gain for the whole song, which is all that loudnorm's
    # linear mode does. Done by hand because loudnorm falls back to compressing,
    # without a word, when the peak or the loudness range does not suit it.
    gain = min(LUFS - lufs2, AIM - peak2)
    codec = ["-c:a", "pcm_s24le"] if dst.lower().endswith(".wav") else ["-c:a", "libmp3lame", "-b:a", "320k"]
    for _ in range(3):
        _ffmpeg(["-i", src, "-map", "0:a:0", "-vn", "-af", ",".join(base + cut + ["volume=%.4fdB:precision=double" % gain]),
                 "-ar", str(RATE), *codec, dst])
        # What came out is measured, not assumed: an MP3 peaks a little higher
        # than the sound it was made from.
        after = _loudness(_measure(dst, [EVEN, LOUD]))
        off = min(LUFS - after[0], AIM - after[1])
        if abs(off) < 0.15 and after[1] < PEAK - 0.05:
            break
        gain += min(off, 0) - 0.05 if after[1] > PEAK - 0.05 else off
    if after[1] > PEAK:
        raise RuntimeError("the peak stayed too high")
    return {"before": {"lufs": round(lufs, 1), "peak": round(peak, 1)},
            "after": {"lufs": round(after[0], 1), "peak": round(after[1], 1)},
            "cut": {"start": round(start, 1), "end": round(seconds - end, 1)},
            "seconds": round(end - start, 2)}
