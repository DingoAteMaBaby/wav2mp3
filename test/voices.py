"""Which model leaves the least voice in an instrumental: real singing (two
pieces of 12 s from songs of MUSDB18's test set, fetched for the test, never kept), group N of 10."""
import io, json, os, subprocess, sys, time, urllib.request, zipfile
import numpy as np, soundfile as sf, torch
from torch import nn
from einops import rearrange
import models
from models import SR, Model, _Yaml, HERE
HF = "https://huggingface.co/"
WANT = {"large": ("pcunwa/BS-Roformer-Large-Inst", "bs_large_v2_inst.ckpt", "config.yaml"),
        "xe_inst": ("pcunwa/BS-Roformer-Leap", "Xe/bs_leap_xe_inst.ckpt", "Xe/leap_xe_config_inst.yaml"),
        "xe_voc": ("pcunwa/BS-Roformer-Leap", "Xe/bs_leap_xe_voc.ckpt", "Xe/leap_xe_config_voc.yaml"),
        "leap_voc": ("pcunwa/BS-Roformer-Leap", "bs_roformer_leap_voc.ckpt", "bs_leap_voc_conf.yaml"),
        "deux": ("becruily/mel-band-roformer-deux", "becruily_deux.ckpt", "config_deux_becruily.yaml")}


def get(repo, name):
    path = os.path.join(HERE, repo.split("/")[1] + "-" + os.path.basename(name))
    if not os.path.exists(path):
        os.makedirs(HERE, exist_ok=True)
        urllib.request.urlretrieve(HF + repo + "/resolve/main/" + name, path)
    return path


class Deeper(nn.Module):
    """A mask head with four more transformer blocks in front (the "Large" model)."""
    def __init__(self, head, dim, T, R, N):
        super().__init__()
        kw = dict(dim=dim, heads=8, dim_head=64, attn_dropout=0., ff_dropout=0., flash_attn=True, norm_output=False)
        a, b = R(dim=64), R(dim=64)
        self.to_freqs = head.to_freqs
        self.layers = nn.ModuleList([nn.ModuleList([T(depth=1, rotary_embed=a, **kw), T(depth=1, rotary_embed=b, **kw)]) for _ in range(4)])
        self.norm = N(dim)

    def forward(self, z):
        for t_, f_ in self.layers:
            b, t, f, d = z.shape
            z = t_(z.permute(0, 2, 1, 3).reshape(b * f, t, d)).reshape(b, f, t, d).permute(0, 2, 1, 3)
            z = f_(z.reshape(b * t, f, d)).reshape(b, t, f, d)
        z = self.norm(z)
        return torch.cat([m(x) for x, m in zip(z.unbind(-2), self.to_freqs)], -1)


def load(key):
    import inspect
    from audio_separator.separator.uvr_lib_v5.roformer import bs_roformer as B
    repo, ck, ym = WANT[key]
    cfg = _Yaml.load(get(repo, ym))
    if key == "deux":
        from audio_separator.separator.uvr_lib_v5.roformer.mel_band_roformer import MelBandRoformer as C
    else:
        C = B.BSRoformer
    known = inspect.signature(C.__init__).parameters
    net = C(**{k: v for k, v in cfg["model"].items() if k in known})
    if key == "large":
        net.mask_estimators = nn.ModuleList([Deeper(h, cfg["model"]["dim"], B.Transformer, B.RotaryEmbedding, B.RMSNorm) for h in net.mask_estimators])
    s = torch.load(get(repo, ck), map_location="cpu", weights_only=True)
    print(key, net.load_state_dict(s.get("state_dict", s.get("state", s))), cfg["training"]["instruments"], cfg["training"].get("target_instrument"))
    m = Model.__new__(Model)
    m.net, m.names = net.eval().float(), ["x"]
    return m


def spec(y):
    return torch.stft(torch.from_numpy(np.asarray(y.T, np.float32)), 2048, 512, window=torch.hann_window(2048), return_complex=True)


def back(s, n):
    return torch.istft(s, 2048, 512, window=torch.hann_window(2048), length=n).numpy().T


def least(*ys):
    """The quietest of several answers, bin by bin, with the first one's phase."""
    S = [spec(y) for y in ys]
    m = torch.stack([x.abs() for x in S]).min(0).values
    return back(m * torch.exp(1j * S[0].angle()), len(ys[0]))


def scores(ref, est, voice):
    import librosa
    sdr = 10 * np.log10(np.sum(ref ** 2) / (np.sum((ref - est) ** 2) + 1e-9))
    R, E = [np.abs(librosa.stft(v.mean(1), n_fft=4096, hop_length=1024)) for v in (ref, est)]
    M = librosa.filters.mel(sr=SR, n_fft=4096, n_mels=512)
    R, E = [librosa.amplitude_to_db(M @ v, ref=3.0) for v in (R, E)]
    d = E - R
    bleed, full = 100 / (1 + d[d > 0].mean()), 100 / (1 - d[d < 0].mean())
    # what of the true voice is still in the error, by half-seconds and bands
    e, v = spec(est - ref), spec(voice)
    left = tot = 0.
    for t in range(0, e.shape[-1], 43):
        for f in range(4, 1024, 32):
            a, b = e[:, f:f + 32, t:t + 43], v[:, f:f + 32, t:t + 43]
            p = float((b.abs() ** 2).sum()) + 1e-9
            c = complex((a * b.conj()).sum()) / p
            left += abs(c) ** 2 * p
            tot += p
    return [round(float(x), 2) for x in (sdr, bleed, full, 10 * np.log10(left / tot + 1e-9))]


class Far(io.RawIOBase):
    """A file on a web server, read in pieces."""
    def __init__(self, url):
        self.url, self.at = url, 0
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60)
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.at

    def seek(self, n, how=0):
        self.at = n + (0, self.at, self.size)[how]
        return self.at

    def readinto(self, b):
        n = min(len(b), self.size - self.at)
        if n <= 0:
            return 0
        for k in range(6):
            try:
                d = urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": "bytes=%d-%d" % (self.at, self.at + n - 1)}), timeout=120).read()
                break
            except Exception:
                time.sleep(5 * (k + 1))
        b[:len(d)] = d
        self.at += len(d)
        return len(d)


def main(group):
    far = io.BufferedReader(Far("https://zenodo.org/records/1117372/files/musdb18.zip"), 1 << 20)
    with zipfile.ZipFile(far) as zf:
        names = sorted(n for n in zf.namelist() if "test" in n and n.endswith(".mp4"))[group::10][:4]
        clips = []
        for n in names:
            zf.extract(n, "clips")
            s = []
            for k in range(1, 5):
                raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "clips/" + n, "-map", "0:%d" % k, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
                s.append(np.frombuffer(raw, np.float32).reshape(-1, 2))
            voice, inst, w = s[3], s[0] + s[1] + s[2], 12 * SR
            loud = [np.sqrt(np.mean(voice[a:a + w] ** 2)) for a in range(0, len(voice) - w, w)]
            for a in (int(np.argmax(loud)), int(np.argsort(loud)[len(loud) // 2])):       # most voice, and a usual piece
                if loud[a] > .005:
                    clips.append((voice[a * w:a * w + w].copy(), inst[a * w:a * w + w].copy()))
    print(len(clips), "clips")
    six = Model("six")
    V = [{"six": six.window(v + i, ["vocals"])["vocals"]} for v, i in clips]
    del six
    for key in ("xe_voc", "deux", "leap_voc"):
        m, t = load(key), time.time()
        for (v, i), g in zip(clips, V):
            y = v + i
            if key == "deux":
                with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=models.FAST):
                    g[key] = m.net(torch.from_numpy(y.T.copy())[None])[0].float().numpy()[0].T[:len(y)]
            else:
                g[key] = m.window(y, ["x"])["x"]
            if key == "leap_voc":
                g["leap swapped"] = -m.window(-y[:, ::-1], ["x"])["x"][:, ::-1]
                g["again"] = m.window(y - (g["six"] + g["xe_voc"] + g["leap_voc"]) / 3, ["x"])["x"]
        print(key, "%.1f s a clip" % ((time.time() - t) / len(clips)))
        del m
    res = {}
    for (v, i), g in zip(clips, V):
        y, a = v + i, lambda *k: sum(g[x] for x in k) / len(k)
        loudest = lambda *k: least(*[y - g[x] for x in k])
        three = a("six", "xe_voc", "leap_voc")
        out = {"six (now)": y - g["six"], "leap": y - g["leap_voc"], "xe": y - g["xe_voc"], "deux": y - g["deux"],
               "leap+swapped": y - a("leap_voc", "leap swapped"), "leap+xe": y - a("leap_voc", "xe_voc"), "six+leap": y - a("six", "leap_voc"),
               "leap+deux": y - a("leap_voc", "deux"), "six+xe+leap": y - three, "all four": y - a("six", "xe_voc", "leap_voc", "deux"),
               "xe+leap+deux": y - a("xe_voc", "leap_voc", "deux"), "three, then again": y - three - g["again"],
               "least leap,deux": loudest("leap_voc", "deux"), "least of four": loudest("leap_voc", "xe_voc", "deux", "six")}
        # the mean, but where the models disagree the one that hears more voice counts more
        S = torch.stack([spec(g[x]) for x in ("leap_voc", "xe_voc", "deux", "six")])
        w = S.abs() ** 2 + 1e-9
        out["four, by strength"] = y - back((S * w).sum(0) / w.sum(0), len(y))
        for k, x in out.items():
            res.setdefault(k, []).append(scores(i, x, v))
    print("RES " + json.dumps(res))


if __name__ == "__main__":
    main(int(sys.argv[1]))
