"""The two separation models, run window by window.

- six: BS-Roformer SW, the cleanest for voices, drums, bass, guitar and piano.
- many: MVSep Mega 53 (ZFTurbo, MIT), 53 instruments with overlapping meanings.

Both are BS-Roformers: one large body, then one small head per instrument.
Only the heads that are asked for are run.
"""
import os
import urllib.request

import numpy as np
import torch

SR = 44100


def _fast():
    """Half-precision helps only where the processor has it; elsewhere it is five times slower."""
    try:
        with open("/proc/cpuinfo") as fh:
            return "bf16" in fh.read()
    except OSError:
        return False


FAST = _fast()
torch.set_num_threads(os.cpu_count())          # torch alone takes half of them; all is 10 to 20 % faster
HERE = os.environ.get("MODEL_DIR", os.path.expanduser("~/models"))
MANY = ("https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.21/"
        "mvsep_mega_model_bs_roformer_53_stems")


def _file(url, name):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        os.makedirs(HERE, exist_ok=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


class _Yaml:
    @staticmethod
    def load(path):
        import yaml

        class L(yaml.SafeLoader):
            pass
        L.add_constructor("tag:yaml.org,2002:python/tuple", lambda l, n: tuple(l.construct_sequence(n)))
        with open(path, encoding="utf-8") as fh:
            return yaml.load(fh, L)


class Model:
    def __init__(self, which):
        if which == "six":
            import logging
            import tempfile
            from audio_separator.separator import Separator
            sep = Separator(output_dir=tempfile.mkdtemp(), model_file_dir=HERE, log_level=logging.ERROR)
            sep.load_model("BS-Roformer-SW.ckpt")
            self.net = sep.model_instance.model_run
            self.names = [s.lower() for s in sep.model_instance.model_data_cfgdict.training.instruments]
        else:
            import inspect
            from audio_separator.separator.uvr_lib_v5.roformer.bs_roformer import BSRoformer
            cfg = _Yaml.load(_file(MANY + ".yaml", "many.yaml"))
            known = inspect.signature(BSRoformer.__init__).parameters
            self.net = BSRoformer(**{k: v for k, v in cfg["model"].items() if k in known})
            state = torch.load(_file(MANY + "_v1.ckpt", "many.ckpt"), map_location="cpu", weights_only=True)
            self.net.load_state_dict(state.get("state_dict", state.get("state", state)))
            self.names = cfg["training"]["instruments"]
        self.net.eval().float()

    def window(self, y, stems):
        """{stem: (n, 2)} for one window of stereo audio (n, 2). BSRoformer's own
        forward, but with only the heads asked for, one at a time: 53 at once
        do not fit in memory."""
        from einops import rearrange
        net, n = self.net, len(y)
        x = torch.from_numpy(np.asarray(y.T, np.float32))
        win = torch.hann_window(net.stft_kwargs["win_length"])
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=FAST):
            spec = torch.stft(x, **net.stft_kwargs, window=win, return_complex=True)          # (s, f, t)
            z = rearrange(torch.view_as_real(spec), "s f t c -> 1 t (f s c)")
            z = net.band_split(z)
            for block in net.layers:
                time_t, freq_t = block[-2], block[-1]
                b, t, f, d = z.shape
                z = time_t(z.permute(0, 2, 1, 3).reshape(b * f, t, d)).reshape(b, f, t, d).permute(0, 2, 1, 3)
                z = freq_t(z.reshape(b * t, f, d)).reshape(b, t, f, d)
            z = net.final_norm(z)
            out = {}
            for s in stems:
                mask = net.mask_estimators[self.names.index(s)](z).float()
                mask = torch.view_as_complex(rearrange(mask, "1 t (f s c) -> s f t c", c=2, s=2).contiguous())
                out[s] = torch.istft(spec * mask, **net.stft_kwargs, window=win, length=n).numpy().T
        return out
