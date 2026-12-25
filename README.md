# wav2mp3

A GitHub Actions job that downloads WAV files, encodes them as 320 kbps MP3
(LAME, constant bit rate) and writes ID3 tags.

It runs on a `repository_dispatch` event of type `convert`. The job list in the
payload and the files it produces are encrypted with AES-256-GCM; the results
are kept for a day as the run's `out` artifact. See `convert.py`.

Secret: `PAYLOAD_KEY` - base64 of the 32-byte key.

An item with `"clean": true` goes through `clean.py` first (ffmpeg only): silence
off both ends, inaudible rumble and any constant offset out, and one volume change
for the whole song to reach -14 LUFS with a true peak of -1 dBTP at most, never
compressed. With `"format": "wav"` it comes back as a 24-bit WAV.
`python test/clean_check.py <ffmpeg>` tries it on made-up sounds.

## split

A second job, `repository_dispatch` type `split`, separates one song into
tracks: `instrumental`, `voices` or `instruments` (everything it can find, with
the times each one plays). Payload and results are sealed the same way; results
are kept for three days as the run's `stems` artifact. See `split.py`.

The song is cut into up to 18 parts, one machine each. Models:

- BS-Roformer SW: voices, drums, bass, guitar, piano, other. Fetched by
  [audio-separator](https://github.com/nomadkaraoke/python-audio-separator).
  Published without a licence, so it is not redistributed here.
- [MVSep Mega 53](https://github.com/ZFTurbo/Music-Source-Separation-Training)
  (MIT), for what the first one leaves together.

- For the voices, next to the first one: [BS-Roformer Leap and Leap Xe](https://huggingface.co/pcunwa/BS-Roformer-Leap)
  (no licence given) and [Mel-Band Roformer Deux](https://huggingface.co/becruily/mel-band-roformer-deux)
  (CC BY-NC). The four answers are merged; the music without them held a third
  less voice than with the first one alone (`test/voices.py`, real singing).

All are fetched from their authors' pages once and kept in the Actions cache;
none is redistributed here. What the last model hears is sorted by family and
only what stands out gets a track (`test/ghosts.py` counts the wrong names);
the rest stays in one track, so that the tracks add up to the song.
WAV tracks travel as FLAC.
A push to the branch `split` runs the job on a generated test song and compares
the tracks with the real ones (`test/bench.py`).
