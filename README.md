# wav2mp3

A GitHub Actions job that downloads WAV files, encodes them as 320 kbps MP3
(LAME, constant bit rate) and writes ID3 tags.

It runs on a `repository_dispatch` event of type `convert`. The job list in the
payload and the files it produces are encrypted with AES-256-GCM; the results
are kept for a day as the run's `out` artifact. See `convert.py`.

Secret: `PAYLOAD_KEY` - base64 of the 32-byte key.
