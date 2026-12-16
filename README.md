# wav2mp3

A GitHub Actions job that downloads WAV files, encodes them as 320 kbps MP3
(LAME, constant bit rate), writes ID3 tags and uploads the results with rclone.

It runs on a `repository_dispatch` event of type `convert`. The job list in the
payload is encrypted with AES-256-GCM; see `convert.py` for its shape.

Secrets:

- `PAYLOAD_KEY` - base64 of the 32-byte key the payload is encrypted with
- `RCLONE_CONF` - an rclone config holding the destination remote
- `REMOTE` - where files go, e.g. `drive:Music` (default `drive:`)
