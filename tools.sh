# Tools and models for `split.py part`, all under ~/kept: a Python of its own
# (the machines' own version changes), a static ffmpeg, the models.
set -e
export MODEL_DIR=~/kept/models UV_PYTHON_INSTALL_DIR=~/kept/python
pip install -q uv 2> /dev/null || pip install -q --break-system-packages uv
uv venv -q --clear --managed-python --python 3.12 ~/kept/venv
uv pip install -q --python ~/kept/venv/bin/python -r requirements-split.txt --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
ln -sf "$(~/kept/venv/bin/python -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')" ~/kept/venv/bin/ffmpeg
PATH=~/kept/venv/bin:$PATH python -c "from models import FILES, Model; Model('six'); [Model(k) for k in FILES]; print('models ready')"
