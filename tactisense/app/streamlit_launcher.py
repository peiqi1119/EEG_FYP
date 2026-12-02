"""Launch the local Streamlit prototype using the current interpreter."""
import os
from pathlib import Path
import subprocess
import sys

from tactisense.ingestion.questionnaires import ROOT
from tactisense.ml.prototype_selected_model import DEFAULT_MODEL


def serve(model=DEFAULT_MODEL, port=8501):
    if isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536:
        raise ValueError('Port must be an integer from 1 to 65535.')
    environment = os.environ.copy()
    environment['EEG_PROTOTYPE_MODEL'] = str(Path(model).resolve())
    command = [sys.executable, '-m', 'streamlit', 'run', str(ROOT/'streamlit_app.py'),
               '--server.address', '127.0.0.1', '--server.port', str(port),
               '--server.headless', 'true', '--browser.gatherUsageStats', 'false']
    try:
        return subprocess.call(command, cwd=ROOT, env=environment)
    except KeyboardInterrupt:
        return 130
