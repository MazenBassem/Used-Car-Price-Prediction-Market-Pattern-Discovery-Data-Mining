#!/bin/zsh
set -eu
cd -- "${0:A:h}"
.venv/bin/python - <<'PY'
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

url = "http://127.0.0.1:8501"
def healthy():
    try:
        with urllib.request.urlopen(url + "/catalog", timeout=2) as response:
            return response.status == 200 and b'"brands"' in response.read()
    except OSError:
        return False

if not healthy():
    log_path = Path("local_app/server.log")
    with log_path.open("a") as log:
        process = subprocess.Popen([sys.executable, "-u", "local_app/app.py"],
                                   stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    for attempt in range(30):
        if healthy():
            break
        if process.poll() is not None:
            raise SystemExit(f"Could not start the app. See {log_path.resolve()}")
        time.sleep(0.5)
    else:
        raise SystemExit(f"The app did not respond. See {log_path.resolve()}")
webbrowser.open(url)
print("Car Price App is running at " + url + ". You can close this Terminal window.")
PY
