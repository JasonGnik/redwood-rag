"""Start the local playground quietly and open it in the default browser."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
STATE = DATA / "playground_server.json"


def healthy(url):
    try:
        with urllib.request.urlopen(url + "/_stcore/health", timeout=1) as response:
            return response.status == 200
    except OSError:
        return False


def start():
    if STATE.exists():
        try:
            state = json.loads(STATE.read_text())
            os.kill(state["pid"], 0)
            if healthy(state["url"]):
                return state["url"]
        except (OSError, ValueError, KeyError):
            pass
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    DATA.mkdir(exist_ok=True)
    with (DATA / "playground.log").open("a") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
             "--server.address=127.0.0.1", f"--server.port={port}", "--server.headless=true"],
            cwd=ROOT, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    for _ in range(100):
        if healthy(url):
            STATE.write_text(json.dumps({"pid": process.pid, "url": url}))
            return url
        if process.poll() is not None:
            break
        time.sleep(0.2)
    process.terminate()
    raise RuntimeError("The playground could not start. See data/playground.log.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    url = start()
    print(url)
    if not args.no_open:
        webbrowser.open(url)
