"""Start the local demo from an extracted project, without training."""
import argparse
from importlib import metadata
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
RUNS = ("E1_base", "E2_fast", "E3_flip")
LOCAL = build_opener(ProxyHandler({}))


def setup():
    if sys.version_info[:2] != (3, 11) or sys.maxsize <= 2**32:
        raise RuntimeError("Please use a 64-bit installation of Python 3.11.")
    for name in ("models/best_model.pth", "dataset/tiles.zip", "dataset/audit.json",
                 "dataset/dataset_manifest.csv", "frontend/index.html"):
        if not (ROOT / name).is_file():
            raise RuntimeError(f"Missing {name}. Download the full ZIP and extract it first.")
    for run in RUNS:
        if not any((ROOT / "runs" / run).glob("events.out.tfevents.*")):
            raise RuntimeError(f"Missing logs in runs/{run}. Extract the full ZIP again.")
    # Only install on first use or if a pinned package is missing or changed.
    requirements = ROOT / "requirements.txt"
    for line in requirements.read_text(encoding="utf-8").splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        name, expected = line.split("==")
        try:
            if metadata.version(name).split("+")[0] == expected:
                continue
        except metadata.PackageNotFoundError:
            pass
        print("Installing dependencies. Internet access is needed for the first run.")
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                        "-r", str(requirements)], cwd=ROOT, check=True)
        break
    print("Checking the bundled data, model and logs. No training is needed.")
    subprocess.run([sys.executable, "src/prepare_data.py"], cwd=ROOT, check=True)


def free_port(preferred):
    for port in range(preferred, preferred + 100):
        with socket.socket() as sock:
            try:
                sock.bind((HOST, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No local port available near {preferred}.")


def ready(url):
    with LOCAL.open(url, timeout=2) as response:
        return json.load(response)


def launch(open_browser):
    app_port, tb_port = free_port(5000), free_port(6006)
    app = f"http://{HOST}:{app_port}/"
    board = f"http://{HOST}:{tb_port}/"
    commands = [
        ["src/app.py", "--host", HOST, "--port", str(app_port)],
        ["-m", "tensorboard.main", "--logdir", "runs", "--host", HOST, "--port", str(tb_port)],
    ]
    children = []
    try:
        print("Starting prediction and TensorBoard on this computer...")
        for command in commands:
            children.append(subprocess.Popen([sys.executable, *command], cwd=ROOT))
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if any(child.poll() is not None for child in children):
                raise RuntimeError("One of the servers stopped. Check the messages above.")
            try:
                if ready(app + "health").get("status") == "ok":
                    tags = ready(board + "data/plugin/scalars/tags")
                    if all("Loss/val" in tags.get(run, {}) for run in RUNS):
                        break
            except (OSError, ValueError):
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("The model or training curves did not load within 120 seconds.")
        print(f"Prediction: {app}")
        print(f"TensorBoard: {board}#scalars")
        if open_browser:
            for url in (app, board + "#scalars"):
                webbrowser.open_new_tab(url)
        input("Keep this window open. Press ENTER to stop both servers.\n")
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            child.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", action="store_true", help="Install and verify only")
    parser.add_argument("--no-browser", action="store_true", help="Print URLs without opening tabs")
    args = parser.parse_args()
    try:
        if args.setup:
            setup()
        else:
            launch(not args.no_browser)
    except (KeyboardInterrupt, EOFError):
        pass
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
