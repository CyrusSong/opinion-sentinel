import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parents[1]
PYTHON_EXECUTABLE = (
    str(ROOT / ".venv" / "Scripts" / "python.exe")
    if os.name == "nt" and (ROOT / ".venv" / "Scripts" / "python.exe").exists()
    else str(ROOT / ".venv" / "bin" / "python")
    if (ROOT / ".venv" / "bin" / "python").exists()
    else sys.executable
)
PROCESS_ENV = os.environ.copy()


def api_is_healthy(api_port: int) -> bool:
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{api_port}/health",
            timeout=2,
        ) as response:
            return response.status == 200
    except OSError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7100)
    parser.add_argument("--api-port", type=int, default=8000)
    args = parser.parse_args()

    children: list[subprocess.Popen] = []
    stopping = False

    def stop_children(*_args) -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        for child in children:
            if child.poll() is None:
                child.terminate()

    signal.signal(signal.SIGINT, stop_children)
    signal.signal(signal.SIGTERM, stop_children)

    try:
        if not api_is_healthy(args.api_port):
            children.append(
                subprocess.Popen(
                    [
                        PYTHON_EXECUTABLE,
                        "-m",
                        "uvicorn",
                        "app.api.main:app",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(args.api_port),
                    ],
                    cwd=ROOT,
                    env=PROCESS_ENV,
                )
            )

        children.append(
            subprocess.Popen(
                [
                    PYTHON_EXECUTABLE,
                    "-m",
                    "streamlit",
                    "run",
                    "frontend/streamlit_app.py",
                    "--server.address",
                    args.host,
                    "--server.port",
                    str(args.port),
                    "--server.headless",
                    "true",
                ],
                cwd=ROOT,
                env={
                    **PROCESS_ENV,
                    "OPINION_API_URL": f"http://127.0.0.1:{args.api_port}",
                },
            )
        )
        display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
        print(f"Opinion Sentinel: http://{display_host}:{args.port}", flush=True)

        while not stopping:
            for child in children:
                if child.poll() is not None:
                    raise RuntimeError(
                        f"Development process exited with code {child.returncode}"
                    )
            time.sleep(1)
    finally:
        stop_children()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()


if __name__ == "__main__":
    main()
