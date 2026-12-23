"""Start Auto Studio: `python -m autostudio` opens the app in the browser."""
from __future__ import annotations

import argparse
import socket
import threading
import webbrowser


def _free_port(preferred: int) -> int:
    for port in [preferred] + list(range(preferred + 1, preferred + 50)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            # like the web server itself: a port left waiting by an app closed a moment ago is free
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit("No free port found")


def main() -> None:
    ap = argparse.ArgumentParser(description="Auto Studio")
    ap.add_argument("--port", type=int, default=7865)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    args = ap.parse_args()

    # a crash inside the graphics-card or AI libraries closes Python without a message: print
    # where it happened in this window instead
    import faulthandler
    import sys
    faulthandler.enable(file=sys.stderr, all_threads=True)

    import uvicorn
    from .config import APP_NAME, DATA_DIR
    from .server import app

    port = _free_port(args.port)
    url = f"http://127.0.0.1:{port}"
    print(f"\n  {APP_NAME} is running at {url}\n  Data folder: {DATA_DIR}\n  Close this window to quit.\n")
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
