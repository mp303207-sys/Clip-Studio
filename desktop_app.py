import os
import socket
import sys
import threading
import time
import urllib.request
import uvicorn
import webview

from main import app


def _get_app_base_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _get_ui_bundle_dir() -> str:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


def _resolve_icon_path() -> str | None:
    base_dir = _get_app_base_dir()
    ui_dir = _get_ui_bundle_dir()
    for candidate in [
        os.path.join(ui_dir, "logo.ico"),
        os.path.join(base_dir, "logo.ico"),
        os.path.join(os.getcwd(), "logo.ico"),
    ]:
        if os.path.exists(candidate):
            return candidate
    return None


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_server(url: str, timeout_sec: float = 40.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


def main():
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)

    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    _wait_for_server(base_url, timeout_sec=40.0)

    window = webview.create_window(
        title="Clip Studio — Shorts Clipper & Editor",
        url=base_url,
        width=1280,
        height=820,
        min_size=(960, 640),
    )

    icon_path = _resolve_icon_path()
    webview.start(icon=icon_path, debug=False)


if __name__ == "__main__":
    main()
