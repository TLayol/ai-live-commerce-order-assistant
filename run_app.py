import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
APP_URL = "http://127.0.0.1:8000"
HEALTH_URL = f"{APP_URL}/api/health"


def _wait_for_server(process: subprocess.Popen[bytes], timeout_seconds: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(HEALTH_URL, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.3)
    return False


def main() -> None:
    if not (PROJECT_ROOT / "backend" / "main.py").exists():
        print("Không tìm thấy file backend/main.py")
        return

    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(PROJECT_ROOT),
    )

    try:
        if _wait_for_server(process):
            webbrowser.open(APP_URL)
            print(f"Đã mở ứng dụng: {APP_URL}")
            print("Nhấn Ctrl+C để dừng server.")
            process.wait()
        else:
            print("Server không sẵn sàng kịp thời gian chờ. Đang dừng tiến trình...")
            process.terminate()
            process.wait(timeout=5)
    except KeyboardInterrupt:
        process.terminate()
        process.wait(timeout=5)


if __name__ == "__main__":
    main()
