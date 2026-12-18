# -*- coding: utf-8 -*-
"""
AI Conversational Order Assistant - Application Launcher
Khởi chạy máy chủ FastAPI & phục vụ giao diện Web trực tiếp
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn

if __name__ == "__main__":
    print("[*] Khởi chạy AI Conversational Order Assistant tại http://127.0.0.1:8000")
    print("[*] Swagger API Docs tại http://127.0.0.1:8000/docs")
    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        app_dir=str(PROJECT_ROOT),
        reload_dirs=[str(PROJECT_ROOT)],
    )
