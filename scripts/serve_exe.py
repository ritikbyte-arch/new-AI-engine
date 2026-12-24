"""Entry point of the built program (his-ai.exe): starts the same server as `uvicorn app.main:app`.

    his-ai.exe                    127.0.0.1:8100 (the only address HIS needs; keep it on this computer)
    his-ai.exe --port 8101
"""

import argparse

import uvicorn

from app.main import app


def main() -> None:
    parser = argparse.ArgumentParser(description="HIS AI server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
