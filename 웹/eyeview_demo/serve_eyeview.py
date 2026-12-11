"""Serve the Eye View research demo and in-memory ROI inference on loopback."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
from pathlib import Path
import socket
from threading import Lock, Thread
import webbrowser


BIND_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_IMAGE_BYTES = 8 * 1024 * 1024
READ_TIMEOUT_SECONDS = 15
SITE_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_PROJECT = Path(r"C:\Projects\GRAPE_Glaucoma")
IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/data.js": ("data.js", "text/javascript; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/assets/case-a.jpg": ("assets/case-a.jpg", "image/jpeg"),
    "/assets/case-b.jpg": ("assets/case-b.jpg", "image/jpeg"),
    "/assets/case-c.jpg": ("assets/case-c.jpg", "image/jpeg"),
    "/assets/case-d.jpg": ("assets/case-d.jpg", "image/jpeg"),
    "/favicon.ico": ("favicon.ico", "image/x-icon"),
}


class EyeViewServer(ThreadingHTTPServer):
    def __init__(self, port: int, project_root: Path) -> None:
        super().__init__((BIND_HOST, port), EyeViewHandler)
        actual_port = self.server_address[1]
        self.allowed_hosts = {f"{host}:{actual_port}" for host in (BIND_HOST, "localhost")}
        if actual_port == 80:
            self.allowed_hosts.update((BIND_HOST, "localhost"))
        self.project_root = project_root
        self.predictor = None
        self.predict_lock = Lock()
        self.input_errors: tuple[type[Exception], ...] = ()
        self.model_name = "ROI 영상 모델"
        self.training_scope = ""
        self.threshold = 0.5
        self.load_finished = False
        self.readiness_message = "로컬 모델을 불러오는 중입니다."

    def load_predictor(self) -> None:
        try:
            from roi_inference import MODEL_NAME, TRAINING_SCOPE, THRESHOLD, RoiInputError, RoiPredictor

            self.model_name = MODEL_NAME
            self.training_scope = TRAINING_SCOPE
            self.threshold = THRESHOLD
            self.input_errors = (RoiInputError,)
            self.predictor = RoiPredictor(self.project_root)
            logging.info("새 ROI 예측 모델 준비 완료")
        except Exception:
            self.readiness_message = "예측 모델을 불러오지 못했습니다. 실행 창에서 오류 내용을 확인하세요."
            logging.exception("예측 모델 초기화 실패")
        finally:
            self.load_finished = True


class EyeViewHandler(BaseHTTPRequestHandler):
    server: EyeViewServer
    server_version = "EyeView"

    def setup(self) -> None:
        self.request.settimeout(READ_TIMEOUT_SECONDS)
        super().setup()

    def log_message(self, fmt: str, *args: object) -> None:
        # Suppress request paths and headers. Server startup and model errors use logging.
        pass

    def _write_response(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass

    def _json(self, status: HTTPStatus, body: dict[str, object]) -> None:
        payload = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._write_response(status, "application/json; charset=utf-8", payload)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json(status, {"error": message})

    def _allowed_request(self) -> bool:
        host = self.headers.get_all("Host", [])
        if len(host) != 1 or host[0] not in self.server.allowed_hosts:
            self._error(HTTPStatus.FORBIDDEN, "로컬 주소에서만 열 수 있습니다.")
            return False
        origins = self.headers.get_all("Origin", [])
        if self.path.startswith("/api/") and (
            (origins and origins != [f"http://{host[0]}"])
            or self.headers.get("Sec-Fetch-Site") in {"cross-site", "same-site"}
        ):
            self._error(HTTPStatus.FORBIDDEN, "Eye View 로컬 페이지에서 다시 시도하세요.")
            return False
        return True

    def do_GET(self) -> None:
        if not self._allowed_request():
            return
        if self.path == "/api/status":
            ready = self.server.predictor is not None
            result = {
                "ready": ready,
                "loading": not ready and not self.server.load_finished,
                "model_name": self.server.model_name,
                "training_scope": self.server.training_scope,
            }
            if not ready:
                result["error"] = self.server.readiness_message
            self._json(HTTPStatus.OK, result)
            return

        static_file = STATIC_FILES.get(self.path)
        if static_file is not None:
            relative_path, content_type = static_file
            path = (SITE_DIRECTORY / relative_path).resolve()
            if path.is_relative_to(SITE_DIRECTORY) and path.is_file():
                try:
                    body = path.read_bytes()
                except OSError:
                    logging.exception("웹 데모 파일을 읽을 수 없습니다")
                    self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "웹 데모 파일을 읽을 수 없습니다.")
                else:
                    self._write_response(HTTPStatus.OK, content_type, body)
                return
        self._error(HTTPStatus.NOT_FOUND, "요청한 경로가 없습니다.")

    def do_POST(self) -> None:
        if not self._allowed_request():
            return
        if self.path != "/api/predict":
            self._error(HTTPStatus.NOT_FOUND, "요청한 경로가 없습니다.")
            return

        predictor = self.server.predictor
        if predictor is None:
            self._error(HTTPStatus.SERVICE_UNAVAILABLE, self.server.readiness_message)
            return

        types = self.headers.get_all("Content-Type", [])
        if len(types) != 1 or types[0].lower() not in IMAGE_TYPES or self.headers.get("Content-Encoding") is not None:
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "JPG, PNG, WebP 안저 ROI 사진을 선택하세요.")
            return
        lengths = self.headers.get_all("Content-Length", [])
        if (
            len(lengths) != 1
            or len(lengths[0]) > 10
            or not lengths[0].isascii()
            or not lengths[0].isdecimal()
            or self.headers.get("Transfer-Encoding") is not None
        ):
            self._error(HTTPStatus.BAD_REQUEST, "사진 데이터 크기를 확인할 수 없습니다.")
            return
        length = int(lengths[0])
        if length > MAX_IMAGE_BYTES:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "8 MiB 이하인 사진을 선택하세요.")
            return
        if length == 0:
            self._error(HTTPStatus.BAD_REQUEST, "선택한 사진이 비어 있습니다.")
            return

        if not self.server.predict_lock.acquire(blocking=False):
            self._error(HTTPStatus.TOO_MANY_REQUESTS, "다른 사진을 분석 중입니다. 잠시 후 다시 시도하세요.")
            return
        try:
            try:
                image_bytes = self.rfile.read(length)
            except (TimeoutError, ConnectionError):
                self._error(HTTPStatus.REQUEST_TIMEOUT, "사진을 읽는 데 시간이 너무 오래 걸렸습니다.")
                return
            if len(image_bytes) != length:
                self._error(HTTPStatus.BAD_REQUEST, "사진 데이터가 끝까지 전송되지 않았습니다.")
                return
            score = float(predictor.predict(image_bytes, types[0].lower()))
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError("predictor returned an invalid score")
        except self.server.input_errors as error:
            self._error(HTTPStatus.BAD_REQUEST, str(error))
            return
        except Exception:
            logging.exception("ROI 예측 실패")
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "사진을 분석하지 못했습니다. 실행 창을 확인하세요.")
            return
        finally:
            self.server.predict_lock.release()

        self._json(
            HTTPStatus.OK,
            {
                "score": score,
                "threshold": self.server.threshold,
                "model_name": self.server.model_name,
                "training_scope": self.server.training_scope,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--open-browser", action="store_true", help="open the live ROI panel in the default browser")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        server = EyeViewServer(args.port, args.project_root)
    except OSError as error:
        parser.exit(1, f"Eye View could not start on http://{BIND_HOST}:{args.port}/ ({error})\n")
    with server:
        live_url = f"http://{BIND_HOST}:{args.port}/#live-roi"
        logging.info("Eye View: %s (Ctrl+C to stop)", live_url)
        Thread(target=server.load_predictor, name="load-roi-model", daemon=True).start()
        if args.open_browser:
            try:
                opened = webbrowser.open(live_url)
            except (webbrowser.Error, OSError):
                opened = False
            if not opened:
                logging.info("브라우저의 주소창에서 %s 열기", live_url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            logging.info("Eye View 종료")


if __name__ == "__main__":
    main()
