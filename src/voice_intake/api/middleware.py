from __future__ import annotations

from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from .security import verify_api_key

_TWILIO_WEBHOOK = "/telephony/twilio/voice"
# Says only that the server is up, so the launcher can wait for it.
HEALTH_PATH = "/healthz"


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Require X-API-Key on every HTTP route except the bare health check.

    The Twilio webhook is exempt only while it authenticates callers itself by
    checking Twilio's request signature. With that check mocked out, it needs
    the API key like any other route.
    """

    def __init__(  # type: ignore[no-untyped-def]
        self, app, api_key: str, twilio_signature_checked: bool = False
    ) -> None:
        super().__init__(app)
        self._key = api_key
        self._twilio_signature_checked = twilio_signature_checked

    async def dispatch(self, request, call_next):  # type: ignore[no-untyped-def]
        if not self._key:
            return await call_next(request)
        if request.method == "OPTIONS" or request.url.path == HEALTH_PATH:
            return await call_next(request)
        if self._twilio_signature_checked and request.url.path == _TWILIO_WEBHOOK:
            return await call_next(request)
        provided = request.headers.get("X-API-Key")
        if not verify_api_key(provided, self._key):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        return await call_next(request)
