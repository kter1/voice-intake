from __future__ import annotations

import unittest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from voice_intake.api.app import create_app
from voice_intake.api.security import (
    DEV_AUDIT_SECRET,
    DEV_STREAM_SECRET,
    make_stream_token,
    resolve_runtime_secrets,
    verify_stream_token,
)
from voice_intake.config import Settings
from voice_intake.db import create_tables, get_engine, make_session_factory


def _mock_embed(texts: list[str]) -> list[list[float]]:
    return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


def _make_secured_app() -> tuple[object, TestClient]:
    settings = Settings(
        database_url="sqlite:///:memory:",
        mock_llm=True,
        api_key="test123",
        audit_hmac_secret="audit-secret",
        stream_auth_secret="stream-secret",
    )
    app = create_app(settings=settings)
    app.state.embed_fn = _mock_embed
    engine = get_engine("sqlite:///:memory:")
    create_tables(engine)
    app.state.session_factory = make_session_factory(engine)
    client = TestClient(app, raise_server_exceptions=False)
    return app, client


class RuntimeSecretsTest(unittest.TestCase):
    def test_create_app_populates_state_immediately(self) -> None:
        settings = Settings(
            database_url="sqlite:///:memory:",
            mock_llm=True,
            audit_hmac_secret="audit-secret",
            stream_auth_secret="stream-secret",
        )
        app = create_app(settings=settings)
        self.assertIs(app.state.settings, settings)
        self.assertEqual(app.state.audit_secret, "audit-secret")
        self.assertEqual(app.state.stream_secret, "stream-secret")
        self.assertIsNotNone(app.state.supervisor_ws_manager)

    def test_customer_pilot_requires_audit_secret(self) -> None:
        settings = Settings(
            api_key="test123",
            audit_hmac_secret="",
            stream_auth_secret="stream-secret",
        )
        with self.assertRaises(RuntimeError):
            resolve_runtime_secrets(settings)

    def test_local_mode_uses_dev_fallbacks(self) -> None:
        settings = Settings(api_key="", audit_hmac_secret="", stream_auth_secret="")
        audit_secret, stream_secret = resolve_runtime_secrets(settings)
        self.assertEqual(audit_secret, DEV_AUDIT_SECRET)
        self.assertEqual(stream_secret, DEV_STREAM_SECRET)


class HTTPAuthTest(unittest.TestCase):
    def setUp(self) -> None:
        self.app, self.client = _make_secured_app()

    def test_protected_route_requires_api_key(self) -> None:
        response = self.client.get("/sessions")
        self.assertEqual(response.status_code, 401)

    def test_protected_route_accepts_correct_api_key(self) -> None:
        response = self.client.get("/sessions", headers={"X-API-Key": "test123"})
        self.assertEqual(response.status_code, 200)

    def test_options_preflight_bypasses_api_key(self) -> None:
        response = self.client.options(
            "/sessions",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(response.status_code, 200)

    def test_unauthorized_response_still_carries_cors_headers(self) -> None:
        response = self.client.get(
            "/sessions",
            headers={"Origin": "http://localhost:5173"},
        )
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.headers.get("access-control-allow-origin"), "http://localhost:5173")

    def test_docs_disabled_when_api_key_set(self) -> None:
        self.assertIsNone(self.app.docs_url)
        self.assertIsNone(self.app.redoc_url)
        self.assertIsNone(self.app.openapi_url)

    def test_supervisor_ws_rejects_wrong_key(self) -> None:
        with self.assertRaises(Exception):
            with self.client.websocket_connect("/ws/supervisors?api_key=wrong"):
                pass


WEBHOOK = "/telephony/twilio/voice"


def _make_telephony_client(**overrides) -> tuple[object, TestClient]:  # type: ignore[no-untyped-def]
    values = {
        "database_url": "sqlite:///:memory:",
        "mock_llm": True,
        "mock_asr": True,
        "mock_rag": True,
        "api_key": "test123",
        "audit_hmac_secret": "audit-secret",
        "stream_auth_secret": "",
        "twilio_account_sid": "",
        "twilio_auth_token": "",
        "mock_twilio_validate": False,
    }
    app = create_app(settings=Settings(**{**values, **overrides}))
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    create_tables(engine)
    app.state.session_factory = make_session_factory(engine)
    return app, TestClient(app, raise_server_exceptions=False)


class TelephonyAuthTest(unittest.TestCase):
    """A secured app must not leave the phone endpoints open."""

    def test_secured_app_never_uses_the_published_stream_secret(self) -> None:
        for mocked in (True, False):
            with self.subTest(mock_twilio_validate=mocked):
                app, _ = _make_telephony_client(mock_twilio_validate=mocked)
                forged = make_stream_token("session-1", DEV_STREAM_SECRET)
                self.assertNotEqual(app.state.stream_secret, DEV_STREAM_SECRET)
                self.assertFalse(
                    verify_stream_token(forged, "session-1", app.state.stream_secret)
                )

    def test_generated_stream_secret_differs_between_apps(self) -> None:
        first, _ = _make_telephony_client()
        second, _ = _make_telephony_client()
        self.assertNotEqual(first.state.stream_secret, second.state.stream_secret)

    def test_mocked_webhook_requires_api_key(self) -> None:
        _, client = _make_telephony_client(mock_twilio_validate=True)
        self.assertEqual(client.post(WEBHOOK, data={"CallSid": "CA1"}).status_code, 401)

    def test_webhook_rejects_empty_key_signature_when_token_is_blank(self) -> None:
        from twilio.request_validator import RequestValidator  # type: ignore[import]

        _, client = _make_telephony_client()
        params = {"CallSid": "CA1"}
        signature = RequestValidator("").compute_signature(f"http://testserver{WEBHOOK}", params)
        response = client.post(
            WEBHOOK, data=params, headers={"X-Twilio-Signature": signature}
        )
        self.assertEqual(response.status_code, 403)

    def test_signed_webhook_does_not_need_api_key(self) -> None:
        from twilio.request_validator import RequestValidator  # type: ignore[import]

        _, client = _make_telephony_client(
            twilio_account_sid="AC1", twilio_auth_token="token", stream_auth_secret="stream"
        )
        params = {"CallSid": "CA1", "From": "+15551234567", "To": "+18005551234"}
        signature = RequestValidator("token").compute_signature(
            f"http://testserver{WEBHOOK}", params
        )
        response = client.post(
            WEBHOOK, data=params, headers={"X-Twilio-Signature": signature}
        )
        self.assertEqual(response.status_code, 200)


def test_health_check_is_open_but_says_nothing_else():
    """The launcher waits on /healthz, which must work with API_KEY set."""
    from fastapi.testclient import TestClient

    from voice_intake.api.app import create_app
    from voice_intake.config import Settings

    app = create_app(Settings(
        mock_llm=True, mock_rag=True, tts_enabled=False, database_url="sqlite:///:memory:",
        api_key="test-key", audit_hmac_secret="test-audit", stream_auth_secret="test-stream",
    ))
    with TestClient(app) as client:
        resp = client.get("/healthz")
        assert (resp.status_code, resp.json()) == (200, {"status": "ok"})
        assert client.get("/capabilities").status_code == 401
        assert client.get("/healthz/../capabilities").status_code == 401


def test_dashboard_origin_is_added_to_configured_origins():
    from fastapi.testclient import TestClient

    from voice_intake.api.app import create_app
    from voice_intake.config import Settings

    app = create_app(Settings(
        mock_llm=True, mock_rag=True, tts_enabled=False, database_url="sqlite:///:memory:",
        api_key="", cors_origins=["https://dashboard.example"],
        dashboard_origin="http://localhost:5174",
    ))
    with TestClient(app) as client:
        for origin in ("https://dashboard.example", "http://localhost:5174", "http://localhost:5173"):
            headers = client.get("/healthz", headers={"Origin": origin}).headers
            assert headers.get("access-control-allow-origin") == origin


def test_negative_retry_count_is_refused():
    import pydantic
    import pytest

    from voice_intake.config import Settings

    assert Settings(llm_max_retries=0).llm_max_retries == 0
    with pytest.raises(pydantic.ValidationError):
        Settings(llm_max_retries=-1)
