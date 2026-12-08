from datetime import datetime
from unittest import TestCase

from pydantic import ValidationError

from app.schemas.session_schema import SessionCreate, SessionOut


class TestSessionModes(TestCase):
    def test_session_creation_accepts_only_standard_review(self):
        for settings in (
            {"session_purpose": "controlled_mock"},
            {"facial_machine_mode": "experimental_auto"},
            {"facial_machine_mode": "disabled"},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValidationError):
                SessionCreate(session_title="Example", **settings)

    def test_session_creation_defaults_to_standard_review(self):
        for settings in ({}, {"facial_machine_mode": None}):
            with self.subTest(settings=settings):
                session = SessionCreate(session_title="Example", **settings)
                self.assertEqual(session.session_purpose, "operational_review")
                self.assertEqual(session.facial_machine_mode, "v1")

    def test_historical_sessions_keep_their_original_mode(self):
        session = SessionOut(
            session_id="SESSION-EXAMPLE",
            case_id="CASE-EXAMPLE",
            session_title="Historical session",
            session_date=datetime(2026, 1, 1),
            started_at=None,
            ended_at=None,
            status="completed",
            created_by="system",
            session_purpose="controlled_mock",
            facial_machine_mode="experimental_auto",
        )
        self.assertEqual(session.model_dump()["facial_machine_mode"], "experimental_auto")
