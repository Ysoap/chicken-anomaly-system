"""Firebase client wrapper for the chicken anomaly detection backend.

The pipeline talks to Firebase in several ways:

- Real-time pipeline status is written to ``/status/current`` for live dashboard monitoring.
- Camera and live streaming metadata is maintained under ``/stream/info`` (RTSP, HLS, snapshot URLs).
- Individual pipeline stage diagnostics are posted under ``/stages/{stage1,stage2,stage3}``.
- Historical daily metrics and incident logs are organized under ``/daily_logs/{YYYY-MM-DD}``.
- Real-time anomaly events are appended to ``/anomalies/events``.
- Push alerts are dispatched via Firebase Cloud Messaging (FCM) on threshold violations.

Credentials are never hardcoded. Pass a service account JSON path to the
constructor or set the ``FIREBASE_CREDENTIALS`` environment variable.
When no credentials are available, or when the ``firebase-admin``
package is not installed, the client runs in a disabled no-op mode: it
logs what it would have sent and returns ``False`` instead of raising.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

STATUS_PATH = "/status/current"
EVENTS_PATH = "/anomalies/events"
STREAM_PATH = "/stream/info"
STAGES_PATH = "/stages"
DAILY_LOGS_PATH = "/daily_logs"

ENV_CREDENTIALS = "FIREBASE_CREDENTIALS"
ENV_DATABASE_URL = "FIREBASE_DATABASE_URL"


class FirebaseClient:
    """Defensive wrapper around firebase-admin for live monitoring and logging.

    Attributes:
        enabled: True only when firebase-admin was initialised with real
            credentials. Every public method is a safe no-op returning
            False when this is False.
    """

    def __init__(
        self,
        credentials_path: Optional[str] = None,
        database_url: Optional[str] = None,
        app_name: str = "chicken-anomaly",
    ) -> None:
        self.credentials_path = credentials_path or os.environ.get(ENV_CREDENTIALS)
        self.database_url = database_url or os.environ.get(ENV_DATABASE_URL)
        self.app_name = app_name
        self.enabled = False
        self._app = None
        self._init_error: Optional[str] = None
        self._initialise()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    def _initialise(self) -> None:
        if not self.credentials_path:
            self._init_error = "no credentials path provided"
            logger.info(
                "Firebase disabled: set %s or pass credentials_path to enable it.",
                ENV_CREDENTIALS,
            )
            return
        try:
            import firebase_admin
            from firebase_admin import credentials
        except ImportError:
            self._init_error = "firebase-admin package is not installed"
            logger.warning(
                "Firebase disabled: firebase-admin is not installed, "
                "continuing in no-op mode."
            )
            return
        try:
            try:
                self._app = firebase_admin.get_app(self.app_name)
            except ValueError:
                options: Dict[str, Any] = {}
                if self.database_url:
                    options["databaseURL"] = self.database_url
                cred = credentials.Certificate(self.credentials_path)
                self._app = firebase_admin.initialize_app(
                    cred, options or None, name=self.app_name
                )
            self.enabled = True
            logger.info("Firebase enabled (app name: %s).", self.app_name)
        except Exception as exc:
            self._init_error = "%s: %s" % (type(exc).__name__, exc)
            logger.warning(
                "Firebase disabled: could not initialise (%s). "
                "Continuing in no-op mode.",
                self._init_error,
            )

    @property
    def status(self) -> Dict[str, Any]:
        """Status dict for the /api/v1/status endpoint."""
        return {
            "enabled": self.enabled,
            "app_name": self.app_name,
            "database_url_configured": bool(self.database_url),
            "error": self._init_error,
        }

    # ------------------------------------------------------------------
    # Live Monitoring & Stream Methods
    # ------------------------------------------------------------------
    def update_current_status(self, status: Dict[str, Any]) -> bool:
        """Overwrite /status/current with the latest pipeline and flock status."""
        if not self.enabled:
            logger.info("Firebase no-op: would update status %s", status)
            return False
        try:
            from firebase_admin import db

            ref = db.reference(STATUS_PATH, app=self._app)
            ref.set(status)
            return True
        except Exception as exc:
            logger.warning("Failed to update current status: %s", exc)
            return False

    def update_stream_info(self, info: Dict[str, Any]) -> bool:
        """Update live camera and RTSP/HLS/Snapshot stream metadata under /stream/info."""
        if not self.enabled:
            logger.info("Firebase no-op: would update stream info %s", info)
            return False
        try:
            from firebase_admin import db

            ref = db.reference(STREAM_PATH, app=self._app)
            ref.update(info)
            return True
        except Exception as exc:
            logger.warning("Failed to update stream info: %s", exc)
            return False

    def update_stage_status(self, stage_key: str, stage_data: Dict[str, Any]) -> bool:
        """Update diagnostic metrics for a specific pipeline stage (stage1, stage2, or stage3)."""
        if not self.enabled:
            logger.info("Firebase no-op: would update stage %s: %s", stage_key, stage_data)
            return False
        try:
            from firebase_admin import db

            path = f"{STAGES_PATH}/{stage_key}"
            ref = db.reference(path, app=self._app)
            ref.update(stage_data)
            return True
        except Exception as exc:
            logger.warning("Failed to update stage status for %s: %s", stage_key, exc)
            return False

    # ------------------------------------------------------------------
    # Daily Logging Methods
    # ------------------------------------------------------------------
    @staticmethod
    def _get_default_date_str() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def update_daily_summary(self, summary: Dict[str, Any], date_str: Optional[str] = None) -> bool:
        """Write or update daily KPI summary under /daily_logs/{date}/summary."""
        date_key = date_str or self._get_default_date_str()
        if not self.enabled:
            logger.info("Firebase no-op: would update daily summary [%s]: %s", date_key, summary)
            return False
        try:
            from firebase_admin import db

            path = f"{DAILY_LOGS_PATH}/{date_key}/summary"
            ref = db.reference(path, app=self._app)
            ref.update(summary)
            return True
        except Exception as exc:
            logger.warning("Failed to update daily summary for %s: %s", date_key, exc)
            return False

    def update_hourly_activity(
        self,
        hour_str: str,
        activity: Dict[str, Any],
        date_str: Optional[str] = None,
    ) -> bool:
        """Update hourly flock activity and anomaly aggregates under /daily_logs/{date}/hourly_activity/{hour}."""
        date_key = date_str or self._get_default_date_str()
        if not self.enabled:
            logger.info("Firebase no-op: would update hourly [%s/%s]: %s", date_key, hour_str, activity)
            return False
        try:
            from firebase_admin import db

            path = f"{DAILY_LOGS_PATH}/{date_key}/hourly_activity/{hour_str}"
            ref = db.reference(path, app=self._app)
            ref.update(activity)
            return True
        except Exception as exc:
            logger.warning("Failed to update hourly activity for %s hour %s: %s", date_key, hour_str, exc)
            return False

    def log_daily_incident(
        self,
        incident: Dict[str, Any],
        date_str: Optional[str] = None,
    ) -> bool:
        """Push a detailed anomaly incident record under /daily_logs/{date}/incidents."""
        date_key = date_str or self._get_default_date_str()
        if not self.enabled:
            logger.info("Firebase no-op: would log daily incident [%s]: %s", date_key, incident)
            return False
        try:
            from firebase_admin import db

            path = f"{DAILY_LOGS_PATH}/{date_key}/incidents"
            ref = db.reference(path, app=self._app)
            ref.push(incident)
            return True
        except Exception as exc:
            logger.warning("Failed to log daily incident for %s: %s", date_key, exc)
            return False

    # ------------------------------------------------------------------
    # Alerts & Anomaly Events
    # ------------------------------------------------------------------
    def push_anomaly_event(self, event: Dict[str, Any]) -> bool:
        """Append one anomaly event under /anomalies/events."""
        if not self.enabled:
            logger.info("Firebase no-op: would push anomaly event %s", event)
            return False
        try:
            from firebase_admin import db

            ref = db.reference(EVENTS_PATH, app=self._app)
            ref.push(event)
            return True
        except Exception as exc:
            logger.warning("Failed to push anomaly event: %s", exc)
            return False

    def send_alert(
        self,
        title: str,
        body: str,
        topic: Optional[str] = None,
        token: Optional[str] = None,
    ) -> bool:
        """Send an FCM push notification to a topic or device token."""
        if not self.enabled:
            logger.info(
                "Firebase no-op: would send alert %r to topic=%s token=%s",
                title,
                topic,
                "set" if token else None,
            )
            return False
        if not topic and not token:
            logger.warning("send_alert called without a topic or token.")
            return False
        try:
            from firebase_admin import messaging

            message = messaging.Message(
                notification=messaging.Notification(title=title, body=body),
                topic=topic,
                token=token,
            )
            messaging.send(message, app=self._app)
            return True
        except Exception as exc:
            logger.warning("Failed to send alert: %s", exc)
            return False


__all__ = [
    "FirebaseClient",
    "STATUS_PATH",
    "EVENTS_PATH",
    "STREAM_PATH",
    "STAGES_PATH",
    "DAILY_LOGS_PATH",
]
