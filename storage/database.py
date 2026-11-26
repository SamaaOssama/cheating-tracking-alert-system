"""
Alert storage.

* FirebaseAlertStore : Firestore for alert records + Firebase Storage for screenshots
* LocalAlertStore    : SQLite fallback (used automatically when Firebase is not
                       configured, and as a safety net if a Firebase write fails)
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import config

log = logging.getLogger(__name__)


@dataclass
class AlertRecord:
    student_id: int
    behavior: str
    confidence: float
    detected_at: str           # ISO wall-clock time, e.g. 2026-11-25T10:35:12
    date: str                  # 2026-11-25
    time: str                  # 10:35:12 AM
    video_name: str
    video_time: str            # position inside the video, mm:ss
    frame_index: int
    screenshot_path: str       # local file
    screenshot_url: str = ""   # Firebase Storage download URL (if uploaded)
    storage: str = ""          # where the record ended up
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self):
        # numpy types (from YOLO) break SQLite and Firestore -> plain Python types
        self.student_id = int(self.student_id)
        self.frame_index = int(self.frame_index)
        self.confidence = round(float(self.confidence), 3)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
class LocalAlertStore:
    name = "Local SQLite"

    def __init__(self, db_path: Path = config.LOCAL_DB_PATH):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        cols = ", ".join(f"{k} TEXT" if k != "id" else "id TEXT PRIMARY KEY"
                         for k in AlertRecord.__dataclass_fields__)
        with self._lock:
            self._conn.execute(f"CREATE TABLE IF NOT EXISTS alerts ({cols})")
            self._conn.commit()

    def save(self, rec: AlertRecord) -> AlertRecord:
        rec.storage = rec.storage or self.name
        d = rec.to_dict()
        keys = ", ".join(d)
        marks = ", ".join("?" for _ in d)
        with self._lock:
            self._conn.execute(f"INSERT OR REPLACE INTO alerts ({keys}) VALUES ({marks})",
                               list(d.values()))
            self._conn.commit()
        return rec

    def list_alerts(self, limit: int = 500) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM alerts ORDER BY detected_at DESC LIMIT ?", (limit,)
            ).fetchall()
        out = [dict(r) for r in rows]
        for r in out:
            r["confidence"] = float(r["confidence"])
            r["student_id"] = int(r["student_id"])
        return out


# ---------------------------------------------------------------------------
class FirebaseAlertStore:
    name = "Firebase Firestore"

    def __init__(self, credentials_path: Path, bucket_name: str = ""):
        import firebase_admin
        from firebase_admin import credentials, firestore, storage

        if not firebase_admin._apps:
            opts = {"storageBucket": bucket_name} if bucket_name else None
            firebase_admin.initialize_app(
                credentials.Certificate(str(credentials_path)), opts)
        self._firestore = firestore
        self.db = firestore.client()
        self.collection = self.db.collection(config.FIRESTORE_COLLECTION)
        self.bucket = storage.bucket() if bucket_name else None
        if self.bucket is not None:
            self.name = "Firebase Firestore + Storage"
        self._fallback: Optional[LocalAlertStore] = None

    def _upload_screenshot(self, path: str) -> str:
        """Uploads to Firebase Storage and returns a permanent download URL
        (same token format the Firebase console uses)."""
        blob_path = f"screenshots/{Path(path).name}"
        token = uuid.uuid4().hex
        blob = self.bucket.blob(blob_path)
        blob.metadata = {"firebaseStorageDownloadTokens": token}
        blob.upload_from_filename(path, content_type="image/jpeg")
        return (f"https://firebasestorage.googleapis.com/v0/b/{self.bucket.name}"
                f"/o/{quote(blob_path, safe='')}?alt=media&token={token}")

    def save(self, rec: AlertRecord) -> AlertRecord:
        try:
            if self.bucket is not None and rec.screenshot_path:
                try:
                    rec.screenshot_url = self._upload_screenshot(rec.screenshot_path)
                except Exception as e:  # keep the record even if the upload fails
                    log.warning("Screenshot upload failed: %s", e)
            rec.storage = self.name
            data = rec.to_dict()
            data["created_at"] = self._firestore.SERVER_TIMESTAMP
            self.collection.document(rec.id).set(data)
            return rec
        except Exception as e:
            log.error("Firestore write failed, saving locally: %s", e)
            if self._fallback is None:
                self._fallback = LocalAlertStore()
            rec.storage = "Local SQLite (Firebase write failed)"
            return self._fallback.save(rec)

    def list_alerts(self, limit: int = 500) -> list[dict]:
        q = (self.collection
             .order_by("detected_at", direction=self._firestore.Query.DESCENDING)
             .limit(limit))
        out = []
        for doc in q.stream():
            d = doc.to_dict()
            d.pop("created_at", None)
            d.setdefault("id", doc.id)
            out.append(d)
        return out


# ---------------------------------------------------------------------------
def create_alert_store():
    """Firebase if a service-account key exists, otherwise local SQLite.
    Returns (store, status_message)."""
    cred = config.FIREBASE_CREDENTIALS
    if cred.exists():
        try:
            store = FirebaseAlertStore(cred, config.FIREBASE_STORAGE_BUCKET)
            return store, f"Database: {store.name}"
        except Exception as e:
            log.exception("Firebase init failed")
            return LocalAlertStore(), f"Database: Local SQLite (Firebase error: {e})"
    return LocalAlertStore(), ("Database: Local SQLite — add firebase/"
                               "serviceAccountKey.json to use Firebase")
