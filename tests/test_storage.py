"""Storage tests: SQLite store for real, Firebase store against fakes (no network)."""
from types import SimpleNamespace

from storage import database
from storage.database import AlertRecord, FirebaseAlertStore, LocalAlertStore


def rec(i=1, path=""):
    return AlertRecord(student_id=i, behavior="Phone detected", confidence=0.87,
                       detected_at=f"2026-11-25T10:35:0{i}", date="2026-11-25",
                       time="10:35:0{i} AM", video_name="exam.mp4", video_time="01:2{i}",
                       frame_index=100 + i, screenshot_path=path)


def test_local_store_roundtrip(tmp_path):
    store = LocalAlertStore(tmp_path / "a.db")
    store.save(rec(1)); store.save(rec(2))
    rows = store.list_alerts()
    assert [r["student_id"] for r in rows] == [2, 1]          # newest first
    assert rows[0]["confidence"] == 0.87 and rows[0]["storage"] == "Local SQLite"


class FakeDoc:
    def __init__(self, sink, doc_id): self.sink, self.doc_id = sink, doc_id
    def set(self, data): self.sink[self.doc_id] = data


class FakeCollection:
    def __init__(self, fail=False): self.docs, self.fail = {}, fail
    def document(self, doc_id):
        if self.fail:
            raise RuntimeError("permission denied")
        return FakeDoc(self.docs, doc_id)


class FakeBlob:
    def __init__(self, name): self.name, self.metadata, self.uploaded = name, None, None
    def upload_from_filename(self, path, content_type): self.uploaded = path


class FakeBucket:
    name = "demo.firebasestorage.app"
    def __init__(self): self.blobs = {}
    def blob(self, name): return self.blobs.setdefault(name, FakeBlob(name))


def fake_store(fail=False, bucket=True):
    s = FirebaseAlertStore.__new__(FirebaseAlertStore)
    s._firestore = SimpleNamespace(SERVER_TIMESTAMP="SERVER_TS")
    s.collection = FakeCollection(fail)
    s.bucket = FakeBucket() if bucket else None
    s.name = "Firebase Firestore + Storage"
    s._fallback = None
    return s


def test_firebase_save_uploads_screenshot_and_writes_doc(tmp_path):
    shot = tmp_path / "20261125_id3_phone.jpg"; shot.write_bytes(b"jpg")
    s = fake_store()
    r = s.save(rec(3, str(shot)))
    blob = s.bucket.blobs["screenshots/20261125_id3_phone.jpg"]
    token = blob.metadata["firebaseStorageDownloadTokens"]
    assert blob.uploaded == str(shot)
    assert r.screenshot_url == ("https://firebasestorage.googleapis.com/v0/b/"
                                "demo.firebasestorage.app/o/screenshots%2F"
                                f"20261125_id3_phone.jpg?alt=media&token={token}")
    doc = s.collection.docs[r.id]
    assert doc["behavior"] == "Phone detected" and doc["created_at"] == "SERVER_TS"


def test_firebase_failure_falls_back_to_sqlite(tmp_path, monkeypatch):
    monkeypatch.setattr(database.config, "LOCAL_DB_PATH", tmp_path / "fb.db")
    monkeypatch.setattr(LocalAlertStore.__init__, "__defaults__", (tmp_path / "fb.db",))
    s = fake_store(fail=True, bucket=False)
    r = s.save(rec(4))
    assert r.storage.startswith("Local SQLite")
    assert LocalAlertStore(tmp_path / "fb.db").list_alerts()[0]["student_id"] == 4


def test_numpy_values_are_converted(tmp_path):
    import numpy as np
    r = rec(5)
    r2 = AlertRecord(**{**r.to_dict(), "confidence": np.float32(0.81234),
                        "student_id": np.int64(9), "frame_index": np.int32(7)})
    assert type(r2.confidence) is float and type(r2.student_id) is int
    store = LocalAlertStore(tmp_path / "n.db"); store.save(r2)
    assert store.list_alerts()[0]["confidence"] == 0.812
