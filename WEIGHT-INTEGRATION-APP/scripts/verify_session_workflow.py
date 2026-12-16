"""Exercise session HTTP routes and PDF output in an isolated station."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from backend.app.core import config

    with tempfile.TemporaryDirectory(prefix="jewellery-sessions-") as directory:
        root = Path(directory)
        settings = config.SettingsStore(root / "settings.json")
        with patch.multiple(config, DATABASE_PATH=root / "app.db", SESSIONS_DIR=root / "sessions"), patch.object(
            config, "SettingsStore", return_value=settings
        ):
            from backend.app import main as backend

        frame = np.full((1080, 1920, 3), 230, dtype=np.uint8)
        cv2.circle(frame, (860, 500), 130, (40, 160, 230), 50)
        instant = "2026-11-30T15:20:00.500+05:30"
        packet = {"status": "MATCH", "packet_number": "PKT-000001", "message": "Verified"}
        detections = 1

        def classify(capture_id, *, count_multiple_only=False):
            state = backend.repository.get(capture_id)
            items = [
                {"index": index, "predicted_label": "Bangle"}
                for index in range(1, detections + 1)
            ]
            state.update(status="awaiting_confirmation", classification={
                "count": detections, "items": [] if count_multiple_only and detections > 1 else items,
            })
            return backend.repository.save(state)

        def complete(capture_id):
            state = backend.repository.get(capture_id)
            state["status"] = "complete"
            state["result"] = {"items": [{
                "index": item["index"], "label": item["confirmed_label"],
                "dimensions": {"image": state["paths"]["original"]},
            } for item in state["classification"]["items"]]}
            backend.repository.save(state)

        client = TestClient(backend.app)

        def select(eligible):
            return [row["session_id"] for row in client.get("/api/sessions", params={"eligible": eligible}).json()]

        def take_tare(mode, session_ref):
            response = client.post("/api/tare-captures", json={"mode": mode, "session_ref": session_ref})
            assert response.status_code == 200, response.text
            return response.json()

        def take_jewel(session_ref, replaces=None):
            params = {"session_ref": session_ref}
            if replaces:
                params["replaces"] = replaces
            response = client.post("/api/captures", params=params)
            assert response.status_code == 200, response.text
            assert set(response.json()["paths"]) == {"original", "evidence"}
            return f"/api/captures/{response.json()['id']}"

        with patch.object(backend, "_timestamp", side_effect=lambda: instant), patch.object(
            backend.captures, "_capture_inputs", side_effect=lambda _: (frame, {}, {
                "unit": "g", "weight_g": 2.25, "age_ms": 0, "connected": True, "frame_captured_at": instant,
            })
        ), patch.object(backend.captures.packet_scanner, "scan", side_effect=lambda _: packet.copy()), patch.object(
            backend.captures, "_prepare"
        ) as prepare, patch.object(backend.analysis, "classify", side_effect=classify) as classify_mock, patch.object(
            backend.analysis, "_check_bangle_placement"
        ), patch.object(
            backend.analysis, "_save_classified_evidence", side_effect=lambda state, *_args, **_kwargs: state["paths"]["original"]
        ), patch.object(
            backend.analysis._executor, "submit"
        ) as queued:
            assert client.post("/api/captures").status_code == 422
            assert client.post("/api/tare-captures", json={"mode": "pledge"}).status_code == 422
            session = client.post("/api/sessions", json={"session_id": " 000123-A ", "declared_piece_count": 2}).json()
            session_ref = session["id"]
            assert session["session_id"] == "000123-A" and session["declared_piece_count"] == 2
            instant = "2026-11-30T15:21:00.500+05:30"
            assert client.post("/api/sessions", json={"session_id": "000123-a", "declared_piece_count": 5}).json() == session
            assert select("pledge") == ["000123-A"] and not select("release")
            assert client.post("/api/tare-captures", json={"mode": "release", "session_ref": session_ref}).status_code == 409
            assert client.post("/api/tare-captures", json={"mode": "pledge", "session_ref": 999}).status_code == 404

            pledge = take_tare("pledge", session_ref)
            assert pledge["packet_number"] == "PKT-000001"
            assert not select("pledge") and select("release") == ["000123-A"]
            assert client.post("/api/tare-captures", json={"mode": "pledge", "session_ref": session_ref}).status_code == 409
            assert client.get("/api/sessions", params={"q": "pkt-000"}).json()[0]["session_id"] == "000123-A"
            assert client.get("/api/sessions", params={"q": "000123"}).json()[0]["session_id"] == "000123-A"
            for url in ("/", "/index.html", "/reports"):
                page = client.get(url)
                assert page.status_code == 200 and page.headers["cache-control"] == "no-store"
            unknown = client.get("/api/missing")
            assert unknown.status_code == 404 and unknown.json()["detail"] == "API endpoint not found."

            instant = "2026-11-30T15:23:01.000+05:30"
            first = take_jewel(session_ref)
            first_id = first.rsplit("/", 1)[-1]
            assert client.post(f"/api/sessions/{session_ref}/finish").status_code == 409
            assert client.post("/api/captures", params={"session_ref": session_ref}).status_code == 409
            assert client.get(f"/api/sessions/{session_ref}").json()["pending_capture"]["id"] == first_id
            instant = "2026-11-30T15:24:02.250+05:30"
            second = take_jewel(session_ref, first_id)
            assert client.post(first + "/item-type").status_code == 409
            label = {"label": "Bangle"}
            for invalid_count in (0, 1.5, "2"):
                assert client.post(second + "/confirm", json={**label, "piece_count": invalid_count}).status_code == 422
            detections = 3
            preview = client.post(second + "/item-type").json()
            assert preview["classification"] == {"count": 3, "items": []}
            assert client.post(second + "/confirm", json={}).status_code == 422
            assert client.post(second + "/confirm", json={"piece_count": 3}).status_code == 422
            assert not queued.called

            detections = 1
            individual_ids = []
            for expected in (1, 2):
                individual = take_jewel(session_ref, second.rsplit("/", 1)[-1] if expected == 1 else None)
                assert not client.get(individual).json()["group_photo"]
                assert client.post(individual + "/confirm", json=label).status_code == 409
                assert client.post(individual + "/item-type").status_code == 200
                confirmed = client.post(individual + "/confirm", json=label).json()
                assert confirmed["status"] == "processing"
                detail = confirmed["session"]
                assert detail["confirmed_individual_count"] == expected
                assert detail["group_capture_ready"] == (expected == 2)
                assert detail["processing_count"] == expected
                individual_ids.append(confirmed["id"])

            assert client.post(f"/api/sessions/{session_ref}/finish").status_code == 409
            for _ in range(2):
                group = take_jewel(session_ref)
                assert client.get(group).json()["group_photo"]
                saved = client.post(group + "/confirm", json={}).json()
                assert saved["capture_kind"] == "group" and saved["status"] == "complete"
                assert saved["photo_only"] and saved["classification"] == {} and saved["result"] == {}
                assert saved["group_piece_count"] == 2
                assert saved["session"]["confirmed_individual_count"] == 2
                assert client.get(group + "/result.png").content.startswith(b"\x89PNG")
            assert prepare.call_count == classify_mock.call_count == 3 and queued.call_count == 2

            for capture_id in individual_ids:
                complete(capture_id)
            finished = client.post(f"/api/sessions/{session_ref}/finish").json()
            assert finished["jewellery_completed_at"] and len(finished["captures"]) == 4
            assert finished["individual_count"] == 2
            for record in finished["captures"]:
                assert record["media"]["result_image"].endswith("/result.png")
                if not record["additional_group"]:
                    assert client.get(record["media"]["items"][0]["dimensions"]).status_code == 200
                else:
                    assert record["piece_count"] == 2
            assert [record["jewel_number"] for record in finished["captures"] if not record["additional_group"]] == [1, 2]
            assert client.post("/api/captures", params={"session_ref": session_ref}).status_code == 409

            instant = "2026-12-01T15:21:01.500+05:30"
            packet.update(packet_number="PKT-000001", status="MISMATCH", barcode="PKT-000001",
                          printed_packet_number="PKT-000002")
            conflicting = take_tare("release", session_ref)
            assert not conflicting["packet_number"] and "differ" in conflicting["packet_verification"]
            packet.update(packet_number="PKT-000002", status="OCR_ONLY", barcode=None,
                          printed_packet_number="PKT-000002")
            assert not take_tare("release", session_ref)["packet_number"]
            assert select("release") == ["000123-A"]
            packet.update(packet_number=None, status="NOT_FOUND", message="Recapture the packet.")
            unreadable = take_tare("release", session_ref)
            assert not unreadable["packet_number"] and "Recapture" in unreadable["packet_verification"]
            packet.update(packet_number="PKT-000001", status="OCR_ONLY", barcode=None,
                          printed_packet_number="PKT-000001", message="Used the printed packet number.")
            accepted = take_tare("release", session_ref)
            assert accepted["packet_number"] == "PKT-000001"
            assert accepted["result"]["packet"]["status"] == "OCR_ONLY"
            assert accepted["packet_verification"] == "Used the printed packet number."
            assert not select("release")

            download = client.get(f"/api/sessions/{session_ref}/report.pdf?download=true")
            assert download.status_code == 200 and download.content.startswith(b"%PDF-")
            assert download.headers["content-disposition"].startswith("attachment;")
            if shutil.which("pdftotext"):
                text = subprocess.run(["pdftotext", "-", "-"], input=download.content, capture_output=True, check=True).stdout.decode()
                assert "Session ID" in text and "Declared jewel count" in text and "J1" in text and "J2" in text
                assert "identified for analysis" not in text
                assert text.index("Individual jewel register") < text.index("Group photo 1") < text.index("Packet tare evidence")
                assert "Group photo 2 | 2 jewels" in text and "4.50 g" in text and "Combined weight: 2.25 g" in text
                assert text.index("Packet tare evidence") < text.index("Supporting result images")
                assert "00:03:01.750 (end occurred first)" in text
                assert "1d 00:00:01.000" in text
                assert "Release tare captured\n\n1 Dec 2026 · 3:21:01 PM" in text and "PKT-000001" in text

            legacy = backend.captures.capture(defer_preparation=True)
            legacy["status"] = "complete"
            backend.repository.save(legacy)
            assert [row["id"] for row in client.get("/api/reports/previous").json()] == [legacy["id"]]
            assert client.get(f"/api/captures/{legacy['id']}/report.pdf").content.startswith(b"%PDF-")

            detections = 1
            one = client.post("/api/sessions", json={"session_id": "SINGLE-ONLY", "declared_piece_count": 1}).json()["id"]
            single = take_jewel(one)
            assert client.post(single + "/item-type").status_code == 200
            assert client.post(single + "/confirm", json={**label, "piece_count": 1}).status_code == 200
            failed = backend.repository.get(single.rsplit("/", 1)[-1])
            failed.update(status="failed", job={"error": "Device unavailable"})
            backend.repository.save(failed)
            detail = client.get(f"/api/sessions/{one}").json()
            assert detail["processing_count"] == 0 and detail["failed_captures"][0]["id"] == failed["id"]
            assert client.post(f"/api/sessions/{one}/finish").status_code == 409
            assert client.delete(f"/api/sessions/{one}/captures/{failed['id']}").status_code == 200
            replacement = take_jewel(one)
            assert not client.get(replacement).json()["group_photo"]
            assert client.post(replacement + "/item-type").status_code == 200
            assert client.post(replacement + "/confirm", json=label).status_code == 200
            complete(replacement.rsplit("/", 1)[-1])
            assert client.post(f"/api/sessions/{one}/finish").status_code == 200
            assert select("pledge") == ["SINGLE-ONLY"]

    print("PASS: session identity and search, individual limits, group photos, background analysis, failure recovery, tare verification, and PDFs.")


if __name__ == "__main__":
    main()
