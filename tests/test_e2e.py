"""End-to-end: enroll a guest, recognize them, delete them, and confirm that
their photo and recognition data are gone.

Unlike recognition/tests, this runs against the real stack: Postgres, the
database API and the Caddy proxy in containers, and the recognition server
(native on Windows, or in its container) with the real InsightFace model.
Same setup as test_db_api.py:

    HOSTNAME=<your machine name> pytest tests/test_e2e.py

URLs can be overridden with TEST_DB_API_URL and TEST_RECOGNITION_URL. If the
database API stores photos somewhere other than ./images (the folder
compose.yaml mounts), set TEST_IMAGES_DIR so the test can check the disk too.
"""

import os
from pathlib import Path

import pytest
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)  # Caddy's local cert

ROOT = Path(__file__).resolve().parent.parent


class TestEndToEnd:
    hostname = os.environ.get("HOSTNAME", None)
    host     = "localhost"
    if hostname:
        host = hostname + ".local"
    port     = os.environ.get("TEST_DB_API_PORT", 8443)
    url_base = os.environ.get(
        "TEST_DB_API_URL",
        f"https://{host}:{str(port)}/api/v1"
    )
    faces_url = os.environ.get(
        "TEST_RECOGNITION_URL",
        url_base.rsplit("/api/v1", 1)[0] + "/faces"
    )
    images_dir = Path(os.environ.get("TEST_IMAGES_DIR", ROOT / "images"))

    def test_enroll_recognize_delete(self):
        header = self._get_auth_header()
        self._require_recognition(header)
        before = self._faces_status(header)

        # 1. Enroll through the database API, as the staff app does. The API
        #    saves the photo and asks the recognition server to load the guest.
        with open(ROOT / "tests/test_images/1.jpeg", "rb") as image:
            response = requests.post(
                self.url_base + "/enroll",
                data={"first_name": "E2E", "last_name": "Guest", "bio": "End-to-end test guest."},
                files={"file": ("1.jpeg", image, "image/jpeg")},
                headers=header,
                verify=False,
            )
        assert response.status_code == 200, response.text
        user = response.json()
        user_id = str(user["id"])
        deleted = False
        try:
            assert user["recognition"]["status"] == "enrolled", user["recognition"]

            # The photo is stored, and the recognition server has the face.
            response = requests.get(self.url_base + f"/users/{user_id}/photo", headers=header, verify=False)
            assert response.status_code == 200 and len(response.content) > 0
            if self.images_dir.is_dir():
                assert (self.images_dir / user_id / "photo.jpg").is_file()
            guests = self._faces_guests(header)
            assert guests.get(user_id) == 1
            after_enroll = self._faces_status(header)
            assert after_enroll["gallery_fingerprint"] != before["gallery_fingerprint"]

            # 2. Recognize: a different shot of the same guest matches them,
            #    and someone who isn't enrolled doesn't.
            results = self._identify(header, self._altered_photo())
            assert any(r["guest_id"] == user_id and r["status"] == "match" for r in results), results
            stranger = self._identify(header, (ROOT / "tests/test_images/2.jpeg").read_bytes())
            assert stranger, "no face found in the stranger photo"
            assert all(r["guest_id"] != user_id or r["status"] == "unknown" for r in stranger), stranger

            # 3. Delete through the database API, as the staff app does.
            response = requests.delete(self.url_base + f"/users/{user_id}", headers=header, verify=False)
            assert response.status_code == 200
            deleted = True

            # 4. Everything about the guest is gone.
            assert requests.get(self.url_base + f"/users/{user_id}", headers=header,
                                verify=False).status_code == 404
            assert requests.get(self.url_base + f"/users/{user_id}/photo", headers=header,
                                verify=False).status_code == 404
            if self.images_dir.is_dir():
                assert not (self.images_dir / user_id).exists()
            assert user_id not in self._faces_guests(header)
            # The face vectors are really gone, not just hidden: the gallery
            # hashes back to exactly what it was before the guest was enrolled.
            after_delete = self._faces_status(header)
            assert after_delete["gallery_fingerprint"] == before["gallery_fingerprint"]
            assert after_delete["vectors"] == before["vectors"]
            results = self._identify(header, (ROOT / "tests/test_images/1.jpeg").read_bytes())
            assert all(r["guest_id"] != user_id for r in results), results
        finally:
            if not deleted:
                requests.delete(self.url_base + f"/users/{user_id}", headers=header, verify=False)
            requests.post(self.url_base + "/logout", headers=header, verify=False)

    #
    # HELPERS
    #

    def _get_auth_header(self):
        body = {
            "username": os.environ.get("INTERNAL_ADMIN_UN", "praesens"),
            "password": os.environ.get("INTERNAL_ADMIN_PW", "changeme"),
        }
        response = requests.post(self.url_base + "/login", json=body, verify=False)
        assert response.status_code == 200
        json = response.json()
        return {"Authorization": f"{json['token_type'].capitalize()} {json['access_token']}"}

    def _require_recognition(self, header):
        response = requests.get(self.url_base + "/recognition", headers=header, verify=False)
        assert response.status_code == 200
        if not response.json()["online"]:
            requests.post(self.url_base + "/logout", headers=header, verify=False)
            pytest.skip("recognition server is not running")

    def _faces_guests(self, header):
        response = requests.get(self.faces_url + "/guests", headers=header, verify=False)
        assert response.status_code == 200
        return response.json()

    def _faces_status(self, header):
        response = requests.get(self.faces_url + "/status", headers=header, verify=False)
        assert response.status_code == 200
        return response.json()

    def _identify(self, header, photo: bytes):
        response = requests.post(self.faces_url + "/identify", headers=header, verify=False,
                                 files={"photo": ("probe.jpg", photo, "image/jpeg")})
        assert response.status_code == 200, response.text
        return response.json()

    def _altered_photo(self) -> bytes:
        """The enrollment photo mirrored, darkened and shrunk, so recognition
        isn't just matching the identical file. Falls back to the original if
        OpenCV isn't installed."""
        data = (ROOT / "tests/test_images/1.jpeg").read_bytes()
        try:
            import cv2
            import numpy as np
        except ImportError:
            return data
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        img = cv2.flip(img, 1)
        img = cv2.convertScaleAbs(img, alpha=0.7, beta=-10)
        h, w = img.shape[:2]
        scale = 640 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
