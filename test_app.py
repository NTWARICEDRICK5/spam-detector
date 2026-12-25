import unittest

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


class ApiTests(unittest.TestCase):
    def test_normal_message(self):
        response = client.post(
            "/predict", json={"message": "Are we still meeting for lunch?"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json()["prediction"], {"ham", "spam"})

    def test_spaces_only(self):
        # your turn
        pass