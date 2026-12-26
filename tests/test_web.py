import io
import json
import unittest
from unittest.mock import patch

from PIL import Image

import web
from utils import LLMError


def png():
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2)).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()

    def test_page_assets_and_samples_are_served(self):
        for path in ("/", "/static/app.js", "/static/style.css", "/samples/dog.png", "/samples/chart.png"):
            with self.subTest(path), self.client.get(path) as response:
                self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.get("/samples/config.py").status_code, 404)

    @patch("web.backend_status", return_value={"online": False, "text_models": [], "vision_models": []})
    def test_status_reports_offline_backend(self, _status):
        data = self.client.get("/api/status").get_json()
        self.assertFalse(data["online"] or data["text_model_ready"] or data["vision_model_ready"])

    @patch("web.iter_debate")
    def test_debate_streams_events(self, run):
        run.return_value = iter([{"type": "status", "message": "x"}, {"type": "done"}])
        response = self.client.post("/api/debate", json={"question": " q ", "rounds": 2, "model": "m"})
        events = [json.loads(line) for line in response.text.splitlines()]
        self.assertEqual([e["type"] for e in events], ["status", "done"])
        run.assert_called_once_with("q", rounds=2, model="m", document=None)

    @patch("web.iter_debate", return_value=iter([{"type": "done"}]))
    def test_attached_document_reaches_the_debate(self, run):
        form = {"question": "q", "rounds": "2", "document": (io.BytesIO(b"Fees are 40."), "fees.txt")}
        self.assertEqual(self.client.post("/api/debate", data=form).status_code, 200)
        run.assert_called_once_with("q", rounds=2, model=None, document={"name": "fees.txt", "text": "Fees are 40."})

    def test_bad_document_is_rejected(self):
        for name, data in (("a.exe", b"x"), ("a.pdf", b"not a pdf"), ("a.docx", b"no"), ("a.txt", b"  ")):
            with self.subTest(name):
                form = {"question": "q", "document": (io.BytesIO(data), name)}
                self.assertEqual(self.client.post("/api/debate", data=form).status_code, 400)

    @patch("web.iter_debate", side_effect=LLMError("Cannot reach Ollama"))
    def test_debate_failure_becomes_an_error_event(self, _run):
        with self.assertLogs(web.app.logger, "WARNING"):
            response = self.client.post("/api/debate", json={"question": "q"})
        self.assertEqual(json.loads(response.text), {"type": "error", "message": "Cannot reach Ollama"})

    def test_debate_rejects_bad_requests(self):
        for body in ([], {}, {"question": " "}, {"question": "q", "rounds": 99}, {"question": "q", "model": 5}):
            with self.subTest(body):
                self.assertEqual(self.client.post("/api/debate", json=body).status_code, 400)

    @patch("web.list_debates", return_value=[{"id": "debate_1.json"}])
    def test_saved_debates(self, _list):
        self.assertEqual(self.client.get("/api/debates").get_json(), [{"id": "debate_1.json"}])
        self.assertEqual(self.client.get("/api/debates/nothing.json").status_code, 404)
        with patch("web.load_debate", return_value={"question": "q"}):
            self.assertEqual(self.client.get("/api/debates/debate_1.json").get_json(), {"question": "q"})

    def post_image(self, **fields):
        return self.client.post("/api/image", data={"image": (png(), "a.png"), **fields})

    @patch("cv_tools.call_vision_llm", return_value="A square.")
    def test_image_upload_reaches_the_vision_model(self, call):
        response = self.post_image(mode="qa", question="What is it?", model="llava")
        self.assertEqual(response.get_json(), {"result": "A square.", "mode": "qa", "model": "llava"})
        self.assertEqual(call.call_args.kwargs["model"], "llava")

    def test_image_errors(self):
        self.assertEqual(self.client.post("/api/image", data={"mode": "ocr"}).status_code, 400)
        self.assertEqual(self.post_image(mode="paint").status_code, 400)
        self.assertEqual(self.post_image(mode="qa").status_code, 400)
        self.assertEqual(self.client.post("/api/image", data={"image": (io.BytesIO(b"no"), "a.png")}).status_code, 400)
        with patch("cv_tools.call_vision_llm", side_effect=LLMError("offline")):
            self.assertEqual(self.post_image(mode="describe").status_code, 502)
        with patch.dict(web.app.config, MAX_CONTENT_LENGTH=10):
            self.assertEqual(self.post_image(mode="describe").status_code, 413)


if __name__ == "__main__":
    unittest.main()
