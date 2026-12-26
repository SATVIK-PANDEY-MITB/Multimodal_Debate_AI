import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import main
import utils

PROJECT = Path(main.__file__).resolve().parent
SCORES = {
    "logical": {"correctness": 10, "clarity": 9, "confidence": 8, "total": 27},
    "creative": {"correctness": 9, "clarity": 8, "confidence": 7, "total": 24},
}


class RegressionTests(unittest.TestCase):
    @patch("debate.retrieve", return_value=[])
    @patch("debate.answer_agent", side_effect=["logical answer", "creative answer"])
    @patch("debate.critic_agent", return_value={"clarity": "vague", "action_items": ["be specific"]})
    @patch("debate.refiner_agent", side_effect=[f"refined {n}" for n in range(6)])
    @patch("debate.score_answers", return_value=SCORES)
    @patch("debate.judge_agent", return_value={"winner": "logical", "reason": "more precise"})
    def test_full_debate_run_prints_rounds_and_winning_answer(self, *_mocks):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(output), redirect_stderr(io.StringIO()):
            main.run_system("What is recursion?", rounds=3, log_dir=folder)
        text = output.getvalue()
        for expected in ("=== ROUND 1 ===", "=== ROUND 2 ===", "=== ROUND 3 ===", "total 27/30", "be specific"):
            self.assertIn(expected, text)
        ending = text.split("=== FINAL WINNER ===")[1]
        self.assertIn("logical (decided by: judge)", ending)
        self.assertIn("refined 4", ending)

    def test_call_llm_handles_unavailable_backend(self):
        with patch("utils.requests.post", side_effect=utils.requests.RequestException("backend unavailable")):
            with self.assertRaises(utils.LLMError):
                utils.call_llm("test prompt", timeout=1)

    def run_from_elsewhere(self, code, **env):
        with tempfile.TemporaryDirectory() as folder:
            return subprocess.run(
                [sys.executable, "-c", code], cwd=folder, capture_output=True, text=True,
                env={**os.environ, "PYTHONPATH": str(PROJECT), **env},
            )

    def test_works_from_another_directory(self):
        done = self.run_from_elsewhere("import rag; print(rag.retrieve('recursion', mode='keyword')[0]['source'])")
        self.assertEqual(done.stdout.strip(), "recursion.txt", done.stderr)

    def test_invalid_configuration_is_explained(self):
        done = self.run_from_elsewhere("import config", OLLAMA_REQUEST_TIMEOUT="soon")
        self.assertEqual(done.returncode, 1)
        self.assertIn("OLLAMA_REQUEST_TIMEOUT must be a positive whole number", done.stderr)
        self.assertNotIn("Traceback", done.stderr)


if __name__ == "__main__":
    unittest.main()
