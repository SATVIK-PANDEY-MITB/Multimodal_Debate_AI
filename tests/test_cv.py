import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from PIL import Image

import cv_tools
import main
from utils import LLMError


def picture(mode="RGB", size=(4, 4), color="red", fmt="PNG"):
    buffer = io.BytesIO()
    Image.new(mode, size, color).save(buffer, format=fmt)
    buffer.seek(0)
    return buffer


class CvTests(unittest.TestCase):
    def run_mode(self, mode, *replies, question=None):
        with patch("cv_tools.call_vision_llm", side_effect=replies) as call:
            result = cv_tools.run_cv_mode(picture(), mode=mode, question=question, model="m")
        return result, call

    def test_modes_dispatch(self):
        self.assertEqual(self.run_mode("describe", "A red square.")[0], "A red square.")
        self.assertEqual(self.run_mode("ocr", '{"text": "Hello"}')[0], "Hello")
        self.assertEqual(self.run_mode("classify", '{"label": "chart"}')[0], "chart")
        self.assertEqual(self.run_mode("chart", "A line chart.")[0], "A line chart.")

    def test_question_reaches_the_vision_model(self):
        result, call = self.run_mode("qa", "Red", question="What color?")
        self.assertEqual(result, "Red")
        self.assertEqual(call.call_args.args[0], "What color?")
        result, _ = self.run_mode("chart", "A line chart.", "Upward", question="What trend?")
        self.assertIn("Answer: Upward", result)

    def test_empty_answer_is_retried_as_json(self):
        result, call = self.run_mode("qa", "", '{"answer": "Red"}', question="What color?")
        self.assertEqual((result, call.call_count), ("Red", 2))

    def test_no_text_is_different_from_failure(self):
        self.assertEqual(self.run_mode("ocr", '{"text": ""}')[0], cv_tools.NO_TEXT_FOUND)
        for mode, replies in {"ocr": [""], "describe": [""], "classify": ['{"label": "cat"}'], "qa": ["", ""]}.items():
            with self.subTest(mode), self.assertRaises(LLMError):
                self.run_mode(mode, *replies)
        with self.assertRaises(LLMError):
            self.run_mode("ocr", LLMError("offline"))

    def test_runaway_follow_up_is_removed(self):
        text = "The dog is brown.\n\n2. What is the dog's expression? \n Answer: Happy."
        self.assertEqual(self.run_mode("qa", text, question="?")[0], "The dog is brown.")

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(ValueError):
            cv_tools.run_cv_mode(picture(), mode="invalid")
        with self.assertRaisesRegex(ValueError, "not found"):
            cv_tools.run_cv_mode("missing.png")
        with self.assertRaisesRegex(ValueError, "not an image"):
            cv_tools.run_cv_mode(io.BytesIO(b"plain text"))

    def test_images_are_flattened_shrunk_and_converted(self):
        clear = Image.open(io.BytesIO(cv_tools.load_image(picture("RGBA", color=(0, 0, 0, 0)))))
        self.assertEqual((clear.mode, clear.getpixel((0, 0))), ("RGB", (255, 255, 255)))
        large = Image.open(io.BytesIO(cv_tools.load_image(picture(size=(4000, 1000), fmt="JPEG"))))
        self.assertEqual((large.format, large.size), ("PNG", (1600, 400)))


class CliTests(unittest.TestCase):
    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    @patch("main.run_cv_mode", return_value="cv output")
    def test_cv_command(self, run):
        self.assertEqual(self.run_main("cv", "--image", "x.png", "--mode", "ocr")[:2], (0, "cv output\n"))
        self.assertEqual(run.call_args.kwargs["mode"], "ocr")

    @patch("main.run_cv_mode", side_effect=LLMError("Cannot reach Ollama"))
    def test_failure_goes_to_stderr_with_exit_code(self, _run):
        code, out, err = self.run_main("cv", "--image", "x.png")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("Cannot reach Ollama", err)

    @patch("main.run_system")
    def test_unquoted_question_and_options(self, run):
        self.run_main("What", "is", "recursion?", "--rounds", "2", "--model", "mistral")
        self.assertEqual(run.call_args.args, ("What is recursion?",))
        self.assertEqual((run.call_args.kwargs["rounds"], run.call_args.kwargs["model"]), (2, "mistral"))


if __name__ == "__main__":
    unittest.main()
