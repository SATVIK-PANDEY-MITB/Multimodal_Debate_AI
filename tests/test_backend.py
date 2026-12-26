"""Ollama client, agents and scoring: every failure must be visible as a failure."""
import json
import unittest
from unittest.mock import Mock, patch

import requests

import utils
from agents import critic_agent, judge_agent
from scoring import score_answers, score_leader


def reply(body, status=200):
    response = Mock(status_code=status, ok=status < 400)
    response.json.return_value = body
    return response


def model_says(*texts):
    return patch("utils.requests.post", side_effect=[reply({"response": text}) for text in texts])


class ClientTests(unittest.TestCase):
    def assert_llm_error(self, expected, **mock):
        with patch("utils.requests.post", **mock), self.assertRaises(utils.LLMError) as caught:
            utils.call_llm("prompt", timeout=1)
        self.assertIn(expected, str(caught.exception))

    def test_failures_raise_actionable_errors(self):
        self.assert_llm_error("ollama serve", side_effect=requests.ConnectionError("refused"))
        self.assert_llm_error("within 1 seconds", side_effect=requests.ReadTimeout())
        self.assert_llm_error("ollama pull", return_value=reply({"error": "model 'x' not found"}, 404))
        self.assert_llm_error("out of memory", return_value=reply({"error": "out of memory"}, 500))
        self.assert_llm_error("empty answer", return_value=reply({"response": "  "}))
        broken = Mock(status_code=200)
        broken.json.side_effect = ValueError
        self.assert_llm_error("unreadable", return_value=broken)

    def test_model_override_is_sent(self):
        with model_says("hi") as post:
            utils.call_llm("prompt", model="mistral")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "mistral")

    @patch("utils.requests.get", side_effect=requests.ConnectionError)
    def test_status_when_offline(self, _get):
        self.assertFalse(utils.backend_status()["online"])

    @patch("utils.requests.get")
    def test_status_separates_text_and_vision_models(self, get):
        get.return_value = reply({"models": [
            {"name": "llama3:latest", "capabilities": ["completion"]},
            {"name": "moondream:latest", "capabilities": ["completion", "vision"]},
        ]})
        status = utils.backend_status()
        self.assertEqual(status["vision_models"], ["moondream:latest"])
        self.assertTrue(utils.is_installed("llama3", status["text_models"]))
        self.assertFalse(utils.is_installed("llama3:70b", status["text_models"]))


class StructuredOutputTests(unittest.TestCase):
    def test_judge_maps_labels_to_sides(self):
        with model_says('{"reason": "ANSWER_1 omits 2 cases. Answer 2 is complete.", "winner": "ANSWER_2"}'):
            verdict = judge_agent("a", "b", "", "q")
        self.assertEqual(verdict, {"winner": "creative", "reason": "The logical answer omits 2 cases. The creative answer is complete."})

    def test_swapped_order_still_credits_the_right_side(self):
        with model_says('{"reason": "Answer 1 is clearer", "winner": "ANSWER_1"}') as post:
            verdict = judge_agent("LOGIC", "CREATE", "", "q", swap=True)
        self.assertEqual(verdict, {"winner": "creative", "reason": "The creative answer is clearer"})
        prompt = post.call_args.kwargs["json"]["prompt"]
        self.assertLess(prompt.index("CREATE"), prompt.index("LOGIC"))
        low, high = ({"correctness": n, "clarity": n, "confidence": n} for n in (2, 9))
        with model_says(json.dumps({"answer_1": high, "answer_2": low})):
            self.assertEqual(score_leader(score_answers("a", "b", "", "q", swap=True)), "creative")

    def test_judge_retries_once_then_reports_no_verdict(self):
        with model_says("truncated {", '{"reason": "ok", "winner": "ANSWER_1"}'):
            self.assertEqual(judge_agent("a", "b", "", "q")["winner"], "logical")
        with model_says("Answer 2 is nice", '{"winner": "BOTH", "reason": ""}'):
            self.assertIsNone(judge_agent("a", "b", "", "q"))

    def test_critic_does_not_invent_feedback(self):
        with model_says("Looks good!", "[]"):
            self.assertIsNone(critic_agent("", "q", "a"))

    def test_scores_are_totalled(self):
        side = {"correctness": 9, "clarity": 8, "confidence": 7}
        with model_says(json.dumps({"answer_1": side, "answer_2": {**side, "clarity": 9}})):
            scores = score_answers("a", "b", "", "q")
        self.assertEqual((scores["logical"]["total"], scores["creative"]["total"]), (24, 25))
        self.assertEqual(score_leader(scores), "creative")

    def test_out_of_range_scores_are_rejected(self):
        side = {"correctness": 9, "clarity": 8, "confidence": 95}
        bad = json.dumps({"answer_1": side, "answer_2": side})
        with model_says(bad, bad):
            self.assertIsNone(score_answers("a", "b", "", "q"))
        self.assertIsNone(score_leader(None))


if __name__ == "__main__":
    unittest.main()
