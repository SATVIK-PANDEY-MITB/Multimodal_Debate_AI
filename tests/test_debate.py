import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import debate
from utils import LLMError

CRITIQUE = {"correctness": "ok", "action_items": ["add an example"]}


def verdict(winner):
    return {"winner": winner, "reason": "clearer"}


def scores(logical, creative):
    return {"logical": {"total": logical}, "creative": {"total": creative}}


class DebateTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log_dir = Path(folder.name)
        self.mocks = {}
        defaults = {
            "retrieve": {"return_value": []},
            "answer_agent": {"side_effect": lambda _c, _q, style, model: f"{style} v0"},
            "critic_agent": {"return_value": CRITIQUE},
            "refiner_agent": {"side_effect": lambda _c, _q, answer, _f, model: answer + "+"},
            "score_answers": {"return_value": scores(20, 25)},
            "judge_agent": {"return_value": verdict("logical")},
        }
        for name, options in defaults.items():
            patcher = patch(f"debate.{name}", **options)
            self.mocks[name] = patcher.start()
            self.addCleanup(patcher.stop)

    def run_debate(self, **options):
        return list(debate.iter_debate("What is recursion?", log_dir=self.log_dir, **options))

    def saved_log(self):
        (path,) = self.log_dir.glob("*.json")
        return json.loads(path.read_text(encoding="utf-8"))

    def test_runs_requested_rounds_and_returns_the_winning_text(self):
        result = self.run_debate(rounds=2)[-1]["result"]
        self.assertEqual([r["round"] for r in result["rounds"]], [1, 2])
        self.assertEqual(result["initial_answers"]["logical"], "logical v0")
        self.assertEqual(result["final"]["answer"], "logical v0++")
        self.assertEqual(self.saved_log(), result)

    def test_judge_overrides_higher_score(self):
        final = self.run_debate(rounds=1)[-1]["result"]["final"]
        self.assertEqual((final["winner"], final["decided_by"]), ("logical", "judge"))

    def test_scores_decide_only_when_judge_is_unusable(self):
        self.mocks["judge_agent"].return_value = None
        final = self.run_debate(rounds=1)[-1]["result"]["final"]
        self.assertEqual((final["winner"], final["decided_by"]), ("creative", "scores"))

    def test_no_winner_is_invented(self):
        self.mocks["judge_agent"].return_value = None
        for value in (None, scores(20, 20)):
            self.mocks["score_answers"].return_value = value
            final = self.run_debate(rounds=1)[-1]["result"]["final"]
            self.assertIsNone(final["winner"])
            self.assertIsNone(final["answer"])

    def test_each_verdict_belongs_to_that_rounds_answers(self):
        self.mocks["judge_agent"].side_effect = [verdict("logical"), verdict("creative"), verdict("creative")]
        rounds = self.run_debate(rounds=2)[-1]["result"]["rounds"]
        self.assertEqual([r["winner_changed"] for r in rounds], [True, False])
        self.assertEqual(self.mocks["judge_agent"].call_args_list[1].args[:2], ("logical v0+", "creative v0+"))

    def test_answer_order_alternates_between_verdicts(self):
        self.run_debate(rounds=3)
        order = [call.kwargs.get("swap", False) for call in self.mocks["judge_agent"].call_args_list]
        self.assertEqual(order, [False, True, False, True])

    def test_separate_judge_model(self):
        with patch("debate.OLLAMA_JUDGE_MODEL", "mistral"):
            self.run_debate(rounds=1, model="llama3")
        self.assertEqual(self.mocks["judge_agent"].call_args.kwargs["model"], "mistral")
        self.assertEqual(self.mocks["score_answers"].call_args.kwargs["model"], "mistral")
        self.assertEqual(self.mocks["critic_agent"].call_args.kwargs["model"], "llama3")

    def test_saved_debates_can_be_listed_and_reopened(self):
        result = self.run_debate(rounds=1)[-1]["result"]
        (self.log_dir / "debate_20200101_000000_old.json").write_text('{"final_winner": "Answer1"}')
        (self.log_dir / "debate_20200101_000001_broken.json").write_text("{")
        (entry,) = debate.list_debates(self.log_dir)
        self.assertEqual((entry["question"], entry["winner"], entry["rounds"]), ("What is recursion?", "logical", 1))
        self.assertEqual(debate.load_debate(entry["id"], self.log_dir), result)
        for name in ("../config.py", "debate_..\\x.json", "debate_missing.json"):
            self.assertIsNone(debate.load_debate(name, self.log_dir))

    def test_document_replaces_the_knowledge_base(self):
        document = {"name": "fees.txt", "text": "Fees are 40."}
        result = self.run_debate(rounds=1, document=document)[-1]["result"]
        self.mocks["retrieve"].assert_not_called()
        self.assertEqual((result["document"], result["sources"][0]["text"]), ("fees.txt", "Fees are 40."))
        context = self.mocks["answer_agent"].call_args.args[0]
        self.assertIn("Fees are 40.", context)
        self.assertIn("say so instead of guessing", context)

    def test_missing_critique_keeps_the_answer(self):
        self.mocks["critic_agent"].side_effect = [None, CRITIQUE]
        answers = self.run_debate(rounds=1)[-1]["result"]["rounds"][0]["answers"]
        self.assertEqual(answers, {"logical": "logical v0", "creative": "creative v0+"})

    def test_failure_midway_raises_and_keeps_partial_log(self):
        self.mocks["critic_agent"].side_effect = LLMError("backend went away")
        with self.assertRaises(LLMError):
            self.run_debate(rounds=1)
        log = self.saved_log()
        self.assertEqual(log["status"], "failed")
        self.assertEqual(log["initial_answers"]["creative"], "creative v0")
        self.assertIsNone(log["final"])

    def test_unwritable_log_does_not_lose_the_result(self):
        with patch("debate.write_debate_log", side_effect=OSError(28, "No space left on device")):
            done = self.run_debate(rounds=1)[-1]
            self.assertEqual(done["result"]["final"]["winner"], "logical")
            self.assertIsNone(done["log_path"])
            self.assertIn("No space left", done["log_error"])
            self.mocks["critic_agent"].side_effect = LLMError("backend went away")
            with self.assertRaises(LLMError):
                self.run_debate(rounds=1)

    def test_failure_before_any_answer_writes_no_log(self):
        self.mocks["answer_agent"].side_effect = LLMError("offline")
        with self.assertRaises(LLMError):
            self.run_debate()
        self.assertEqual(list(self.log_dir.iterdir()), [])

    def test_input_validation(self):
        for question, rounds in (("  ", 1), (None, 1), ("x" * 2001, 1), ("q", 0), ("q", 6), ("q", "2"), ("q", True)):
            with self.subTest(question=str(question)[:5], rounds=rounds), self.assertRaises(ValueError):
                debate.validate_request(question, rounds)

    def test_logs_written_in_the_same_second_do_not_overwrite(self):
        for _ in range(3):
            debate.write_debate_log({"question": "¿?"}, self.log_dir)
        self.assertEqual(len(list(self.log_dir.iterdir())), 3)


class NormalizeTests(unittest.TestCase):
    def test_strips_only_commentary_about_the_answer(self):
        cases = {
            "Here is the improved answer:\n\nA stack is LIFO.": "A stack is LIFO.",
            "**Note** here is a stack: LIFO.": "**Note** here is a stack: LIFO.",
            "Here is why it works: it halves the range.": "Here is why it works: it halves the range.",
            "# Title\nBody.": "Body.",
            "Sorted data is required.\n\nNote: I condensed the answer.\nI also cut detail.": "Sorted data is required.",
            "Day 47.\n\nI've rewritten the answer to add detail.": "Day 47.",
            "Use a stack.\n\nNote: Input must be sorted.": "Use a stack.\n\nNote: Input must be sorted.",
        }
        for text, expected in cases.items():
            with self.subTest(text):
                self.assertEqual(debate.normalize_answer(text, "q"), expected)

    @patch("debate.call_llm")
    def test_code_comments_survive(self, call):
        text = "Use:\n```python\n# base case\nif n == 0:\n    return 1\n```"
        self.assertEqual(debate.normalize_answer(text, "q"), text)
        call.assert_not_called()

    @patch("debate.call_llm")
    def test_long_answer_is_shortened_with_line_breaks_kept(self, call):
        call.return_value = "One.\n\nTwo. Three. Four. Five. Six. Seven. Eight."
        self.assertEqual(debate.normalize_answer("Word. " * 9, "q"), "One.\n\nTwo. Three. Four. Five. Six.")

    def test_numbered_lists_are_not_counted_as_sentences(self):
        text = "\n".join(f"{n}. item" for n in range(1, 9))
        self.assertEqual(debate.normalize_answer(text, "q"), text)


if __name__ == "__main__":
    unittest.main()
