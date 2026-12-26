import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rag


class KeywordRetrievalTests(unittest.TestCase):
    def sources(self, query, **options):
        return [d["source"] for d in rag.retrieve(query, mode="keyword", **options)]

    def test_finds_the_matching_document(self):
        self.assertEqual(self.sources("What is recursion?"), ["recursion.txt"])
        self.assertEqual(self.sources("Why does binary search need sorted data?"), ["binary_search.txt"])
        self.assertEqual(self.sources("What are tokens?"), ["llm.txt"])

    def test_returns_nothing_when_nothing_is_relevant(self):
        for query in ("What is dynamic programming?", "Is time travel possible?", "what is it", ""):
            with self.subTest(query):
                self.assertEqual(self.sources(query), [])

    def test_missing_or_empty_folder_is_not_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.sources("recursion", docs_dir=Path(folder)), [])
            self.assertEqual(self.sources("recursion", docs_dir=Path(folder) / "missing"), [])


class EmbeddingRetrievalTests(unittest.TestCase):
    def test_weak_matches_are_dropped(self):
        with tempfile.TemporaryDirectory() as folder, patch("rag._embedding_model") as model:
            for name in "ab":
                Path(folder, f"{name}.txt").write_text(name)
            model.return_value.encode.return_value = [[1.0, 0.0], [0.1, 0.99], [0.9, 0.44]]
            found = rag.retrieve("q", k=2, mode="embedding", docs_dir=Path(folder))
        self.assertEqual([d["source"] for d in found], ["b.txt"])

    def test_missing_package_gives_install_command(self):
        rag._embedding_model.cache_clear()
        with patch.dict("sys.modules", {"sentence_transformers": None}):
            with self.assertRaisesRegex(RuntimeError, "requirements-embeddings.txt"):
                rag.retrieve("recursion", mode="embedding")


if __name__ == "__main__":
    unittest.main()
