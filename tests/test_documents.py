import io
import unittest
import zipfile

from pypdf import PdfWriter

import documents
import rag


class ReadTests(unittest.TestCase):
    def test_text_and_word_files(self):
        self.assertEqual(documents.read_document("C:\\x\\a.md", "\ufeffHé  llo".encode())["text"], "Hé llo")
        self.assertEqual(documents.read_document("C:\\x\\a.md", b"x")["name"], "a.md")
        body = "".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in ("First", "Second"))
        xml = f'<w:document xmlns:w="{documents._WORD[1:-1]}"><w:body>{body}</w:body></w:document>'
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("word/document.xml", xml)
        self.assertEqual(documents.read_document("a.docx", buffer.getvalue())["text"], "First\n\nSecond")

    def test_pdf_without_text_is_explained(self):
        for password, expected in ((None, "Scanned"), ("secret", "password")):
            writer, buffer = PdfWriter(), io.BytesIO()
            writer.add_blank_page(100, 100)
            if password:
                writer.encrypt(password, algorithm="RC4-128")
            writer.write(buffer)
            with self.assertRaisesRegex(ValueError, expected):
                documents.read_document("a.pdf", buffer.getvalue())


class PassageTests(unittest.TestCase):
    def setUp(self):
        filler = "\n\n".join(f"Section {n}. " + "General remarks about the campus. " * 30 for n in range(20))
        self.document = {"name": "guide.txt", "text": f"{filler}\n\nThe library fine is 7 rupees per day.\n\n{filler}"}

    def test_splitting_keeps_everything_within_the_limit(self):
        for text in (self.document["text"], "x" * 5000):
            passages = documents.split_passages(text)
            self.assertLessEqual(max(map(len, passages)), documents.PASSAGE_CHARS)
            self.assertEqual("".join("".join(passages).split()), "".join(text.split()))

    def test_finds_the_passage_with_the_answer(self):
        found = rag.retrieve_from_document("How much is the library fine?", self.document, mode="keyword")
        self.assertLessEqual(len(found), 4)
        self.assertIn("7 rupees", " ".join(p["text"] for p in found))

    def test_general_request_uses_the_beginning(self):
        found = rag.retrieve_from_document("Summarize it", self.document, mode="keyword")
        self.assertEqual([p["position"] for p in found], [0, 1, 2, 3])
        self.assertEqual(found[0]["method"], "beginning of document")


if __name__ == "__main__":
    unittest.main()
