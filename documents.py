"""Read an attached document and pick the passages that matter for a question."""
import io
import re
import zipfile
from pathlib import PurePath
from xml.etree import ElementTree

from pypdf import PdfReader

DOCUMENT_TYPES = (".pdf", ".docx", ".txt", ".md")
MAX_DOCUMENT_CHARS = 400_000
PASSAGE_CHARS = 1200
_WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _read_pdf(data):
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("This PDF is password protected. Remove the password and try again.")
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def _read_docx(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entry = archive.getinfo("word/document.xml")
        if entry.file_size > 50_000_000:
            raise ValueError("This Word document is too large.")
        root = ElementTree.fromstring(archive.read(entry))
    paragraphs = ("".join(t.text or "" for t in p.iter(f"{_WORD}t")) for p in root.iter(f"{_WORD}p"))
    return "\n\n".join(paragraphs)


def read_document(name, data):
    """Return {"name", "text"} for the bytes of a supported file, or raise ValueError."""
    name = PurePath(name.replace("\\", "/")).name
    suffix = PurePath(name).suffix.lower()
    if suffix not in DOCUMENT_TYPES:
        raise ValueError(f"Unsupported document type. Use one of: {', '.join(DOCUMENT_TYPES)}")
    try:
        if suffix == ".pdf":
            text = _read_pdf(data)
        elif suffix == ".docx":
            text = _read_docx(data)
        else:
            text = data.decode("utf-8-sig", errors="replace")
    except ValueError:
        raise
    except Exception as error:  # Parsers raise many different types for damaged files.
        raise ValueError(f"{name} could not be read. The file may be damaged.") from error

    text = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n").replace("\x00", "")).strip()
    if not text:
        raise ValueError(f"No text was found in {name}. Scanned pages are images and cannot be read.")
    if len(text) > MAX_DOCUMENT_CHARS:
        raise ValueError(f"{name} is too long (maximum {MAX_DOCUMENT_CHARS:,} characters of text).")
    return {"name": name, "text": text}


def split_passages(text, size=PASSAGE_CHARS):
    """Split at paragraph, line or sentence ends into passages of at most `size` characters."""
    passages = []
    while len(text) > size:
        # Take the last natural break in the second half of the window.
        breaks = [match.end() for match in re.finditer(r"\n+|[.!?]\s", text[:size])]
        cut = breaks[-1] if breaks and breaks[-1] > size // 2 else text.rfind(" ", 1, size)
        cut = cut if cut > 0 else size
        passages.append(text[:cut].strip())
        text = text[cut:]
    passages.append(text.strip())
    return [passage for passage in passages if passage]
