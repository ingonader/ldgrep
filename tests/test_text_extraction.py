from pathlib import Path
import logging
import shutil
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import pytest

from ldgrep import text_extraction
from ldgrep.output import OCR_LOG_LEVEL

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def sample(name: str) -> Path:
    return DATA_DIR / name


def assert_text_contains(lines: list[str], text: str) -> None:
    assert text.casefold() in "\n".join(lines).casefold()


@pytest.mark.parametrize(
    "extractor",
    [
        text_extraction.extract_pdf_text_pypdf,
        text_extraction.extract_pdf_text_pymupdf,
        text_extraction.extract_pdf_text,
    ],
)
def test_pdf_extractors_include_page_markers_and_text(extractor) -> None:
    """Verify PDF extractors preserve page markers and extract sample text.

    Args:
        extractor: PDF extraction function under test.
    """
    lines = extractor(sample("moby-dick.pdf"))

    # Check that page boundaries and extracted content are both retained.
    assert lines[0] == "[PDF page 1]"
    assert any(line.startswith("[PDF page ") for line in lines)
    assert_text_contains(lines, "Call me Ishmael")


def test_pdf_extractor_falls_back_to_pypdf(monkeypatch) -> None:
    """Verify PDF extraction falls back to pypdf when PyMuPDF fails.

    Args:
        monkeypatch: Pytest fixture for replacing extractor functions.
    """
    expected = ["[PDF page 1]", "fallback text"]

    # Force the preferred engine to fail so the fallback path is exercised.
    def fail_pymupdf(path: Path) -> list[str]:
        raise RuntimeError("PyMuPDF could not read the document")

    monkeypatch.setattr(text_extraction, "extract_pdf_text_pymupdf", fail_pymupdf)
    monkeypatch.setattr(
        text_extraction, "extract_pdf_text_pypdf", lambda path: expected
    )

    assert text_extraction.extract_pdf_text(sample("moby-dick.pdf")) == expected


def test_pdf_ocr_uses_configured_threshold_and_language(monkeypatch) -> None:
    expected = ["[PDF page 1]", "searchable text"]
    ocr_calls: list[tuple[Path, int, str]] = []
    monkeypatch.setattr(
        text_extraction, "extract_pdf_text_pymupdf", lambda path: expected.copy()
    )

    def fake_ocr(path: Path, min_text: int, ocr_lang: str) -> list[str]:
        ocr_calls.append((path, min_text, ocr_lang))
        return ["recognized image text"]

    monkeypatch.setattr(text_extraction, "_extract_pdf_ocr", fake_ocr)

    assert text_extraction.extract_pdf_text(
        Path("sample.pdf"),
        use_ocr=True,
        ocr_min_text=42,
        ocr_lang="deu+eng",
    ) == [*expected, "recognized image text"]
    assert ocr_calls == [(Path("sample.pdf"), 42, "deu+eng")]


@pytest.mark.parametrize(
    ("page_text", "threshold", "expected_sources", "expected_decisions"),
    [
        (
            ["a", "bc"],
            4,
            ["PDF page 1", "PDF page 2"],
            [
                "PDF page 1 OCR decision: whole-page OCR (1 < threshold 4)",
                "PDF page 2 OCR decision: whole-page OCR (2 < threshold 4)",
            ],
        ),
        (
            ["ab", "cde"],
            3,
            ["PDF page 1", "PDF page 2, image 17"],
            [
                "PDF page 1 OCR decision: whole-page OCR (2 < threshold 3)",
                "PDF page 2 OCR decision: embedded-image OCR only "
                "(3 >= threshold 3)",
            ],
        ),
    ],
)
def test_pdf_ocr_decision_is_per_page(
    monkeypatch,
    capsys: pytest.CaptureFixture[str],
    page_text: list[str],
    threshold: int,
    expected_sources: list[str],
    expected_decisions: list[str],
) -> None:
    from ldgrep.ldgrep import configure_logging

    monkeypatch.setattr(logging.getLogger("ldgrep"), "level", logging.WARNING)

    class Page:
        def __init__(self, text: str, include_image: bool) -> None:
            self.text = text
            self.include_image = include_image

        def get_text(self, _kind: str) -> str:
            return self.text

        def get_images(self, full: bool) -> list[tuple[int]]:
            return [(17,)] if self.include_image else []

        def get_pixmap(self, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(tobytes=lambda _format: b"page image")

    class Document:
        def __init__(self, pages: list[Page]) -> None:
            self.pages = pages

        def __enter__(self) -> "Document":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def __iter__(self):
            return iter(self.pages)

        def extract_image(self, _xref: int) -> dict[str, bytes]:
            return {"image": b"embedded image"}

    pages = [Page(text, include_image=True) for text in page_text]
    monkeypatch.setitem(
        sys.modules,
        "pymupdf",
        SimpleNamespace(open=lambda _path: Document(pages), Matrix=lambda *_args: None),
    )
    monkeypatch.setattr(
        text_extraction,
        "extract_pdf_text_pymupdf",
        lambda _path: ["[PDF page 1]", *page_text],
    )
    ocr_sources: list[str] = []
    monkeypatch.setattr(
        text_extraction,
        "_ocr_image",
        lambda _image, source, _lang: ocr_sources.append(source) or [],
    )
    configure_logging("DEBUG")

    text_extraction.extract_pdf_text(
        Path("sample.pdf"), use_ocr=True, ocr_min_text=threshold
    )

    diagnostics = capsys.readouterr().err
    for page_number, text in enumerate(page_text, start=1):
        assert (
            f"PDF page {page_number}: extracted {len(text.strip())} text characters"
            in diagnostics
        )
    for decision in expected_decisions:
        assert decision in diagnostics
    assert ocr_sources == expected_sources


def test_ooxml_image_ocr_reads_only_embedded_image_files(
    monkeypatch, tmp_path: Path
) -> None:
    source = tmp_path / "document.docx"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("word/media/image1.png", b"image bytes")
        archive.writestr("word/document.xml", b"not an image")
        archive.writestr("custom/image2.png", b"not embedded media")

    calls: list[tuple[bytes, str, str]] = []

    def fake_ocr(image: bytes, source: str, ocr_lang: str) -> list[str]:
        calls.append((image, source, ocr_lang))
        return ["recognized text"]

    monkeypatch.setattr(text_extraction, "_ocr_image", fake_ocr)
    with zipfile.ZipFile(source) as archive:
        lines = text_extraction._extract_ooxml_images(
            archive, use_ocr=True, ocr_lang="deu"
        )

    assert lines == ["recognized text"]
    assert calls == [(b"image bytes", "word/media/image1.png", "deu")]


def test_ocr_image_invokes_tesseract(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    result = SimpleNamespace(stdout=b"recognized text\n")
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append((command, kwargs))
        return result

    monkeypatch.setattr(text_extraction.subprocess, "run", fake_run)
    caplog.set_level(logging.DEBUG, logger="ldgrep")

    assert text_extraction._ocr_image(b"image bytes", "image.png", lang="deu+eng") == [
        "[OCR: image.png]",
        "recognized text",
    ]
    assert calls == [
        (
            ["tesseract", "stdin", "stdout", "-l", "deu+eng"],
            {
                "input": b"image bytes",
                "capture_output": True,
                "check": True,
                "timeout": 120,
            },
        )
    ]
    assert "OCR completed for image.png: extracted 15 text characters" in caplog.text
    assert "recognized text" not in caplog.text


def test_ocr_log_level_includes_recognized_text(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        text_extraction.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(stdout=b"recognized text\n"),
    )
    caplog.set_level(OCR_LOG_LEVEL, logger="ldgrep")

    text_extraction._ocr_image(b"image bytes", "image.png", lang="eng")

    ocr_records = [
        record for record in caplog.records if record.levelno == OCR_LOG_LEVEL
    ]
    assert len(ocr_records) == 1
    assert ocr_records[0].levelname == "OCR"
    assert ocr_records[0].getMessage() == ("OCR text from image.png:\nrecognized text")


def test_extract_text_automatically_ocr_standalone_image(
    monkeypatch, tmp_path: Path
) -> None:
    image_path = tmp_path / "scan.PNG"
    image_path.write_bytes(b"image bytes")
    calls: list[tuple[bytes, str, str]] = []

    def fake_ocr(image: bytes, source: str, lang: str) -> list[str]:
        calls.append((image, source, lang))
        return ["recognized text"]

    monkeypatch.setattr(text_extraction, "_ocr_image", fake_ocr)

    assert text_extraction.extract_text(image_path, ocr_lang="deu") == [
        "recognized text"
    ]
    assert calls == [(b"image bytes", str(image_path), "deu")]


@pytest.mark.parametrize("suffix", [".md", ".markdown", ".qmd", ".rmd"])
def test_extract_text_ocr_markdown_inline_local_images(
    monkeypatch, tmp_path: Path, suffix: str
) -> None:
    markdown_path = tmp_path / f"notes{suffix}"
    assets_path = tmp_path / "assets"
    assets_path.mkdir()
    image_with_spaces = assets_path / "2022-05-03 16.48.19.jpg"
    image_with_spaces.write_bytes(b"image with spaces")
    image_path = tmp_path / "scan copy.PNG"
    image_path.write_bytes(b"image bytes")
    markdown_path.write_text(
        "Text before\n"
        "![photo](./assets/2022-05-03 16.48.19.jpg)\n"
        "![scan](scan%20copy.PNG)\n"
        "![remote](https://example.test/remote.png)\n"
        "![unsupported](diagram.svg)\n"
        "Text after\n",
        encoding="utf-8",
    )
    calls: list[tuple[bytes, str, str]] = []

    def fake_ocr(image: bytes, source: str, lang: str) -> list[str]:
        calls.append((image, source, lang))
        return ["recognized text"]

    monkeypatch.setattr(text_extraction, "_ocr_image", fake_ocr)

    assert text_extraction.extract_text(
        markdown_path, use_ocr=True, ocr_lang="deu"
    ) == [
        "Text before",
        "![photo](./assets/2022-05-03 16.48.19.jpg)",
        "![scan](scan%20copy.PNG)",
        "![remote](https://example.test/remote.png)",
        "![unsupported](diagram.svg)",
        "Text after",
        "recognized text",
        "recognized text",
    ]
    assert calls == [
        (b"image with spaces", str(image_with_spaces), "deu"),
        (b"image bytes", str(image_path), "deu"),
    ]


def test_extract_text_ocr_rmd_markdown_and_include_graphics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rmd_path = tmp_path / "report.Rmd"
    assets_path = tmp_path / "assets"
    assets_path.mkdir()
    markdown_image = assets_path / "markdown.png"
    r_image = assets_path / "r plot.jpg"
    knitr_image = assets_path / "knitr.webp"
    markdown_image.write_bytes(b"markdown image")
    r_image.write_bytes(b"r image")
    knitr_image.write_bytes(b"knitr image")
    rmd_path.write_text(
        "![Markdown](assets/markdown.png)\n"
        "```{r}\n"
        "include_graphics(path = 'assets/r plot.jpg')\n"
        "knitr::include_graphics(\"assets/knitr.webp\")\n"
        "include_graphics(\"assets/markdown.png\")\n"
        "```\n",
        encoding="utf-8",
    )
    calls: list[tuple[bytes, str, str]] = []

    def fake_ocr(image: bytes, source: str, lang: str) -> list[str]:
        calls.append((image, source, lang))
        return [Path(source).name]

    monkeypatch.setattr(text_extraction, "_ocr_image", fake_ocr)

    assert text_extraction.extract_text(
        rmd_path, use_ocr=True, ocr_lang="deu"
    ) == [
        "![Markdown](assets/markdown.png)",
        "```{r}",
        "include_graphics(path = 'assets/r plot.jpg')",
        "knitr::include_graphics(\"assets/knitr.webp\")",
        "include_graphics(\"assets/markdown.png\")",
        "```",
        "markdown.png",
        "r plot.jpg",
        "knitr.webp",
    ]
    assert calls == [
        (b"markdown image", str(markdown_image), "deu"),
        (b"r image", str(r_image), "deu"),
        (b"knitr image", str(knitr_image), "deu"),
    ]


@pytest.mark.parametrize("suffix", [".md", ".markdown", ".qmd", ".rmd"])
def test_extract_text_ocr_markdown_reference_and_html_images(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, suffix: str
) -> None:
    document = tmp_path / f"images{suffix}"
    assets = tmp_path / "assets"
    assets.mkdir()
    reference_image = assets / "reference image.png"
    html_image = assets / "html.jpg"
    reference_image.write_bytes(b"reference image")
    html_image.write_bytes(b"html image")
    document.write_text(
        "![full][diagram]\n"
        "![collapsed][]\n"
        "![shortcut]\n"
        "<img alt='chart' src='assets/html.jpg'>\n"
        "<IMG SRC=\"assets/reference%20image.png\" />\n"
        "\n"
        "[diagram]: <assets/reference image.png> \"Reference title\"\n"
        "[collapsed]: assets/reference%20image.png\n"
        "[shortcut]: assets/html.jpg\n",
        encoding="utf-8",
    )
    calls: list[tuple[bytes, str, str]] = []

    def fake_ocr(image: bytes, source: str, lang: str) -> list[str]:
        calls.append((image, source, lang))
        return [Path(source).name]

    monkeypatch.setattr(text_extraction, "_ocr_image", fake_ocr)

    assert text_extraction.extract_text(
        document, use_ocr=True, ocr_lang="deu"
    ) == [
        "![full][diagram]",
        "![collapsed][]",
        "![shortcut]",
        "<img alt='chart' src='assets/html.jpg'>",
        "<IMG SRC=\"assets/reference%20image.png\" />",
        "",
        "[diagram]: <assets/reference image.png> \"Reference title\"",
        "[collapsed]: assets/reference%20image.png",
        "[shortcut]: assets/html.jpg",
        "reference image.png",
        "html.jpg",
    ]
    assert calls == [
        (b"reference image", str(reference_image), "deu"),
        (b"html image", str(html_image), "deu"),
    ]


def test_extract_text_ocr_markdown_images_with_special_filenames(
    monkeypatch, tmp_path: Path
) -> None:
    filenames_and_destinations = [
        ("photo (1) [final].jpg", "photo (1) [final].jpg"),
        ("escaped (2).png", r"escaped \(2\).png"),
        ("angle [3].gif", "<angle [3].gif>"),
        ("with title.webp", '<with title.webp> "caption"'),
    ]
    image_links = []
    expected_calls = []
    for index, (filename, destination) in enumerate(filenames_and_destinations):
        image_path = tmp_path / filename
        image_path.write_bytes(filename.encode())
        image_links.append(f"![image {index}]({destination})")
        expected_calls.append((filename.encode(), str(image_path), "deu"))

    markdown_path = tmp_path / "notes.md"
    markdown_path.write_text("\n".join(image_links), encoding="utf-8")
    calls: list[tuple[bytes, str, str]] = []

    def fake_ocr(image: bytes, source: str, lang: str) -> list[str]:
        calls.append((image, source, lang))
        return [Path(source).name]

    monkeypatch.setattr(text_extraction, "_ocr_image", fake_ocr)

    assert text_extraction.extract_text(
        markdown_path, use_ocr=True, ocr_lang="deu"
    ) == [*image_links, *(filename for filename, _ in filenames_and_destinations)]
    assert calls == expected_calls


@pytest.mark.parametrize(
    ("filename", "expected_text"),
    [
        ("moby-dick.docx", "Call me Ishmael"),
        ("rime-of-the-ancient-mariner.docx", "Ancient Mariner"),
    ],
)
def test_docx_extracts_paragraph_text(filename: str, expected_text: str) -> None:
    """Verify DOCX extraction returns paragraphs from the sample documents.

    Args:
        filename: Name of the DOCX sample file.
        expected_text: Text expected in the extracted paragraphs.
    """
    lines = text_extraction.extract_docx_text(sample(filename))

    # The samples contain narrative text in paragraph form.
    assert lines
    assert_text_contains(lines, expected_text)


def test_rtf_extracts_structured_text_and_unicode(tmp_path: Path) -> None:
    source = tmp_path / "rich.rtf"
    source.write_bytes(
        br"{\rtf1\ansi\ansicpg1252 "
        br"{\header Header text\par}"
        br"{\footer Footer text\par}"
        br"Body \u8217?word \u-10179?\u-8704?\par"
        br"{\footnote Footnote text\par}"
        br"{\trowd\cellx1000 First\cell\cellx2000 Second\cell\row}"
        br"{\fonttbl{\f0 Times New Roman;}}"
        br"}"
    )

    extracted = text_extraction.extract_rtf_text(source)
    searchable = "\n".join(extracted)

    assert "Header text" in searchable
    assert "Footer text" in searchable
    assert "Body ’word 😀" in searchable
    assert "Footnote text" in searchable
    assert "First\tSecond" in searchable
    assert "Times New Roman" not in searchable


def test_rtf_ocr_processes_embedded_picture(monkeypatch, tmp_path: Path) -> None:
    source = tmp_path / "picture.rtf"
    source.write_bytes(
        br"{\rtf1 Text before{\pict\pngblip 89504e470d0a1a0a}Text after}"
    )
    calls: list[tuple[bytes, str, str]] = []

    def fake_ocr(image: bytes, image_source: str, language: str) -> list[str]:
        calls.append((image, image_source, language))
        return ["recognized image text"]

    monkeypatch.setattr(text_extraction, "_ocr_image", fake_ocr)

    assert text_extraction.extract_rtf_text(source) == ["Text beforeText after"]
    assert text_extraction.extract_rtf_text(
        source, use_ocr=True, ocr_lang="deu"
    ) == ["Text beforeText after", "recognized image text"]
    assert calls == [
        (b"\x89PNG\r\n\x1a\n", "RTF embedded image 1", "deu")
    ]


def test_rtf_decodes_multibyte_escaped_text(tmp_path: Path) -> None:
    source = tmp_path / "multibyte.rtf"
    source.write_bytes(br"{\rtf1\ansi\ansicpg932 \'82\'a0}")

    assert text_extraction.extract_rtf_text(source) == ["あ"]


def test_doc_extracts_text_when_antiword_is_installed() -> None:
    """Verify legacy DOC extraction when antiword is available."""
    if shutil.which("antiword") is None:
        # The extractor depends on this external system utility.
        pytest.skip("antiword is required to extract legacy .doc files")

    lines = text_extraction.extract_doc_text(sample("moby-dick.doc"))

    assert lines
    assert_text_contains(lines, "Call me Ishmael")


def test_pptx_extracts_slide_text() -> None:
    """Verify PPTX extraction includes slide markers and visible text."""
    lines = text_extraction.extract_pptx_text(sample("moby-dick.pptx"))

    # Slide markers make the extracted content traceable to its source slide.
    assert lines[0] == "[Slide 1]"
    assert_text_contains(lines, "Ishmael")


@pytest.mark.parametrize("filename", ["moby-dick.odt", "moby-dick.odp"])
def test_odf_extracts_text(filename: str) -> None:
    """Verify ODF extraction returns non-empty text from sample files.

    Args:
        filename: Name of the ODF sample file.
    """
    lines = text_extraction.extract_odf_text(sample(filename))

    # The two ODF samples differ in document type but should contain readable text.
    assert lines
    assert any(line.strip() for line in lines)


@pytest.mark.parametrize(
    ("extractor", "filename"),
    [
        (text_extraction.extract_xlsx_text, "rime-of-the-ancient-mariner.xlsx"),
        (text_extraction.extract_xls_text, "rime-of-the-ancient-mariner.xls"),
        (text_extraction.extract_ods_text, "rime-of-the-ancient-mariner.ods"),
    ],
)
def test_spreadsheet_extractors_include_sheet_names_and_text(
    extractor, filename: str
) -> None:
    """Verify spreadsheet extraction includes sheet names and cell content.

    Args:
        extractor: Spreadsheet extraction function under test.
        filename: Name of the spreadsheet sample file.
    """
    lines = extractor(sample(filename))

    # Each spreadsheet output row starts with a sheet name and uses the default delimiter.
    assert lines
    assert all("|" in line for line in lines)
    assert_text_contains(lines, "Mariner")


def test_spreadsheet_extractors_respect_custom_separator() -> None:
    """Verify spreadsheet extractors use a caller-provided separator."""
    for extractor, filename in [
        (text_extraction.extract_xlsx_text, "rime-of-the-ancient-mariner.xlsx"),
        (text_extraction.extract_xls_text, "rime-of-the-ancient-mariner.xls"),
        (text_extraction.extract_ods_text, "rime-of-the-ancient-mariner.ods"),
    ]:
        # Confirm the requested delimiter is applied to every emitted row.
        lines = extractor(sample(filename), separator="::")

        assert lines
        assert all("::" in line for line in lines)


def test_legacy_ppt_converts_to_pptx_and_extracts(monkeypatch, tmp_path: Path) -> None:
    """Verify legacy PPT conversion passes the converted file to extraction.

    Args:
        monkeypatch: Pytest fixture for replacing subprocess and extraction.
        tmp_path: Temporary directory fixture for the source presentation.
    """
    source = tmp_path / "presentation.ppt"
    source.touch()
    extracted_file: Path | None = None

    # Simulate LibreOffice creating the converted file without invoking it.
    def fake_run(command, **kwargs):
        nonlocal extracted_file
        output_dir = Path(command[command.index("--outdir") + 1])
        extracted_file = output_dir / "presentation.pptx"
        extracted_file.touch()
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    def fake_extract_pptx(path: Path) -> list[str]:
        assert path == extracted_file
        return ["[Slide 1]", "converted slide"]

    monkeypatch.setattr(text_extraction.subprocess, "run", fake_run)
    monkeypatch.setattr(text_extraction, "extract_pptx_text", fake_extract_pptx)

    # Extraction should receive the temporary PPTX and return its text.
    assert text_extraction.extract_ppt_text(source) == [
        "[Slide 1]",
        "converted slide",
    ]


@pytest.mark.parametrize(
    ("filename", "expected_text"),
    [
        ("moby-dick.txt", "Call me Ishmael"),
        ("moby-dick.md", "Call me Ishmael"),
        ("moby-dick.docx", "Call me Ishmael"),
        ("moby-dick.pdf", "Call me Ishmael"),
        ("moby-dick.odt", "Ishmael"),
        ("moby-dick.odp", None),
        ("moby-dick.pptx", "Ishmael"),
        ("rime-of-the-ancient-mariner.xlsx", "Mariner"),
        ("rime-of-the-ancient-mariner.xls", "Mariner"),
        ("rime-of-the-ancient-mariner.ods", "Mariner"),
    ],
)
def test_extract_text_dispatches_supported_data_files(
    filename: str, expected_text: str | None
) -> None:
    """Verify extension-based dispatch for the supplied supported files.

    Args:
        filename: Name of a sample file to dispatch.
        expected_text: Optional text expected in the extracted result.
    """
    lines = text_extraction.extract_text(sample(filename))

    # A missing expected phrase is intentional for the presentation sample.
    assert lines
    if expected_text is not None:
        assert_text_contains(lines, expected_text)


def test_extract_text_replaces_invalid_utf8(tmp_path: Path) -> None:
    """Verify plain-text extraction replaces invalid UTF-8 bytes.

    Args:
        tmp_path: Temporary directory fixture for the test file.
    """
    path = tmp_path / "invalid.bin"
    path.write_bytes(b"first line\ninvalid: \xff")

    # Invalid bytes should be replaced instead of preventing text extraction.
    assert text_extraction.extract_text(path) == [
        "first line",
        "invalid: \N{REPLACEMENT CHARACTER}",
    ]


def test_extract_text_matches_extension_case_insensitively(tmp_path: Path) -> None:
    """Verify plain-text dispatch accepts uppercase file extensions.

    Args:
        tmp_path: Temporary directory fixture for the test file.
    """
    path = tmp_path / "sample.TXT"
    path.write_text("plain text", encoding="utf-8")

    # Uppercase suffixes should use the same plain-text path as lowercase ones.
    assert text_extraction.extract_text(path) == ["plain text"]


@pytest.mark.parametrize(
    "suffix",
    [
        ".markdown",
        ".qmd",
        ".Rmd",
        ".mdx",
        ".rst",
        ".adoc",
        ".asciidoc",
        ".org",
        ".textile",
        ".wiki",
        ".tex",
        ".bib",
        ".typ",
        ".ipynb",
        ".eml",
        ".vtt",
        ".srt",
        ".ics",
        ".djot",
        ".mediawiki",
        ".creole",
        ".dokuwiki",
        ".muse",
        ".t2t",
        ".opml",
        ".jats",
        ".docbook",
    ],
)
def test_added_plain_text_extensions_use_text_dispatch(
    tmp_path: Path, suffix: str
) -> None:
    path = tmp_path / f"sample{suffix}"
    path.write_text("plain text", encoding="utf-8")

    assert text_extraction.extract_text(path, use_ocr=True) == ["plain text"]


def test_extract_text_dispatches_rtf(tmp_path: Path) -> None:
    source = tmp_path / "sample.rtf"
    source.write_bytes(br"{\rtf1 RTF dispatch works}")

    assert text_extraction.extract_text(source) == ["RTF dispatch works"]


@pytest.mark.parametrize(
    ("suffix", "extractor_name"),
    [
        (".pdf", "extract_pdf_text"),
        (".doc", "extract_doc_text"),
        (".docx", "extract_docx_text"),
        (".rtf", "extract_rtf_text"),
        (".ppt", "extract_ppt_text"),
        (".pptx", "extract_pptx_text"),
        (".xls", "extract_xls_text"),
        (".xlsx", "extract_xlsx_text"),
        (".odt", "extract_odf_text"),
        (".odp", "extract_odf_text"),
        (".ods", "extract_ods_text"),
    ],
)
def test_extract_text_passes_ocr_to_supported_formats(
    monkeypatch, suffix: str, extractor_name: str
) -> None:
    calls: list[dict[str, object]] = []

    def fake_extractor(path: Path, **kwargs: object) -> list[str]:
        calls.append(kwargs)
        return ["recognized text"]

    monkeypatch.setattr(text_extraction, extractor_name, fake_extractor)

    result = text_extraction.extract_text(
        Path(f"sample{suffix}"),
        use_ocr=True,
        ocr_min_text=42,
        ocr_lang="deu+eng",
    )

    assert result == ["recognized text"]
    expected = {"use_ocr": True, "ocr_lang": "deu+eng"}
    if suffix == ".pdf":
        expected["ocr_min_text"] = 42
    assert calls == [expected]


@pytest.mark.parametrize(
    ("extractor", "module_name", "message"),
    [
        (text_extraction.extract_pdf_text_pypdf, "pypdf", "pypdf"),
        (text_extraction.extract_pdf_text_pymupdf, "pymupdf", "pymupdf"),
        (text_extraction.extract_docx_text, "docx", "python-docx"),
        (text_extraction.extract_pptx_text, "pptx", "python-pptx"),
        (text_extraction.extract_xlsx_text, "openpyxl", "openpyxl"),
        (text_extraction.extract_xls_text, "xlrd", "xlrd"),
        (text_extraction.extract_ods_text, "odf.opendocument", "odfpy"),
    ],
)
def test_extractors_report_missing_optional_dependencies(
    extractor, module_name: str, message: str, monkeypatch
) -> None:
    """Verify optional-format dependencies produce actionable errors."""
    monkeypatch.setitem(sys.modules, module_name, None)

    with pytest.raises(RuntimeError, match=message):
        extractor(Path("sample"))


def test_pdf_extractors_handle_empty_pages(monkeypatch) -> None:
    """Verify pages with no extractable text still get page markers."""
    import types

    page = SimpleNamespace(
        extract_text=lambda: None,
        get=lambda key, default=None: default,
    )
    reader = SimpleNamespace(
        pages=[page],
        get_fields=lambda: {},
        metadata={},
        trailer={"/Root": {}},
        outline=[],
    )
    monkeypatch.setitem(
        sys.modules,
        "pypdf",
        types.SimpleNamespace(PdfReader=lambda path: reader),
    )

    assert text_extraction.extract_pdf_text_pypdf(Path("sample")) == ["[PDF page 1]"]


def test_pdf_extracts_annotations_forms_metadata_and_bookmarks(tmp_path: Path) -> None:
    """Verify both PDF engines return annotations, fields, properties, and outlines."""
    import pymupdf

    source = tmp_path / "rich.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "PDF body text")
    annotation = page.add_text_annot((72, 100), "Annotation body")
    annotation.set_info(
        title="Review title",
        subject="Review subject",
        content="Annotation body",
    )

    widget = pymupdf.Widget()
    widget.field_name = "customer"
    widget.field_label = "Customer"
    widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
    widget.field_value = "Ahab"
    widget.rect = pymupdf.Rect(72, 140, 220, 165)
    page.add_widget(widget)
    widget.update()

    document.set_metadata(
        {
            "title": "PDF title",
            "subject": "PDF subject",
            "keywords": "alpha, beta",
        }
    )
    document.set_xml_metadata("""<x:xmpmeta xmlns:x="adobe:ns:meta/">
          <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
            <rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/">
              <dc:description><rdf:Alt><rdf:li xml:lang="x-default">
                PDF description
              </rdf:li></rdf:Alt></dc:description>
            </rdf:Description>
          </rdf:RDF>
        </x:xmpmeta>""")
    document.set_toc([[1, "Chapter bookmark", 1]])
    document.save(source)
    document.close()

    for extractor in (
        text_extraction.extract_pdf_text_pymupdf,
        text_extraction.extract_pdf_text_pypdf,
    ):
        extracted = "\n".join(extractor(source))
        for expected in [
            "Annotation body",
            "Customer: Ahab",
            "Title: PDF title",
            "Subject: PDF subject",
            "Keywords: alpha, beta",
            "Description: PDF description",
            "Chapter bookmark",
        ]:
            assert expected in extracted


def test_pymupdf_extracts_page_text(monkeypatch) -> None:
    """Verify PyMuPDF page text is split into lines and the document is closed."""
    import types

    class Document:
        closed = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def __iter__(self):
            return iter([SimpleNamespace(get_text=lambda mode: "one\ntwo\n")])

    doc = Document()
    monkeypatch.setitem(
        sys.modules, "pymupdf", types.SimpleNamespace(open=lambda path: doc)
    )

    assert text_extraction.extract_pdf_text_pymupdf(Path("sample")) == [
        "[PDF page 1]",
        "one",
        "two",
    ]
    assert doc.closed


def test_extract_doc_text_returns_lines_and_reports_failures(
    monkeypatch, tmp_path: Path
) -> None:
    """Verify antiword success, missing executable, and conversion errors."""
    monkeypatch.setattr(text_extraction.shutil, "which", lambda name: None)
    source = tmp_path / "sample.doc"
    source.touch()
    monkeypatch.setattr(
        text_extraction.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="first\nsecond\n"),
    )
    assert text_extraction.extract_doc_text(source) == ["first", "second"]

    monkeypatch.setattr(
        text_extraction.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError()),
    )
    with pytest.raises(RuntimeError, match="antiword"):
        text_extraction.extract_doc_text(source)

    monkeypatch.setattr(
        text_extraction.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            subprocess.CalledProcessError(1, "antiword", stderr="bad document\n")
        ),
    )
    with pytest.raises(RuntimeError, match="bad document"):
        text_extraction.extract_doc_text(source)


def test_docx_preserves_empty_paragraphs_and_line_breaks(
    monkeypatch, tmp_path: Path
) -> None:
    """Verify DOCX extraction preserves empty paragraphs and split lines."""
    import types

    monkeypatch.setitem(
        sys.modules,
        "docx",
        types.SimpleNamespace(Document=lambda path: None),
    )
    source = tmp_path / "sample.docx"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr(
            "word/document.xml",
            b"""<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
              <w:body>
                <w:p><w:r><w:t>first</w:t><w:br/><w:t>second</w:t></w:r></w:p>
                <w:p/>
              </w:body>
            </w:document>""",
        )

    assert text_extraction.extract_docx_text(source) == [
        "first",
        "second",
        "",
    ]


def test_docx_extracts_tables_notes_comments_links_and_metadata(
    monkeypatch, tmp_path: Path
) -> None:
    """Verify DOCX rich content and core properties are searchable."""
    import types

    monkeypatch.setitem(
        sys.modules, "docx", types.SimpleNamespace(Document=lambda path: None)
    )
    source = tmp_path / "rich.docx"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr(
            "word/document.xml",
            b"""<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
              <w:body>
                <w:p><w:r><w:t>Body</w:t></w:r><w:r><w:drawing><w:txbxContent>
                  <w:p><w:r><w:t>Text box</w:t></w:r></w:p>
                </w:txbxContent></w:drawing></w:r></w:p>
                <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Table cell</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
                <w:p><w:hyperlink r:id="rId1"><w:r><w:t>Link label</w:t></w:r></w:hyperlink></w:p>
              </w:body>
            </w:document>""",
        )
        for part, text in [
            ("header1.xml", "Header text"),
            ("footer1.xml", "Footer text"),
            ("footnotes.xml", "Footnote text"),
            ("endnotes.xml", "Endnote text"),
            ("comments.xml", "Comment text"),
        ]:
            archive.writestr(
                f"word/{part}",
                f"""<w:root xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
                  <w:p><w:r><w:t>{text}</w:t></w:r></w:p>
                </w:root>""",
            )
        archive.writestr(
            "word/_rels/document.xml.rels",
            b"""<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
              <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink"
                Target="https://example.test/word" TargetMode="External"/>
            </Relationships>""",
        )
        archive.writestr(
            "docProps/core.xml",
            b"""<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
                xmlns:dc="http://purl.org/dc/elements/1.1/">
              <dc:title>Word title</dc:title><dc:subject>Word subject</dc:subject>
              <cp:keywords>word, search</cp:keywords><dc:description>Word description</dc:description>
            </cp:coreProperties>""",
        )

    extracted = "\n".join(text_extraction.extract_docx_text(source))
    for expected in [
        "Body",
        "Text box",
        "Table cell",
        "Header text",
        "Footer text",
        "Footnote text",
        "Endnote text",
        "Comment text",
        "Hyperlink: https://example.test/word",
        "Title: Word title",
        "Subject: Word subject",
        "Keywords: word, search",
        "Description: Word description",
    ]:
        assert expected in extracted


def test_pptx_extracts_shapes_tables_groups_and_notes(
    monkeypatch, tmp_path: Path
) -> None:
    """Verify recursive slide content and optional speaker notes are included."""
    import types

    def shape(
        *,
        text=(),
        rows=(),
        children=(),
        shape_type=1,
    ):
        return SimpleNamespace(
            has_text_frame=True,
            text_frame=SimpleNamespace(
                paragraphs=[SimpleNamespace(text=value) for value in text]
            ),
            has_table=bool(rows),
            table=SimpleNamespace(
                rows=[
                    SimpleNamespace(
                        cells=[SimpleNamespace(text=value) for value in row]
                    )
                    for row in rows
                ]
            ),
            shape_type=shape_type,
            shapes=children,
        )

    slide = SimpleNamespace(
        shapes=[
            shape(text=[" Title ", " "]),
            shape(rows=[[" A ", "B"], ["", ""]]),
            shape(shape_type=6, children=[shape(text=["nested"])]),
        ],
        has_notes_slide=True,
        notes_slide=SimpleNamespace(
            notes_text_frame=SimpleNamespace(text=" note one\nnote two ")
        ),
    )
    empty_notes = SimpleNamespace(
        shapes=[],
        has_notes_slide=True,
        notes_slide=SimpleNamespace(notes_text_frame=None),
    )
    monkeypatch.setitem(
        sys.modules,
        "pptx",
        types.SimpleNamespace(
            Presentation=lambda path: SimpleNamespace(slides=[slide, empty_notes])
        ),
    )
    source = tmp_path / "sample.pptx"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr(
            "ppt/comments/comment1.xml",
            b"""<p:cmLst xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
              <p:cm><p:text><a:p><a:r><a:t>Slide comment</a:t></a:r></a:p></p:text></p:cm>
            </p:cmLst>""",
        )
        archive.writestr(
            "ppt/slides/_rels/slide1.xml.rels",
            b"""<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
              <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink"
                Target="https://example.test/slide" TargetMode="External"/>
            </Relationships>""",
        )
        archive.writestr(
            "docProps/core.xml",
            b"""<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
                xmlns:dc="http://purl.org/dc/elements/1.1/">
              <dc:title>Slide deck title</dc:title>
            </cp:coreProperties>""",
        )

    assert text_extraction.extract_pptx_text(source) == [
        "[Slide 1]",
        "Title",
        "A | B",
        "nested",
        "[Speaker Notes - Slide 1]",
        "note one",
        "note two",
        "[Slide 2]",
        "Comment: Slide comment",
        "Hyperlink: https://example.test/slide",
        "Title: Slide deck title",
    ]


@pytest.mark.parametrize(
    ("run_error", "result", "message"),
    [
        (FileNotFoundError(), None, "LibreOffice"),
        (subprocess.TimeoutExpired("libreoffice", 120), None, "timed out"),
        (
            None,
            SimpleNamespace(returncode=1, stderr="conversion failed", stdout=""),
            "conversion failed",
        ),
        (
            None,
            SimpleNamespace(returncode=0, stderr="", stdout="no file"),
            "no file",
        ),
    ],
)
def test_legacy_ppt_reports_conversion_failures(
    monkeypatch, tmp_path: Path, run_error, result, message: str
) -> None:
    """Verify missing tools, timeouts, and unsuccessful conversions are reported."""
    source = tmp_path / "presentation.ppt"
    source.touch()

    def fake_run(command, **kwargs):
        if run_error is not None:
            raise run_error
        return result

    monkeypatch.setattr(text_extraction.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match=message):
        text_extraction.extract_ppt_text(source)


def test_odf_reports_missing_content_and_preserves_inline_spacing(
    tmp_path: Path,
) -> None:
    """Verify ODF archive errors and paragraph spacing/break serialization."""
    missing_content = tmp_path / "missing.odt"
    with zipfile.ZipFile(missing_content, "w") as archive:
        archive.writestr("mimetype", "application/vnd.oasis.opendocument.text")
    with pytest.raises(RuntimeError, match="content.xml"):
        text_extraction.extract_odf_text(missing_content)

    document = tmp_path / "content.odt"
    content = b"""<office:document-content
        xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
        xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
      <office:body><office:text>
        <text:h> Heading </text:h>
        <text:p>left<text:s text:c="2"/>middle<text:tab/>right<text:line-break/>next<text:span>nested</text:span> tail</text:p>
        <text:p><text:line-break/></text:p>
        <text:p/>
      </office:text></office:body>
    </office:document-content>"""
    with zipfile.ZipFile(document, "w") as archive:
        archive.writestr("content.xml", content)

    assert text_extraction.extract_odf_text(document) == [
        " Heading ",
        "left  middle\tright",
        "nextnested tail",
        "",
        "",
    ]


def test_odf_extracts_nested_content_links_and_metadata(tmp_path: Path) -> None:
    """Verify ODF tables, frames, notes, comments, links, and metadata."""
    document = tmp_path / "rich-content.odt"
    content = b"""<office:document-content
        xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
        xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
        xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
        xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
        xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0"
        xmlns:xlink="http://www.w3.org/1999/xlink">
      <office:body><office:text>
        <table:table><table:table-row><table:table-cell>
          <text:p>Table cell text</text:p>
        </table:table-cell></table:table-row></table:table>
        <draw:frame><draw:text-box><text:p>Frame text</text:p></draw:text-box></draw:frame>
        <text:p>Link <text:a xlink:href="https://example.test/doc">target</text:a></text:p>
        <text:p>Footnote <text:note><text:note-citation>1</text:note-citation>
          <text:note-body><text:p>Footnote body</text:p></text:note-body>
        </text:note></text:p>
        <text:p>Endnote <text:note text:note-class="endnote">
          <text:note-citation>2</text:note-citation>
          <text:note-body><text:p>Endnote body</text:p></text:note-body>
        </text:note></text:p>
        <office:annotation><text:p>Comment text</text:p></office:annotation>
        <presentation:notes><draw:frame><draw:text-box>
          <text:p>Speaker note text</text:p>
        </draw:text-box></draw:frame></presentation:notes>
      </office:text></office:body>
    </office:document-content>"""
    metadata = b"""<office:document-meta
        xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
        xmlns:meta="urn:oasis:names:tc:opendocument:xmlns:meta:1.0"
        xmlns:dc="http://purl.org/dc/elements/1.1/">
      <office:meta>
        <dc:title>Document title</dc:title>
        <dc:subject>Document subject</dc:subject>
        <meta:keyword>alpha</meta:keyword><meta:keyword>beta</meta:keyword>
        <dc:description>Document description</dc:description>
      </office:meta>
    </office:document-meta>"""
    with zipfile.ZipFile(document, "w") as archive:
        archive.writestr("content.xml", content)
        archive.writestr("meta.xml", metadata)

    lines = text_extraction.extract_odf_text(document)
    extracted = "\n".join(lines)

    for expected in [
        "Table cell text",
        "Frame text",
        "Link target (https://example.test/doc)",
        "Footnote body",
        "Endnote body",
        "Comment text",
        "Speaker note text",
        "Title: Document title",
        "Subject: Document subject",
        "Keywords: alpha, beta",
        "Description: Document description",
    ]:
        assert expected in extracted
    assert lines.count("Footnote body") == 1
    assert lines.count("Endnote body") == 1


def test_xlsx_extracts_extra_text_and_closes_workbook(
    monkeypatch, tmp_path: Path
) -> None:
    """Verify cell values, drawing text, comments, links, metadata, and cleanup."""
    import types

    class Sheet:
        title = "Data"

        def iter_rows(self, *, values_only):
            assert values_only
            yield (None, 3, False)

    workbook = SimpleNamespace(
        worksheets=[Sheet()],
        close=lambda: setattr(workbook, "closed", True),
        closed=False,
    )
    monkeypatch.setitem(
        sys.modules,
        "openpyxl",
        types.SimpleNamespace(
            load_workbook=lambda **kwargs: (
                setattr(workbook, "options", kwargs) or workbook
            )
        ),
    )

    source = tmp_path / "sample.xlsx"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr(
            "xl/drawings/drawing1.xml",
            b"""<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
                xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
              <xdr:sp><xdr:txBody><a:p><a:r><a:t>Text box</a:t></a:r></a:p></xdr:txBody></xdr:sp>
            </xdr:wsDr>""",
        )
        archive.writestr(
            "xl/comments1.xml",
            b"""<comments xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
              <commentList><comment ref="A1" authorId="0"><text><r><t>Cell comment</t></r></text></comment></commentList>
            </comments>""",
        )
        archive.writestr(
            "xl/worksheets/_rels/sheet1.xml.rels",
            b"""<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
              <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink"
                Target="https://example.test/cell" TargetMode="External"/>
            </Relationships>""",
        )
        archive.writestr(
            "docProps/core.xml",
            b"""<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
                xmlns:dc="http://purl.org/dc/elements/1.1/">
              <dc:title>Workbook title</dc:title>
            </cp:coreProperties>""",
        )

    assert text_extraction.extract_xlsx_text(source, separator="::") == [
        "Data::::3::False",
        "Text box",
        "Comment: Cell comment",
        "Hyperlink: https://example.test/cell",
        "Title: Workbook title",
    ]
    assert workbook.closed
    assert workbook.options == {
        "filename": str(source),
        "read_only": True,
        "data_only": True,
    }


def test_xlsx_closes_workbook_when_reading_fails(monkeypatch) -> None:
    """Verify a workbook is closed even when worksheet iteration raises."""
    import types

    class Sheet:
        title = "Data"

        def iter_rows(self, *, values_only):
            raise ValueError("invalid sheet")

    workbook = SimpleNamespace(
        worksheets=[Sheet()],
        closed=False,
    )
    workbook.close = lambda: setattr(workbook, "closed", True)
    monkeypatch.setitem(
        sys.modules,
        "openpyxl",
        types.SimpleNamespace(load_workbook=lambda **kwargs: workbook),
    )

    with pytest.raises(ValueError, match="invalid sheet"):
        text_extraction.extract_xlsx_text(Path("sample"))
    assert workbook.closed


def test_xls_normalizes_cell_types_and_unknown_errors(monkeypatch) -> None:
    """Verify XLS blanks, dates, booleans, errors, and ordinary values."""
    import types
    from datetime import datetime

    monkeypatch.setattr(text_extraction.shutil, "which", lambda name: None)
    cells = [
        SimpleNamespace(ctype=0, value=""),
        SimpleNamespace(ctype=6, value=""),
        SimpleNamespace(ctype=3, value=2.5),
        SimpleNamespace(ctype=4, value=1),
        SimpleNamespace(ctype=5, value=7),
        SimpleNamespace(ctype=5, value=99),
        SimpleNamespace(ctype=1, value="text"),
    ]
    sheet = SimpleNamespace(
        name="Data",
        nrows=1,
        ncols=len(cells),
        cell=lambda row, col: cells[col],
        hyperlink_map={
            (0, 0): SimpleNamespace(url_or_path="https://example.test/legacy")
        },
        cell_note_map={(0, 0): SimpleNamespace(text="Legacy comment")},
    )
    workbook = SimpleNamespace(sheets=lambda: [sheet], datemode=0)
    fake_xlrd = types.SimpleNamespace(
        XL_CELL_EMPTY=0,
        XL_CELL_BLANK=6,
        XL_CELL_DATE=3,
        XL_CELL_BOOLEAN=4,
        XL_CELL_ERROR=5,
        error_text_from_code={7: "#DIV/0!"},
        open_workbook=lambda **kwargs: workbook,
        xldate_as_datetime=lambda value, datemode: datetime(2024, 1, 2),
    )
    monkeypatch.setitem(sys.modules, "xlrd", fake_xlrd)

    assert text_extraction.extract_xls_text(Path("sample"), separator=";") == [
        "Data;;;2024-01-02T00:00:00;true;#DIV/0!;99;text",
        "Hyperlink: https://example.test/legacy",
        "Comment: Legacy comment",
    ]


def test_ods_extracts_typed_values_inline_text_and_repeated_cells(
    monkeypatch, tmp_path: Path
) -> None:
    """Verify ODS text serialization and typed-cell fallbacks."""
    import types
    from odf.table import CoveredTableCell, Table, TableCell, TableRow
    from odf.text import A, LineBreak, P, S, Span, Tab

    row = TableRow()

    visible = TableCell()
    paragraph = P(text="visible")
    paragraph.addElement(S(c=2))
    paragraph.addElement(Span(text="nested"))
    paragraph.addElement(Tab())
    paragraph.addElement(A(href="https://example.test/sheet", text="linked"))
    paragraph.addElement(LineBreak())
    paragraph.addText("last")
    visible.addElement(paragraph)
    row.addElement(visible)

    for attributes in [
        {"valuetype": "string", "stringvalue": "str"},
        {"valuetype": "float", "value": "1.5"},
        {"valuetype": "currency", "value": "2"},
        {"valuetype": "percentage", "value": "0.5"},
        {"valuetype": "boolean", "booleanvalue": "true"},
        {"valuetype": "date", "datevalue": "2024-01-02"},
        {"valuetype": "time", "timevalue": "PT1H"},
        {"valuetype": "unknown", "value": "fallback"},
        {"valuetype": "unknown", "datevalue": "fallback date"},
        {"valuetype": "unknown"},
    ]:
        row.addElement(TableCell(**attributes))

    row.addElement(CoveredTableCell())
    row.addElement(TableCell(numbercolumnsrepeated="2"))
    row.childNodes.extend(
        [
            SimpleNamespace(nodeType=3, ELEMENT_NODE=1),
            SimpleNamespace(nodeType=1, ELEMENT_NODE=1, qname=("unknown", "node")),
        ]
    )
    table = SimpleNamespace(
        getAttribute=lambda name: "Data",
        getElementsByType=lambda element_type: (
            [row] if element_type is TableRow else []
        ),
    )
    document = SimpleNamespace(
        spreadsheet=SimpleNamespace(getElementsByType=lambda element_type: [table])
    )
    monkeypatch.setitem(
        sys.modules["odf.opendocument"].__dict__,
        "load",
        lambda path: document,
    )

    source = tmp_path / "sample.ods"
    content = b"""<office:document-content
        xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
        xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
        xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0">
      <office:body><office:spreadsheet>
        <draw:frame><draw:text-box><text:p>Floating text box</text:p></draw:text-box></draw:frame>
      </office:spreadsheet></office:body>
    </office:document-content>"""
    metadata = b"""<office:document-meta
        xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
        xmlns:dc="http://purl.org/dc/elements/1.1/">
      <office:meta><dc:title>Sheet title</dc:title></office:meta>
    </office:document-meta>"""
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("content.xml", content)
        archive.writestr("meta.xml", metadata)

    assert text_extraction.extract_ods_text(source, separator=";") == [
        "Data;visible  nested\tlinked (https://example.test/sheet)\nlast;str;1.5;2;0.5;true;2024-01-02;PT1H;fallback;fallback date;;;;",
        "Floating text box",
        "Title: Sheet title",
    ]


@pytest.mark.parametrize(
    ("suffix", "extractor_name"),
    [(".doc", "extract_doc_text"), (".ppt", "extract_ppt_text")],
)
def test_extract_text_dispatches_legacy_office_formats(
    monkeypatch, suffix: str, extractor_name: str
) -> None:
    """Verify legacy office extensions use their dedicated extractors."""
    expected = [f"handled {suffix}"]
    monkeypatch.setattr(text_extraction, extractor_name, lambda path: expected)

    assert text_extraction.extract_text(Path(f"legacy{suffix}")) == expected
