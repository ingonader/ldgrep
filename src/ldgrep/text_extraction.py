from contextlib import contextmanager
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
import logging
from pathlib import Path
import re
import shutil
import subprocess
import string
import tempfile
from urllib.parse import unquote, urlsplit
import zipfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser

from .file_discovery import SUPPORTED_IMAGE_EXTENSIONS
from .output import OCR_LOG_LEVEL, capture_pymupdf_diagnostics

OOXML_WORD_NAMESPACE = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
OOXML_DRAWING_NAMESPACE = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
OOXML_PACKAGE_REL_NAMESPACE = (
    "{http://schemas.openxmlformats.org/package/2006/relationships}"
)
OOXML_CORE_NAMESPACE = "{http://schemas.openxmlformats.org/package/2006/metadata/core-properties}"
OOXML_DC_NAMESPACE = "{http://purl.org/dc/elements/1.1/}"

ODF_TEXT_NAMESPACE = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
ODF_TABLE_NAMESPACE = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
ODF_XLINK_NAMESPACE = "{http://www.w3.org/1999/xlink}"
ODF_DC_NAMESPACE = "{http://purl.org/dc/elements/1.1/}"
ODF_META_NAMESPACE = "{urn:oasis:names:tc:opendocument:xmlns:meta:1.0}"
ODF_PARAGRAPH_TAGS = {f"{ODF_TEXT_NAMESPACE}p", f"{ODF_TEXT_NAMESPACE}h"}

logger = logging.getLogger("ldgrep")


@dataclass
class OcrActivity:
    """Track OCR attempts made while extracting one source file."""

    source: str | None = None
    attempts: int = 0


_current_ocr_activity: ContextVar[OcrActivity | None] = ContextVar(
    "ldgrep_ocr_activity", default=None
)


@contextmanager
def track_ocr_activity(source: str | None = None) -> Iterator[OcrActivity]:
    """Track OCR attempts for the duration of one extraction.

    Args:
        source: Optional file identity to include in OCR debug messages.

    Yields:
        The activity counter updated by OCR attempts within the context.
    """
    activity = OcrActivity(source=source)
    token = _current_ocr_activity.set(activity)
    try:
        yield activity
    finally:
        _current_ocr_activity.reset(token)


def _debug_ocr(message: str, *args: object) -> None:
    """Log an OCR diagnostic with the active file identity when available.

    Args:
        message: Logging format string for the diagnostic.
        *args: Values interpolated into the format string.
    """
    activity = _current_ocr_activity.get()
    if activity is not None and activity.source is not None:
        logger.debug("%s: " + message, activity.source, *args)
    else:
        logger.debug(message, *args)


def _ocr_image(image: bytes, source: str, lang: str) -> list[str]:
    """Recognize text in one image using the Tesseract command-line program.

    Args:
        image: Encoded image data to recognize.
        source: Description of the image, included in the output marker and
            error messages.
        lang: Tesseract language code or `+`-separated language codes.

    Returns:
        OCR text split into lines, preceded by a source marker. Returns an
        empty list when no text is recognized.

    Raises:
        RuntimeError: If Tesseract is unavailable, times out, or cannot
            process the image.
    """
    activity = _current_ocr_activity.get()
    if activity is not None:
        activity.attempts += 1
    _debug_ocr("OCR attempted for %s", source)

    try:
        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", lang],
            input=image,
            capture_output=True,
            check=True,
            timeout=120,
        )
    except FileNotFoundError as exc:
        _debug_ocr("OCR unavailable for %s: Tesseract is not installed", source)
        raise RuntimeError(
            "OCR requires Tesseract; install the tesseract-ocr system package."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        _debug_ocr("OCR unavailable for %s: timed out", source)
        raise RuntimeError(f"OCR timed out while processing {source}.") from exc
    except subprocess.CalledProcessError as exc:
        details = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        ).strip()
        _debug_ocr("OCR unavailable for %s: Tesseract could not process it", source)
        raise RuntimeError(f"Tesseract could not process {source}. {details}") from exc

    text = result.stdout.decode("utf-8", errors="replace").strip()
    if not text:
        _debug_ocr("OCR completed for %s: no text recognized", source)
        return []
    _debug_ocr(
        "OCR completed for %s: extracted %d text characters",
        source,
        len(text),
    )
    activity = _current_ocr_activity.get()
    if activity is not None and activity.source is not None:
        logger.log(
            OCR_LOG_LEVEL,
            "%s: OCR text from %s:\n%s",
            activity.source,
            source,
            text,
        )
    else:
        logger.log(OCR_LOG_LEVEL, "OCR text from %s:\n%s", source, text)
    return [f"[OCR: {source}]", *text.splitlines()]


def _is_markdown_escaped(text: str, position: int) -> bool:
    """Check whether a Markdown token is escaped by an odd backslash count.

    Args:
        text: Markdown source being inspected.
        position: Index of the token whose escape status should be checked.

    Returns:
        True when the character before the position is escaped by an odd number
        of backslashes.
    """
    backslashes = 0
    position -= 1
    while position >= 0 and text[position] == "\\":
        backslashes += 1
        position -= 1
    return backslashes % 2 == 1


def _find_markdown_bracket_end(text: str, start: int) -> int | None:
    """Find the matching closing bracket for a Markdown label.

    Args:
        text: Markdown source to inspect.
        start: Index of the opening `[` bracket.

    Returns:
        The index of the matching closing bracket, or `None` if unmatched.
    """
    depth = 0
    position = start
    while position < len(text):
        character = text[position]
        if character == "\\":
            position += 2
            continue
        if character == "[":
            depth += 1
        elif character == "]":
            depth -= 1
            if depth == 0:
                return position
        position += 1
    return None


def _markdown_title_end(text: str, start: int) -> int | None:
    """Find the end of a Markdown title that follows a link destination.

    Args:
        text: Markdown source containing an optional link title.
        start: Index at the first whitespace or opening quote immediately after a
            destination.

    Returns:
        The index immediately after the closing title delimiter, or `None` if no
        valid title is present.
    """
    position = start
    while position < len(text) and text[position].isspace():
        position += 1
    if position == start or position == len(text):
        return None

    opening = text[position]
    if opening in {"'", '"'}:
        position += 1
        while position < len(text):
            if text[position] == "\\":
                position += 2
                continue
            if text[position] == opening:
                position += 1
                break
            position += 1
        else:
            return None
    elif opening == "(":
        depth = 1
        position += 1
        while position < len(text) and depth:
            if text[position] == "\\":
                position += 2
                continue
            if text[position] == "(":
                depth += 1
            elif text[position] == ")":
                depth -= 1
            position += 1
        if depth:
            return None
    else:
        return None

    while position < len(text) and text[position].isspace():
        position += 1
    return position + 1 if position < len(text) and text[position] == ")" else None


def _parse_markdown_image_destination(
    text: str, start: int
) -> tuple[str, int] | None:
    """Parse a Markdown image destination and the position after it.

    Args:
        text: Markdown source for the image syntax.
        start: Index immediately after the opening `(` of the image URL.

    Returns:
        A `(destination, end_index)` tuple when a valid destination is parsed, or
        `None` when the destination is malformed.
    """
    position = start
    while position < len(text) and text[position].isspace():
        position += 1
    if position == len(text):
        return None

    if text[position] == "<":
        destination_start = position + 1
        position = destination_start
        while position < len(text):
            if text[position] == "\\":
                position += 2
                continue
            if text[position] == ">":
                destination = text[destination_start:position]
                position += 1
                if position < len(text) and text[position] == ")":
                    return destination, position + 1
                title_end = _markdown_title_end(text, position)
                if title_end is not None:
                    return destination, title_end
                while position < len(text) and text[position].isspace():
                    position += 1
                if position < len(text) and text[position] == ")":
                    return destination, position + 1
                return None
            position += 1
        return None

    destination_start = position
    parenthesis_depth = 0
    while position < len(text):
        character = text[position]
        if character == "\\":
            position += 2
            continue
        if character == "(":
            parenthesis_depth += 1
        elif character == ")":
            if parenthesis_depth == 0:
                destination = text[destination_start:position].rstrip()
                if destination:
                    return destination, position + 1
                return None
            parenthesis_depth -= 1
        elif character.isspace() and parenthesis_depth == 0:
            title_end = _markdown_title_end(text, position)
            if title_end is not None:
                destination = text[destination_start:position].rstrip()
                if destination:
                    return destination, title_end
        position += 1
    return None


def _markdown_image_destinations(text: str) -> Iterator[str]:
    """Yield destinations from inline and reference-style Markdown images.

    Args:
        text: Markdown source to scan for image syntax.

    Yields:
        The URL or path destination for each inline image link.
    """
    references = _markdown_reference_definitions(text)
    position = 0
    while True:
        image_start = text.find("![", position)
        if image_start < 0:
            return
        if _is_markdown_escaped(text, image_start):
            position = image_start + 2
            continue

        label_end = _find_markdown_bracket_end(text, image_start + 1)
        if label_end is None or label_end + 1 >= len(text):
            position = image_start + 2
            continue
        if text[label_end + 1] == "(":
            parsed = _parse_markdown_image_destination(text, label_end + 2)
            if parsed is None:
                position = label_end + 2
                continue
            destination, position = parsed
            yield destination
            continue

        if text[label_end + 1] == "[":
            reference_end = _find_markdown_bracket_end(text, label_end + 1)
            if reference_end is None:
                position = label_end + 2
                continue
            reference_label = text[label_end + 2:reference_end]
            position = reference_end + 1
        else:
            reference_label = text[image_start + 2:label_end]
            position = label_end + 1

        reference_label = reference_label.strip() or text[
            image_start + 2:label_end
        ].strip()
        normalized_label = _normalize_markdown_reference_label(reference_label)
        destination = references.get(normalized_label)
        if destination is not None:
            yield destination


def _normalize_markdown_reference_label(label: str) -> str:
    """Normalize a Markdown reference label for case-insensitive matching."""
    return " ".join(label.split()).casefold()


def _markdown_reference_definitions(text: str) -> dict[str, str]:
    """Parse Markdown reference-style image link definitions.

    Args:
        text: Markdown source containing optional reference definitions.

    Returns:
        Mapping from normalized labels to image destinations.
    """
    definitions: dict[str, str] = {}
    definition_pattern = re.compile(
        r"(?m)^ {0,3}\[((?:\\.|[^\]])+)\]:[ \t]*"
        r"(?:<([^>\n]+)>|(\S+))(?:[ \t]+(?:"
        r'"[^"\n]*"|\'[^\'\n]*\'|\([^)\n]*\)))?[ \t]*$'
    )
    for match in definition_pattern.finditer(text):
        label = match.group(1)
        destination = match.group(2) or match.group(3)
        normalized_label = _normalize_markdown_reference_label(label)
        if normalized_label not in definitions:
            definitions[normalized_label] = destination
    return definitions


class _HtmlImageParser(HTMLParser):
    """Collect image source attributes from HTML markup."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sources: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if tag.casefold() != "img":
            return
        for name, value in attrs:
            if name.casefold() == "src" and value:
                self.sources.append(value)
                return

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        self.handle_starttag(tag, attrs)


def _html_image_destinations(text: str) -> Iterator[str]:
    """Yield src attributes from HTML image tags.

    Args:
        text: Document source containing possible HTML image tags.

    Yields:
        The src attribute value for each HTML image.
    """
    parser = _HtmlImageParser()
    parser.feed(text)
    yield from parser.sources


def _rmarkdown_include_graphics_destinations(text: str) -> Iterator[str]:
    """Yield image destinations from R Markdown include_graphics calls.

    Args:
        text: R Markdown source to scan for include_graphics calls.

    Yields:
        The quoted or unquoted path passed to include_graphics.
    """
    call_pattern = re.compile(
        r"(?<![\w.])(?:knitr\s*::\s*)?include_graphics\s*\("
    )
    for match in call_pattern.finditer(text):
        position = match.end()
        while position < len(text) and text[position].isspace():
            position += 1

        path_match = re.match(r"path\s*=", text[position:])
        if path_match:
            position += path_match.end()
            while position < len(text) and text[position].isspace():
                position += 1

        if position >= len(text):
            continue

        quote = text[position]
        if quote in {"'", '"'}:
            position += 1
            destination_start = position
            while position < len(text):
                if text[position] == "\\":
                    position += 2
                    continue
                if text[position] == quote:
                    yield text[destination_start:position]
                    break
                position += 1
        else:
            destination_start = position
            while position < len(text):
                if text[position] in {",", ")"} or text[position].isspace():
                    break
                position += 1
            destination = text[destination_start:position].strip()
            if destination:
                yield destination


def _unescape_markdown_destination(destination: str) -> str:
    """Unescape Markdown-escaped ASCII punctuation in a link destination."""
    unescaped = []
    position = 0
    while position < len(destination):
        if (
            destination[position] == "\\"
            and position + 1 < len(destination)
            and destination[position + 1] in string.punctuation
        ):
            position += 1
        unescaped.append(destination[position])
        position += 1
    return "".join(unescaped)


def _unescape_r_string_destination(destination: str) -> str:
    """Unescape backslashes used to quote characters in R string literals."""
    unescaped = []
    position = 0
    while position < len(destination):
        if (
            destination[position] == "\\"
            and position + 1 < len(destination)
            and destination[position + 1] in {"\\", "'", '"'}
        ):
            position += 1
        unescaped.append(destination[position])
        position += 1
    return "".join(unescaped)


def _extract_document_image_ocr(
    path: Path, text: str, ocr_lang: str
) -> list[str]:
    """OCR images referenced from Markdown and R Markdown markup.

    Args:
        path: Document file containing the image references.
        text: Document source to scan for image links.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        OCR text recovered from any supported referenced local image files.
    """
    destination_sources: tuple[
        tuple[Iterator[str], Callable[[str], str]], ...
    ] = (
        (
            _markdown_image_destinations(text),
            lambda destination: unquote(
                _unescape_markdown_destination(destination)
            ),
        ),
        (
            _html_image_destinations(text),
            lambda destination: unquote(destination),
        ),
    )
    if path.suffix.lower() == ".rmd":
        destination_sources += (
            (
                _rmarkdown_include_graphics_destinations(text),
                lambda destination: unquote(
                    _unescape_r_string_destination(destination)
                ),
            ),
        )
    return _extract_referenced_image_ocr(
        path, destination_sources, ocr_lang
    )


def _extract_referenced_image_ocr(
    path: Path,
    destination_sources: tuple[
        tuple[Iterator[str], Callable[[str], str]], ...
    ],
    ocr_lang: str,
) -> list[str]:
    """Resolve and OCR unique local images from markup destinations.

    Args:
        path: Document file whose directory is the base for relative paths.
        destination_sources: Destination iterators paired with normalizers.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        OCR text recovered from the unique supported local image files.
    """
    lines = []
    seen_paths: set[Path] = set()
    for destinations, normalize_destination in destination_sources:
        for raw_destination in destinations:
            destination = normalize_destination(raw_destination)
            image_path = path.parent / destination
            if not image_path.is_file():
                parsed_destination = urlsplit(destination)
                if parsed_destination.scheme or parsed_destination.netloc:
                    continue
                image_path = path.parent / parsed_destination.path
            if image_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            resolved_image_path = image_path.resolve()
            if resolved_image_path in seen_paths:
                continue
            seen_paths.add(resolved_image_path)
            lines.extend(
                _ocr_image(
                    resolved_image_path.read_bytes(),
                    str(resolved_image_path),
                    ocr_lang,
                )
            )

    return lines


def _extract_ooxml_images(
    archive: zipfile.ZipFile, use_ocr: bool, ocr_lang: str
) -> list[str]:
    """OCR embedded images stored in an OOXML package's media directories.

    Args:
        archive: Open OOXML package containing the document's media assets.
        use_ocr: Whether to run OCR on the embedded images.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        OCR text lines from supported images, or an empty list when OCR is
        disabled or no text is recognized.

    Raises:
        RuntimeError: If OCR cannot be completed by Tesseract.
        zipfile.BadZipFile: If an embedded image cannot be read from the
            package.
    """
    if not use_ocr and not logger.isEnabledFor(logging.DEBUG):
        return []

    media_prefixes = ("word/media/", "ppt/media/", "xl/media/")
    image_names = [
        name
        for name in archive.namelist()
        if name.startswith(media_prefixes)
        and Path(name).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    if not use_ocr:
        for name in image_names:
            _debug_ocr("OCR skipped for embedded image %s: OCR is disabled", name)
        if not image_names:
            _debug_ocr("OCR skipped: no supported embedded images found")
        return []

    if not image_names:
        _debug_ocr("OCR skipped: no supported embedded images found")
    lines = []
    for name in image_names:
        lines.extend(_ocr_image(archive.read(name), name, ocr_lang))
    return lines


def _extract_odf_images(path: Path, use_ocr: bool, ocr_lang: str) -> list[str]:
    """OCR embedded images stored in an OpenDocument package.

    Args:
        path: OpenDocument file whose `Pictures/` assets should be inspected.
        use_ocr: Whether to run OCR on the embedded images.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        OCR text lines from supported images, or an empty list when OCR is
        disabled or no text is recognized.

    Raises:
        RuntimeError: If OCR cannot be completed by Tesseract.
        zipfile.BadZipFile: If the document is not a valid ZIP package or an
            embedded image cannot be read.
    """
    if not use_ocr and not logger.isEnabledFor(logging.DEBUG):
        return []

    lines = []
    with zipfile.ZipFile(path) as archive:
        image_names = [
            name
            for name in archive.namelist()
            if name.startswith("Pictures/")
            and Path(name).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]
        if not use_ocr:
            for name in image_names:
                _debug_ocr(
                    "OCR skipped for embedded image %s: OCR is disabled", name
                )
            if not image_names:
                _debug_ocr("OCR skipped: no supported embedded images found")
            return []

        if not image_names:
            _debug_ocr("OCR skipped: no supported embedded images found")
        for name in image_names:
            lines.extend(_ocr_image(archive.read(name), name, ocr_lang))
    return lines


def _extract_ooxml_paragraph_text(
    paragraph: ET.Element,
    text_tag: str,
    paragraph_tag: str,
) -> str:
    """Serialize text and line breaks from an OOXML paragraph.

    Args:
        paragraph: Paragraph element whose text should be serialized.
        text_tag: Qualified XML tag used for run text in the document format.
        paragraph_tag: Qualified XML tag used for paragraphs, to skip nested
            text-box paragraphs that are extracted separately.

    Returns:
        Paragraph text with tabs and explicit line breaks preserved.
    """
    parts = []

    def visit(element: ET.Element, is_root: bool = False) -> None:
        """Recursively collect text and formatting markers from an OOXML node.

        Args:
            element: XML element to inspect.
            is_root: Whether the current element is the paragraph root node.
        """
        if not is_root and element.tag == paragraph_tag:
            return

        if element.tag == text_tag:
            parts.append(element.text or "")
            return

        if element.tag in {
            f"{OOXML_WORD_NAMESPACE}tab",
            f"{OOXML_DRAWING_NAMESPACE}tab",
        }:
            parts.append("\t")
            return

        if element.tag in {
            f"{OOXML_WORD_NAMESPACE}br",
            f"{OOXML_WORD_NAMESPACE}cr",
            f"{OOXML_DRAWING_NAMESPACE}br",
        }:
            parts.append("\n")
            return

        for child in element:
            visit(child)

    visit(paragraph, is_root=True)
    return "".join(parts)


def _extract_ooxml_paragraphs(
    archive: zipfile.ZipFile,
    part_names: list[str],
    paragraph_tag: str,
    text_tag: str,
    *,
    preserve_empty: bool = True,
) -> list[str]:
    """Extract paragraph text from selected OOXML package parts.

    Args:
        archive: Open OOXML ZIP package.
        part_names: Package paths of XML parts to search.
        paragraph_tag: Qualified XML tag identifying paragraphs.
        text_tag: Qualified XML tag identifying text runs.
        preserve_empty: Whether to retain paragraphs with no visible text.

    Returns:
        Extracted paragraph contents split into lines.
    """
    lines = []

    for part_name in part_names:
        root = ET.fromstring(archive.read(part_name))
        for paragraph in root.iter(paragraph_tag):
            text = _extract_ooxml_paragraph_text(
                paragraph, text_tag, paragraph_tag
            )
            if text or preserve_empty:
                lines.extend(text.splitlines() or [""])

    return lines


def _extract_ooxml_hyperlinks(archive: zipfile.ZipFile) -> list[str]:
    """Collect unique external hyperlink targets from package relationships.

    Args:
        archive: Open OOXML ZIP package.

    Returns:
        One labeled line for each unique external hyperlink URL.
    """
    urls = []

    for part_name in archive.namelist():
        if not part_name.endswith(".rels"):
            continue

        root = ET.fromstring(archive.read(part_name))
        for relation in root.iter(f"{OOXML_PACKAGE_REL_NAMESPACE}Relationship"):
            if (
                relation.get("Type", "").endswith("/hyperlink")
                and relation.get("TargetMode") == "External"
            ):
                target = relation.get("Target")
                if target and target not in urls:
                    urls.append(target)

    return [f"Hyperlink: {url}" for url in urls]


def _extract_ooxml_metadata(archive: zipfile.ZipFile) -> list[str]:
    """Extract standard title, subject, keywords, and description properties.

    Args:
        archive: Open OOXML ZIP package.

    Returns:
        Labeled metadata lines found in `docProps/core.xml`.
    """
    try:
        root = ET.fromstring(archive.read("docProps/core.xml"))
    except KeyError:
        return []

    fields = (
        ("Title", f"{OOXML_DC_NAMESPACE}title"),
        ("Subject", f"{OOXML_DC_NAMESPACE}subject"),
        ("Keywords", f"{OOXML_CORE_NAMESPACE}keywords"),
        ("Description", f"{OOXML_DC_NAMESPACE}description"),
    )
    lines = []

    for label, tag in fields:
        values = [
            "".join(element.itertext()).strip()
            for element in root.iter(tag)
            if "".join(element.itertext()).strip()
        ]
        if values:
            lines.append(f"{label}: {', '.join(values)}")

    return lines


def _extract_ooxml_comments(archive: zipfile.ZipFile) -> list[str]:
    """Extract comment text from Word, PowerPoint, and Excel comment parts.

    Args:
        archive: Open OOXML ZIP package.

    Returns:
        Comment contents as labeled lines.
    """
    comment_parts = [
        name
        for name in archive.namelist()
        if name.endswith(".xml")
        and (
            re.fullmatch(r"word/comments[^/]*\.xml", name)
            or re.fullmatch(r"xl/comments[^/]*\.xml", name)
            or name.startswith("ppt/comments/")
            or name.startswith("xl/threadedComments/")
        )
    ]
    lines = []

    for part_name in comment_parts:
        root = ET.fromstring(archive.read(part_name))
        for comment in root.iter():
            if comment.tag.rsplit("}", 1)[-1] not in {
                "comment",
                "cm",
                "threadedComment",
            }:
                continue

            text = "".join(
                element.text or ""
                for element in comment.iter()
                if element.tag.rsplit("}", 1)[-1] == "t"
            )
            text = comment.get("text", text).strip()
            if text:
                lines.append(f"Comment: {text}")

    return lines


@contextmanager
def _convert_with_libreoffice(path: Path, output_format: str) -> Iterator[Path]:
    """Convert a legacy Office document into a temporary OOXML file.

    Args:
        path: Legacy Office file to convert.
        output_format: LibreOffice output format, such as `docx` or `xlsx`.

    Yields:
        Path to the converted file, valid until the context manager exits.

    Raises:
        RuntimeError: If LibreOffice is missing, conversion fails, or times out.
    """
    with tempfile.TemporaryDirectory(prefix="ldgrep_") as temp_dir:
        try:
            result = subprocess.run(
                [
                    "libreoffice",
                    "--headless",
                    "--convert-to",
                    output_format,
                    "--outdir",
                    temp_dir,
                    str(path.resolve()),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Legacy Office conversion requires LibreOffice."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                "LibreOffice conversion timed out after 120 seconds."
            ) from exc

        converted = Path(temp_dir) / f"{path.stem}.{output_format}"
        if result.returncode != 0 or not converted.is_file():
            details = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(
                f"LibreOffice could not convert {path.suffix} file. {details}"
            )

        yield converted


def _extract_pdf_metadata(
    metadata: Mapping[str, object],
    xmp_metadata: bytes | str | None = None,
) -> list[str]:
    """Extract standard title, subject, keywords, and description metadata.

    Args:
        metadata: PDF document-information dictionary.
        xmp_metadata: Optional XMP metadata stream.

    Returns:
        Labeled lines for each available metadata field.
    """
    xmp_values: dict[str, str] = {}
    if xmp_metadata:
        root = ET.fromstring(xmp_metadata)
        namespaces = {
            "dc": "http://purl.org/dc/elements/1.1/",
            "pdf": "http://ns.adobe.com/pdf/1.3/",
        }
        for label, namespace, tag in [
            ("Title", namespaces["dc"], "title"),
            ("Subject", namespaces["dc"], "subject"),
            ("Keywords", namespaces["pdf"], "Keywords"),
            ("Description", namespaces["dc"], "description"),
        ]:
            values = [
                " ".join(text.strip() for text in element.itertext() if text.strip())
                for element in root.iter(f"{{{namespace}}}{tag}")
            ]
            values = [value for value in values if value]
            if values:
                xmp_values[label] = ", ".join(values)

    keys = (
        ("Title", ("title", "/Title")),
        ("Subject", ("subject", "/Subject")),
        ("Keywords", ("keywords", "/Keywords")),
        ("Description", ("description", "/Description")),
    )
    lines = []
    for label, aliases in keys:
        value = next((metadata[key] for key in aliases if metadata.get(key)), None)
        if value is not None:
            if isinstance(value, (list, tuple)):
                text = ", ".join(str(part) for part in value)
            else:
                text = str(value)
            text = text.strip()
        else:
            text = ""
        if not text:
            text = xmp_values.get(label, "")
        if not text and label == "Keywords":
            text = xmp_values.get("Subject", "")
        if text:
            lines.append(f"{label}: {text}")

    return lines


def _extract_pdf_pypdf_features(reader) -> list[str]:
    """Extract annotations, form fields, metadata, and bookmarks with pypdf.

    Args:
        reader: Open `pypdf.PdfReader` instance.

    Returns:
        Searchable lines for all supported PDF supplemental content.
    """
    lines = []
    for page_number, page in enumerate(reader.pages, start=1):
        for annotation_ref in page.get("/Annots", []):
            annotation = annotation_ref.get_object()
            subtype = str(annotation.get("/Subtype", "")).strip("/")
            if subtype == "Widget":
                continue

            content = str(annotation.get("/Contents", "")).strip()
            title = str(annotation.get("/T", "")).strip()
            subject = str(annotation.get("/Subj", "")).strip()
            details = [value for value in (title, subject, content) if value]
            if details:
                details.insert(0, subtype)
                lines.append(
                    f"[PDF Annotation - Page {page_number}] " + ": ".join(details)
                )

    for field_name, field in (reader.get_fields() or {}).items():
        value = field.get("/V") if hasattr(field, "get") else None
        label = field.get("/TU") if hasattr(field, "get") else None
        display_name = label or field_name
        text = (
            f"{display_name}: {value}"
            if value is not None
            else str(display_name)
        )
        lines.append(f"[PDF Form Field] {text}")

    info = reader.metadata or {}
    xmp_stream = reader.trailer["/Root"].get("/Metadata")
    xmp_bytes = xmp_stream.get_object().get_data() if xmp_stream else None
    lines.extend(_extract_pdf_metadata(info, xmp_bytes))

    def append_bookmarks(bookmarks) -> None:
        """Append bookmark titles from a nested PDF outline structure.

        Args:
            bookmarks: PDF outline entries or nested lists returned by pypdf.
        """
        for bookmark in bookmarks:
            if isinstance(bookmark, list):
                append_bookmarks(bookmark)
            else:
                title = getattr(bookmark, "title", None)
                if title:
                    lines.append(f"[PDF Bookmark] {title}")

    append_bookmarks(reader.outline)
    return lines


def _extract_pdf_pymupdf_features(document) -> list[str]:
    """Extract annotations, widgets, metadata, and bookmarks with PyMuPDF.

    Args:
        document: Open PyMuPDF document.

    Returns:
        Searchable lines for all supported PDF supplemental content.
    """
    lines = []

    for page_number, page in enumerate(document, start=1):
        annotations = page.annots() if hasattr(page, "annots") else None
        for annotation in annotations or []:
            info = annotation.info
            details = [
                str(info.get(key, "")).strip()
                for key in ("subject", "title", "content")
                if info.get(key)
            ]
            if details:
                lines.append(
                    f"[PDF Annotation - Page {page_number}] " + ": ".join(details)
                )

        widgets = page.widgets() if hasattr(page, "widgets") else None
        for widget in widgets or []:
            name = str(getattr(widget, "field_name", "") or "").strip()
            value = getattr(widget, "field_value", None)
            label = str(getattr(widget, "field_label", "") or "").strip()
            field_name = label or name
            if field_name or value is not None:
                field_value = "" if value is None else str(value)
                lines.append(f"[PDF Form Field] {field_name}: {field_value}".rstrip())

    metadata = getattr(document, "metadata", None) or {}
    xmp_metadata = (
        document.get_xml_metadata()
        if hasattr(document, "get_xml_metadata")
        else None
    )
    lines.extend(_extract_pdf_metadata(metadata, xmp_metadata))

    get_toc = getattr(document, "get_toc", None)
    if get_toc is not None:
        for entry in get_toc():
            if len(entry) >= 3 and entry[1]:
                lines.append(f"[PDF Bookmark] {entry[1]}")

    return lines


def extract_pdf_text_pypdf(path: Path) -> list[str]:
    """Extract page text from a PDF, marking each page in the result.

    Args:
        path: PDF file to read.

    Returns:
        Extracted text as lines, with a page marker before each page's text.

    Raises:
        RuntimeError: If the pypdf dependency is unavailable.
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF support requires: python -m pip install pypdf") from exc

    lines = []

    reader = PdfReader(str(path))

    for page_number, page in enumerate(reader.pages, start=1):
        # Keep the PDF page number available in the extracted text.
        lines.append(f"[PDF page {page_number}]")

        text = page.extract_text() or ""
        lines.extend(text.splitlines())

    lines.extend(_extract_pdf_pypdf_features(reader))
    return lines


def extract_pdf_text_pymupdf(path: Path) -> list[str]:
    """Extract text from a PDF, marking each page in the result.

    Args:
        path: PDF file to read.

    Returns:
        Extracted text as lines, with a page marker before each page's text.

    Raises:
        RuntimeError: If the pypdf dependency is unavailable.
    """
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PDF support requires: python -m pip install pymupdf"
        ) from exc

    lines = []

    with capture_pymupdf_diagnostics(pymupdf):
        with pymupdf.open(path) as doc:
            for page_number, page in enumerate(doc, start=1):
                lines.append(f"[PDF page {page_number}]")

                text = page.get_text("text") or ""
                lines.extend(text.splitlines())

            lines.extend(_extract_pdf_pymupdf_features(doc))

    return lines


def _extract_pdf_ocr(path: Path, min_text: int, ocr_lang: str) -> list[str]:
    """OCR sparse-text PDF pages or embedded images on text-rich pages.

    Args:
        path: PDF file to inspect.
        min_text: Minimum character count of extracted text for each page.
            Pages below this count are OCRed in full; other pages have only
            their embedded images OCRed.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        OCR text lines for the selected page images.

    Raises:
        RuntimeError: If PyMuPDF or Tesseract is unavailable, or OCR cannot
            process an image.
    """
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PDF OCR support requires PyMuPDF: python -m pip install pymupdf"
        ) from exc

    lines: list[str] = []
    with capture_pymupdf_diagnostics(pymupdf):
        with pymupdf.open(path) as document:
            pages = list(document)
            page_text_lengths = [
                len((page.get_text("text") or "").strip()) for page in pages
            ]
            seen_images: set[int] = set()
            for page_number, (page, page_length) in enumerate(
                zip(pages, page_text_lengths, strict=True), start=1
            ):
                _debug_ocr(
                    "PDF page %d: extracted %d text characters",
                    page_number,
                    page_length,
                )
                if page_length < min_text:
                    _debug_ocr(
                        "PDF page %d OCR decision: whole-page OCR "
                        "(%d < threshold %d)",
                        page_number,
                        page_length,
                        min_text,
                    )
                    pixmap = page.get_pixmap(
                        matrix=pymupdf.Matrix(300 / 72, 300 / 72),
                        alpha=False,
                    )
                    lines.extend(
                        _ocr_image(
                            pixmap.tobytes("png"),
                            f"PDF page {page_number}",
                            ocr_lang,
                        )
                    )
                    continue

                _debug_ocr(
                    "PDF page %d OCR decision: embedded-image OCR only "
                    "(%d >= threshold %d)",
                    page_number,
                    page_length,
                    min_text,
                )
                page_images = page.get_images(full=True)
                for image_info in page_images:
                    xref = image_info[0]
                    if xref in seen_images:
                        _debug_ocr(
                            "PDF page %d, image %d: OCR skipped (already processed)",
                            page_number,
                            xref,
                        )
                        continue
                    seen_images.add(xref)
                    extracted = document.extract_image(xref)
                    lines.extend(
                        _ocr_image(
                            extracted["image"],
                            f"PDF page {page_number}, image {xref}",
                            ocr_lang,
                        )
                    )
                if not page_images:
                    _debug_ocr(
                        "PDF page %d: OCR skipped (no embedded images)", page_number
                    )

    return lines


def extract_pdf_text(
    path: Path,
    *,
    use_ocr: bool = False,
    ocr_min_text: int = 100,
    ocr_lang: str = "eng+deu",
) -> list[str]:
    """Extract PDF text, preferring PyMuPDF and falling back to pypdf.

    Args:
        path: PDF file to read.
        use_ocr: Whether to OCR embedded images and pages with sparse text.
        ocr_min_text: Minimum extracted text characters per page before using
            embedded-image OCR instead of whole-page OCR.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        Extracted text as lines, with a page marker before each page's text.

    Raises:
        RuntimeError: If OCR is enabled and PyMuPDF or Tesseract cannot process
            the document.
    """
    try:
        lines = extract_pdf_text_pymupdf(path)
    except Exception:
        lines = extract_pdf_text_pypdf(path)

    if use_ocr:
        lines.extend(_extract_pdf_ocr(path, ocr_min_text, ocr_lang))
    return lines


def extract_doc_text(
    path: Path, *, use_ocr: bool = False, ocr_lang: str = "eng+deu"
) -> list[str]:
    """Extract a legacy Word `.doc`, converting it when LibreOffice is available.

    Args:
        path: Legacy Word document to read.
        use_ocr: Whether to OCR embedded images. Requires LibreOffice.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        Extracted document content split into lines.

    Raises:
        RuntimeError: If the selected converter is missing or cannot process the
            document.
    """
    if shutil.which("libreoffice"):
        with _convert_with_libreoffice(path, "docx") as converted:
            if use_ocr:
                return extract_docx_text(
                    converted, use_ocr=True, ocr_lang=ocr_lang
                )
            return extract_docx_text(converted)

    if use_ocr:
        raise RuntimeError(
            "OCR of embedded images in .doc files requires LibreOffice."
        )

    try:
        result = subprocess.run(
            ["antiword", str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "DOC support requires antiword. "
            "Install it with: sudo apt install antiword"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"antiword could not extract text: {exc.stderr.strip()}"
        ) from exc

    return result.stdout.splitlines()


@dataclass
class _RtfGroupState:
    """Track inherited RTF group parsing state."""

    start: int
    skip: bool = False
    first_control: bool = True
    ignorable: bool = False
    unicode_fallback: int = 1
    encoding: str = "cp1252"


_RTF_IGNORED_DESTINATIONS = {
    "colortbl",
    "datastore",
    "filetbl",
    "fonttbl",
    "listoverridetable",
    "listtable",
    "revtbl",
    "rsidtbl",
    "stylesheet",
    "themedata",
    "xmlnstbl",
}

_RTF_CONTROL_SYMBOLS = {
    "~": "\u00a0",
    "_": "\u2011",
    "-": "",
    "{": "{",
    "}": "}",
    "\\": "\\",
}

_RTF_CONTROL_WORD_TEXT = {
    "bullet": "\u2022",
    "emdash": "\u2014",
    "emspace": "\u2003",
    "endash": "\u2013",
    "enspace": "\u2002",
    "ldblquote": "\u201c",
    "lquote": "\u2018",
    "qmspace": "\u2005",
    "rdblquote": "\u201d",
    "rquote": "\u2019",
    "zwj": "\u200d",
    "zwnj": "\u200c",
}


def _read_rtf_control(
    data: bytes, position: int
) -> tuple[str, int | None, int]:
    """Read an RTF control word or symbol following a backslash.

    Args:
        data: Raw RTF document bytes.
        position: Index immediately after the backslash.

    Returns:
        The control name, optional numeric parameter, and index after the token.
    """
    if position >= len(data):
        return "", None, position

    first = data[position]
    if not (65 <= first <= 90 or 97 <= first <= 122):
        if first == ord("'") and position + 2 < len(data):
            try:
                return "'", int(data[position + 1 : position + 3], 16), position + 3
            except ValueError:
                return "'", None, position + 1
        return chr(first), None, position + 1

    end = position
    while end < len(data) and (
        65 <= data[end] <= 90 or 97 <= data[end] <= 122
    ):
        end += 1
    name = data[position:end].decode("ascii").lower()

    number_start = end
    if end < len(data) and data[end] in (ord("-"), ord("+")):
        end += 1
    while end < len(data) and 48 <= data[end] <= 57:
        end += 1
    parameter = int(data[number_start:end]) if end > number_start else None
    if end < len(data) and data[end] == ord(" "):
        end += 1
    return name, parameter, end


def _rtf_group_end(data: bytes, start: int) -> int:
    """Find the closing brace of an RTF group, accounting for escaped braces.

    Args:
        data: Raw RTF document bytes.
        start: Index of the group's opening brace.

    Returns:
        Index of the matching closing brace, or the final byte when malformed.
    """
    depth = 0
    position = start
    while position < len(data):
        byte = data[position]
        if byte == ord("\\"):
            name, parameter, end = _read_rtf_control(data, position + 1)
            if name == "bin" and parameter is not None and parameter > 0:
                position = min(end + parameter, len(data))
            else:
                position = end
            continue
        if byte == ord("{"):
            depth += 1
        elif byte == ord("}"):
            depth -= 1
            if depth == 0:
                return position
        position += 1
    return len(data) - 1


def _rtf_picture_bytes(data: bytes, start: int, end: int) -> bytes:
    """Decode hexadecimal and binary image payloads from an RTF picture group.

    Args:
        data: Raw RTF document bytes.
        start: Index immediately after the ``\\pict`` control word.
        end: Index of the picture group's closing brace.

    Returns:
        The decoded image bytes.
    """
    image = bytearray()
    hex_data = bytearray()
    position = start
    while position < end:
        byte = data[position]
        if byte == ord("\\"):
            name, parameter, next_position = _read_rtf_control(data, position + 1)
            if name == "bin" and parameter is not None and parameter > 0:
                if hex_data:
                    try:
                        image.extend(bytes.fromhex(hex_data.decode("ascii")))
                    except ValueError:
                        pass
                    hex_data.clear()
                binary_end = min(next_position + parameter, end)
                image.extend(data[next_position:binary_end])
                position = binary_end
            else:
                position = next_position
            continue
        if byte in b"0123456789abcdefABCDEF":
            hex_data.append(byte)
        position += 1

    if hex_data:
        if len(hex_data) % 2:
            hex_data.pop()
        try:
            image.extend(bytes.fromhex(hex_data.decode("ascii")))
        except ValueError:
            pass
    return bytes(image)


def _is_rtf_raster_image(image: bytes) -> bool:
    """Return whether image bytes use a raster format supported by Tesseract.

    Args:
        image: Decoded image data from an RTF picture group.

    Returns:
        True for recognized BMP, GIF, JPEG, PNG, TIFF, and WebP signatures.
    """
    signatures = (
        b"BM",
        b"GIF87a",
        b"GIF89a",
        b"\x89PNG\r\n\x1a\n",
        b"\xff\xd8\xff",
        b"II*\x00",
        b"MM\x00*",
    )
    return image.startswith(signatures) or (
        len(image) >= 12
        and image.startswith(b"RIFF")
        and image[8:12] == b"WEBP"
    )


def extract_rtf_text(
    path: Path, *, use_ocr: bool = False, ocr_lang: str = "eng+deu"
) -> list[str]:
    """Extract searchable text and optionally OCR images from an RTF document.

    RTF groups containing document content (including tables, headers, footers,
    and footnotes) are retained; formatting and non-visible metadata groups are
    skipped. No external converter is required.

    Args:
        path: RTF document to read.
        use_ocr: Whether to OCR embedded pictures.
        ocr_lang: Tesseract language code or ``+``-separated language codes.

    Returns:
        Extracted document text split into lines, followed by OCR text.

    Raises:
        RuntimeError: If OCR is enabled and Tesseract cannot process an image.
    """
    data = path.read_bytes()
    output: list[str] = []
    text_bytes = bytearray()
    images: list[bytes] = []
    stack = [_RtfGroupState(start=0)]
    position = 0
    fallback_to_skip = 0
    pending_high_surrogate: int | None = None

    def flush_pending_surrogate() -> None:
        """Replace an unmatched UTF-16 high surrogate with a safe character."""
        nonlocal pending_high_surrogate
        if pending_high_surrogate is not None:
            output.append("\ufffd")
            pending_high_surrogate = None

    def flush_text() -> None:
        """Decode buffered source bytes using the active RTF code page."""
        if text_bytes:
            flush_pending_surrogate()
        if text_bytes and not stack[-1].skip:
            output.append(
                text_bytes.decode(stack[-1].encoding, errors="replace")
            )
        text_bytes.clear()

    while position < len(data):
        state = stack[-1]
        byte = data[position]
        if byte == ord("{"):
            flush_text()
            flush_pending_surrogate()
            stack.append(
                _RtfGroupState(
                    start=position,
                    skip=state.skip,
                    unicode_fallback=state.unicode_fallback,
                    encoding=state.encoding,
                )
            )
            position += 1
            continue
        if byte == ord("}"):
            flush_text()
            flush_pending_surrogate()
            if len(stack) > 1:
                stack.pop()
            position += 1
            continue
        if byte != ord("\\"):
            if byte in (ord("\r"), ord("\n")):
                position += 1
            elif fallback_to_skip:
                fallback_to_skip -= 1
                position += 1
            else:
                flush_pending_surrogate()
                if not state.skip:
                    text_bytes.append(byte)
                position += 1
            continue

        name, parameter, next_position = _read_rtf_control(data, position + 1)
        if fallback_to_skip:
            if name == "'" or (not name.isalpha() and name != "*"):
                fallback_to_skip -= 1
                position = next_position
                continue
            position = next_position
            continue

        if name == "*":
            state.ignorable = True
            position = next_position
            continue
        elif name == "'":
            if parameter is not None and not state.skip:
                text_bytes.append(parameter)
            position = next_position
            continue

        flush_text()
        if pending_high_surrogate is not None and name != "u":
            flush_pending_surrogate()

        if name.isalpha() and state.first_control:
            state.first_control = False
            if name in _RTF_IGNORED_DESTINATIONS or (
                state.ignorable and name not in {"shppict", "nonshppict"}
            ):
                state.skip = True
            elif name == "pict":
                end = _rtf_group_end(data, state.start)
                image = _rtf_picture_bytes(data, next_position, end)
                if image:
                    images.append(image)
                state.skip = True
                position = end
                continue

        if name in {"par", "line", "softline"} and not state.skip:
            output.append("\n")
        elif name == "tab" and not state.skip:
            output.append("\t")
        elif name in {"cell", "nestcell"} and not state.skip:
            output.append("\t")
        elif name in {"row", "nestrow", "page", "column"} and not state.skip:
            output.append("\n")
        elif name in _RTF_CONTROL_SYMBOLS and not state.skip:
            output.append(_RTF_CONTROL_SYMBOLS[name])
        elif name in _RTF_CONTROL_WORD_TEXT and not state.skip:
            output.append(_RTF_CONTROL_WORD_TEXT[name])
        elif name == "u" and parameter is not None and not state.skip:
            codepoint = parameter & 0xFFFF
            if pending_high_surrogate is not None:
                if 0xDC00 <= codepoint <= 0xDFFF:
                    scalar = (
                        0x10000
                        + ((pending_high_surrogate - 0xD800) << 10)
                        + codepoint
                        - 0xDC00
                    )
                    output.append(chr(scalar))
                    pending_high_surrogate = None
                else:
                    flush_pending_surrogate()
                    if 0xD800 <= codepoint <= 0xDBFF:
                        pending_high_surrogate = codepoint
                    elif 0xDC00 <= codepoint <= 0xDFFF:
                        output.append("\ufffd")
                    else:
                        output.append(chr(codepoint))
            elif 0xD800 <= codepoint <= 0xDBFF:
                pending_high_surrogate = codepoint
            elif 0xDC00 <= codepoint <= 0xDFFF:
                output.append("\ufffd")
            else:
                output.append(chr(codepoint))
            fallback_to_skip = state.unicode_fallback
        elif name == "uc" and parameter is not None:
            state.unicode_fallback = max(0, parameter)
        elif name == "ansicpg" and parameter is not None:
            codepage = "utf-8" if parameter == 65001 else f"cp{parameter}"
            try:
                "".encode(codepage)
            except LookupError:
                codepage = "cp1252"
            state.encoding = codepage
        elif name == "ansi":
            state.encoding = "cp1252"
        elif name in {"mac", "pc", "pca"}:
            state.encoding = {"mac": "mac_roman", "pc": "cp437", "pca": "cp850"}[
                name
            ]
        elif name == "bin" and parameter is not None:
            position = min(next_position + max(0, parameter), len(data))
            continue

        position = next_position

    flush_text()
    flush_pending_surrogate()
    lines = "".join(output).splitlines()
    for index, image in enumerate(images, start=1):
        if use_ocr:
            if _is_rtf_raster_image(image):
                lines.extend(
                    _ocr_image(image, f"RTF embedded image {index}", ocr_lang)
                )
            else:
                _debug_ocr(
                    "OCR skipped for RTF embedded image %d: unsupported raster format",
                    index,
                )
        elif logger.isEnabledFor(logging.DEBUG):
            _debug_ocr("OCR skipped for RTF embedded image %d: OCR is disabled", index)
    if not images:
        _debug_ocr("OCR skipped: no embedded RTF images found")
    return lines


def extract_docx_text(
    path: Path, *, use_ocr: bool = False, ocr_lang: str = "eng+deu"
) -> list[str]:
    """Extract content and core properties from a Word `.docx` document.

    Args:
        path: Word document to read.
        use_ocr: Whether to OCR embedded images.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        Paragraph contents from the body, tables, frames, headers, footers,
        footnotes, endnotes, and comments, followed by metadata and hyperlinks.

    Raises:
        RuntimeError: If python-docx is unavailable or OCR cannot be completed
            by Tesseract.
        Exception: If the document cannot be opened or parsed.
    """
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError(
            "DOCX support requires: " "python -m pip install python-docx"
        ) from exc

    Document(str(path))
    with zipfile.ZipFile(path) as archive:
        part_names = [
            name
            for name in archive.namelist()
            if re.fullmatch(
                r"word/(?:document|header\d*|footer\d*|footnotes|endnotes|comments)\.xml",
                name,
            )
        ]
        part_names.sort(key=lambda name: (name != "word/document.xml", name))
        lines = _extract_ooxml_paragraphs(
            archive,
            part_names,
            f"{OOXML_WORD_NAMESPACE}p",
            f"{OOXML_WORD_NAMESPACE}t",
        )
        lines.extend(_extract_ooxml_hyperlinks(archive))
        lines.extend(_extract_ooxml_metadata(archive))
        lines.extend(_extract_ooxml_images(archive, use_ocr, ocr_lang))

    return lines


def extract_pptx_text(
    path: Path, *, use_ocr: bool = False, ocr_lang: str = "eng+deu"
) -> list[str]:
    """Extract slide text, tables, notes, comments, hyperlinks, and metadata.

    Args:
        path: PowerPoint `.pptx` file to read.
        use_ocr: Whether to OCR embedded images.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        Slide text, tables, notes, comments, hyperlinks, and metadata as lines.

    Raises:
        RuntimeError: If python-pptx is unavailable or OCR cannot be completed
            by Tesseract.
    """
    try:
        from pptx import Presentation
    except ImportError as exc:
        raise RuntimeError(
            "PowerPoint support requires: " "python -m pip install python-pptx"
        ) from exc

    presentation = Presentation(str(path))
    lines = []

    def extract_shape(shape):
        """Collect text recursively from one shape and its descendants.

        Args:
            shape: PowerPoint shape to inspect.

        Returns:
            Non-empty text paragraphs and table rows found in the shape.
        """
        extracted = []

        # Read both standard text frames and tabular content on the shape.
        if shape.has_text_frame:
            for paragraph in shape.text_frame.paragraphs:
                text = paragraph.text.strip()
                if text:
                    extracted.append(text)

        if shape.has_table:
            for row in shape.table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    extracted.append(" | ".join(cells))

        # Shape type 6 represents a group of shapes.
        if shape.shape_type == 6:
            for child in shape.shapes:
                extracted.extend(extract_shape(child))

        return extracted

    for slide_number, slide in enumerate(presentation.slides, start=1):
        # Extract visible slide text.
        lines.append(f"[Slide {slide_number}]")

        for shape in slide.shapes:
            lines.extend(extract_shape(shape))

        # Extract speaker notes, when present.
        if slide.has_notes_slide:
            notes_slide = slide.notes_slide

            # notes_text_frame contains the actual notes text,
            # excluding slide images and slide-number placeholders.
            notes_frame = notes_slide.notes_text_frame

            if notes_frame is not None:
                notes_text = notes_frame.text.strip()

                if notes_text:
                    lines.append(f"[Speaker Notes - Slide {slide_number}]")
                    lines.extend(notes_text.splitlines())

    with zipfile.ZipFile(path) as archive:
        lines.extend(_extract_ooxml_comments(archive))
        lines.extend(_extract_ooxml_hyperlinks(archive))
        lines.extend(_extract_ooxml_metadata(archive))
        lines.extend(_extract_ooxml_images(archive, use_ocr, ocr_lang))

    return lines


def extract_ppt_text(
    path: Path, *, use_ocr: bool = False, ocr_lang: str = "eng+deu"
) -> list[str]:
    """Convert a legacy `.ppt` presentation and extract its text.

    LibreOffice performs the conversion because python-pptx reads only the
    newer `.pptx` format.

    Args:
        path: Legacy PowerPoint presentation to convert.
        use_ocr: Whether to OCR embedded images in the converted presentation.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        Slide text, tables, notes, comments, hyperlinks, and metadata as lines.

    Raises:
        RuntimeError: If LibreOffice is missing, conversion fails or times out,
            or OCR cannot be completed by Tesseract.
    """
    with _convert_with_libreoffice(path, "pptx") as converted:
        if use_ocr:
            return extract_pptx_text(
                converted, use_ocr=True, ocr_lang=ocr_lang
            )
        return extract_pptx_text(converted)


def _extract_odf_xml_text(element: ET.Element) -> str:
    """Serialize ODF inline content, retaining spacing and hyperlink targets.

    Args:
        element: XML element whose inline content should be serialized.

    Returns:
        The element's text with ODF spacing, line breaks, and link URLs included.
    """
    extracted = [element.text or ""]

    for child in element:
        if child.tag == f"{ODF_TEXT_NAMESPACE}s":
            extracted.append(" " * int(child.get(f"{ODF_TEXT_NAMESPACE}c", "1")))
        elif child.tag == f"{ODF_TEXT_NAMESPACE}tab":
            extracted.append("\t")
        elif child.tag == f"{ODF_TEXT_NAMESPACE}line-break":
            extracted.append("\n")
        elif child.tag == f"{ODF_TEXT_NAMESPACE}a":
            link_text = _extract_odf_xml_text(child)
            href = child.get(f"{ODF_XLINK_NAMESPACE}href")
            extracted.append(f"{link_text} ({href})" if href else link_text)
        elif child.tag in ODF_PARAGRAPH_TAGS:
            pass
        else:
            extracted.append(_extract_odf_xml_text(child))

        extracted.append(child.tail or "")

    return "".join(extracted)


def _extract_odf_paragraphs(
    content: bytes, *, exclude_table_cells: bool = False
) -> list[str]:
    """Extract paragraphs from ODF content XML.

    Args:
        content: Raw bytes from the package's `content.xml` file.
        exclude_table_cells: Whether to omit paragraphs inside spreadsheet cells.

    Returns:
        Extracted paragraph and heading text split into lines.

    Raises:
        ET.ParseError: If `content` is not well-formed XML.
    """
    root = ET.fromstring(content)
    parents = {
        child: parent
        for parent in root.iter()
        for child in parent
    } if exclude_table_cells else {}
    lines = []

    for element in root.iter():
        if element.tag not in ODF_PARAGRAPH_TAGS:
            continue

        parent = parents.get(element)
        in_table_cell = False
        while parent is not None:
            if parent.tag == f"{ODF_TABLE_NAMESPACE}table-cell":
                in_table_cell = True
                break
            parent = parents.get(parent)

        if exclude_table_cells and in_table_cell:
            continue

        lines.extend(_extract_odf_xml_text(element).splitlines() or [""])

    return lines


def _extract_odf_metadata(metadata: bytes | None) -> list[str]:
    """Extract standard document metadata from ODF metadata XML.

    Args:
        metadata: Raw bytes from `meta.xml`, or `None` if the package has no
            metadata file.

    Returns:
        Labeled lines for each available title, subject, keyword, and description.

    Raises:
        ET.ParseError: If `metadata` is not well-formed XML.
    """
    if metadata is None:
        return []

    root = ET.fromstring(metadata)
    fields = (
        ("Title", f"{ODF_DC_NAMESPACE}title"),
        ("Subject", f"{ODF_DC_NAMESPACE}subject"),
        ("Keywords", f"{ODF_META_NAMESPACE}keyword"),
        ("Description", f"{ODF_DC_NAMESPACE}description"),
    )
    lines = []

    for label, tag in fields:
        values = [
            "".join(element.itertext()).strip()
            for element in root.iter(tag)
            if "".join(element.itertext()).strip()
        ]
        if values:
            lines.append(f"{label}: {', '.join(values)}")

    return lines


def _read_odf_parts(path: Path) -> tuple[bytes, bytes | None]:
    """Read the content and optional metadata XML parts from an ODF package.

    Args:
        path: Path to the ODF ZIP archive.

    Returns:
        A tuple containing the required `content.xml` bytes and the optional
        `meta.xml` bytes.

    Raises:
        RuntimeError: If the archive does not contain `content.xml`.
        zipfile.BadZipFile: If `path` is not a valid ZIP archive.
    """
    with zipfile.ZipFile(path) as archive:
        try:
            content = archive.read("content.xml")
        except KeyError as exc:
            raise RuntimeError(
                "OpenDocument file does not contain content.xml"
            ) from exc

        try:
            metadata = archive.read("meta.xml")
        except KeyError:
            metadata = None

    return content, metadata


def extract_odf_text(
    path: Path, *, use_ocr: bool = False, ocr_lang: str = "eng+deu"
) -> list[str]:
    """Extract text and metadata from an OpenDocument text or presentation.

    Args:
        path: OpenDocument Text or Presentation file containing `content.xml`.
        use_ocr: Whether to OCR embedded images.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        Paragraph text, including tables, notes, comments, and text frames,
        followed by available document metadata.

    Raises:
        RuntimeError: If the archive does not contain `content.xml` or OCR
            cannot be completed by Tesseract.
    """
    content, metadata = _read_odf_parts(path)
    lines = _extract_odf_paragraphs(content)
    lines.extend(_extract_odf_metadata(metadata))
    lines.extend(_extract_odf_images(path, use_ocr, ocr_lang))
    return lines


def _extract_xlsx_supplemental_text(
    path: Path, *, use_ocr: bool = False, ocr_lang: str = "eng+deu"
) -> list[str]:
    """Extract Excel drawing text, comments, hyperlinks, and core properties.

    Args:
        path: XLSX package to inspect.
        use_ocr: Whether to OCR embedded images.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        Additional searchable text not included in worksheet cell values.

    Raises:
        RuntimeError: If OCR cannot be completed by Tesseract.
    """
    lines = []
    with zipfile.ZipFile(path) as archive:
        drawing_parts = [
            name
            for name in archive.namelist()
            if name.startswith("xl/drawings/")
            and name.endswith(".xml")
            and "/_rels/" not in name
        ]
        lines.extend(
            _extract_ooxml_paragraphs(
                archive,
                drawing_parts,
                f"{OOXML_DRAWING_NAMESPACE}p",
                f"{OOXML_DRAWING_NAMESPACE}t",
                preserve_empty=False,
            )
        )
        lines.extend(_extract_ooxml_comments(archive))
        lines.extend(_extract_ooxml_hyperlinks(archive))
        lines.extend(_extract_ooxml_metadata(archive))
        lines.extend(_extract_ooxml_images(archive, use_ocr, ocr_lang))

    return lines


def extract_xlsx_text(
    path: Path,
    separator: str = "|",
    *,
    use_ocr: bool = False,
    ocr_lang: str = "eng+deu",
) -> list[str]:
    """Extract worksheet rows from an Excel `.xlsx` workbook.

    Each output line begins with the sheet name, followed by cell values joined
    with `separator`.

    Args:
        path: Workbook to read.
        separator: String used between the sheet name and cell values.
        use_ocr: Whether to OCR embedded images.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        Delimited worksheet rows followed by drawing text, comments,
        hyperlinks, and metadata.

    Raises:
        RuntimeError: If openpyxl is unavailable or OCR cannot be completed by
            Tesseract.
    """
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError(
            "Excel support requires: python -m pip install openpyxl"
        ) from exc

    # Read cached cell results in streaming mode to limit memory use.
    workbook = load_workbook(filename=str(path), read_only=True, data_only=True)
    lines = []

    try:
        for sheet in workbook.worksheets:
            for row in sheet.iter_rows(values_only=True):
                values = ["" if value is None else str(value) for value in row]
                lines.append(separator.join([sheet.title, *values]))
    finally:
        workbook.close()

    lines.extend(
        _extract_xlsx_supplemental_text(
            path, use_ocr=use_ocr, ocr_lang=ocr_lang
        )
    )
    return lines


def extract_xls_text(
    path: Path,
    separator: str = "|",
    *,
    use_ocr: bool = False,
    ocr_lang: str = "eng+deu",
) -> list[str]:
    """Extract rows and worksheet names from a legacy Excel `.xls` workbook.

    Args:
        path: Workbook to read.
        separator: String used between the sheet name and cell values.
        use_ocr: Whether to OCR embedded images. Requires LibreOffice.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        One delimited string for each worksheet row, with values normalized
        according to their Excel cell type, followed by available comments,
        hyperlinks, drawing text, and metadata.

    Raises:
        RuntimeError: If xlrd or required LibreOffice support is unavailable,
            or OCR cannot be completed by Tesseract.
    """
    try:
        import xlrd
    except ImportError as exc:
        raise RuntimeError(
            "Legacy Excel support requires: python -m pip install xlrd"
        ) from exc

    # Open workbook. Note that Cell types need normalization
    # because dates and booleans are not plain strings.
    workbook = xlrd.open_workbook(filename=str(path))
    lines = []

    for sheet in workbook.sheets():
        for row_idx in range(sheet.nrows):
            values = []

            for col_idx in range(sheet.ncols):
                cell = sheet.cell(row_idx, col_idx)

                if cell.ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK):
                    value = ""
                elif cell.ctype == xlrd.XL_CELL_DATE:
                    value = xlrd.xldate_as_datetime(
                        cell.value, workbook.datemode
                    ).isoformat()
                elif cell.ctype == xlrd.XL_CELL_BOOLEAN:
                    value = str(bool(cell.value)).lower()
                elif cell.ctype == xlrd.XL_CELL_ERROR:
                    value = xlrd.error_text_from_code.get(cell.value, str(cell.value))
                else:
                    value = str(cell.value)

                values.append(value)

            lines.append(separator.join([sheet.name, *values]))

        if not shutil.which("libreoffice"):
            for hyperlink in getattr(sheet, "hyperlink_map", {}).values():
                target = getattr(hyperlink, "url_or_path", None)
                if target:
                    lines.append(f"Hyperlink: {target}")
            for note in getattr(sheet, "cell_note_map", {}).values():
                text = getattr(note, "text", "")
                if text:
                    lines.append(f"Comment: {text}")

    if shutil.which("libreoffice"):
        with _convert_with_libreoffice(path, "xlsx") as converted:
            if use_ocr:
                lines.extend(
                    _extract_xlsx_supplemental_text(
                        converted, use_ocr=True, ocr_lang=ocr_lang
                    )
                )
            else:
                lines.extend(_extract_xlsx_supplemental_text(converted))
    elif use_ocr:
        raise RuntimeError(
            "OCR of embedded images in .xls files requires LibreOffice."
        )

    return lines


def extract_ods_text(
    path: Path,
    separator: str = "|",
    *,
    use_ocr: bool = False,
    ocr_lang: str = "eng+deu",
) -> list[str]:
    """Extract spreadsheet rows, standalone text, and ODS metadata.

    Visible paragraph text takes precedence; typed cell attributes provide a
    fallback for values without textual paragraphs.

    Args:
        path: OpenDocument Spreadsheet file to read.
        separator: String used between the sheet name and cell values.
        use_ocr: Whether to OCR embedded images.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        Delimited worksheet rows followed by text outside cells and metadata.

    Raises:
        RuntimeError: If odfpy is unavailable, the archive lacks `content.xml`,
            or OCR cannot be completed by Tesseract.
    """
    try:
        from odf.opendocument import load
        from odf.table import Table, TableRow, TableCell, CoveredTableCell
        from odf.text import P, Span, S, Tab, LineBreak
    except ImportError as exc:
        raise RuntimeError("ODS support requires: python -m pip install odfpy") from exc

    # Load once, then serialize each row into the common line-based search format.
    document = load(str(path))
    lines = []

    def extract_paragraph_text(paragraph) -> str:
        """Convert an ODF paragraph and its inline nodes to text.

        Args:
            paragraph: ODF paragraph element to serialize.

        Returns:
            Paragraph text with explicit spaces, tabs, and line breaks retained.
        """
        parts = []

        def visit(node):
            """Append a node's text and recursively visit nested elements.

            Args:
                node: ODF DOM node to serialize into the enclosing result.
            """
            if node.nodeType == node.TEXT_NODE:
                parts.append(node.data)
            elif node.nodeType == node.ELEMENT_NODE:
                if node.tagName == "text:s":
                    count = int(node.getAttribute("c") or 1)
                    parts.append(" " * count)
                elif node.tagName == "text:tab":
                    parts.append("\t")
                elif node.tagName == "text:line-break":
                    parts.append("\n")
                elif node.tagName == "text:a":
                    for child in node.childNodes:
                        visit(child)
                    href = node.getAttribute("href")
                    if href:
                        parts.append(f" ({href})")
                elif node.tagName in {"text:p", "text:h"}:
                    return
                else:
                    for child in node.childNodes:
                        visit(child)

        for child in paragraph.childNodes:
            visit(child)

        return "".join(parts)

    def extract_cell_value(cell) -> str:
        """Return visible paragraph text or the cell's typed stored value.

        Args:
            cell: ODF table cell to inspect.

        Returns:
            Cell text or a string representation of its stored value.
        """
        paragraphs = cell.getElementsByType(P)
        text = "\n".join(extract_paragraph_text(paragraph) for paragraph in paragraphs)

        # Prefer visible text when present.
        if text:
            return text

        # Otherwise, inspect the ODS cell's typed value attributes.
        value_type = cell.getAttribute("valuetype")

        if value_type == "string":
            return cell.getAttribute("stringvalue") or ""

        if value_type == "float":
            return cell.getAttribute("value") or ""

        if value_type == "currency":
            return cell.getAttribute("value") or ""

        if value_type == "percentage":
            return cell.getAttribute("value") or ""

        if value_type == "boolean":
            return cell.getAttribute("booleanvalue") or ""

        if value_type == "date":
            return cell.getAttribute("datevalue") or ""

        if value_type == "time":
            return cell.getAttribute("timevalue") or ""

        # Fallback for files with missing or unexpected value types.
        for attribute in (
            "stringvalue",
            "value",
            "datevalue",
            "timevalue",
            "booleanvalue",
        ):
            value = cell.getAttribute(attribute)
            if value is not None:
                return str(value)

        return ""

    for sheet in document.spreadsheet.getElementsByType(Table):
        sheet_name = sheet.getAttribute("name")

        for row in sheet.getElementsByType(TableRow):
            values = []

            for cell in row.childNodes:
                if cell.nodeType != cell.ELEMENT_NODE:
                    continue

                if cell.qname not in (TableCell().qname, CoveredTableCell().qname):
                    continue

                # Covered cells represent merged cells and have no value.
                if cell.qname == CoveredTableCell().qname:
                    values.append("")
                    continue

                values.append(extract_cell_value(cell))

                # Account for repeated columns in ODS files.
                repeat = int(cell.getAttribute("numbercolumnsrepeated") or 1)
                values.extend([""] * (repeat - 1))

            lines.append(separator.join([sheet_name, *values]))

    content, metadata = _read_odf_parts(path)
    lines.extend(_extract_odf_paragraphs(content, exclude_table_cells=True))
    lines.extend(_extract_odf_metadata(metadata))
    lines.extend(_extract_odf_images(path, use_ocr, ocr_lang))

    return lines


def extract_text(
    path: Path,
    *,
    use_ocr: bool = False,
    ocr_min_text: int = 100,
    ocr_lang: str = "eng+deu",
) -> list[str]:
    """Dispatch a file to the extractor for its extension.

    Supported office and PDF formats use dedicated extractors. Supported image
    files are OCRed; other files are decoded as UTF-8 text with undecodable
    bytes replaced.

    Args:
        path: File whose text should be extracted.
        use_ocr: Whether to OCR embedded images in supported document formats.
        ocr_min_text: Minimum PDF page-text characters before using
            embedded-image OCR instead of whole-page OCR for that page.
        ocr_lang: Tesseract language code or `+`-separated language codes.

    Returns:
        Extracted content as a list of lines.
    """
    # Normalize the suffix so extension matching is case-insensitive.
    suffix = path.suffix.lower()

    if suffix in SUPPORTED_IMAGE_EXTENSIONS:
        return _ocr_image(path.read_bytes(), str(path), ocr_lang)

    if suffix == ".pdf":
        if use_ocr:
            return extract_pdf_text(
                path,
                use_ocr=True,
                ocr_min_text=ocr_min_text,
                ocr_lang=ocr_lang,
            )
        return extract_pdf_text(path)

    elif suffix == ".doc":
        if use_ocr:
            return extract_doc_text(path, use_ocr=True, ocr_lang=ocr_lang)
        return extract_doc_text(path)

    elif suffix == ".docx":
        if use_ocr:
            return extract_docx_text(path, use_ocr=True, ocr_lang=ocr_lang)
        return extract_docx_text(path)

    elif suffix == ".rtf":
        if use_ocr:
            return extract_rtf_text(path, use_ocr=True, ocr_lang=ocr_lang)
        return extract_rtf_text(path)

    elif suffix in {".odt", ".odp"}:
        if use_ocr:
            return extract_odf_text(path, use_ocr=True, ocr_lang=ocr_lang)
        return extract_odf_text(path)

    elif suffix == ".pptx":
        if use_ocr:
            return extract_pptx_text(path, use_ocr=True, ocr_lang=ocr_lang)
        return extract_pptx_text(path)

    elif suffix == ".xlsx":
        if use_ocr:
            return extract_xlsx_text(path, use_ocr=True, ocr_lang=ocr_lang)
        return extract_xlsx_text(path)

    elif suffix == ".xls":
        if use_ocr:
            return extract_xls_text(path, use_ocr=True, ocr_lang=ocr_lang)
        return extract_xls_text(path)

    elif suffix == ".ods":
        if use_ocr:
            return extract_ods_text(path, use_ocr=True, ocr_lang=ocr_lang)
        return extract_ods_text(path)

    elif suffix == ".ppt":
        if use_ocr:
            return extract_ppt_text(path, use_ocr=True, ocr_lang=ocr_lang)
        return extract_ppt_text(path)

    else:
        text = path.read_text(
            encoding="utf-8",
            errors="replace",
        )
        lines = text.splitlines()
        if suffix in {".md", ".markdown", ".qmd", ".rmd"} and use_ocr:
            lines.extend(_extract_document_image_ocr(path, text, ocr_lang))
        return lines

    return []
