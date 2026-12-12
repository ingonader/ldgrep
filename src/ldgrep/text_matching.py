import logging
import re
import sys
from bisect import bisect_right
from collections.abc import Iterator
from pathlib import Path

import regex

from .file_discovery import SUPPORTED_IMAGE_EXTENSIONS
from .output import print_file, progress_enabled, report_tool_message
from .regex_utils import compile_pattern
from .text_extraction import extract_text, track_ocr_activity

# from line_profiler import profile

# works only with one parameter, for some reason:
# uv run kernprof -l -v -m ldgrep.ldgrep -- 'ab(.*\n.*){0,4}ab'

logger = logging.getLogger("ldgrep")

OCR_DOCUMENT_EXTENSIONS = {
    ".doc",
    ".docx",
    ".md",
    ".odt",
    ".odp",
    ".pdf",
    ".ppt",
    ".pptx",
    ".xls",
    ".xlsx",
    ".ods",
}

DEFAULT_MAX_MATCH_LINE_SPAN = 10
# Avoid window setup for short documents; documents exceeding this line count
# use overlapping windows even when the configured span is larger.
MULTILINE_WINDOW_LINE_THRESHOLD = 10


def _contains_newline(pattern: str) -> bool:
    """Return whether a regex source contains a literal newline or `\\n`."""
    if "\n" in pattern:
        return True

    backslash_count = 0
    for character in pattern:
        if character == "\\":
            backslash_count += 1
            continue

        if character == "n" and backslash_count % 2:
            return True

        backslash_count = 0

    return False


def _iter_multiline_windows(
    text: str,
    lines: list[str],
    line_starts: list[int],
    max_match_line_span: int,
) -> Iterator[tuple[int, str]]:
    """Yield overlapping multiline search windows and their document offsets.

    Args:
        text: Newline-joined document text.
        lines: Extracted document lines.
        line_starts: Absolute character offsets for each line in ``text``.
        max_match_line_span: Maximum number of lines in each window.

    Yields:
        A window's absolute starting offset and text.
    """
    line_count = len(lines)
    # Include partial windows at the end so every possible starting line is searched.
    for start_line in range(line_count):
        end_line = min(start_line + max_match_line_span, line_count)
        start_offset = line_starts[start_line]
        end_offset = line_starts[end_line] - 1 if end_line < line_count else len(text)
        if start_line == 0 and end_line == line_count:
            window_text = text
        else:
            window_text = text[start_offset:end_offset]
        yield start_offset, window_text


def compile_search_pattern(
    pattern: str,
    ignore_case: bool = False,
    fuzzy: int = 0,
    fixed: bool = False,
) -> re.Pattern[str] | regex.Pattern[str]:
    """Compile a search pattern with multiline and optional fuzzy matching.

    Args:
        pattern: Regular expression source, or literal text when ``fixed``.
        ignore_case: Whether to match case-insensitively.
        fuzzy: Maximum insertions, deletions, and substitutions allowed.
        fixed: Whether to treat every character in ``pattern`` as literal.

    Returns:
        The compiled pattern. Fuzzy patterns use the ``regex`` module and
        newline-containing expressions enable ``re.MULTILINE``.
    """
    flags = re.IGNORECASE if ignore_case else 0
    if fixed:
        pattern = re.escape(pattern)

    if _contains_newline(pattern):
        flags |= re.MULTILINE

    return compile_pattern(pattern, flags, fuzzy=fuzzy)


def merge_ranges(
    ranges: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Merge overlapping and adjacent inclusive integer ranges.

    Args:
        ranges: Integer ranges in `(start, end)` form.

    Returns:
        A sorted list of merged ranges.
    """
    merged = []

    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], end),
            )
        else:
            merged.append((start, end))

    return merged


def truncate_match_line(
    line: str,
    pattern: re.Pattern[str] | regex.Pattern[str],
    matchlen: int,
    red: str,
    reset: str,
    match_spans: list[tuple[int, int]] | None = None,
) -> str:
    """Build excerpts around every match, merging intersecting excerpts.

    Excerpts are at most `matchlen` characters long unless a match itself is
    shorter. Gaps and omitted text are represented by `...`.

    Args:
        line: Full source line containing zero or more matches.
        pattern: Compiled expression used to locate and highlight matches.
        matchlen: Target maximum length of each excerpt.
        red: ANSI escape sequence used to begin match highlighting; empty
            disables highlighting.
        reset: ANSI escape sequence that ends highlighting.
        match_spans: Optional line-local match spans, used for multiline matches.

    Returns:
        A concatenation of excerpts, ellipses, and optional ANSI highlights.
    """
    # Center a window on each match, expanding it when the match is longer.
    spans = (
        match_spans
        if match_spans is not None
        else [(match.start(), match.end()) for match in pattern.finditer(line)]
    )
    ranges = []
    for match_start, match_end in spans:
        window_length = max(matchlen, match_end - match_start)
        center = (match_start + match_end) // 2
        start = max(0, center - window_length // 2)
        end = min(len(line), start + window_length)
        start = max(0, end - window_length)
        ranges.append((start, end))

    excerpts = []
    previous_end = 0
    for start, end in merge_ranges(ranges):
        if start > previous_end:
            excerpts.append("...")

        excerpt_spans = [
            (max(match_start, start) - start, min(match_end, end) - start)
            for match_start, match_end in spans
            if match_start <= end and match_end >= start
        ]
        excerpts.append(
            highlight_match_spans(line[start:end], excerpt_spans, red, reset)
        )
        previous_end = end

    if previous_end < len(line):
        excerpts.append("...")

    return "".join(excerpts)


def highlight_match_spans(
    line: str,
    spans: list[tuple[int, int]],
    red: str,
    reset: str,
) -> str:
    """Wrap the matches in a line with the configured highlight escape codes.

    Args:
        line: Source line to render.
        spans: Zero-based `(start, end)` match ranges within the line.
        red: ANSI start sequence for highlighted matches.
        reset: ANSI reset sequence to end a highlight.

    Returns:
        The original line, optionally with its matching ranges wrapped in color
        codes.
    """
    if not red:
        return line

    highlighted = []
    previous_end = 0
    for start, end in spans:
        highlighted.append(line[previous_end:start])
        highlighted.append(f"{red}{line[start:end]}{reset}")
        previous_end = end
    highlighted.append(line[previous_end:])

    return "".join(highlighted)


def truncate_context_line(line: str, matchlen: int) -> str:
    """Limit a context-only line to the configured character count.

    Args:
        line: Context line to display.
        matchlen: Maximum number of source characters to retain.

    Returns:
        The original line when short enough, otherwise the beginning
        of the input line plus `...`.
    """
    # Context lines do not need a centered excerpt because they contain no match.
    if len(line) > matchlen:
        line = line[:matchlen] + "..."
    return line


# @profile
def search_file(
    path: Path,
    pattern: re.Pattern[str] | regex.Pattern[str],
    before: int,
    after: int,
    red: str = "",
    reset: str = "",
    matchlen: int | None = None,
    display_name: str | None = None,
    link_path: Path | None = None,
    use_ocr: bool = False,
    ocr_min_text: int = 100,
    ocr_lang: str = "eng+deu",
    max_hits: int | None = None,
    max_match_line_span: int = DEFAULT_MAX_MATCH_LINE_SPAN,
) -> int:
    """Extract, search, and print a file's matching lines and context.

    Read or extraction errors are reported to standard error and treated as
    zero matches so a batch search can continue.

    Args:
        path: File to extract and search.
        pattern: Compiled regular expression to search for.
        before: Number of preceding context lines to show per match.
        after: Number of following context lines to show per match.
        red: Optional ANSI escape sequence to start match highlighting.
        reset: ANSI escape sequence to end match highlighting.
        matchlen: Optional maximum excerpt size for displayed lines.
        display_name: Optional display path, used for archive members.
        link_path: Optional real file path used as the clickable hyperlink
            target when displaying an archive member.
        use_ocr: Whether to OCR embedded images in supported document formats.
        ocr_min_text: Minimum PDF page-text characters before using
            embedded-image OCR instead of whole-page OCR for that page.
        ocr_lang: Tesseract language code or `+`-separated language codes.
        max_hits: Optional maximum number of individual regex matches to display.
        max_match_line_span: Maximum consecutive lines in a multiline regex
            search window. Windowing is applied when a document exceeds this
            span or the global short-document threshold.

    Returns:
        Number of individual regex matches found, or zero if extraction fails
        or there are no matches.
    """
    source_name = (
        f"{link_path}!/{display_name}"
        if link_path is not None and display_name is not None
        else display_name or str(path)
    )
    if max_hits == 0:
        return 0

    suffix = path.suffix.lower()
    is_image = suffix in SUPPORTED_IMAGE_EXTENSIONS
    ocr_enabled = is_image or use_ocr

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("%s: OCR enabled=%s", source_name, ocr_enabled)
        if is_image:
            logger.debug(
                "%s: standalone image OCR is enabled automatically", source_name
            )
        elif suffix not in OCR_DOCUMENT_EXTENSIONS:
            logger.debug(
                "%s: OCR skipped (format %s does not support OCR)",
                source_name,
                suffix or "<no extension>",
            )
        elif not use_ocr:
            logger.debug("%s: OCR skipped (--ocr was not requested)", source_name)

    try:
        # Convert every supported input format to the same list-of-lines representation.
        with track_ocr_activity(source_name) as ocr_activity:
            if use_ocr:
                lines = extract_text(
                    path,
                    use_ocr=True,
                    ocr_min_text=ocr_min_text,
                    ocr_lang=ocr_lang,
                )
            elif is_image:
                lines = extract_text(path, ocr_lang=ocr_lang)
            else:
                lines = extract_text(path)
    except Exception as exc:
        if logger.isEnabledFor(logging.DEBUG) and ocr_enabled:
            logger.debug("OCR unavailable for %s: %s", source_name, exc)
        logger.info(
            "%s: OCR attempted=%s; matching lines=0",
            source_name,
            bool(ocr_activity.attempts),
        )
        report_tool_message("warning", f"cannot read {source_name}: {exc}", source_name)
        return 0

    # Keep each regex hit separate so the limit counts matches, not lines.
    hit_spans: list[list[tuple[int, int, int]]] = []

    if (
        isinstance(pattern, regex.Pattern) or _contains_newline(pattern.pattern)
    ) and lines:
        text = "\n".join(lines)
        line_starts = []
        offset = 0
        for line in lines:
            line_starts.append(offset)
            offset += len(line) + 1

        if (
            len(lines) <= max_match_line_span
            and len(lines) <= MULTILINE_WINDOW_LINE_THRESHOLD
        ):
            windows = ((0, text),)
        else:
            windows = _iter_multiline_windows(
                text,
                lines,
                line_starts,
                max_match_line_span,
            )

        window_hits: list[tuple[tuple[int, int], list[tuple[int, int, int]]]] = []
        seen_match_keys: set[tuple[int, int]] = set()
        for window_offset, window_text in windows:
            for match in pattern.finditer(window_text):
                absolute_start = window_offset + match.start()
                absolute_end = window_offset + match.end()
                match_key = (absolute_start, absolute_end)
                if match_key in seen_match_keys:
                    continue
                seen_match_keys.add(match_key)

                start_line = bisect_right(line_starts, absolute_start) - 1
                end_line = bisect_right(line_starts, absolute_end) - 1
                spans = []
                for index in range(start_line, end_line + 1):
                    line_start = line_starts[index]
                    line_end = line_start + len(lines[index])
                    spans.append(
                        (
                            index,
                            max(absolute_start, line_start) - line_start,
                            min(absolute_end, line_end) - line_start,
                        )
                    )
                window_hits.append((match_key, spans))

        # A later overlapping window may find a match starting before a hit
        # found in an earlier window, so order and limit only after deduplication.
        window_hits.sort(key=lambda hit: hit[0])
        if max_hits is not None:
            window_hits = window_hits[:max_hits]
        hit_spans.extend(spans for _, spans in window_hits)
    else:
        for index, line in enumerate(lines):
            if max_hits is not None and len(hit_spans) >= max_hits:
                break
            for match in pattern.finditer(line):
                hit_spans.append(
                    [
                        (index, match.start(), match.end()),
                    ]
                )
                if max_hits is not None and len(hit_spans) >= max_hits:
                    break

    line_spans: list[list[tuple[int, int]]] = [[] for _ in lines]
    matched_indexes: set[int] = set()
    for hit in hit_spans:
        for index, start, end in hit:
            matched_indexes.add(index)
            line_spans[index].append((start, end))

    matches = sorted(matched_indexes)

    logger.info(
        "%s: OCR attempted=%s; matching lines=%d",
        source_name,
        bool(ocr_activity.attempts),
        len(matches),
    )

    if not matches:
        return 0

    # Merge overlapping context windows to avoid printing the same line twice.
    ranges = merge_ranges(
        [
            (
                max(0, index - before),
                min(len(lines) - 1, index + after),
            )
            for index in matches
        ]
    )

    if progress_enabled():
        print("\r\033[K", end="", file=sys.stderr)
    if link_path is not None and display_name is not None:
        output_name = f"!/{display_name}"
    else:
        output_name = display_name or ""
    print_file(link_path or path, output_name)

    for start, end in ranges:
        for index in range(start, end + 1):
            line_number = index + 1
            line = lines[index]

            if index in matched_indexes:
                # line contains a match:
                if matchlen is not None:
                    line = truncate_match_line(
                        line,
                        pattern,
                        matchlen,
                        red,
                        reset,
                        line_spans[index],
                    )
                else:
                    # Highlight every occurrence of the search pattern, if configured.
                    line = highlight_match_spans(line, line_spans[index], red, reset)

                print(f"{line_number}: {line}")
            else:
                # line does not contain match, just a context line:
                if matchlen is not None:
                    line = truncate_context_line(line, matchlen)
                print(f"{line_number}- {line}")

        # Separator after each match (only if there is context)
        if (start != end) and (before + after > 0):
            print("---")

    return len(hit_spans)
