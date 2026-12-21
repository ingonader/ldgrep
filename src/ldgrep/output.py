from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from html import escape
import logging
import re
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import TextIO
import warnings

import webcolors

OCR_LOG_LEVEL = 5
logging.addLevelName(OCR_LOG_LEVEL, "OCR")
ANSI_BOLD = "\033[1m"
ANSI_RESET = "\033[0m"
ANSI_DARK_GREY = "\033[38;5;238m"
MARKPATH_COLOR = "\033[34m"
_common_search_path: str | None = None


def set_common_search_path(path: str | None) -> None:
    """Set the shared search-root prefix used by file labels in this run."""
    global _common_search_path
    _common_search_path = path

_active_tool_capture: ContextVar[tuple["ToolMessageCollector", str] | None] = (
    ContextVar("active_tool_capture", default=None)
)


class ToolMessageCollector:
    """Capture and summarize warnings and errors from document-processing tools."""

    def __init__(self, warning_mode: str, error_mode: str) -> None:
        self.modes = {"warning": warning_mode, "error": error_mode}
        self.messages: dict[tuple[str, str, str | None, str], Counter[str]] = (
            defaultdict(Counter)
        )

    def add(
        self,
        level: str,
        message: str,
        source: str,
        count: int = 1,
        display_message: str | None = None,
        *,
        tool: str | None = None,
    ) -> None:
        """Record a diagnostic and its document type.

        Args:
            level: Either `warning` or `error`.
            message: Diagnostic text used for digest and condensed summaries.
            source: File path or archive-member name that produced the message.
            count: Number of occurrences represented by this diagnostic.
            display_message: Optional expanded message used by `show` mode.
            tool: Optional tool name used by the compact `count` mode.
        """
        mode = self.modes[level]
        if mode == "hide":
            return
        if mode == "show":
            print(
                f"{level.upper()}: {display_message or message}",
                file=sys.stderr,
                flush=True,
            )
            return
        member_name = source.rsplit("!/", maxsplit=1)[-1]
        document_type = Path(member_name).suffix.lower().removeprefix(".") or "text"
        self.messages[(level, document_type, tool, message)][source] += count

    @contextmanager
    def capture(self, source: str) -> Iterator[None]:
        """Capture tool log records and Python warnings while processing a source."""
        collector = self
        active_token = _active_tool_capture.set((self, source))

        class ToolLogHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                active = _active_tool_capture.get()
                if active is None or active[0] is not collector:
                    return
                if record.name == "ldgrep" or record.name.startswith("ldgrep."):
                    return
                level = "error" if record.levelno >= logging.ERROR else "warning"
                if record.levelno >= logging.WARNING:
                    collector.add(
                        level,
                        f"{record.name}: {record.getMessage()}",
                        active[1],
                        tool=record.name.partition(".")[0],
                    )

        root_logger = logging.getLogger()
        handler = ToolLogHandler()
        root_logger.addHandler(handler)
        try:
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                try:
                    yield
                finally:
                    for warning in caught_warnings:
                        collector.add(
                            "warning",
                            f"{warning.category.__name__}: {warning.message}",
                            source,
                        )
        finally:
            root_logger.removeHandler(handler)
            _active_tool_capture.reset(active_token)

    def print_summary(self) -> None:
        """Print the configured count, digest, or condensed summary."""
        for level in ("warning", "error"):
            mode = self.modes[level]
            if mode not in ("digest", "condense", "count"):
                continue
            messages = [
                (document_type, tool, message, sources)
                for (
                    message_level,
                    document_type,
                    tool,
                    message,
                ), sources in self.messages.items()
                if message_level == level
            ]
            if not messages:
                continue
            if mode == "count":
                counts: Counter[str] = Counter()
                for document_type, tool, _, sources in messages:
                    counts[tool or document_type] += sum(sources.values())
                summary = ", ".join(
                    f"{name} ({count})" for name, count in counts.items()
                )
                print(f"Tool {level}s: {summary}")
                continue
            print(f"Tool {level}s ({mode}):")
            for document_type, _, message, sources in sorted(
                messages, key=lambda item: (item[0], item[1] or "", item[2])
            ):
                print(f"  {document_type}: {message} ({sum(sources.values())})")
                if mode == "condense":
                    for source, count in sorted(sources.items()):
                        print(f"    {source} ({count})")


def report_tool_message(level: str, message: str, source: str) -> None:
    """Report a tool warning or error using the active capture policy."""
    active = _active_tool_capture.get()
    if active is None:
        print_error(f"{level.capitalize()}: {message}")
    else:
        active[0].add(level, message, source)


@contextmanager
def capture_pymupdf_diagnostics(pymupdf: ModuleType) -> Iterator[None]:
    """Route native MuPDF diagnostics through the active tool-message policy."""
    active = _active_tool_capture.get()
    if active is None:
        yield
        return

    mupdf = pymupdf.mupdf
    error_callback = mupdf.set_error_callback_s.printfn
    warning_callback = mupdf.set_warning_callback_s.printfn
    set_error_callback = mupdf.fz_set_error_callback
    set_warning_callback = mupdf.fz_set_warning_callback
    collector, source = active
    pending_warning: str | None = None

    def flush_pending_warning(repeat_count: int = 1) -> None:
        nonlocal pending_warning
        if pending_warning is None:
            return
        message = pending_warning
        if not message.startswith(("PDF warning:", "MuPDF warning:")):
            message = f"MuPDF warning: {message}"
        display_message = message
        if repeat_count > 1:
            display_message = f"{message} ... repeated {repeat_count} times..."
        collector.add(
            "warning",
            message,
            source,
            count=repeat_count,
            display_message=display_message,
            tool="MuPDF",
        )
        pending_warning = None

    def report_error(message: str) -> None:
        if not message.startswith(("PDF error:", "MuPDF error:")):
            message = f"MuPDF error: {message}"
        collector.add("error", message, source, tool="MuPDF")

    def report_warning(message: str) -> None:
        nonlocal pending_warning
        repetition = re.fullmatch(r"\.\.\. repeated (\d+) times\.\.\.", message)
        if repetition and pending_warning is not None:
            count = int(repetition.group(1))
            if count > 0:
                flush_pending_warning(count)
                return
        flush_pending_warning()
        pending_warning = message

    try:
        set_error_callback(report_error)
        set_warning_callback(report_warning)
        try:
            yield
        finally:
            try:
                mupdf.fz_flush_warnings()
            finally:
                flush_pending_warning()
    finally:
        set_error_callback(error_callback)
        set_warning_callback(warning_callback)


def configure_colors(mode: str) -> tuple[str, str]:
    """Choose ANSI color codes based on the requested color mode.

    Args:
        mode: One of `"always"`, `"never"`, or `"auto"`. Auto mode
            enables colors only when standard output is connected to a TTY.

    Returns:
        A pair containing the color-start and reset escape sequences, or two
        empty strings when color output is disabled.
    """
    # Auto mode avoids emitting terminal escapes when output is redirected.
    use_color = mode == "always" or (mode == "auto" and sys.stdout.isatty())

    if use_color:
        return "\033[31m", "\033[0m"

    return "", ""


def parse_color(value: str) -> str:
    """Convert a CSS color name or RGB hex value to a terminal color escape.

    Args:
        value: CSS named color or a `#RGB` or `#RRGGBB` hexadecimal color.

    Returns:
        An ANSI truecolor foreground escape sequence.

    Raises:
        ValueError: If `value` is not a supported color.
    """
    normalized = value.strip().lower()
    if re.fullmatch(r"#[0-9a-f]{3}", normalized):
        red, green, blue = (int(digit * 2, 16) for digit in normalized[1:])
    elif re.fullmatch(r"#[0-9a-f]{6}", normalized):
        red, green, blue = (
            int(normalized[index : index + 2], 16) for index in (1, 3, 5)
        )
    else:
        try:
            rgb = (
                (102, 51, 153)
                if normalized == "rebeccapurple"
                else webcolors.name_to_rgb(normalized)
            )
        except ValueError:
            raise ValueError(
                "expected a CSS color name or #RGB/#RRGGBB hexadecimal color"
            ) from None
        red, green, blue = rgb

    return f"\033[38;2;{red};{green};{blue}m"


def progress_enabled() -> bool:
    """Return whether terminal progress output is enabled.

    Returns:
        True when the ldgrep logger is configured for progress messages and both
        standard streams are attached to a TTY.
    """
    return (
        logging.getLogger("ldgrep").getEffectiveLevel() > logging.INFO
        and sys.stdout.isatty()
        and sys.stderr.isatty()
    )


def hyperlink(path: Path) -> str:
    """Format a file path as a file-URI label for search output."""
    uri = path.resolve().as_uri()
    return f"{uri} "


class OutputCapture:
    """Mirror stdout while retaining its text for an optional output file."""

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self.parts: list[str] = []
        self.capture_enabled = False

    def write(self, text: str) -> int:
        """Write text to the original stream and retain it for HTML output."""
        if self.capture_enabled:
            self.parts.append(text)
        return self.stream.write(text)

    def start_capture(self) -> None:
        """Retain subsequent writes for HTML output."""
        self.capture_enabled = True

    def flush(self) -> None:
        """Flush the original standard-output stream."""
        self.stream.flush()

    def isatty(self) -> bool:
        """Return whether the original standard-output stream is a terminal."""
        return self.stream.isatty()

    def getvalue(self) -> str:
        """Return all text written through this capture."""
        return "".join(self.parts)


def _html_text(text: str) -> str:
    """Convert ANSI-styled terminal output to an HTML fragment."""
    runs: list[tuple[str, bool, str | None]] = []
    bold = False
    color: str | None = None
    last_end = 0
    ansi = re.compile(r"\033\[([0-9;]*)m")

    def append_plain(value: str) -> None:
        if value:
            runs.append((value, bold, color))

    for match in ansi.finditer(text):
        append_plain(text[last_end : match.start()])
        codes = [int(code) if code else 0 for code in match.group(1).split(";")]
        index = 0
        while index < len(codes):
            code = codes[index]
            if code == 0:
                bold = False
                color = None
            elif code == 1:
                bold = True
            elif 30 <= code <= 37:
                color = {
                    30: "#000000",
                    31: "#ff0000",
                    32: "#008000",
                    33: "#808000",
                    34: "#0000ff",
                    35: "#800080",
                    36: "#008080",
                    37: "#c0c0c0",
                }[code]
            elif code == 38 and codes[index + 1 : index + 2] == [2]:
                if index + 4 < len(codes):
                    color = "#{:02x}{:02x}{:02x}".format(*codes[index + 2 : index + 5])
                    index += 4
            index += 1
        last_end = match.end()
    append_plain(text[last_end:])

    content = "".join(value for value, _, _ in runs)
    links = [
        (match.start(), match.end(), match.group())
        for match in re.finditer(r"file://[^\s]+", content)
    ]

    rendered: list[str] = []
    content_offset = 0
    link_index = 0
    for run, run_bold, run_color in runs:
        run_end = content_offset + len(run)
        position = content_offset
        while position < run_end:
            while link_index < len(links) and links[link_index][1] <= position:
                link_index += 1
            active_link = (
                links[link_index]
                if link_index < len(links)
                and links[link_index][0] <= position < links[link_index][1]
                else None
            )
            if active_link is not None:
                end = min(run_end, active_link[1])
            elif link_index < len(links) and links[link_index][0] < run_end:
                end = links[link_index][0]
            else:
                end = run_end

            value = escape(content[position:end].replace("\r", ""))
            style = []
            if run_color is not None:
                style.append(f"color: {run_color}")
            if run_bold:
                style.append("font-weight: bold")
            if style:
                value = f'<span style="{"; ".join(style)}">{value}</span>'
            if active_link is not None:
                value = f'<a href="{escape(active_link[2], quote=True)}">{value}</a>'
            rendered.append(value)
            position = end
        content_offset = run_end
    return "".join(rendered)


def _ansi_runs(text: str) -> list[tuple[str, bool, str | None]]:
    """Split text into plain text and ANSI bold/color runs."""
    runs: list[tuple[str, bool, str | None]] = []
    bold = False
    color: str | None = None
    last_end = 0
    ansi = re.compile(r"\033\[([0-9;]*)m")

    for match in ansi.finditer(text):
        value = text[last_end : match.start()]
        if value:
            runs.append((value, bold, color))
        codes = [int(code) if code else 0 for code in match.group(1).split(";")]
        index = 0
        while index < len(codes):
            code = codes[index]
            if code == 0:
                bold = False
                color = None
            elif code == 1:
                bold = True
            elif 30 <= code <= 37:
                color = {
                    30: "#000000",
                    31: "#ff0000",
                    32: "#008000",
                    33: "#808000",
                    34: "#0000ff",
                    35: "#800080",
                    36: "#008080",
                    37: "#c0c0c0",
                }[code]
            elif code == 38 and codes[index + 1 : index + 2] == [2]:
                if index + 4 < len(codes):
                    color = "#{:02x}{:02x}{:02x}".format(*codes[index + 2 : index + 5])
                    index += 4
            index += 1
        last_end = match.end()
    value = text[last_end:]
    if value:
        runs.append((value, bold, color))
    return runs


def _markdown_file_label(line: str) -> str:
    """Convert a captured file label into a Markdown link."""
    runs = _ansi_runs(line.replace("\r", "").strip())
    plain = "".join(value for value, _, _ in runs)
    uri_match = re.search(r"file://[^\s]+", plain)
    if uri_match is None:
        return escape(plain)

    uri = uri_match.group()
    markpath_spans: list[tuple[int, int]] = []
    offset = 0
    for value, _, color in runs:
        run_end = offset + len(value)
        if color is not None:
            markpath_spans.append((offset, run_end))
        offset = run_end

    rendered: list[str] = []
    position = 0
    for start, end in markpath_spans:
        if start > position:
            rendered.append(escape(plain[position:start]))
        rendered.append(f"=={escape(plain[start:end])}==")
        position = end
    if position < len(plain):
        rendered.append(escape(plain[position:]))

    label = "".join(rendered)
    if not label:
        label = escape(plain)
    return f"[{label}]({uri})"


def write_html_output(path: Path, text: str) -> None:
    """Write captured terminal output as a styled, linked HTML document."""
    title = escape(path.name)
    document = (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        f"<title>{title}</title>\n"
        "<style>body{font-family:monospace}pre{white-space:pre-wrap}"
        "a{color:inherit;text-decoration:underline}</style>\n"
        "</head>\n"
        "<body>\n"
        f"<pre>{_html_text(text)}</pre>\n"
        "</body>\n"
        "</html>\n"
    )
    path.write_text(document, encoding="utf-8")


def write_markdown_output(path: Path, text: str) -> None:
    """Write captured output as Markdown with HTML for extracted text.

    Args:
        path: Destination Markdown filename.
        text: Captured terminal output.
    """
    lines = text.replace("\r", "").splitlines()
    document_indexes: list[int] = []
    for index, line in enumerate(lines[:-1]):
        is_separator = bool(re.fullmatch(r"_+", line.strip())) or (
            line.strip() == "---"
        )
        if is_separator and "file://" in lines[index + 1]:
            document_indexes.append(index)

    preamble_lines = lines[: document_indexes[0]] if document_indexes else lines
    document_parts: list[str] = []
    if preamble_lines:
        preamble = "\n".join(preamble_lines).strip("\n")
        if preamble:
            document_parts.append(f"```\n{escape(preamble)}\n```")

    final_summaries: list[str] = []
    for document_index_position, separator_index in enumerate(document_indexes):
        document_parts.append("---")
        document_parts.append(_markdown_file_label(lines[separator_index + 1]))

        block_start = separator_index + 2
        block_end = (
            document_indexes[document_index_position + 1]
            if document_index_position + 1 < len(document_indexes)
            else len(lines)
        )
        block_lines = lines[block_start:block_end]
        extracted_lines = [
            line
            for line in block_lines
            if not re.match(r"Searched \d+ files\b", line)
        ]
        for line in block_lines:
            if re.match(r"Searched \d+ files\b", line):
                final_summaries.append(line)

        extracted = "\n".join(extracted_lines).strip("\n")
        if extracted:
            document_parts.append(f"<pre>{_html_text(extracted)}</pre>")

    if not document_indexes:
        extracted = text.replace("\r", "").strip("\n")
        if extracted:
            document_parts.append(f"<pre>{_html_text(extracted)}</pre>")
    if final_summaries:
        document_parts.append("\n".join(escape(line) for line in final_summaries))
    document = "\n\n".join(part for part in document_parts if part)
    if document:
        document += "\n"
    path.write_text(document, encoding="utf-8")


def highlight_match_spans(
    line: str,
    spans: list[tuple[int, int]],
    red: str,
    reset: str,
) -> str:
    """Wrap the matches in a string with the configured highlight escape codes.

    Args:
        line: Source string to render.
        spans: Zero-based `(start, end)` match ranges within the string.
        red: ANSI start sequence for highlighted matches; empty disables color.
        reset: ANSI reset sequence to end a highlight.

    Returns:
        The original string, optionally with its matching ranges wrapped in
        color codes.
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


def _matching_spans(
    text: str,
    patterns: list[re.Pattern[str]],
) -> list[tuple[int, int]]:
    """Return merged match spans for path-marking patterns.

    Args:
        text: Displayed path text to search.
        patterns: Compiled regexes used to locate matching parts.

    Returns:
        Sorted, non-overlapping match spans.
    """
    spans = sorted(
        (match.start(), match.end())
        for pattern in patterns
        for match in pattern.finditer(text)
    )
    merged_spans: list[tuple[int, int]] = []
    for start, end in spans:
        if merged_spans and start <= merged_spans[-1][1]:
            merged_spans[-1] = (
                merged_spans[-1][0],
                max(merged_spans[-1][1], end),
            )
        else:
            merged_spans.append((start, end))
    return merged_spans


def _common_uri_prefix_length(uri_path: str, common_path: str) -> int:
    """Return the URI prefix length including the separator slash."""
    common_uri = Path(common_path).resolve().as_uri()
    common_uri_path = common_uri[len("file://") :]
    if not common_uri_path.endswith("/"):
        common_uri_path += "/"
    if uri_path.startswith(common_uri_path):
        return len(common_uri_path)
    return 0


def print_file(
    link_path: Path,
    output_name: str,
    markpath_patterns: list[re.Pattern[str]] | None = None,
    color_enabled: bool = False,
    reset: str = "",
    markpath_color: str | None = None,
    common_path: str | None = None,
) -> None:
    """Print a terminal-width separator followed by a file's display label.

    Args:
        link_path: Path used for the displayed file hyperlink.
        output_name: Optional name appended to the hyperlink, as for archive
            members.
        markpath_patterns: Optional regexes used to color displayed path text.
        color_enabled: Whether path coloring is enabled.
        reset: ANSI reset sequence used to end each color span.
        markpath_color: Optional color override; defaults to `MARKPATH_COLOR`.
        common_path: Resolved search-root path to de-emphasize in the label.
    """
    terminal_width = shutil.get_terminal_size(fallback=(80, 24)).columns
    print("_" * terminal_width)
    link = hyperlink(link_path)
    uri = link[:-1]
    uri_scheme = "file://"
    uri_path = uri[len(uri_scheme) :]
    common_length = 0
    if common_path:
        common_length = _common_uri_prefix_length(uri_path, common_path)
    elif _common_search_path:
        common_length = _common_uri_prefix_length(
            uri_path,
            _common_search_path,
        )

    if markpath_patterns and color_enabled:
        displayed_path = f"{uri_path}{output_name}"
        uri_path_length = len(uri_path)
        spans = _matching_spans(displayed_path, markpath_patterns)
        uri_spans = [
            (start, min(end, uri_path_length))
            for start, end in spans
            if start < uri_path_length
        ]
        output_spans = [
            (max(start, uri_path_length) - uri_path_length, end - uri_path_length)
            for start, end in spans
            if end > uri_path_length
        ]
        if common_length:
            boundaries = {0, len(uri_path), common_length}
            for start, end in uri_spans:
                boundaries.update((start, end))
            marked_uri_path = ""
            for start, end in zip(sorted(boundaries), sorted(boundaries)[1:]):
                segment = uri_path[start:end]
                if any(
                    mark_start <= start and end <= mark_end
                    for mark_start, mark_end in uri_spans
                ):
                    marked_uri_path += (
                        f"{markpath_color or MARKPATH_COLOR}{segment}"
                        f"{reset}{ANSI_BOLD}"
                    )
                elif end <= common_length:
                    marked_uri_path += f"{ANSI_DARK_GREY}{segment}{reset}{ANSI_BOLD}"
                else:
                    marked_uri_path += segment
            link = f"{uri_scheme}{marked_uri_path} "
            print(f"\r{ANSI_BOLD}{link[:-1]} {output_name}{ANSI_BOLD}{ANSI_RESET}")
            return
        marked_uri_path = highlight_match_spans(
            uri_path,
            uri_spans,
            markpath_color or MARKPATH_COLOR,
            f"{reset}{ANSI_BOLD}",
        )
        output_name = highlight_match_spans(
            output_name,
            output_spans,
            markpath_color or MARKPATH_COLOR,
            reset,
        )
        link = f"{uri_scheme}{marked_uri_path} "
    elif common_length:
        common_part = uri_path[:common_length]
        remaining_part = uri_path[common_length:]
        link = f"{uri_scheme}{ANSI_DARK_GREY}{common_part}{ANSI_RESET}{ANSI_BOLD}{remaining_part}"
        print(f"\r{ANSI_BOLD}{link} {output_name}{ANSI_RESET}")
        return
    link = f"{ANSI_BOLD}{link[:-1]}{ANSI_RESET} "
    print(f"\r{link}{output_name}")


def print_error(message: str) -> None:
    """Print an error to stderr and mirror it to stdout when appropriate.

    Args:
        message: Text to display to the user.
    """
    print(message, file=sys.stderr)
    if not sys.stdout.isatty() and sys.stderr.isatty():
        print(message, file=sys.stdout)


def show_search_progress(
    current: int,
    total: int,
    filename: str,
    bar_width: int = 20,
    label: str = "",
) -> None:
    """Write a single-line progress indicator to standard error.

    Args:
        current: Number of completed items.
        total: Total number of items; zero displays a zero-percent bar.
        filename: Current filename or status text shown beside the bar.
        bar_width: Number of characters used for the progress bar.
        label: Optional prefix distinguishing progress categories.
    """
    filename = str(filename)
    terminal_width = shutil.get_terminal_size(fallback=(80, 24)).columns

    # Clamp available filename space to avoid negative padding on narrow terminals.
    fraction = current / total if total else 0
    filled = int(bar_width * fraction)
    bar = "#" * filled + "." * (bar_width - filled)

    prefix = f"\r{label}[{bar}] {fraction:6.1%} "
    available = max(0, terminal_width - len(prefix) - 1)

    # Truncate long filenames.
    if len(filename) > available:
        filename = (
            "..." + filename[-(available - 3) :]
            if available > 3
            else filename[:available]
        )

    message = prefix + filename

    if progress_enabled():
        print(message.ljust(terminal_width - 1), end="", file=sys.stderr, flush=True)
