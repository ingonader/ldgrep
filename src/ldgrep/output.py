from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import os
import re
import shutil
import sys
from pathlib import Path
from types import ModuleType
from urllib.parse import quote_from_bytes
import warnings

import webcolors

OCR_LOG_LEVEL = 5
logging.addLevelName(OCR_LOG_LEVEL, "OCR")
ANSI_BOLD = "\033[1m"
ANSI_RESET = "\033[0m"
MARKFILE_COLOR = "\033[34m"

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


def _highlight_filename(
    filename: str,
    patterns: list[re.Pattern[str]],
    color_enabled: bool,
    reset: str,
    displayed_filename: str | None = None,
    markfile_color: str | None = None,
) -> str:
    """Apply markfile patterns to a filename component.

    Args:
        filename: The unescaped filename text used for regex matching.
        patterns: Compiled regexes used to locate matching parts.
        color_enabled: Whether terminal color output is enabled.
        reset: ANSI reset sequence used to end each color span.
        displayed_filename: Optional encoded filename text shown in the URI.
        markfile_color: Optional color override; defaults to `MARKFILE_COLOR`.

    Returns:
        The filename with matching parts wrapped in the markfile color.
    """
    if not patterns or not color_enabled:
        return (
            displayed_filename
            if displayed_filename is not None
            else filename
        )

    spans = sorted(
        (match.start(), match.end())
        for pattern in patterns
        for match in pattern.finditer(filename)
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

    if displayed_filename is not None:
        merged_spans = [
            (
                len(quote_from_bytes(os.fsencode(filename[:start]), safe="/")),
                len(quote_from_bytes(os.fsencode(filename[:end]), safe="/")),
            )
            for start, end in merged_spans
        ]
        filename = displayed_filename

    return highlight_match_spans(
        filename, merged_spans, markfile_color or MARKFILE_COLOR, reset
    )


def _highlight_display_name(
    display_name: str,
    patterns: list[re.Pattern[str]],
    reset: str,
    markfile_color: str | None,
) -> str:
    """Mark filename components in an archive-member display name.

    Args:
        display_name: Display path containing archive members.
        patterns: Compiled regexes used to locate matching filename parts.
        reset: ANSI reset sequence used to end each color span.
        markfile_color: Optional color override; defaults to `MARKFILE_COLOR`.

    Returns:
        The display name with matching filename parts colored.
    """
    sections = []
    for section in display_name.split("!/"):
        components = section.split("/")
        components[-1] = _highlight_filename(
            components[-1], patterns, True, reset, markfile_color=markfile_color
        )
        sections.append("/".join(components))
    return "!/".join(sections)


def print_file(
    link_path: Path,
    output_name: str,
    markfile_patterns: list[re.Pattern[str]] | None = None,
    color_enabled: bool = False,
    reset: str = "",
    markfile_color: str | None = None,
) -> None:
    """Print a terminal-width separator followed by a file's display label.

    Args:
        link_path: Path used for the displayed file hyperlink.
        output_name: Optional name appended to the hyperlink, as for archive
            members.
        markfile_patterns: Optional regexes used to color filename components.
        color_enabled: Whether filename coloring is enabled.
        reset: ANSI reset sequence used to end each color span.
        markfile_color: Optional color override; defaults to `MARKFILE_COLOR`.
    """
    terminal_width = shutil.get_terminal_size(fallback=(80, 24)).columns
    print("=" * terminal_width)
    link = hyperlink(link_path)
    if markfile_patterns and color_enabled:
        uri = link[:-1]
        uri_prefix, _, uri_filename = uri.rpartition("/")
        uri_reset = f"{reset}{ANSI_BOLD}"
        marked_uri_filename = _highlight_filename(
            link_path.resolve().name,
            markfile_patterns,
            True,
            uri_reset,
            uri_filename,
            markfile_color,
        )
        link = f"{uri_prefix}/{marked_uri_filename} "
        output_name = _highlight_display_name(
            output_name, markfile_patterns, reset, markfile_color
        )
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
