#!/usr/bin/env python3

import argparse
import os
import textwrap
import re
import regex
import sys
import tomllib
from collections import Counter, deque
from pathlib import Path
import tempfile

import logging

from .archive_handling import (
    archive_member_names,
    archive_suffix,
    collect_archives,
    copy_archive_member,
    decompress_zstd_archive,
    is_searchable_archive_member,
)
from .file_discovery import (
    SUPPORTED_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
    DEFAULT_EXTENSIONS,
    get_allowed_extensions,
    collect_files,
)
from .regex_utils import (
    DEFAULT_EXCLUDE_DIRS_SPEC,
    compile_pattern,
    compile_single_regex,
    compile_exclude_patterns,
    compile_pathname_patterns,
)
from .output import (
    OCR_LOG_LEVEL,
    OutputCapture,
    print_error,
    progress_enabled,
    show_search_progress,
    configure_colors,
    parse_color as convert_color,
    write_html_output,
    write_markdown_output,
    ToolMessageCollector,
    report_tool_message,
    set_common_search_path,
)
from .text_matching import compile_search_pattern, search_file

_logging_handler: logging.Handler | None = None
_output_paths: list[Path] | None = None
_output_capture: OutputCapture | None = None


def parse_output_filename(value: str) -> str:
    """Validate that an output filename requests a supported format.

    Args:
        value: Output filename supplied on the command line.

    Returns:
        The unchanged filename when its extension selects HTML output.

    Raises:
        argparse.ArgumentTypeError: If the filename extension is unsupported.
    """
    if Path(value).suffix.lower() not in {".html", ".htm", ".md"}:
        raise argparse.ArgumentTypeError(
            "supported output formats are HTML (.html, .htm) and Markdown (.md)"
        )
    return value


def _option_is_provided(action: argparse.Action, argv: list[str]) -> bool:
    """Check whether argv explicitly supplies one of an action's options.

    Args:
        action: Parser action whose option strings are checked.
        argv: Command-line arguments to inspect.

    Returns:
        Whether any of the action's option strings appears in ``argv``.
    """
    for argument in argv:
        if argument == "--":
            return False
        for option in action.option_strings:
            if argument == option:
                return True
            if option.startswith("--") and argument.startswith(f"{option}="):
                return True
            if len(option) == 2 and option.startswith("-") and argument.startswith(
                option
            ):
                return True
    return False


def configure_logging(level: str = "WARNING") -> None:
    """Configure CLI logging.

    ldgrep log messages are sent to standard error.

    Args:
        level: Standard logging level name or the custom `OCR` level.
    """
    global _logging_handler

    logger = logging.getLogger("ldgrep")
    if _logging_handler is not None:
        logger.removeHandler(_logging_handler)
    _logging_handler = logging.StreamHandler(sys.stderr)
    _logging_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(_logging_handler)
    logger.setLevel(OCR_LOG_LEVEL if level == "OCR" else getattr(logging, level))
    logger.propagate = False


def parse_sort_spec(value: str) -> str:
    """Validate and normalize a candidate-file sort specification.

    The specification must contain one sort key (`a`, `c`, `t`, or `u`) and may
    include `r` to reverse the order. A value of `r` alone is normalized to
    `ar`, meaning reverse alphabetical order.

    Args:
        value: Sort key and optional reverse flag supplied on the command line.

    Returns:
        The validated sort specification, with `r` normalized to `ar` when
        provided alone.

    Raises:
        argparse.ArgumentTypeError: If the value contains an unsupported,
            repeated, or conflicting option.
    """
    if (
        not value
        or any(option not in "actur" for option in value)
        or len(set(value)) != len(value)
        or sum(option in "actu" for option in value) > 1
    ):
        raise argparse.ArgumentTypeError(
            "sort must contain one of 'a', 'c', 't', or 'u', optionally with 'r'"
        )

    if not any(option in "actu" for option in value):
        if value == "r":
            return "ar"
        raise argparse.ArgumentTypeError(
            "sort must contain one of 'a', 'c', 't', or 'u', optionally with 'r'"
        )

    return value


def parse_color(value: str) -> str:
    """Validate a user-supplied color for use as an argparse type.

    Args:
        value: CSS color name or RGB hexadecimal color.

    Returns:
        The ANSI truecolor escape sequence for the color.

    Raises:
        argparse.ArgumentTypeError: If the value is not a supported color.
    """
    try:
        return convert_color(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


class PreserveNewlinesFormatter(argparse.HelpFormatter):

    def _fill_text(self, text, width, indent):
        """Wrap help text while preserving paragraph and line breaks.

        Args:
            text: Help text to wrap.
            width: Maximum width for each wrapped line.
            indent: Prefix applied to each resulting line.

        Returns:
            The formatted text with one wrapped paragraph per original line.
        """
        return "\n".join(
            textwrap.fill(line, width, initial_indent=indent, subsequent_indent=indent)
            for line in text.splitlines()
        )

    def _split_lines(self, text, width):
        """Split help text into wrapped lines without collapsing line breaks.

        Args:
            text: Help text to split and wrap.
            width: Maximum width for each line.

        Returns:
            A list of wrapped lines for argparse rendering.
        """
        return [
            wrapped_line
            for line in text.splitlines()
            for wrapped_line in textwrap.wrap(line, width)
        ]


class ldgrepArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        """Display a formatted CLI usage error and exit.

        Args:
            message: Description of the argument validation problem.
        """
        print_error(self.format_usage().rstrip("\n"))
        print_error(f"{self.prog}: error: {message}")
        self.exit(2)


def _load_config_defaults(parser: ldgrepArgumentParser, argv: list[str]) -> None:
    """Load option defaults from the requested TOML configuration file.

    Args:
        parser: Parser whose option defaults are updated from the file.
        argv: Command-line arguments to inspect for ``--config``.
    """
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config")
    config_args, _ = config_parser.parse_known_args(argv)
    if config_args.config is None:
        return

    try:
        with Path(config_args.config).open("rb") as config_file:
            config = tomllib.load(config_file)
    except OSError as exc:
        parser.error(f"cannot read configuration file {config_args.config!r}: {exc}")
    except tomllib.TOMLDecodeError as exc:
        parser.error(f"invalid TOML configuration file {config_args.config!r}: {exc}")

    option_actions = {}
    for action in parser._actions:
        if not action.option_strings or action.dest in {"config", "help"}:
            continue
        option_actions[action.dest] = action
        for option_string in action.option_strings:
            key = (
                option_string[2:].replace("-", "_")
                if option_string.startswith("--")
                else option_string[1:]
            )
            option_actions[key] = action

    unknown_options = sorted(set(config) - option_actions.keys())
    if unknown_options:
        parser.error("unknown configuration option(s): " + ", ".join(unknown_options))

    defaults = {}
    configured_options = {}
    for name, value in config.items():
        action = option_actions[name]
        if action.dest in configured_options:
            parser.error(
                f"configuration options {configured_options[action.dest]!r} and "
                f"{name!r} both refer to {action.dest!r}"
            )
        configured_options[action.dest] = name
        config_value = value
        if action.dest == "output":
            if isinstance(value, str):
                output_values = [value]
            elif isinstance(value, list) and all(
                isinstance(item, str) for item in value
            ):
                output_values = value
            else:
                parser.error(
                    f"configuration option {name!r} must be a string or "
                    "an array of strings"
                )
            try:
                config_value = [
                    action.type(item) if action.type is not None else item
                    for item in output_values
                ]
            except (argparse.ArgumentTypeError, TypeError, ValueError) as exc:
                parser.error(
                    f"invalid value for configuration option {name!r}: {exc}"
                )
            if not _option_is_provided(action, argv):
                defaults[action.dest] = config_value
            continue

        if action.nargs == 0:
            valid_type = isinstance(value, bool)
            expected_type = "a boolean"
        elif action.type is int:
            valid_type = type(value) is int
            expected_type = "an integer"
        else:
            valid_type = isinstance(value, str)
            expected_type = "a string"
        if not valid_type:
            parser.error(f"configuration option {name!r} must be {expected_type}")

        try:
            value = action.type(value) if action.type is not None else value
        except (argparse.ArgumentTypeError, TypeError, ValueError) as exc:
            parser.error(f"invalid value for configuration option {name!r}: {exc}")
        if action.choices is not None and value not in action.choices:
            parser.error(
                f"invalid value for configuration option {name!r}: "
                f"choose from {', '.join(map(str, action.choices))}"
            )
        defaults[action.dest] = config_value

    parser.set_defaults(**defaults)


def _common_search_path(paths: list[str]) -> str:
    """Return the resolved directory prefix shared by all search arguments."""
    resolved_roots: list[str] = []
    for argument in paths:
        path = Path(argument).expanduser()
        resolved = path.resolve()
        resolved_roots.append(str(resolved if resolved.is_dir() else resolved.parent))
    if not resolved_roots:
        return str(Path(".").resolve())
    return os.path.commonpath(resolved_roots)


def _run_impl() -> int:
    """Run the command-line document search and return its process status.

    The command parses search options, discovers matching documents and
    optionally archive members, prints matching lines with context, and reports
    progress on standard error.

    Returns:
        `0` when at least one matching line is found, otherwise `1`.

    Raises:
        SystemExit: For invalid command-line arguments or invalid regular
            expressions, as handled by :mod:`argparse`.
    """
    parser = ldgrepArgumentParser(
        description=(
            "Search "
            + ", ".join([i[1:] for i in SUPPORTED_EXTENSIONS])
            + " as well as any other plain-text files "
            + "using regular expressions, or literal text with --fixed."
        ),
        formatter_class=PreserveNewlinesFormatter,
    )

    parser.add_argument(
        "--config",
        metavar="FILENAME",
        help=(
            "Load option defaults from a TOML configuration file. "
            + "Specifying options explicitly (via the flags listed below) "
            + "overrides these defaults."
        ),
    )

    parser.add_argument(
        "-o",
        "--output",
        action="append",
        type=parse_output_filename,
        metavar="FILENAME",
        help=(
            "Also write the search output to an HTML (.html, .htm) or "
            "Markdown (.md) file. May be specified more than once."
        ),
    )

    parser.add_argument(
        "pattern",
        help=(
            "Required. Pattern searched in the extracted text. "
            + "Use --fixed to treat it as literal text; then '\\n' is literal "
            + "and cross-line matching requires an actual newline. "
            + "In regex mode, expressions containing '\\n' can match across lines; otherwise "
            + "each line is searched independently."
        ),
    )

    parser.add_argument(
        "paths",
        nargs="*",
        default=["."],
        help=(
            "Optional. One or more files or directories. Directories are "
            + "searched recursively. Defaults to the current directory ('.')."
        ),
    )

    parser.add_argument(
        "-e",
        "--ext",
        type=str,
        default=None,
        metavar="REGEXES",
        help=(
            "Comma-separated regular expressions full-matched against file "
            + "suffixes, with or without the leading dot. For example, "
            + "'txt,md' selects .txt and .md, 'py|js' selects .py and .js, "
            + "'docx?' selects .doc and .docx, and `py,` selects .py and "
            + "extensionless files. \n"
            + "Defaults: \n'"
            + ",".join([i[1:] for i in DEFAULT_EXTENSIONS])
            + "';\n"
            + "Specifying this option replaces the defaults;\n"
            + "A leading '+' (for example, '+py,R,sh') adds patterns to defaults;\n"
            + "A leading '^' (for example, '^pdf,docx') removes matching extensions "
            + "from the defaults.\n"
            + "An empty entry selects files without an extension; ',' searches only "
            + "extensionless files, while 'py,' searches .py and "
            + "extensionless files.\n"
            + "Other supported extensions, such as '"
            + ",".join([i[1:] for i in (SUPPORTED_EXTENSIONS - DEFAULT_EXTENSIONS)])
            + "', must be explicitly requested. "
            + "Use 'allimg', 'images', or 'allimages' to select every supported "
            + "image extension."
        ),
    )

    parser.add_argument(
        "-f",
        "--filename",
        metavar="REGEX",
        help=(
            "Search only files whose name without its extension matches this "
            + "regular expression. For archives, it is applied to the archive "
            + "name (with its archive suffix removed) and separately to each "
            + "member-name stem."
        ),
    )

    parser.add_argument(
        "-p",
        "--pathname",
        default=None,
        metavar="REGEX",
        help=(
            "A regular expression matched against relative directory paths. "
            "Use '|' for alternatives. For archives, the expression is applied "
            "separately to the directory "
            "containing the archive and to directories within each member "
            "path; the paths are not combined. A matching directory and its "
            "contents are included. There are no default patterns, so all "
            "directory paths are included by default."
        ),
    )

    parser.add_argument(
        "--markpath",
        default=None,
        metavar="REGEX",
        help=(
            "A regular expression matched against the fully qualified path "
            "in the displayed file label, excluding the file:// prefix. Use "
            "'|' for alternatives. Matching parts are colored separately "
            "from content matches. There are no defaults."
        ),
    )

    parser.add_argument(
        "--markpathcolor",
        type=parse_color,
        default=None,
        metavar="COLOR",
        help=(
            "Set the --markpath highlight color using a CSS color name or "
            "#RGB/#RRGGBB hexadecimal value. Default: terminal blue."
        ),
    )

    parser.add_argument(
        "--matchcolor",
        type=parse_color,
        default=None,
        metavar="COLOR",
        help=(
            "Set the content-match color using a CSS color name or "
            "#RGB/#RRGGBB hexadecimal value. Default: terminal red."
        ),
    )

    parser.add_argument(
        "-x",
        "--exclude",
        default=None,
        metavar="REGEX",
        help=(
            "A regular expression matched against relative directory paths and file paths or names. "
            + "Use '|' for alternatives. For archives, the expression is "
            + "applied separately to the archive path and to each member path. "
            + "Matching files and directories (including their contents) are excluded.\n"
            + "Defaults: \n'"
            + DEFAULT_EXCLUDE_DIRS_SPEC
            + "'\n"
            + "Specifying an expression replaces the defaults.\n"
            + "A leading '+' adds the expression to the defaults.\n"
            + "A leading '^' removes matching defaults (for example, '^renv|venv' removes matching "
            + "renv and venv defaults).\n"
            + "Excluded paths are summarized by pattern; use --list-excluded to list them."
        ),
    )

    parser.add_argument(
        "--list-excluded",
        action="store_true",
        help=        "List each excluded file or directory path instead of summarizing by pattern.",
    )

    parser.add_argument(
        "-i",
        "--ignore-case",
        action="store_true",
        help=(
            "Ignore case in the content pattern, file-name pattern, and "
            + "directory pathname-inclusion and exclusion patterns, as well "
            + "as --markpath patterns."
        ),
    )

    parser.add_argument(
        "-F",
        "--fixed",
        action="store_true",
        help=(
            "Treat the content pattern literally; '\\n' is a backslash and n, "
            "not a line break."
        ),
    )

    parser.add_argument(
        "--fuzzy",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Allow up to N total insertions, deletions, or substitutions in the "
            "content pattern only. Fuzzy matches may cross lines, with newline "
            "characters counting as insertions. Default: 0."
        ),
    )

    parser.add_argument(
        "--re2",
        action="store_true",
        help=(
            "Use Google RE2 for the content pattern instead of Python's "
            "standard regular-expression engine. RE2 does not support fuzzy "
            "matching."
        ),
    )

    parser.add_argument(
        "-a",
        "--include-archives",
        action="store_true",
        help=(
            "Also inspect supported archive files found at the given paths "
            + "and search eligible members. Archive pathname filters apply to "
            + "the container's directory; member pathname filters apply "
            + "separately inside it. Ordinary files are searched first."
        ),
    )

    parser.add_argument(
        "--ocr",
        action="store_true",
        help=(
            "Use Tesseract OCR for inline, reference-style, and HTML "
            "images in Markdown, Quarto (.md, .markdown, and .qmd), "
            "R Markdown (.Rmd, including include_graphics), and embedded "
            "images in supported Office and OpenDocument files and PDFs. "
            "Selected standalone images are always OCRed."
        ),
    )

    parser.add_argument(
        "--ocr-min-text",
        type=int,
        default=100,
        metavar="CHARS",
        help=(
            "For PDFs, OCR each whole page when its extracted text contains "
            + "fewer than CHARS characters. Default: 100."
        ),
    )

    parser.add_argument(
        "--ocr-lang",
        type=str,
        default="eng+deu",
        metavar="LANG",
        help=("Tesseract language code(s), joined with '+'. " + "Default: eng+deu."),
    )

    parser.add_argument(
        "-B",
        "--before-context",
        type=int,
        default=0,
        metavar="N",
        help="Print up to N lines before each matching line. Default: 0.",
    )

    parser.add_argument(
        "-A",
        "--after-context",
        type=int,
        default=0,
        metavar="N",
        help="Print up to N lines after each matching line. Default: 0.",
    )

    parser.add_argument(
        "-C",
        "--context",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Print up to N lines before and after each match. This overrides "
            + "-A and -B if they are also supplied."
        ),
    )

    parser.add_argument(
        "--raw",
        action="store_true",
        help=(
            "Print lines without line numbers or context markers; retain range "
            "separators."
        ),
    )

    parser.add_argument(
        "-l",
        "--matchlen",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Limit displayed line excerpts to approximately CHARS characters, "
            + "centered on each match. A match longer than this value is kept "
            + "whole. Context-only lines are shortened from the beginning. "
            + "Must be a positive integer."
        ),
    )

    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        metavar="N",
        help="Limit the number of matching documents returned, including archive members.",
    )

    parser.add_argument(
        "--max-hits",
        type=int,
        default=None,
        metavar="N",
        help="Limit the number of individual regex matches displayed per document.",
    )

    parser.add_argument(
        "--sort",
        type=parse_sort_spec,
        default="t",
        choices=["a", "t", "c", "u", "ar", "tr", "cr", "ur"],
        help=(
            "Sort ordinary files and archives before searching. 'a' sorts "
            + "alphabetically by fully resolved path; 'c' by change time; "
            + "'t' by modification time (default); 'u' by last access time. "
            + "Time sorts place newest files first. Add 'r' to reverse the "
            + "selected order, e.g. 'tr' searches oldest-modified files first. "
            + "'r' alone reverses alphabetical order."
        ),
    )

    parser.add_argument(
        "-c",
        "--color",
        choices=["auto", "always", "never"],
        default="auto",
        help=(
            "Set match coloring to 'auto', 'always', or 'never'. 'auto' "
            + "(the default) uses color when standard output is a terminal."
        ),
    )

    parser.add_argument(
        "--log-level",
        type=str.upper,
        choices=("OCR", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default="WARNING",
        help=(
            "Set logging detail to OCR (include recognized text), DEBUG, INFO, "
            "WARNING (default), ERROR, or CRITICAL. Logs are written to standard "
            "error."
        ),
    )

    parser.add_argument(
        "--tool-warnings",
        choices=("show", "condense", "digest", "count", "hide"),
        default="hide",
        help=(
            "How to report warnings from document-processing tools: show each "
            "message, summarize messages and files (condense), summarize messages "
            "and counts (digest), a count by tool or file type, or hide them. "
            "Default: hide."
        ),
    )

    parser.add_argument(
        "--tool-errors",
        choices=("show", "condense", "digest", "count", "hide"),
        default="count",
        help=(
            "How to report errors from document-processing tools: show each "
            "message, summarize messages and files (condense), summarize messages "
            "and counts (digest), a count by tool or file type, or hide them. "
            "Default: count."
        ),
    )

    # Load file defaults before parsing; explicit command-line values override them.
    _load_config_defaults(parser, sys.argv[1:])

    # Parse and normalize command-line options before discovering input files.
    args = parser.parse_args()
    global _output_paths
    _output_paths = [Path(path) for path in args.output] if args.output else None
    if _output_paths is not None and _output_capture is not None:
        _output_capture.start_capture()
    configure_logging(args.log_level)
    tool_messages = ToolMessageCollector(args.tool_warnings, args.tool_errors)

    # for interactive debugging:
    # args = parser.parse_args(["-a", "ishmael", str(Path(os.getcwd()).parent.parent)])

    red, reset = configure_colors(args.color)
    if args.matchcolor is not None and red:
        red = args.matchcolor

    before = args.before_context
    after = args.after_context

    # The combined context option overrides the individual before/after values.
    if args.context is not None:
        before = after = args.context

    if before < 0 or after < 0:
        parser.error("Context values must be non-negative")

    if args.matchlen is not None and args.matchlen < 1:
        parser.error("Match length must be a positive integer")

    if args.max_docs is not None and args.max_docs < 0:
        parser.error("Maximum documents must be non-negative")

    if args.max_hits is not None and args.max_hits < 0:
        parser.error("Maximum hits must be non-negative")

    if args.ocr_min_text < 0:
        parser.error("OCR minimum text threshold must be non-negative")

    if args.fuzzy < 0:
        parser.error("Fuzzy error limit must be non-negative")

    if args.re2 and args.fuzzy:
        parser.error("--re2 cannot be used with --fuzzy")

    # Compile all expressions up front so invalid patterns fail before searching.
    try:
        pattern = compile_search_pattern(
            args.pattern,
            args.ignore_case,
            fuzzy=args.fuzzy,
            fixed=args.fixed,
            re2_engine=args.re2,
        )
    except ImportError as exc:
        parser.error(f"{exc}; install it with 'pip install google-re2'")
    except (re.error, regex.error) as exc:
        error_type = "RE2 " if args.re2 else ""
        parser.error(f"Invalid {error_type}regular expression: {exc}")

    filename_pattern = None
    if args.filename is not None:
        try:
            filename_pattern = compile_pattern(
                args.filename, re.IGNORECASE if args.ignore_case else 0
            )
        except re.error as exc:
            parser.error(f"Invalid filename regular expression: {exc}")

    try:
        allowed_extensions = get_allowed_extensions(args.ext)
    except re.error as exc:
        parser.error(f"Invalid extension regular expression: {exc}")

    try:
        exclude_patterns = compile_exclude_patterns(
            args.exclude,
            re.IGNORECASE if args.ignore_case else 0,
        )
    except re.error as exc:
        parser.error(f"Invalid directory exclusion regular expression: {exc}")

    try:
        pathname_patterns = compile_pathname_patterns(
            args.pathname,
            re.IGNORECASE if args.ignore_case else 0,
        )
    except re.error as exc:
        parser.error(f"Invalid pathname inclusion regular expression: {exc}")

    markpath_patterns = []
    if args.markpath is not None:
        try:
            markpath_pattern = compile_single_regex(
                args.markpath,
                re.IGNORECASE if args.ignore_case else 0,
            )
            if markpath_pattern is not None:
                markpath_patterns = [markpath_pattern]
        except re.error as exc:
            parser.error(f"Invalid markpath regular expression: {exc}")
    common_search_path = _common_search_path(args.paths)
    set_common_search_path(common_search_path)

    excluded_paths: set[str] = set()
    excluded_path_patterns: dict[str, str] = {}
    excluded_archive_formats: Counter[str] = Counter()

    # Discover ordinary files and archives separately because their contents
    # require different extraction paths.
    files = collect_files(
        args.paths,
        args.ext,
        filename_pattern,
        args.sort,
        exclude_patterns,
        excluded_paths,
        excluded_path_patterns,
        pathname_patterns,
        excluded_archive_formats,
    )
    files_unique_extensions = {path.suffix for path in files}
    archives = (
        collect_archives(
            args.paths,
            filename_pattern,
            args.sort,
            exclude_patterns,
            excluded_paths,
            excluded_path_patterns,
            pathname_patterns,
        )
        if args.include_archives
        else []
    )

    # Keep extracted nested archives alive until their searchable members have
    # been copied and searched.
    nested_archive_temp = (
        tempfile.TemporaryDirectory(prefix="ldgrep_nested_") if archives else None
    )
    nested_archive_root = (
        Path(nested_archive_temp.name) if nested_archive_temp is not None else None
    )
    nested_archive_count = 0
    decompressed_archive_count = 0

    # Filter archive members with the same extension policy used for normal files.
    archive_members = []
    archive_queue = deque((path, str(path), path) for path in archives)
    while archive_queue:
        archive_path, archive_display_path, link_path = archive_queue.popleft()
        archive_filter_display_path = (
            archive_display_path if archive_display_path != str(link_path) else None
        )
        archive_read_path = archive_path
        try:
            with tool_messages.capture(archive_display_path):
                if archive_suffix(archive_path.name) == ".tar.zst":
                    assert nested_archive_root is not None
                    decompressed_archive_count += 1
                    archive_read_path = (
                        nested_archive_root
                        / f"zstd_archive{decompressed_archive_count}.tar"
                    )
                    with archive_read_path.open("wb") as destination:
                        decompress_zstd_archive(archive_path, destination)
                archive_type, member_names = archive_member_names(archive_read_path)
        except Exception as exc:
            if archive_read_path != archive_path:
                archive_read_path.unlink(missing_ok=True)
            tool_messages.add(
                "warning",
                f"cannot read archive {archive_display_path}: {exc}",
                archive_display_path,
            )
            continue

        compressed_stream = archive_type == "compressed"
        for member_name in member_names:
            nested_suffix = archive_suffix(member_name)
            if nested_suffix is not None:
                # The member's directory filters apply before expanding its
                # contents; its full archive suffix determines its filename stem.
                member_extension = Path(member_name).suffix.lower()
                member_path_included = is_searchable_archive_member(
                    member_name,
                    [compile_pattern(re.escape(member_extension), 0)],
                    None,
                    exclude_patterns=exclude_patterns,
                    excluded_paths=excluded_paths,
                    archive_path=link_path,
                    excluded_path_patterns=excluded_path_patterns,
                    pathname_patterns=pathname_patterns,
                    archive_display_path=archive_filter_display_path,
                )
                nested_stem = member_name[: -len(nested_suffix)]
                if member_path_included and (
                    filename_pattern is None
                    or filename_pattern.search(Path(nested_stem).name)
                ):
                    assert nested_archive_root is not None
                    nested_archive_count += 1
                    nested_path = (
                        nested_archive_root
                        / f"archive{nested_archive_count}{nested_suffix}"
                    )
                    try:
                        with nested_path.open("wb") as destination:
                            copy_archive_member(
                                archive_read_path,
                                archive_type,
                                member_name,
                                destination,
                            )
                    except Exception as exc:
                        nested_path.unlink(missing_ok=True)
                        nested_display_path = f"{archive_display_path}!/{member_name}"
                        report_tool_message(
                            "warning",
                            f"cannot read {nested_display_path}: {exc}",
                            nested_display_path,
                        )
                    else:
                        archive_queue.append(
                            (
                                nested_path,
                                f"{archive_display_path}!/{member_name}",
                                link_path,
                            )
                        )

            if is_searchable_archive_member(
                member_name,
                allowed_extensions,
                filename_pattern,
                compressed_stream,
                exclude_patterns,
                excluded_paths,
                link_path,
                excluded_path_patterns,
                pathname_patterns,
                archive_filter_display_path,
            ):
                archive_members.append(
                    (
                        archive_read_path,
                        archive_type,
                        member_name,
                        compressed_stream,
                        archive_display_path,
                        link_path,
                    )
                )

    if excluded_paths:
        if args.list_excluded:
            paths = ", ".join(sorted(excluded_paths))
            print(f"Excluded {len(excluded_paths)} matching paths: {paths}")
        else:
            counts = Counter(excluded_path_patterns.values())
            summary = ", ".join(
                f"{pattern.replace(r'\.', '.')} ({counts[pattern]})"
                for pattern in sorted(counts)
            )
            print(f"Excluded matching patterns: {summary}")

    if excluded_archive_formats:
        summary = ", ".join(
            f"{archive_format} ({count})"
            for archive_format, count in sorted(excluded_archive_formats.items())
        )
        print(f"Excluded archive formats (from non-archive candidates): {summary}")

    if not files and not archives:
        print_error("No supported files found.")
        return 1

    # get filenames from archives, and their extentions:
    archive_members_filenames = [Path(i[2]) for i in archive_members]
    archive_members_unique_extensions = {i.suffix for i in archive_members_filenames}
    unique_extensions = files_unique_extensions | archive_members_unique_extensions
    unique_extensions_str = ",".join([i[1:] for i in unique_extensions])

    # Print number of files, and number of archives and their content-files.
    files_searched = 0
    files_total = len(files)
    if args.include_archives:
        print(
            f"Found {files_total} files, and {len(archives)} archives containing another {len(archive_members)} files..."
        )
        archive_note = ""
    else:
        archive_note = " (not searching archives)"
    print(f"Matched extentions in candidate files: {unique_extensions_str}")
    print(f"Searching {len(files)} candidate files...{archive_note}")

    total_hits = 0
    documents_returned = 0
    archive_members_searched = 0

    def search_ocr_options(path: Path) -> dict[str, object]:
        """Return the OCR settings that apply to this file.

        Args:
            path: Candidate document or standalone image.

        Returns:
            The language setting for standalone images, or OCR settings for
            documents when `--ocr` is enabled.
        """
        if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            return {"ocr_lang": args.ocr_lang}
        if args.ocr:
            return {
                "use_ocr": True,
                "ocr_min_text": args.ocr_min_text,
                "ocr_lang": args.ocr_lang,
            }
        return {}

    def search_hit_options() -> dict[str, int]:
        """Return the per-document hit limit, if the user configured one."""
        if args.max_hits is None:
            return {}
        return {"max_hits": args.max_hits}

    def search_display_options() -> dict[str, bool]:
        """Return optional display settings for per-document search output."""
        if args.raw:
            return {"raw": True}
        return {}

    def search_markpath_options() -> dict[str, object]:
        """Return path-marking patterns when the user supplied any.

        Returns:
            Markpath patterns and an optional color override, or an empty
            mapping when path marking is disabled.
        """
        if markpath_patterns:
            options: dict[str, object] = {
                "markpath_patterns": markpath_patterns,
            }
            if args.markpathcolor is not None:
                options["markpath_color"] = args.markpathcolor
            return options
        return {}

    # Search ordinary files first, updating progress after each completed file.
    for path in files:
        if args.max_docs is not None and documents_returned >= args.max_docs:
            break
        with tool_messages.capture(str(path)):
            hits = search_file(
                path,
                pattern,
                before,
                after,
                red,
                reset,
                args.matchlen,
                **search_ocr_options(path),
                **search_display_options(),
                **search_hit_options(),
                **search_markpath_options(),
            )
        total_hits += hits
        if hits:
            documents_returned += 1
        files_searched += 1
        show_search_progress(
            files_searched,
            len(files),
            path,
            bar_width=20,
            label="Files " if args.include_archives else "",
        )

    # Clear stderr for correct printing afterwards.
    if progress_enabled():
        print("\r\033[K", end="", file=sys.stderr)

    if args.include_archives:
        if files:
            if progress_enabled():
                print("\r\033[K", end="", file=sys.stderr)
        elif not files:
            show_search_progress(0, 0, "No ordinary files", label="Files ")
            if progress_enabled():
                print("\r\033[K", end="", file=sys.stderr)

        print(f"Searching {len(archive_members)} candidate files in archives...")

        # Extract each member to a temporary file before reusing search_file.
        if archive_members:
            with tempfile.TemporaryDirectory(prefix="ldgrep_archive_") as temp_dir:
                temp_root = Path(temp_dir)
                for index, (
                    archive_path,
                    archive_type,
                    member_name,
                    _,
                    archive_display_path,
                    link_path,
                ) in enumerate(archive_members, start=1):
                    if (
                        args.max_docs is not None
                        and documents_returned >= args.max_docs
                    ):
                        break
                    member_path = temp_root / f"member{Path(member_name).suffix}"
                    member_display_path = f"{archive_display_path}!/{member_name}"
                    display_name = member_name
                    if archive_display_path != str(link_path):
                        display_name = (
                            f"{archive_display_path[len(str(link_path)) + 2:]}!/"
                            f"{member_name}"
                        )
                    with tool_messages.capture(member_display_path):
                        try:
                            with member_path.open("wb") as destination:
                                copy_archive_member(
                                    archive_path,
                                    archive_type,
                                    member_name,
                                    destination,
                                )
                            member_hits = search_file(
                                member_path,
                                pattern,
                                before,
                                after,
                                red,
                                reset,
                                args.matchlen,
                                display_name=display_name,
                                link_path=link_path,
                                **search_ocr_options(member_path),
                                **search_display_options(),
                                **search_hit_options(),
                                **search_markpath_options(),
                            )
                            total_hits += member_hits
                            if member_hits:
                                documents_returned += 1
                        except Exception as exc:
                            report_tool_message(
                                "warning",
                                f"cannot read {member_display_path}: {exc}",
                                member_display_path,
                            )
                    archive_members_searched += 1

                    show_search_progress(
                        index,
                        len(archive_members),
                        link_path.name,
                        bar_width=20,
                        label="Archives ",
                    )
        elif not archive_members:
            show_search_progress(0, 0, "No matching archive members", label="Archives ")

    # Print newline on stderr for correct printing afterwards.
    if progress_enabled():
        print("\r\033[K", end="", file=sys.stderr)

    if nested_archive_temp is not None:
        nested_archive_temp.cleanup()
    tool_messages.print_summary()

    # Print summary of searched files.
    if args.include_archives:
        print(
            f"Searched {files_searched} files, and {len(archives)} archives "
            f"containing another {archive_members_searched} files."
        )
    else:
        print(f"Searched {files_searched} files (archives excluded by user).")

    return 0 if total_hits else 1


def _run() -> int:
    """Run the application while optionally capturing stdout for HTML output."""
    global _output_capture, _output_paths
    _output_paths = None
    original_stdout = sys.stdout
    captured_stdout = OutputCapture(original_stdout)
    _output_capture = captured_stdout
    sys.stdout = captured_stdout
    try:
        return _run_impl()
    finally:
        sys.stdout = original_stdout
        _output_capture = None
        set_common_search_path(None)
        if _output_paths is not None:
            output_text = captured_stdout.getvalue()
            for output_path in _output_paths:
                if output_path.suffix.lower() == ".md":
                    write_markdown_output(output_path, output_text)
                else:
                    write_html_output(output_path, output_text)


def main() -> int:
    """Run the command-line application, reporting user interruptions cleanly."""
    try:
        return _run()
    except KeyboardInterrupt:
        print_error("Interrupted by user")
        return 130


if __name__ == "__main__":
    sys.exit(main())
