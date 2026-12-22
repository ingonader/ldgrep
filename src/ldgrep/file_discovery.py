from collections import Counter
import os
import re
import sys
from pathlib import Path

from .archive_handling import ARCHIVE_SUFFIXES, archive_suffix
from .output import print_error, progress_enabled
from .regex_utils import (
    compile_pattern,
    find_excluded_directory_match,
    find_excluded_file_match,
    is_included_directory_path,
    parse_regex_spec,
)
from .archive_handling import (
    is_allowed_extension,
    show_candidate_id_progress,
    sort_paths,
)

SUPPORTED_IMAGE_EXTENSIONS = {
    ".bmp",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

PLAIN_TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".qmd",
    ".rmd",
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
}

SUPPORTED_EXTENSIONS = PLAIN_TEXT_EXTENSIONS | {
    ".pdf",
    ".doc",
    ".docx",
    ".rtf",
    ".odt",
    ".odp",
    ".ppt",
    ".pptx",
    ".xlsx",
    ".xls",
    ".ods",
} | SUPPORTED_IMAGE_EXTENSIONS

DEFAULT_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".rtf",
    ".odt",
    ".odp",
    ".pptx",
} | PLAIN_TEXT_EXTENSIONS

VALID_FORMATS = {extension.lstrip(".") for extension in SUPPORTED_EXTENSIONS}
IMAGE_EXTENSION_ALIASES = {"allimg", "images", "allimages"}


def _expand_image_extension_aliases(extension_spec: str | None) -> str | None:
    """Replace image pseudo-extensions with the supported image extensions.

    Args:
        extension_spec: Optional comma-separated extension specification,
            possibly prefixed with `+` or `^`.

    Returns:
        The specification with `allimg`, `images`, and `allimages` expanded
        to the supported image extensions.
    """
    if extension_spec is None:
        return None

    modifier = extension_spec[:1] if extension_spec.startswith(("+", "^")) else ""
    patterns = extension_spec[len(modifier) :].split(",")
    expanded_patterns = []
    image_extensions = [
        extension.removeprefix(".")
        for extension in sorted(SUPPORTED_IMAGE_EXTENSIONS)
    ]

    for pattern in patterns:
        if pattern.strip().casefold() in IMAGE_EXTENSION_ALIASES:
            expanded_patterns.extend(image_extensions)
        else:
            expanded_patterns.append(pattern)

    return modifier + ",".join(expanded_patterns)


def get_allowed_extensions(
    extension_spec: str | None,
) -> list[re.Pattern[str]]:
    """Compile extension patterns, including default modifiers.

    Args:
        extension_spec: Comma-separated regular expressions matched against
            file suffixes. A leading `+` adds patterns to the defaults, and a
            leading `^` removes matching extensions from the defaults. Empty
            entries select files without an extension for ordinary and `+`
            specifications. `allimg`, `images`, and `allimages` expand to all
            supported image extensions. `None` selects only the defaults.

    Returns:
        Compiled regular expressions for matching file suffixes, including the
        empty suffix when extensionless files are selected.
    """
    extension_spec = _expand_image_extension_aliases(extension_spec)
    modifier, extension_patterns = parse_regex_spec(
        extension_spec,
        re.IGNORECASE,
        empty_pattern=r"^$",
    )
    if extension_spec is not None and modifier is None:
        return extension_patterns

    allowed_extensions = []
    for extension in DEFAULT_EXTENSIONS:
        if modifier != "^" or not is_allowed_extension(
            extension, extension_patterns
        ):
            allowed_extensions.append(
                compile_pattern(re.escape(extension), re.IGNORECASE)
            )
    if modifier != "^":
        allowed_extensions.extend(extension_patterns)

    return allowed_extensions


def _literal_archive_suffixes(extension_spec: str | None) -> set[str]:
    """Return supported archive suffixes selected literally.

    Args:
        extension_spec: User-supplied comma-separated extension expressions.

    Returns:
        Normalized archive suffixes that were supplied as exact entries.
    """
    if extension_spec is None or extension_spec.startswith("^"):
        return set()

    extension_spec = _expand_image_extension_aliases(extension_spec)
    if extension_spec is None:
        return set()
    if extension_spec.startswith("+"):
        extension_spec = extension_spec[1:]

    literal_suffixes: set[str] = set()
    for extension in extension_spec.split(","):
        extension = extension.strip().lower()
        if not extension:
            continue
        suffix = extension if extension.startswith(".") else f".{extension}"
        if suffix in ARCHIVE_SUFFIXES:
            literal_suffixes.add(suffix)
    return literal_suffixes


def collect_files(
    inputs: list[str],
    formats: str | None = None,
    filename_pattern: re.Pattern[str] | None = None,
    sort_spec: str = "t",
    exclude_patterns: list[re.Pattern[str]] | None = None,
    excluded_paths: set[str] | None = None,
    excluded_path_patterns: dict[str, str] | None = None,
    pathname_patterns: list[re.Pattern[str]] | None = None,
    excluded_archive_formats: Counter[str] | None = None,
) -> list[Path]:
    """Find unique files matching extension, name, and directory filters.

    Directories are searched recursively. Nonexistent paths are reported to
    standard error and skipped.

    Args:
        inputs: File and directory paths to search.
        formats: Comma-separated extension regular expressions. A leading `+`
            adds to the default extensions, and a leading `^` removes matching
            extensions from the defaults. Empty entries select files without
            an extension. `allimg`, `images`, and `allimages` select all supported
            image extensions. `None` selects the default extensions.
        filename_pattern: Optional regular expression matched against each
            filename, including its extension.
        sort_spec: Sort key (`a`, `c`, `t`, or `u`) and optional reverse flag
            (`r`).
        exclude_patterns: Optional expressions matched against relative
            directory paths before they are traversed, and against file paths.
        excluded_paths: Optional set populated with paths excluded by these
            patterns.
        excluded_path_patterns: Optional mapping of excluded paths to the
            pattern that matched them.
        pathname_patterns: Optional expressions that only include matching
            relative directory paths. An empty list includes all paths.
        excluded_archive_formats: Optional counter populated with archive
            formats excluded from ordinary file candidates.

    Returns:
        Resolved matching file paths in the requested order.
    """

    allowed_extensions = get_allowed_extensions(formats)
    literal_archive_suffixes = _literal_archive_suffixes(formats)
    exclude_patterns = exclude_patterns or []
    pathname_patterns = pathname_patterns or []

    files = set()
    counted_archive_paths: set[Path] = set()

    def is_allowed_candidate(candidate: Path) -> bool:
        suffix = archive_suffix(candidate.name)
        if suffix is None:
            return is_allowed_extension(candidate.suffix, allowed_extensions)

        archive_suffix_matches = is_allowed_extension(suffix, allowed_extensions)
        if suffix in literal_archive_suffixes and archive_suffix_matches:
            return True

        if (
            archive_suffix_matches
            or is_allowed_extension(candidate.suffix, allowed_extensions)
        ) and excluded_archive_formats is not None:
            resolved_path = candidate.resolve()
            if resolved_path not in counted_archive_paths:
                counted_archive_paths.add(resolved_path)
                excluded_archive_formats[suffix.removeprefix(".")] += 1
        return False

    def record_excluded_file(candidate: Path, pattern: re.Pattern[str]) -> None:
        if excluded_paths is None:
            return
        excluded_path = str(
            Path(os.path.relpath(candidate.absolute(), Path.cwd()))
        )
        if excluded_path not in excluded_paths:
            excluded_paths.add(excluded_path)
            if excluded_path_patterns is not None:
                excluded_path_patterns[excluded_path] = pattern.pattern

    for item in inputs:
        path = Path(item).expanduser()

        if not path.exists():
            print_error(f"Warning: not found: {item}")
            continue

        if path.is_file():
            relative_path = Path(os.path.relpath(path.absolute(), Path.cwd()))
            excluded_match = find_excluded_directory_match(
                relative_path.parent, exclude_patterns
            )
            excluded_file_pattern = (
                None
                if excluded_match is not None
                else find_excluded_file_match(path.absolute(), exclude_patterns)
            )
            if excluded_match is not None and excluded_paths is not None:
                excluded_directory, exclude_pattern = excluded_match
                excluded_path = str(excluded_directory)
                if excluded_path not in excluded_paths:
                    excluded_paths.add(excluded_path)
                    if excluded_path_patterns is not None:
                        excluded_path_patterns[excluded_path] = exclude_pattern.pattern
            elif excluded_file_pattern is not None:
                record_excluded_file(path, excluded_file_pattern)
            if (
                excluded_match is None
                and excluded_file_pattern is None
                and is_included_directory_path(
                    relative_path.parent, pathname_patterns
                )
                and (
                    filename_pattern is None
                    or filename_pattern.search(path.name)
                )
                and is_allowed_candidate(path)
            ):
                files.add(path.resolve())
                file_cnt = len(files)
                show_candidate_id_progress(file_cnt, "files")
            continue

        if path.is_dir():
            search_root = path.absolute()
            excluded_root = find_excluded_directory_match(path.name, exclude_patterns)
            if excluded_root is not None:
                if excluded_paths is not None:
                    excluded_directory, exclude_pattern = excluded_root
                    excluded_path = str(Path(os.path.relpath(search_root, Path.cwd())))
                    if excluded_path not in excluded_paths:
                        excluded_paths.add(excluded_path)
                        if excluded_path_patterns is not None:
                            excluded_path_patterns[excluded_path] = (
                                exclude_pattern.pattern
                            )
            else:
                for current_root, dirnames, filenames in os.walk(search_root):
                    current_path = Path(current_root)
                    relative_root = current_path.relative_to(search_root)
                    kept_dirnames = []
                    for dirname in dirnames:
                        excluded_match = find_excluded_directory_match(
                            relative_root / dirname, exclude_patterns
                        )
                        if excluded_match is None:
                            kept_dirnames.append(dirname)
                        elif excluded_paths is not None:
                            excluded_directory, exclude_pattern = excluded_match
                            excluded_path = str(
                                Path(os.path.relpath(search_root, Path.cwd()))
                                / Path(str(excluded_directory))
                            )
                            if excluded_path not in excluded_paths:
                                excluded_paths.add(excluded_path)
                                if excluded_path_patterns is not None:
                                    excluded_path_patterns[excluded_path] = (
                                        exclude_pattern.pattern
                                    )
                    dirnames[:] = kept_dirnames
                    for filename in filenames:
                        candidate = current_path / filename
                        excluded_file_pattern = find_excluded_file_match(
                            candidate.absolute(), exclude_patterns
                        )
                        if excluded_file_pattern is not None:
                            record_excluded_file(candidate, excluded_file_pattern)
                            continue
                        if (
                            candidate.is_file()
                            and is_included_directory_path(
                                (
                                    search_root.name
                                    if current_path == search_root
                                    else current_path.relative_to(search_root)
                                ),
                                pathname_patterns,
                            )
                            and (
                                filename_pattern is None
                                or filename_pattern.search(candidate.name)
                            )
                            and is_allowed_candidate(candidate)
                        ):
                            files.add(candidate.resolve())
                            file_cnt = len(files)
                            show_candidate_id_progress(file_cnt, "files")

    if progress_enabled():
        print("\r\033[K", end="", file=sys.stderr)
    return sort_paths(files, sort_spec)
