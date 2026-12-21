import re
from pathlib import PurePath, PurePosixPath
from typing import overload

import regex

DEFAULT_EXCLUDE_DIRS = (
    r"/\.git/",
    r"/\.svn/",
    r"/\.hg/",
    r"/__pycache__/",
    r"/\.pytest_cache/",
    r"/\.mypy_cache/",
    r"/\.ruff_cache/",
    r"/\.tox/",
    r"/\.nox/",
    r"/node_modules/",
    r"/\.venv/",
    r"/venv/",
    r"/virtualenv/",
    r"/renv/library/",
    r"/renv/sandbox/",
    r"/\.next/",
    r"/\.nuxt/",
    r"/\.terraform/",
    r"/target/",
    r"/\.gradle/",
)
DEFAULT_EXCLUDE_DIRS_SPEC = ",".join(DEFAULT_EXCLUDE_DIRS)


@overload
def compile_pattern(pattern: str, flags: int) -> re.Pattern[str]: ...


@overload
def compile_pattern(
    pattern: str, flags: int, *, fuzzy: int
) -> re.Pattern[str] | regex.Pattern[str]: ...


def compile_pattern(
    pattern: str, flags: int, *, fuzzy: int = 0
) -> re.Pattern[str] | regex.Pattern[str]:
    """Compile a regular expression, optionally allowing fuzzy edits.

    Args:
        pattern: Regular expression source.
        flags: Flags passed unchanged to the selected regex compiler.
        fuzzy: Maximum insertions, deletions, and substitutions allowed.

    Returns:
        A compiled standard-library or fuzzy regular expression.

    Raises:
        re.error: If a standard regular expression is invalid.
        regex.error: If a fuzzy regular expression is invalid.
    """
    if fuzzy < 0:
        raise ValueError("fuzzy must be non-negative")
    if fuzzy == 0:
        return re.compile(pattern, flags)

    fuzzy_pattern = f"(?:{pattern}){{e<={fuzzy}}}"
    return regex.compile(
        fuzzy_pattern,
        flags | regex.BESTMATCH | regex.VERSION0,
    )


def compile_regex_list(
    value: str,
    flags: int = 0,
    *,
    empty_pattern: str | None = None,
) -> list[re.Pattern[str]]:
    """Compile comma-separated regular expressions into a list of patterns.

    Empty entries are ignored unless ``empty_pattern`` is provided, in which
    case they compile as that expression.

    Args:
        value: Comma-separated regular expressions to compile.
        flags: Flags passed to :func:`re.compile` for each expression.
        empty_pattern: Expression to use for empty entries. If ``None``,
            empty entries are skipped.

    Returns:
        Compiled regular expression patterns, in input order.

    Raises:
        re.error: If any expression is invalid.
    """
    patterns = []
    for expression in value.split(","):
        expression = expression.strip()
        if not expression:
            if empty_pattern is None:
                continue
            expression = empty_pattern
        patterns.append(compile_pattern(expression, flags))
    return patterns


def compile_single_regex(
    value: str,
    flags: int = 0,
) -> re.Pattern[str] | None:
    """Compile one regular expression, treating an empty value as no pattern.

    Args:
        value: Regular expression source.
        flags: Flags passed to :func:`re.compile`.

    Returns:
        The compiled expression, or ``None`` if ``value`` is empty.

    Raises:
        re.error: If the expression is invalid.
    """
    expression = value.strip()
    return compile_pattern(expression, flags) if expression else None


def parse_regex_spec(
    value: str | None,
    flags: int = 0,
    *,
    empty_pattern: str | None = None,
) -> tuple[str | None, list[re.Pattern[str]]]:
    """Parse and compile a comma-separated regex specification.

    A leading ``+`` or ``^`` is removed and returned as the modifier. Callers
    use ``+`` to add patterns to defaults and ``^`` to remove matching defaults.

    Args:
        value: Comma-separated regular expressions, or ``None``.
        flags: Flags passed to :func:`re.compile`.
        empty_pattern: Pattern used for empty entries. Empty entries are
            ignored when this is ``None`` or when ``value`` uses ``^``.

    Returns:
        A tuple containing the optional modifier and the compiled patterns.
        If ``value`` is ``None``, returns ``(None, [])``.

    Raises:
        re.error: If any expression is invalid.
    """
    if value is None:
        return None, []

    modifier = value[0] if value.startswith(("+", "^")) else None
    if modifier is not None:
        value = value[1:]

    return modifier, compile_regex_list(
        value,
        flags,
        empty_pattern=empty_pattern if modifier != "^" else None,
    )


def compile_exclude_patterns(
    value: str | None,
    flags: int = 0,
) -> list[re.Pattern[str]]:
    """Compile file and directory exclusions with optional default modifiers.

    Args:
        value: An exclusion regex, or ``None`` to use only the defaults.
            Without a prefix, the supplied expression replaces the defaults;
            ``+`` adds it to them, and ``^`` removes matching defaults.
        flags: Flags passed to :func:`re.compile`.

    Returns:
        Compiled exclusion patterns.

    Raises:
        re.error: If any supplied expression is invalid.
    """
    if value is None:
        return compile_regex_list(DEFAULT_EXCLUDE_DIRS_SPEC, flags)

    modifier = value[0] if value.startswith(("+", "^")) else None
    expression = value[1:] if modifier is not None else value
    pattern = compile_single_regex(expression, flags)
    patterns = [pattern] if pattern is not None else []
    if modifier is None:
        return patterns

    default_patterns = compile_regex_list(DEFAULT_EXCLUDE_DIRS_SPEC, flags)
    if modifier == "+":
        return default_patterns + patterns

    return [
        default
        for default in default_patterns
        if not any(pattern.search(default.pattern) for pattern in patterns)
    ]


def compile_pathname_patterns(
    value: str | None,
    flags: int = 0,
) -> list[re.Pattern[str]]:
    """Compile a pathname inclusion expression.

    Args:
        value: A relative-directory regular expression, or ``None`` to include
            all paths.
        flags: Flags passed to :func:`re.compile`.

    Returns:
        The compiled pathname-inclusion expression, if provided. There are no
        defaults or default-set modifiers.

    Raises:
        re.error: If any supplied expression is invalid.
    """
    if value is None:
        return []
    pattern = compile_single_regex(value, flags)
    return [pattern] if pattern is not None else []


def find_directory_match(
    relative_path: str | PurePosixPath,
    patterns: list[re.Pattern[str]],
) -> tuple[PurePosixPath, re.Pattern[str]] | None:
    """Find the first relative directory prefix matching a pattern.

    Each directory prefix is checked in plain, trailing-slash, and
    slash-delimited forms. Prefixes and patterns are considered in order.

    Args:
        relative_path: Relative directory path whose prefixes to check.
        patterns: Compiled expressions used to match directory paths.

    Returns:
        A tuple containing the matching prefix and pattern, or ``None``.
    """
    path = PurePosixPath(str(relative_path).replace("\\", "/"))
    parts = [part for part in path.parts if part not in {".", "/", ""}]
    for end in range(1, len(parts) + 1):
        prefix = "/".join(parts[:end])
        candidates = (prefix, prefix + "/", "/" + prefix + "/")
        for pattern in patterns:
            if any(pattern.search(candidate) for candidate in candidates):
                return PurePosixPath(prefix), pattern
    return None


def is_included_directory_path(
    relative_path: str | PurePosixPath,
    pathname_patterns: list[re.Pattern[str]],
) -> bool:
    """Return whether a relative directory path is included.

    An empty pattern list includes every path.
    """
    return not pathname_patterns or find_directory_match(
        relative_path, pathname_patterns
    ) is not None


def is_excluded_directory_path(
    relative_path: str | PurePosixPath,
    exclude_patterns: list[re.Pattern[str]],
) -> bool:
    """Check whether any directory in a relative path matches an exclusion.

    Each directory prefix is tested in its plain, trailing-slash, and
    slash-delimited forms.

    Args:
        relative_path: Relative path whose directory components to check.
        exclude_patterns: Compiled expressions used to match directory paths.

    Returns:
        ``True`` if any directory component matches an expression; otherwise,
        ``False``.
    """
    return find_excluded_directory_path(relative_path, exclude_patterns) is not None


def find_excluded_directory_path(
    relative_path: str | PurePosixPath,
    exclude_patterns: list[re.Pattern[str]],
) -> PurePosixPath | None:
    """Return the first directory prefix matching an exclusion pattern.

    Args:
        relative_path: Relative path whose directory components to check.
        exclude_patterns: Compiled expressions used to match directory paths.

    Returns:
        The matching directory prefix, or ``None`` if no directory is excluded.
    """
    match = find_excluded_directory_match(relative_path, exclude_patterns)
    return match[0] if match is not None else None


def find_excluded_directory_match(
    relative_path: str | PurePosixPath,
    exclude_patterns: list[re.Pattern[str]],
) -> tuple[PurePosixPath, re.Pattern[str]] | None:
    """Find the first directory prefix and exclusion pattern that match.

    Each directory prefix is checked in its plain, trailing-slash, and
    slash-delimited forms. Prefixes and patterns are considered in order.

    Args:
        relative_path: Relative path whose directory components to check.
        exclude_patterns: Compiled expressions used to match directory paths.

    Returns:
        A tuple containing the matching directory prefix and regex pattern, or
        ``None`` if no directory is excluded.
    """
    return find_directory_match(relative_path, exclude_patterns)


def find_excluded_file_match(
    file_path: str | PurePath,
    exclude_patterns: list[re.Pattern[str]],
) -> re.Pattern[str] | None:
    """Find an exclusion pattern matching a file path or its filename.

    The full path, a slash-prefixed form, and the filename alone are checked
    so expressions can target paths as well as specific names.

    Args:
        file_path: File path to check.
        exclude_patterns: Compiled expressions used to match file paths.

    Returns:
        The first matching pattern, or ``None`` if no pattern matches.
    """
    normalized_path = str(file_path).replace("\\", "/")
    filename = PurePosixPath(normalized_path).name
    candidates = (normalized_path, "/" + normalized_path.lstrip("/"), filename)
    for pattern in exclude_patterns:
        if any(pattern.search(candidate) for candidate in candidates):
            return pattern
    return None
