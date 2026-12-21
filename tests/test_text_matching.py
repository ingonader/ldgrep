import re
import sys
from pathlib import Path
from types import SimpleNamespace

import regex
import pytest

from ldgrep import output, regex_utils, text_matching


def _set_output_terminal_width(
    monkeypatch: pytest.MonkeyPatch, terminal_width: int
) -> None:
    monkeypatch.setattr(
        output.shutil,
        "get_terminal_size",
        lambda fallback: SimpleNamespace(columns=terminal_width),
    )


@pytest.mark.parametrize(
    ("expression", "multiline"),
    [
        (r"first\nsecond", True),
        ("first\nsecond", True),
        (r"literal\\ntext", False),
        ("single line", False),
    ],
)
def test_compile_search_pattern_selects_multiline_mode(
    expression: str, multiline: bool
) -> None:
    pattern = text_matching.compile_search_pattern(expression)

    assert bool(pattern.flags & re.MULTILINE) is multiline


def test_compile_search_pattern_escapes_fixed_pattern() -> None:
    pattern = text_matching.compile_search_pattern("a.b", fixed=True)

    assert pattern.search("a.b") is not None
    assert pattern.search("axb") is None


def test_compile_search_pattern_uses_re2_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, bool, bool, bool]] = []

    class Options:
        case_sensitive = True
        log_errors = True
        one_line = True

    class Re2Error(Exception):
        pass

    def compile_re2(pattern: str, *, options: Options) -> re.Pattern[str]:
        calls.append(
            (
                pattern,
                options.case_sensitive,
                options.one_line,
                options.log_errors,
            )
        )
        flags = 0 if options.case_sensitive else re.IGNORECASE
        return re.compile(pattern, flags)

    monkeypatch.setitem(
        sys.modules,
        "re2",
        SimpleNamespace(Options=Options, error=Re2Error, compile=compile_re2),
    )

    pattern = text_matching.compile_search_pattern(
        "needle", ignore_case=True, re2_engine=True
    )

    assert calls == [("needle", False, False, False)]
    assert pattern.fullmatch("NEEDLE") is not None


def test_compile_search_pattern_re2_preserves_multiline_anchors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Options:
        case_sensitive = True
        one_line = False

    def compile_re2(pattern: str, *, options: Options) -> re.Pattern[str]:
        return re.compile(pattern)

    monkeypatch.setitem(
        sys.modules,
        "re2",
        SimpleNamespace(Options=Options, error=re.error, compile=compile_re2),
    )

    pattern = text_matching.compile_search_pattern(
        r"^first$\n^second$", re2_engine=True
    )

    assert pattern.search("first\nsecond") is not None


def test_compile_search_pattern_reports_re2_syntax_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Options:
        case_sensitive = True
        one_line = False

    class Re2Error(Exception):
        pass

    def compile_re2(pattern: str, *, options: Options) -> re.Pattern[str]:
        raise Re2Error("invalid perl operator: (?=")

    monkeypatch.setitem(
        sys.modules,
        "re2",
        SimpleNamespace(Options=Options, error=Re2Error, compile=compile_re2),
    )

    with pytest.raises(re.error, match=r"invalid perl operator"):
        text_matching.compile_search_pattern("(?=needle)", re2_engine=True)


@pytest.mark.parametrize(
    ("expression", "lines", "ignore_case", "expected_count", "expected_matches"),
    [
        (
            r"\b(?:cat|dog)\d{2}\b",
            ["a cat07", "DOG12", "dog1", "scatter99"],
            True,
            2,
            ["<cat07>", "<DOG12>"],
        ),
        (
            r"^BEGIN$\n^(?:cat|dog)\d{2}$\n^END$",
            [
                "before",
                "BEGIN",
                "cat07",
                "END",
                "middle",
                "BEGIN",
                "DOG12",
                "END",
                "after",
            ],
            True,
            2,
            ["<BEGIN>", "<cat07>", "<DOG12>", "<END>"],
        ),
        (
            r"start.*end",
            ["start middle end", "start", "end", "start x end"],
            False,
            2,
            ["<start middle end>", "<start x end>"],
        ),
    ],
)
def test_search_results_match_across_regex_engines(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    expression: str,
    lines: list[str],
    ignore_case: bool,
    expected_count: int,
    expected_matches: list[str],
) -> None:
    path = tmp_path / "engine-parity.txt"
    _set_output_terminal_width(monkeypatch, terminal_width=40)
    monkeypatch.setattr(text_matching, "extract_text", lambda source: lines)

    results: dict[str, tuple[int, str]] = {}
    for engine in ("re", "regex", "re2"):
        if engine == "regex":
            flags = regex.IGNORECASE if ignore_case else 0
            if "\n" in expression or r"\n" in expression:
                flags |= regex.MULTILINE
            pattern = regex.compile(expression, flags)
        else:
            pattern = text_matching.compile_search_pattern(
                expression,
                ignore_case=ignore_case,
                re2_engine=engine == "re2",
            )

        count = text_matching.search_file(
            path,
            pattern,
            before=0,
            after=0,
            red="<",
            reset=">",
        )
        results[engine] = (count, capsys.readouterr().out)

    assert results["re"] == results["regex"] == results["re2"]
    count, rendered_results = results["re"]
    assert count == expected_count
    for expected_match in expected_matches:
        assert expected_match in rendered_results


@pytest.mark.parametrize("expression", ["(?=needle)", r"(needle)\1"])
def test_compile_search_pattern_re2_rejects_unsupported_constructs(
    expression: str,
) -> None:
    with pytest.raises(re.error):
        text_matching.compile_search_pattern(expression, re2_engine=True)


def test_compile_search_pattern_rejects_re2_with_fuzzy_matching() -> None:
    with pytest.raises(ValueError, match="--re2 cannot be used with fuzzy matching"):
        text_matching.compile_search_pattern("needle", fuzzy=1, re2_engine=True)


@pytest.mark.parametrize(
    ("text", "fuzzy_counts"),
    [
        ("cart", (0, 1, 0)),
        ("ct", (0, 0, 1)),
        ("cut", (1, 0, 0)),
    ],
)
def test_compile_search_pattern_supports_fuzzy_edit_operations(
    text: str,
    fuzzy_counts: tuple[int, int, int],
) -> None:
    pattern = text_matching.compile_search_pattern("cat", fuzzy=1)

    match = pattern.fullmatch(text)
    assert match is not None
    assert match.fuzzy_counts == fuzzy_counts


def test_compile_search_pattern_fuzzy_supports_alternatives_and_classes() -> None:
    alternative = text_matching.compile_search_pattern("cat|dog", fuzzy=1)
    character_class = text_matching.compile_search_pattern("c[ae]t", fuzzy=1)

    assert alternative.fullmatch("dag") is not None
    assert character_class.fullmatch("cot") is not None


def test_compile_search_pattern_fuzzy_preserves_flags_and_explicit_newlines() -> None:
    pattern = text_matching.compile_search_pattern(
        r"first\nsecond",
        ignore_case=True,
        fuzzy=1,
    )

    assert pattern.fullmatch("FIRST\nsecond") is not None
    assert pattern.flags & re.IGNORECASE
    assert pattern.flags & re.MULTILINE


def test_compile_search_pattern_counts_inserted_newline_as_fuzzy_error() -> None:
    pattern = text_matching.compile_search_pattern("needle", fuzzy=1)

    match = pattern.fullmatch("need\nle")
    assert match is not None
    assert match.fuzzy_counts == (0, 1, 0)


def test_compile_pattern_uses_standard_regex_when_fuzzy_is_zero() -> None:
    default_pattern = regex_utils.compile_pattern("cat", 0)
    zero_pattern = regex_utils.compile_pattern("cat", 0, fuzzy=0)

    assert isinstance(default_pattern, re.Pattern)
    assert isinstance(zero_pattern, re.Pattern)
    assert default_pattern.fullmatch("cut") is None
    assert zero_pattern.fullmatch("cut") is None


@pytest.mark.parametrize(
    ("ranges", "expected"),
    [
        ([(5, 7), (1, 2), (3, 4), (10, 12)], [(1, 7), (10, 12)]),
        ([], []),
        ([(4, 4)], [(4, 4)]),
    ],
)
def test_merge_ranges(
    ranges: list[tuple[int, int]], expected: list[tuple[int, int]]
) -> None:
    assert text_matching.merge_ranges(ranges) == expected


def test_truncate_match_line_shows_centered_excerpts() -> None:
    line = "0123456789abcdefghij"

    assert (
        text_matching.truncate_match_line(line, re.compile(r"34|ef"), 6, "", "")
        == "...123456...cdefgh..."
    )


def test_truncate_match_line_keeps_long_matches_and_highlights() -> None:
    assert (
        text_matching.truncate_match_line(
            "0123456789abcdefghij", re.compile("3456789"), 4, "<", ">"
        )
        == "...<3456789>..."
    )

    assert (
        text_matching.truncate_match_line(
            "one hit two hit", re.compile("hit"), 20, "<", ">"
        )
        == "one <hit> two <hit>"
    )


def test_truncate_match_line_returns_empty_when_no_match() -> None:
    assert (
        text_matching.truncate_match_line(
            "nothing here", re.compile("missing"), 5, "", ""
        )
        == "..."
    )


@pytest.mark.parametrize(
    ("line", "matchlen", "expected"),
    [
        ("short", 5, "short"),
        ("long context line", 4, "long..."),
    ],
)
def test_truncate_context_line(line: str, matchlen: int, expected: str) -> None:
    assert text_matching.truncate_context_line(line, matchlen) == expected


def test_search_file_prints_matches_and_merged_context(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "fake.txt"
    _set_output_terminal_width(monkeypatch, terminal_width=40)
    monkeypatch.setattr(
        text_matching,
        "extract_text",
        lambda source: [
            "before",
            "needle one",
            "between",
            "needle two",
            "after",
        ],
    )

    count = text_matching.search_file(path, re.compile("needle"), before=1, after=1)

    captured = capsys.readouterr()
    assert count == 2
    assert captured.out == (
        "_" * 40 + "\n"
        f"\r\033[1m{path.resolve().as_uri()}\033[0m \n"
        "1- before\n"
        "2: needle one\n"
        "3- between\n"
        "4: needle two\n"
        "5- after\n"
        "---\n"
    )
    assert captured.err == ""


def test_search_file_right_aligns_line_numbers_to_document_length(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "fake.txt"
    _set_output_terminal_width(monkeypatch, terminal_width=40)
    lines = [f"line {number}" for number in range(1, 13)]
    lines[0] = "needle first"
    lines[9] = "needle tenth"
    monkeypatch.setattr(text_matching, "extract_text", lambda source: lines)

    count = text_matching.search_file(
        path, re.compile("needle"), before=1, after=1
    )

    captured = capsys.readouterr()
    assert count == 2
    assert captured.out == (
        "_" * 40 + "\n"
        f"\r\033[1m{path.resolve().as_uri()}\033[0m \n"
        " 1: needle first\n"
        " 2- line 2\n"
        "---\n"
        " 9- line 9\n"
        "10: needle tenth\n"
        "11- line 11\n"
        "---\n"
    )


def test_search_file_limits_regex_hits_without_limiting_context(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "fake.txt"
    _set_output_terminal_width(monkeypatch, terminal_width=40)
    monkeypatch.setattr(
        text_matching,
        "extract_text",
        lambda source: [
            "before",
            "needle one",
            "between",
            "needle two",
            "after",
        ],
    )

    count = text_matching.search_file(
        path,
        re.compile("needle"),
        before=1,
        after=1,
        max_hits=1,
    )

    captured = capsys.readouterr()
    assert count == 1
    assert captured.out == (
        "_" * 40 + "\n"
        f"\r\033[1m{path.resolve().as_uri()}\033[0m \n"
        "1- before\n"
        "2: needle one\n"
        "3- between\n"
        "---\n"
    )
    assert "needle two" not in captured.out


def test_search_file_max_hits_counts_occurrences_on_one_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "fake.txt"
    _set_output_terminal_width(monkeypatch, terminal_width=40)
    monkeypatch.setattr(
        text_matching,
        "extract_text",
        lambda source: ["needle needle", "next"],
    )

    count = text_matching.search_file(
        path,
        re.compile("needle"),
        before=0,
        after=1,
        red="<",
        reset=">",
        max_hits=1,
    )

    captured = capsys.readouterr()
    assert count == 1
    assert "1: <needle> needle\n2- next\n" in captured.out


def test_search_file_with_zero_max_hits_does_not_extract(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    def fail_extraction(source: Path) -> list[str]:
        pytest.fail("search should stop when max_hits is zero")

    monkeypatch.setattr(text_matching, "extract_text", fail_extraction)

    assert (
        text_matching.search_file(
            tmp_path / "fake.txt",
            re.compile("needle"),
            before=0,
            after=0,
            max_hits=0,
        )
        == 0
    )
    assert capsys.readouterr().out == ""


def test_search_file_matches_multiple_lines_and_highlights_each_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "fake.txt"
    _set_output_terminal_width(monkeypatch, terminal_width=40)
    monkeypatch.setattr(
        text_matching,
        "extract_text",
        lambda source: ["before", "start", "middle", "end", "after"],
    )

    count = text_matching.search_file(
        path,
        text_matching.compile_search_pattern(r"start\nmiddle\nend"),
        before=0,
        after=0,
        red="<",
        reset=">",
    )

    captured = capsys.readouterr()
    assert count == 1
    assert captured.out == (
        "_" * 40 + "\n"
        f"\r\033[1m{path.resolve().as_uri()}\033[0m \n"
        "2: <start>\n"
        "3: <middle>\n"
        "4: <end>\n"
    )


def test_search_file_fuzzy_match_spans_lines_with_newline_insertion(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "fake.txt"
    _set_output_terminal_width(monkeypatch, terminal_width=40)
    monkeypatch.setattr(
        text_matching,
        "extract_text",
        lambda source: ["need", "le"],
    )

    count = text_matching.search_file(
        path,
        text_matching.compile_search_pattern("needle", fuzzy=1),
        before=0,
        after=0,
        red="<",
        reset=">",
    )

    captured = capsys.readouterr()
    assert count == 1
    assert "1: <need>\n2: <le>\n" in captured.out


def test_search_file_multiline_anchors_match_each_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "fake.txt"
    monkeypatch.setattr(
        text_matching,
        "extract_text",
        lambda source: ["first", "second", "third"],
    )

    count = text_matching.search_file(
        path,
        text_matching.compile_search_pattern(r"^second$\n^third$"),
        before=0,
        after=0,
    )

    captured = capsys.readouterr()
    assert count == 1
    assert "2: second\n3: third\n" in captured.out


def test_search_file_dot_does_not_match_newline(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        text_matching,
        "extract_text",
        lambda source: ["first", "second"],
    )

    assert (
        text_matching.search_file(
            tmp_path / "fake.txt",
            text_matching.compile_search_pattern("first.*second\n"),
            before=0,
            after=0,
        )
        == 0
    )
    assert capsys.readouterr().out == ""


def test_search_file_formats_archive_member_link(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "archive.zip"
    _set_output_terminal_width(monkeypatch, terminal_width=40)
    monkeypatch.setattr(output, "MARKPATH_COLOR", "<file>")
    monkeypatch.setattr(text_matching, "extract_text", lambda source: ["fake match"])

    count = text_matching.search_file(
        path,
        re.compile("match"),
        before=0,
        after=0,
        red="<",
        reset=">",
        display_name="folder/member.txt",
        link_path=path,
        markpath_patterns=[re.compile("archive|member")],
    )

    captured = capsys.readouterr()
    assert count == 1
    assert captured.out == (
        "_" * 40 + "\n"
        f"\r\033[1m{path.resolve().as_uri().removesuffix('archive.zip')}"
        "<file>archive>\033[1m.zip\033[0m "
        "!/folder/<file>member>.txt\n"
        "1: fake <match>\n"
    )


def test_search_file_without_matches_prints_nothing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(text_matching, "extract_text", lambda source: ["fake text"])

    assert (
        text_matching.search_file(
            tmp_path / "fake.txt", re.compile("missing"), before=0, after=0
        )
        == 0
    )
    assert capsys.readouterr().out == ""


def test_search_file_reports_extraction_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    def fail_extraction(source: Path) -> list[str]:
        raise OSError("fake read failure")

    monkeypatch.setattr(text_matching, "extract_text", fail_extraction)
    path = tmp_path / "fake.txt"

    assert text_matching.search_file(path, re.compile("needle"), before=0, after=0) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"Warning: cannot read {path}: fake read failure" in captured.err
