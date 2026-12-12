import re
from pathlib import Path
from types import SimpleNamespace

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
        "=" * 40 + "\n"
        f"\r{path.resolve().as_uri()} \n"
        "1- before\n"
        "2: needle one\n"
        "3- between\n"
        "4: needle two\n"
        "5- after\n"
        "---\n"
    )
    assert captured.err == ""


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
        "=" * 40 + "\n"
        f"\r{path.resolve().as_uri()} \n"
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
        "=" * 40 + "\n"
        f"\r{path.resolve().as_uri()} \n"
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


@pytest.mark.parametrize(
    ("lines", "expression", "span"),
    [
        (["a", "b", "c", "d"], r"b\nc", 3),
        (["a", "b", "c", "d"], r"a\nb\nc", 3),
        (["a", "b", "c", "d"], r"c\nd", 3),
        (["a", "b", "c", "d", "e"], r"c\nd\ne", 3),
    ],
)
def test_search_file_finds_multiline_matches_in_overlapping_windows(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    lines: list[str],
    expression: str,
    span: int,
) -> None:
    monkeypatch.setattr(text_matching, "extract_text", lambda source: lines)

    count = text_matching.search_file(
        tmp_path / "fake.txt",
        text_matching.compile_search_pattern(expression),
        before=0,
        after=0,
        max_match_line_span=span,
    )

    assert count == 1
    assert capsys.readouterr().out


def test_search_file_deduplicates_matches_found_in_overlapping_windows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        text_matching, "extract_text", lambda source: ["a", "b", "c", "d", "e"]
    )

    count = text_matching.search_file(
        tmp_path / "fake.txt",
        text_matching.compile_search_pattern(r"b\nc"),
        before=0,
        after=0,
        max_match_line_span=3,
    )

    assert count == 1


def test_iter_multiline_windows_includes_tail_windows_with_absolute_offsets() -> None:
    lines = ["one", "two", "three", "four"]
    text = "\n".join(lines)
    line_starts = [0, 4, 8, 14]

    assert list(
        text_matching._iter_multiline_windows(text, lines, line_starts, 3)
    ) == [
        (0, "one\ntwo\nthree"),
        (4, "two\nthree\nfour"),
        (8, "three\nfour"),
        (14, "four"),
    ]


def test_search_file_keeps_identical_multiline_matches_at_distinct_offsets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        text_matching, "extract_text", lambda source: ["a", "b", "a", "b", "c"]
    )

    count = text_matching.search_file(
        tmp_path / "fake.txt",
        text_matching.compile_search_pattern(r"a\nb"),
        before=0,
        after=0,
        max_match_line_span=3,
    )

    assert count == 2


def test_search_file_reports_multiple_multiline_matches_in_one_window(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        text_matching, "extract_text", lambda source: ["a", "b", "a", "b", "c"]
    )

    count = text_matching.search_file(
        tmp_path / "fake.txt",
        text_matching.compile_search_pattern(r"a\nb"),
        before=0,
        after=0,
        max_match_line_span=5,
    )

    assert count == 2


def test_search_file_deduplicates_zero_length_matches_across_windows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        text_matching, "extract_text", lambda source: ["x", "x", "x", "x"]
    )

    count = text_matching.search_file(
        tmp_path / "fake.txt",
        text_matching.compile_search_pattern(r"(?=\n)|(?=x)"),
        before=0,
        after=0,
        max_match_line_span=2,
    )

    assert count == 7


@pytest.mark.parametrize(
    ("lines", "span", "expected_count"),
    [
        (["a", "a"], 3, 2),
        (["a", "a", "a"], 3, 3),
        (["a", "a", "a", "a"], 3, 5),
        ([], 3, 0),
    ],
)
def test_search_file_handles_multiline_document_lengths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    lines: list[str],
    span: int,
    expected_count: int,
) -> None:
    monkeypatch.setattr(text_matching, "extract_text", lambda source: lines)

    count = text_matching.search_file(
        tmp_path / "fake.txt",
        text_matching.compile_search_pattern(r"a\n|a"),
        before=0,
        after=0,
        max_match_line_span=span,
    )

    assert count == expected_count


def test_search_file_max_hits_counts_unique_multiline_matches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        text_matching, "extract_text", lambda source: ["a", "b", "a", "b", "c"]
    )

    count = text_matching.search_file(
        tmp_path / "fake.txt",
        text_matching.compile_search_pattern(r"a\nb"),
        before=0,
        after=0,
        max_hits=2,
        max_match_line_span=3,
    )

    assert count == 2


def test_search_file_window_matches_keep_document_relative_line_numbers(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        text_matching,
        "extract_text",
        lambda source: ["first", "second", "third", "fourth"],
    )

    count = text_matching.search_file(
        tmp_path / "fake.txt",
        text_matching.compile_search_pattern(r"third\nfourth"),
        before=0,
        after=0,
        max_match_line_span=2,
    )

    assert count == 1
    assert "3: third\n4: fourth\n" in capsys.readouterr().out


def test_search_file_default_multiline_span_is_ten_lines(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert text_matching.DEFAULT_MAX_MATCH_LINE_SPAN == 10
    lines = [str(index) for index in range(11)]
    monkeypatch.setattr(text_matching, "extract_text", lambda source: lines)

    count = text_matching.search_file(
        tmp_path / "fake.txt",
        text_matching.compile_search_pattern(r"0\n1\n2\n3\n4\n5\n6\n7\n8\n9"),
        before=0,
        after=0,
    )

    assert count == 1


def test_search_file_rejects_matches_spanning_more_than_configured_lines(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        text_matching, "extract_text", lambda source: ["a", "b", "c", "d"]
    )

    count = text_matching.search_file(
        tmp_path / "fake.txt",
        text_matching.compile_search_pattern(r"a\nb\nc"),
        before=0,
        after=0,
        max_match_line_span=2,
    )

    assert count == 0


def test_search_file_multiline_window_search_respects_case_insensitivity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        text_matching, "extract_text", lambda source: ["First", "SECOND", "third"]
    )

    count = text_matching.search_file(
        tmp_path / "fake.txt",
        text_matching.compile_search_pattern(r"first\nsecond", ignore_case=True),
        before=0,
        after=0,
        max_match_line_span=2,
    )

    assert count == 1


def test_search_file_fixed_multiline_pattern_works_across_windows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        text_matching,
        "extract_text",
        lambda source: ["prefix", "first", "second", "suffix"],
    )

    count = text_matching.search_file(
        tmp_path / "fake.txt",
        text_matching.compile_search_pattern("first\nsecond", fixed=True),
        before=0,
        after=0,
        max_match_line_span=2,
    )

    assert count == 1


def test_search_file_multiline_window_search_uses_fuzzy_regex_engine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        text_matching, "extract_text", lambda source: ["need", "le", "other"]
    )

    count = text_matching.search_file(
        tmp_path / "fake.txt",
        text_matching.compile_search_pattern("needle", fuzzy=1),
        before=0,
        after=0,
        max_match_line_span=2,
    )

    assert count == 1


def test_search_file_multiline_window_search_reproduces_greedy_regression(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        text_matching,
        "extract_text",
        lambda source: [
            "prefix",
            "ab",
            "middle",
            "middle",
            "middle",
            "ab",
            "suffix",
        ],
    )

    count = text_matching.search_file(
        tmp_path / "fake.txt",
        text_matching.compile_search_pattern(r"ab(.*\n.*){0,4}ab"),
        before=0,
        after=0,
        max_match_line_span=5,
    )

    assert count == 1


def test_search_file_formats_archive_member_link(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "archive.zip"
    _set_output_terminal_width(monkeypatch, terminal_width=40)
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
    )

    captured = capsys.readouterr()
    assert count == 1
    assert captured.out == (
        "=" * 40 + "\n"
        f"\r{path.resolve().as_uri()} !/folder/member.txt\n"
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
