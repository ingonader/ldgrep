import argparse
from collections import Counter
from io import BytesIO
import logging
import re
import sys
import warnings
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldgrep import ldgrep, output
from ldgrep import text_extraction


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("a", "a"),
        ("c", "c"),
        ("t", "t"),
        ("u", "u"),
        ("ar", "ar"),
        ("ra", "ra"),
        ("tr", "tr"),
        ("r", "ar"),
    ],
)
def test_parse_sort_spec_accepts_valid_values(value: str, expected: str) -> None:
    assert ldgrep.parse_sort_spec(value) == expected


@pytest.mark.parametrize("value", ["", "x", "aa", "rr", "ac", "arx", "ca"])
def test_parse_sort_spec_rejects_invalid_values(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        ldgrep.parse_sort_spec(value)


def _prepare_cli(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(ldgrep.sys, "argv", ["ldgrep", *args])
    monkeypatch.setattr(
        ldgrep,
        "configure_logging",
        lambda level="WARNING": logging.getLogger("ldgrep").setLevel(logging.WARNING),
    )
    monkeypatch.setattr(ldgrep, "configure_colors", lambda color: ("<", ">"))
    monkeypatch.setattr(ldgrep, "progress_enabled", lambda: False)
    monkeypatch.setattr(ldgrep, "show_search_progress", lambda *args, **kwargs: None)


def test_config_sets_defaults_and_command_line_overrides_them(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    config = tmp_path / "ldgrep.toml"
    config.write_text(
        'i = true\n'
        'c = "never"\n'
        "B = 1\n"
        'markpath = "document"\n'
        'markpathcolor = "AliceBlue"\n',
        encoding="utf-8",
    )
    document = tmp_path / "document.md"
    document.write_text("before\nNEEDLE\n", encoding="utf-8")
    colors: list[str] = []
    _prepare_cli(
        monkeypatch,
        "--config",
        str(config),
        "--color",
        "always",
        "needle",
        str(document),
    )
    monkeypatch.setattr(
        ldgrep,
        "configure_colors",
        lambda color: (colors.append(color) or ("<", ">")),
    )

    assert ldgrep._run() == 0

    assert colors == ["always"]
    captured = capsys.readouterr().out
    assert "NEEDLE" in captured
    assert "before" in captured
    assert "\033[38;2;240;248;255m" in captured


@pytest.mark.parametrize(
    ("contents", "expected_message"),
    [
        ("unknown_option = true\n", "unknown configuration option"),
        ("color = 1\n", "configuration option 'color' must be a string"),
        (
            "output = [1]\n",
            "configuration option 'output' must be a string or an array of strings",
        ),
        ('color = "invalid"\n', "invalid value for configuration option 'color'"),
        ('ignore_case = "yes"\n', "configuration option 'ignore_case' must be a boolean"),
        ("ignore_case = true\ni = false\n", "both refer to 'ignore_case'"),
        ("color = [\n", "invalid TOML configuration file"),
    ],
)
def test_run_rejects_invalid_config(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    contents: str,
    expected_message: str,
) -> None:
    config = tmp_path / "ldgrep.toml"
    config.write_text(contents, encoding="utf-8")
    _prepare_cli(monkeypatch, "--config", str(config), "needle")

    with pytest.raises(SystemExit) as exc_info:
        ldgrep._run()

    assert exc_info.value.code == 2
    assert expected_message in capsys.readouterr().err


def test_run_reports_missing_config_file(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    missing_config = tmp_path / "missing.toml"
    _prepare_cli(monkeypatch, "--config", str(missing_config), "needle")

    with pytest.raises(SystemExit) as exc_info:
        ldgrep._run()

    assert exc_info.value.code == 2
    assert "cannot read configuration file" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("arguments", "expected_message"),
    [
        (["[", "input"], "Invalid regular expression:"),
        (
            ["needle", "input", "--filename", "["],
            "Invalid filename regular expression:",
        ),
        (["needle", "input", "--ext", "["], "Invalid extension regular expression:"),
        (
            ["needle", "input", "--exclude", "["],
            "Invalid directory exclusion regular expression:",
        ),
        (
            ["needle", "input", "--pathname", "["],
            "Invalid pathname inclusion regular expression:",
        ),
        (
            ["needle", "input", "--markpath", "["],
            "Invalid markpath regular expression:",
        ),
        (
            ["needle", "input", "--markpathcolor", "not-a-color"],
            "expected a CSS color name",
        ),
        (
            ["needle", "input", "--matchcolor", "not-a-color"],
            "expected a CSS color name",
        ),
        (
            ["needle", "input", "-o", "results.txt"],
            "supported output formats are HTML",
        ),
        (["needle", "input", "-B", "-1"], "Context values must be non-negative"),
        (["needle", "input", "-l", "0"], "Match length must be a positive integer"),
        (
            ["needle", "input", "--max-docs", "-1"],
            "Maximum documents must be non-negative",
        ),
        (["needle", "input", "--max-hits", "-1"], "Maximum hits must be non-negative"),
        (
            ["needle", "input", "--ocr-min-text", "-1"],
            "OCR minimum text threshold must be non-negative",
        ),
        (
            ["needle", "input", "--fuzzy", "-1"],
            "Fuzzy error limit must be non-negative",
        ),
        (
            ["needle", "input", "--fuzzy", "invalid"],
            "invalid int value",
        ),
        (
            ["needle", "input", "--re2", "--fuzzy", "1"],
            "--re2 cannot be used with --fuzzy",
        ),
    ],
)
def test_run_rejects_invalid_arguments(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    expected_message: str,
) -> None:
    _prepare_cli(monkeypatch, *arguments)

    with pytest.raises(SystemExit) as exc_info:
        ldgrep._run()

    assert exc_info.value.code == 2
    assert expected_message in capsys.readouterr().err


def test_run_searches_ordinary_files_with_parsed_options(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    calls: list[
        tuple[Path, re.Pattern[str], int, int, str, str, int | None, bool]
    ] = []
    collection: dict[str, object] = {}

    def collect_files(
        paths: list[str],
        formats: str | None,
        filename_pattern: re.Pattern[str] | None,
        sort_spec: str,
        exclude_patterns: list[re.Pattern[str]],
        excluded_paths: set[str],
        excluded_path_patterns: dict[str, str],
        pathname_patterns: list[re.Pattern[str]],
        excluded_archive_formats: Counter[str],
    ) -> list[Path]:
        collection.update(
            paths=paths,
            formats=formats,
            filename_pattern=filename_pattern,
            sort_spec=sort_spec,
            exclude_patterns=exclude_patterns,
            excluded_paths=excluded_paths,
            excluded_path_patterns=excluded_path_patterns,
            pathname_patterns=pathname_patterns,
            excluded_archive_formats=excluded_archive_formats,
        )
        return [first, second]

    def search_file(
        path: Path,
        pattern: re.Pattern[str],
        before: int,
        after: int,
        red: str,
        reset: str,
        matchlen: int | None,
        raw: bool,
    ) -> int:
        calls.append((path, pattern, before, after, red, reset, matchlen, raw))
        return 1 if path == first else 0

    _prepare_cli(
        monkeypatch,
        "Needle",
        str(tmp_path),
        "--ignore-case",
        "--exclude",
        "renv|venv",
        "--pathname",
        "target|docs",
        "-B",
        "1",
        "-A",
        "2",
        "-C",
        "3",
        "-l",
        "8",
        "-e",
        "+py",
        "-f",
        "report",
        "--sort",
        "tr",
        "--color",
        "always",
        "--raw",
    )
    monkeypatch.setattr(ldgrep, "collect_files", collect_files)
    monkeypatch.setattr(ldgrep, "search_file", search_file)

    assert ldgrep._run() == 0

    assert collection["paths"] == [str(tmp_path)]
    assert collection["formats"] == "+py"
    assert collection["sort_spec"] == "tr"
    exclude_patterns = collection["exclude_patterns"]
    assert isinstance(exclude_patterns, list)
    assert [pattern.pattern for pattern in exclude_patterns] == ["renv|venv"]
    assert all(pattern.flags & re.IGNORECASE for pattern in exclude_patterns)
    pathname_patterns = collection["pathname_patterns"]
    assert isinstance(pathname_patterns, list)
    assert [pattern.pattern for pattern in pathname_patterns] == ["target|docs"]
    filename_pattern = collection["filename_pattern"]
    assert isinstance(filename_pattern, re.Pattern)
    assert filename_pattern.pattern == "report"
    assert filename_pattern.flags & re.IGNORECASE
    assert [call[0] for call in calls] == [first, second]
    assert all(call[1].pattern == "Needle" for call in calls)
    assert all(call[1].flags & re.IGNORECASE for call in calls)
    assert all(call[2:] == (3, 3, "<", ">", 8, True) for call in calls)
    captured = capsys.readouterr()
    assert "Searching 2 candidate files... (not searching archives)" in captured.out
    assert "Searched 2 files (archives excluded by user)." in captured.out


def test_run_marks_fully_qualified_display_path_case_insensitively(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample,file:@.md"
    path.write_text("needle\n", encoding="utf-8")
    monkeypatch.setattr(output, "MARKPATH_COLOR", "<file>")
    _prepare_cli(
        monkeypatch,
        "needle",
        str(path),
        "--markpath",
        f"file://|{tmp_path.name}|SAMPLE%2CFILE%3A%40|MD",
        "--ignore-case",
        "--color",
        "always",
    )

    assert ldgrep._run() == 0

    captured = capsys.readouterr().out
    assert f"<file>{tmp_path.name}>" in captured
    assert "\033[38;5;238m/" in captured
    assert "<file>sample%2Cfile%3A%40>" in captured
    assert "<file>md>" in captured
    assert "<needle>" in captured
    assert "\033[1m<file>file://" not in captured


def test_run_uses_requested_markpath_color(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample.md"
    path.write_text("needle\n", encoding="utf-8")
    _prepare_cli(
        monkeypatch,
        "needle",
        str(path),
        "--markpath",
        "sample",
        "--markpathcolor",
        "tomato",
        "--color",
        "always",
    )

    assert ldgrep._run() == 0

    assert "\033[38;2;255;99;71msample>" in capsys.readouterr().out


def test_run_uses_requested_match_color(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample.md"
    path.write_text("needle\n", encoding="utf-8")
    _prepare_cli(
        monkeypatch,
        "needle",
        str(path),
        "--matchcolor",
        "#0f8",
        "--color",
        "always",
    )

    assert ldgrep._run() == 0

    assert "\033[38;2;0;255;136mneedle>" in capsys.readouterr().out


@pytest.mark.parametrize("option", ["-o", "--output"])
def test_run_writes_colored_html_with_clickable_file_link(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    option: str,
) -> None:
    document = tmp_path / "marked document.md"
    document.write_text("needle\n", encoding="utf-8")
    output_file = tmp_path / "results.html"
    _prepare_cli(
        monkeypatch,
        "needle",
        str(document),
        option,
        str(output_file),
        "--markpath",
        "marked",
        "--color",
        "always",
    )
    monkeypatch.setattr(
        ldgrep,
        "configure_colors",
        lambda color: ("\033[31m", "\033[0m"),
    )

    assert ldgrep._run() == 0

    terminal_output = capsys.readouterr().out
    html_output = output_file.read_text(encoding="utf-8")
    file_uri = document.resolve().as_uri()
    assert "\033[31mneedle\033[0m" in terminal_output
    assert f'<a href="{file_uri}">' in html_output
    assert "color: #0000ff" in html_output
    assert "color: #ff0000" in html_output
    assert "needle" in html_output


def test_run_writes_multiple_output_formats(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    document = tmp_path / "marked document.md"
    document.write_text("needle\n", encoding="utf-8")
    markdown_file = tmp_path / "results.md"
    html_file = tmp_path / "results.html"
    _prepare_cli(
        monkeypatch,
        "needle",
        str(document),
        "-o",
        str(markdown_file),
        "--output",
        str(html_file),
    )

    assert ldgrep._run() == 0

    assert "needle" in markdown_file.read_text(encoding="utf-8")
    assert "needle" in html_file.read_text(encoding="utf-8")


def test_config_accepts_multiple_output_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    document = tmp_path / "document.md"
    document.write_text("needle\n", encoding="utf-8")
    markdown_file = tmp_path / "config-output.md"
    html_file = tmp_path / "config-output.html"
    config = tmp_path / "ldgrep.toml"
    config.write_text(
        f'output = ["{markdown_file}", "{html_file}"]\n',
        encoding="utf-8",
    )
    _prepare_cli(
        monkeypatch,
        "--config",
        str(config),
        "needle",
        str(document),
    )

    assert ldgrep._run() == 0

    assert "needle" in markdown_file.read_text(encoding="utf-8")
    assert "needle" in html_file.read_text(encoding="utf-8")


def test_command_line_output_overrides_configured_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    document = tmp_path / "document.md"
    document.write_text("needle\n", encoding="utf-8")
    config_output = tmp_path / "config-output.md"
    command_line_output = tmp_path / "command-line-output.html"
    config = tmp_path / "ldgrep.toml"
    config.write_text(f'output = ["{config_output}"]\n', encoding="utf-8")
    _prepare_cli(
        monkeypatch,
        "--config",
        str(config),
        "needle",
        str(document),
        "-o",
        str(command_line_output),
    )

    assert ldgrep._run() == 0

    assert not config_output.exists()
    assert "needle" in command_line_output.read_text(encoding="utf-8")


def test_run_writes_markdown_with_colored_clickable_file_link(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    document = tmp_path / "marked document.md"
    document.write_text("needle\n", encoding="utf-8")
    output_file = tmp_path / "results.md"
    _prepare_cli(
        monkeypatch,
        "needle",
        str(document),
        "--output",
        str(output_file),
        "--markpath",
        "marked",
        "--color",
        "always",
    )
    monkeypatch.setattr(
        ldgrep,
        "configure_colors",
        lambda color: ("\033[31m", "\033[0m"),
    )

    assert ldgrep._run() == 0

    markdown_output = output_file.read_text(encoding="utf-8")
    file_uri = document.resolve().as_uri()
    assert markdown_output.startswith("```\nMatched extentions in candidate files:")
    assert "\n```\n\n---\n" in markdown_output
    assert "\nSearching 1 candidate files..." in markdown_output
    assert "\n\n---\n" in markdown_output
    assert "==marked==%20document.md" in markdown_output
    assert f"]({file_uri})" in markdown_output
    assert "==marked==" in markdown_output
    assert "color: #ff0000" in markdown_output
    assert "<pre>" in markdown_output
    assert "</pre>" in markdown_output
    assert "<a " not in markdown_output
    assert "needle" in markdown_output


def test_run_raw_suppresses_line_and_context_markers(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample.md"
    path.write_text(
        "before\nneedle one\nbetween\ngap one\ngap two\n"
        "near second\nneedle two\nfinish\n",
        encoding="utf-8",
    )
    _prepare_cli(monkeypatch, "needle", str(path), "--raw", "-C", "1")

    assert ldgrep._run() == 0

    captured = capsys.readouterr().out
    expected_lines = [
        "before",
        "<needle> one",
        "between",
        "---",
        "near second",
        "<needle> two",
        "finish",
    ]
    output_lines = captured.splitlines()
    first_line = output_lines.index("before")
    assert output_lines[first_line : first_line + len(expected_lines)] == expected_lines
    assert output_lines.count("---") == 2
    assert "1-" not in captured
    assert "2:" not in captured


def test_run_uses_fuzzy_matching_for_content_pattern(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample.md"
    path.write_text("cut\n", encoding="utf-8")
    _prepare_cli(monkeypatch, "cat", str(path), "--fuzzy", "1")

    assert ldgrep._run() == 0

    assert "<cut>" in capsys.readouterr().out


def test_run_uses_re2_for_content_pattern(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample.md"
    path.write_text("NEEDLE\n", encoding="utf-8")
    calls: list[str] = []

    class Options:
        case_sensitive = True
        one_line = True

    def compile_re2(pattern: str, *, options: Options) -> re.Pattern[str]:
        calls.append(pattern)
        return re.compile(pattern, 0 if options.case_sensitive else re.IGNORECASE)

    monkeypatch.setitem(
        sys.modules,
        "re2",
        SimpleNamespace(Options=Options, error=re.error, compile=compile_re2),
    )
    _prepare_cli(monkeypatch, "needle", str(path), "--re2", "--ignore-case")

    assert ldgrep._run() == 0

    assert calls == ["needle"]
    assert "<NEEDLE>" in capsys.readouterr().out


def test_run_reports_re2_compilation_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    class Options:
        case_sensitive = True
        one_line = False

    class Re2Error(Exception):
        pass

    def compile_re2(pattern: str, *, options: Options) -> re.Pattern[str]:
        raise Re2Error(b"invalid perl operator: (?=")

    monkeypatch.setitem(
        sys.modules,
        "re2",
        SimpleNamespace(Options=Options, error=Re2Error, compile=compile_re2),
    )
    _prepare_cli(monkeypatch, "(?=needle)", str(tmp_path), "--re2")

    with pytest.raises(SystemExit) as exc_info:
        ldgrep._run()

    assert exc_info.value.code == 2
    assert "Invalid RE2 regular expression: invalid perl operator" in (
        capsys.readouterr().err
    )


def test_run_reports_missing_optional_re2_dependency(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setitem(sys.modules, "re2", None)
    _prepare_cli(monkeypatch, "needle", str(tmp_path), "--re2")

    with pytest.raises(SystemExit) as exc_info:
        ldgrep._run()

    assert exc_info.value.code == 2
    assert "requires the 'google-re2' package" in capsys.readouterr().err


@pytest.mark.parametrize("fixed_option", ["--fixed", "-F"])
def test_run_matches_content_pattern_literally(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fixed_option: str,
) -> None:
    path = tmp_path / "sample.md"
    path.write_text("a.b\naxb\n", encoding="utf-8")
    _prepare_cli(monkeypatch, "a.b", str(path), fixed_option)

    assert ldgrep._run() == 0

    output = capsys.readouterr().out
    assert "<a.b>" in output
    assert "axb" not in output


@pytest.mark.parametrize("fuzzy_args", [[], ["--fuzzy", "0"]])
def test_run_without_fuzzy_preserves_exact_matching(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fuzzy_args: list[str],
) -> None:
    path = tmp_path / "sample.md"
    path.write_text("cut\n", encoding="utf-8")
    _prepare_cli(monkeypatch, "cat", str(path), *fuzzy_args)

    assert ldgrep._run() == 1

    assert "<cut>" not in capsys.readouterr().out


def test_run_does_not_apply_fuzzy_matching_to_filename_filter(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "needle.md"
    path.write_text("neadle\n", encoding="utf-8")
    _prepare_cli(
        monkeypatch,
        "neadle",
        str(path),
        "--fuzzy",
        "1",
        "--filename",
        "neadle",
    )

    assert ldgrep._run() == 1

    assert "No supported files found." in capsys.readouterr().err


def test_run_limits_hits_per_document_with_context(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("needle one\nneedle two\nneedle three\n", encoding="utf-8")
    second.write_text("needle four\nneedle five\nneedle six\n", encoding="utf-8")
    _prepare_cli(
        monkeypatch,
        "needle",
        str(tmp_path),
        "--sort",
        "a",
        "--max-hits",
        "2",
        "--after-context",
        "1",
    )

    assert ldgrep._run() == 0

    captured = capsys.readouterr()
    assert captured.out.count(": <needle>") == 4
    assert "3- needle three" in captured.out
    assert "3: <needle> three" not in captured.out
    assert "1: <needle> four" in captured.out
    assert "2: <needle> five" in captured.out
    assert "3- needle six" in captured.out


def test_run_limits_documents_across_files_and_archive_members(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from zipfile import ZipFile

    ordinary = tmp_path / "ordinary.md"
    ordinary.write_text("needle ordinary\n", encoding="utf-8")
    archive = tmp_path / "documents.zip"
    with ZipFile(archive, "w") as archive_file:
        archive_file.writestr("first.md", "needle first member\n")
        archive_file.writestr("second.md", "needle second member\n")

    _prepare_cli(
        monkeypatch,
        "needle",
        str(tmp_path),
        "--include-archives",
        "--sort",
        "a",
        "--max-docs",
        "2",
    )

    assert ldgrep._run() == 0

    captured = capsys.readouterr()
    assert "<needle> ordinary" in captured.out
    assert "<needle> first member" in captured.out
    assert "needle second member" not in captured.out
    assert "Searching 2 candidate files in archives..." in captured.out
    assert (
        "Searched 1 files, and 1 archives containing another 1 files." in captured.out
    )


def test_run_max_docs_limits_returned_documents_not_documents_searched(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from zipfile import ZipFile

    (tmp_path / "a-no-match.md").write_text("nothing here\n", encoding="utf-8")
    (tmp_path / "b-match.md").write_text("needle ordinary\n", encoding="utf-8")
    archive = tmp_path / "documents.zip"
    with ZipFile(archive, "w") as archive_file:
        archive_file.writestr("a-no-match.md", "nothing here either\n")
        archive_file.writestr("b-match.md", "needle archive member\n")
        archive_file.writestr("c-too-late.md", "needle beyond the limit\n")

    _prepare_cli(
        monkeypatch,
        "needle",
        str(tmp_path),
        "--include-archives",
        "--sort",
        "a",
        "--max-docs",
        "2",
    )

    assert ldgrep._run() == 0

    captured = capsys.readouterr()
    assert "<needle> ordinary" in captured.out
    assert "<needle> archive member" in captured.out
    assert "needle beyond the limit" not in captured.out
    assert (
        "Searched 2 files, and 1 archives containing another 2 files."
        in captured.out
    )


@pytest.mark.parametrize(
    ("language_args", "expected_language"),
    [
        ([], "eng+deu"),
        (["--ocr-lang", "deu+eng"], "deu+eng"),
    ],
)
def test_run_passes_ocr_options_to_search(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    language_args: list[str],
    expected_language: str,
) -> None:
    file_path = tmp_path / "scan.pdf"
    search_options: list[dict[str, object]] = []
    _prepare_cli(
        monkeypatch,
        "needle",
        str(file_path),
        "--ocr",
        "--ocr-min-text",
        "42",
        *language_args,
    )
    monkeypatch.setattr(ldgrep, "collect_files", lambda *args: [file_path])

    def fake_search(*args, **kwargs) -> int:
        search_options.append(kwargs)
        return 1

    monkeypatch.setattr(ldgrep, "search_file", fake_search)

    assert ldgrep._run() == 0
    assert search_options == [
        {
            "use_ocr": True,
            "ocr_min_text": 42,
            "ocr_lang": expected_language,
        }
    ]


def test_run_passes_language_for_selected_images_without_ocr_flag(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "scan.png"
    search_options: list[dict[str, object]] = []
    _prepare_cli(
        monkeypatch,
        "needle",
        str(image_path),
        "--ext",
        "images",
        "--ocr-lang",
        "deu",
    )
    monkeypatch.setattr(ldgrep, "collect_files", lambda *args: [image_path])

    def fake_search(*args, **kwargs) -> int:
        search_options.append(kwargs)
        return 1

    monkeypatch.setattr(ldgrep, "search_file", fake_search)

    assert ldgrep._run() == 0
    assert search_options == [{"ocr_lang": "deu"}]


@pytest.mark.parametrize(
    ("level", "expected"), [("info", "INFO"), ("DEBUG", "DEBUG"), ("ocr", "OCR")]
)
def test_run_configures_requested_log_level(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    level: str,
    expected: str,
) -> None:
    configured_levels: list[str] = []
    _prepare_cli(monkeypatch, "needle", str(tmp_path), "--log-level", level)
    monkeypatch.setattr(
        ldgrep, "configure_logging", lambda value: configured_levels.append(value)
    )
    monkeypatch.setattr(ldgrep, "collect_files", lambda *args: [])

    assert ldgrep._run() == 1
    assert configured_levels == [expected]


def test_tool_message_defaults_hide_warnings_and_count_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    files = [tmp_path / "first.pdf", tmp_path / "second.pdf"]
    _prepare_cli(monkeypatch, "needle", str(tmp_path))
    monkeypatch.setattr(ldgrep, "collect_files", lambda *args: files)

    def fake_search(*args, **kwargs) -> int:
        tool_logger = logging.getLogger("test_tool")
        tool_logger.warning("optional feature unavailable")
        tool_logger.error("document parse failed")
        warnings.warn("deprecated parser API", UserWarning)
        return 0

    monkeypatch.setattr(ldgrep, "search_file", fake_search)

    assert ldgrep._run() == 1

    captured = capsys.readouterr()
    assert "deprecated parser API" not in captured.out
    assert "optional feature unavailable" not in captured.out
    assert "Tool errors: test_tool (2)" in captured.out
    assert captured.out.index("Tool errors") < captured.out.index("Searched 2 files")
    assert "deprecated parser API" not in captured.err
    assert "document parse failed" not in captured.err


def test_tool_warning_condense_includes_affected_files(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.docx"
    second = tmp_path / "second.docx"
    _prepare_cli(
        monkeypatch,
        "needle",
        str(tmp_path),
        "--tool-warnings",
        "condense",
        "--tool-errors",
        "hide",
    )
    monkeypatch.setattr(ldgrep, "collect_files", lambda *args: [first, second])

    def fake_search(path: Path, *args, **kwargs) -> int:
        if path == first:
            warnings.warn("legacy metadata ignored", UserWarning)
        return 0

    monkeypatch.setattr(ldgrep, "search_file", fake_search)

    assert ldgrep._run() == 1

    captured = capsys.readouterr()
    assert "Tool warnings (condense):" in captured.out
    assert "docx: UserWarning: legacy metadata ignored (1)" in captured.out
    assert f"{first} (1)" in captured.out
    assert str(second) not in captured.out
    assert "Tool errors" not in captured.out
    assert "legacy metadata ignored" not in captured.err


def test_tool_show_prints_each_tool_message(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "broken.pdf"
    _prepare_cli(
        monkeypatch,
        "needle",
        str(path),
        "--tool-warnings",
        "show",
        "--tool-errors",
        "show",
    )
    monkeypatch.setattr(ldgrep, "collect_files", lambda *args: [path])

    def fake_search(*args, **kwargs) -> int:
        tool_logger = logging.getLogger("test_tool")
        tool_logger.warning("recoverable issue")
        tool_logger.error("fatal parser issue")
        warnings.warn("third-party warning", UserWarning)
        return 0

    monkeypatch.setattr(ldgrep, "search_file", fake_search)

    assert ldgrep._run() == 1

    captured = capsys.readouterr()
    assert "WARNING: test_tool: recoverable issue" in captured.err
    assert "ERROR: test_tool: fatal parser issue" in captured.err
    assert "WARNING: UserWarning: third-party warning" in captured.err
    assert "Tool warnings" not in captured.out
    assert "Tool errors" not in captured.out


def test_run_accepts_count_tool_mode(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "report.docx"
    _prepare_cli(monkeypatch, "needle", str(path), "--tool-errors", "count")
    monkeypatch.setattr(ldgrep, "collect_files", lambda *args: [path])

    def fake_search(*args, **kwargs) -> int:
        logging.getLogger("test_tool").error("parse failed")
        return 0

    monkeypatch.setattr(ldgrep, "search_file", fake_search)

    assert ldgrep._run() == 1

    captured = capsys.readouterr()
    assert "Tool errors: test_tool (1)" in captured.out


def test_configure_logging_sets_custom_ocr_level() -> None:
    from ldgrep.output import OCR_LOG_LEVEL

    ldgrep.configure_logging("OCR")

    assert logging.getLogger("ldgrep").level == OCR_LOG_LEVEL


def test_info_logs_one_summary_per_file_and_archive_member(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zipfile import ZipFile

    document = tmp_path / "ordinary.md"
    document.write_text("needle\n")
    archive = tmp_path / "documents.zip"
    with ZipFile(archive, "w") as archive_file:
        archive_file.writestr("folder/member.md", "needle\n")

    monkeypatch.setattr(
        ldgrep.sys,
        "argv",
        ["ldgrep", "needle", str(tmp_path), "-a", "--log-level", "INFO"],
    )

    assert ldgrep._run() == 0

    stderr = capsys.readouterr().err
    info_lines = [line for line in stderr.splitlines() if line.startswith("INFO:")]
    assert len(info_lines) == 2
    assert any(
        "ordinary.md" in line and "matching lines=1" in line for line in info_lines
    )
    assert any(
        "documents.zip!/folder/member.md" in line and "matching lines=1" in line
        for line in info_lines
    )
    assert all(
        "page" not in line.lower() and "image" not in line.lower()
        for line in info_lines
    )


def test_default_log_level_preserves_normal_output(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = tmp_path / "ordinary.md"
    document.write_text("needle\n")
    monkeypatch.setattr(ldgrep.sys, "argv", ["ldgrep", "needle", str(document)])

    assert ldgrep._run() == 0

    captured = capsys.readouterr()
    assert "1: needle" in captured.out
    assert "Searched 1 files (archives excluded by user)." in captured.out
    assert "INFO:" not in captured.err
    assert "DEBUG:" not in captured.err
    assert logging.getLogger("ldgrep").getEffectiveLevel() == logging.WARNING


def test_info_summary_reports_standalone_image_ocr(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = tmp_path / "scan.png"
    image.write_bytes(b"image")
    monkeypatch.setattr(
        text_extraction.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(stdout=b"needle\n"),
    )
    monkeypatch.setattr(
        ldgrep.sys,
        "argv",
        ["ldgrep", "needle", str(image), "-e", "images", "--log-level", "INFO"],
    )

    assert ldgrep._run() == 0

    info_lines = [
        line
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("INFO:")
    ]
    assert len(info_lines) == 1
    assert "scan.png: OCR attempted=True; matching lines=1" in info_lines[0]


def test_ocr_markdown_image_logs_and_searches_recognized_text(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown = tmp_path / "notes.md"
    markdown.write_text("![scan](scan.png)\n", encoding="utf-8")
    (tmp_path / "scan.png").write_bytes(b"image")
    monkeypatch.setattr(
        text_extraction.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(stdout=b"needle from image\n"),
    )
    monkeypatch.setattr(
        ldgrep.sys,
        "argv",
        ["ldgrep", "needle", str(markdown), "--ocr", "--log-level", "OCR"],
    )

    assert ldgrep._run() == 0

    captured = capsys.readouterr()
    assert "needle from image" in captured.out
    assert f"{markdown}: OCR attempted=True; matching lines=1" in captured.err
    assert f"OCR text from {tmp_path / 'scan.png'}:\nneedle from image" in captured.err


def test_run_clears_completed_progress_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "final.md"
    _prepare_cli(monkeypatch, "needle", str(file_path))
    monkeypatch.setattr(ldgrep, "collect_files", lambda *args: [file_path])
    monkeypatch.setattr(ldgrep, "search_file", lambda *args: 0)
    monkeypatch.setattr(ldgrep, "progress_enabled", lambda: True)

    def show_progress(*args: object, **kwargs: object) -> None:
        print(
            "\r[####################] 100.0% final.md", end="", file=ldgrep.sys.stderr
        )

    monkeypatch.setattr(ldgrep, "show_search_progress", show_progress)

    assert ldgrep._run() == 1

    stderr = capsys.readouterr().err
    assert "100.0% final.md" in stderr
    assert stderr.endswith("\r\033[K")


def test_run_returns_failure_when_no_supported_files_are_found(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare_cli(monkeypatch, "needle", "input")
    monkeypatch.setattr(ldgrep, "collect_files", lambda *args: [])

    assert ldgrep._run() == 1
    assert capsys.readouterr().err == "No supported files found.\n"


def test_run_defaults_paths_to_current_directory(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_cli(monkeypatch, "needle")
    collected_paths: list[str] = []

    def collect_files(paths: list[str], *args: object) -> list[Path]:
        collected_paths.extend(paths)
        return []

    monkeypatch.setattr(ldgrep, "collect_files", collect_files)

    assert ldgrep._run() == 1

    assert collected_paths == ["."]
    assert capsys.readouterr().err == "No supported files found.\n"


def test_run_reports_only_paths_actually_excluded(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    included = tmp_path / "included.md"
    excluded = tmp_path / "custom" / "nested" / "excluded.md"
    excluded.parent.mkdir(parents=True)
    included.write_text("needle\n")
    excluded.write_text("needle\n")
    _prepare_cli(monkeypatch, "needle", str(tmp_path), "--exclude", "+custom")
    monkeypatch.setattr(ldgrep, "search_file", lambda *args, **kwargs: 1)

    assert ldgrep._run() == 0

    captured = capsys.readouterr()
    assert "Excluded matching patterns: custom (1)" in captured.out
    assert "nested" not in captured.out
    assert "excluded.md" not in captured.out


def test_run_lists_excluded_paths_when_requested(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    included = tmp_path / "included.md"
    excluded = tmp_path / "custom" / "nested" / "excluded.md"
    excluded.parent.mkdir(parents=True)
    included.write_text("needle\n")
    excluded.write_text("needle\n")
    _prepare_cli(
        monkeypatch,
        "needle",
        str(tmp_path),
        "--exclude",
        "+custom",
        "--list-excluded",
    )
    monkeypatch.setattr(ldgrep, "search_file", lambda *args, **kwargs: 1)

    assert ldgrep._run() == 0

    captured = capsys.readouterr()
    assert "Excluded 1 matching paths:" in captured.out
    assert "custom" in captured.out
    assert "nested" not in captured.out
    assert "excluded.md" not in captured.out


def test_run_summarizes_excluded_paths_by_pattern_count(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    (tmp_path / "first" / ".git").mkdir(parents=True)
    (tmp_path / "second" / ".git").mkdir(parents=True)
    (tmp_path / "included.md").write_text("needle\n")
    _prepare_cli(monkeypatch, "needle", str(tmp_path))
    monkeypatch.setattr(ldgrep, "search_file", lambda *args, **kwargs: 1)

    assert ldgrep._run() == 0

    captured = capsys.readouterr()
    assert "/.git/ (2)" in captured.out
    assert r"/\.git/ (2)" not in captured.out
    assert str(tmp_path) not in captured.out


def test_run_reports_archive_formats_excluded_from_ordinary_files(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    (tmp_path / "one.zip").touch()
    (tmp_path / "two.tar.gz").touch()
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "hidden.md").touch()
    _prepare_cli(monkeypatch, "needle", str(tmp_path), "-e", "+.*")

    assert ldgrep._run() == 1

    captured = capsys.readouterr()
    assert "Excluded matching patterns: /.git/ (1)" in captured.out
    assert (
        "Excluded archive formats (from non-archive candidates): "
        "tar.gz (1), zip (1)" in captured.out
    )
    assert captured.out.index("Excluded matching patterns:") < captured.out.index(
        "Excluded archive formats (from non-archive candidates):"
    )


def test_run_searches_matching_archive_members(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    archive = tmp_path / "documents.zip"
    archive.touch()
    member = "folder/needle.md"
    search_calls: list[tuple[Path, str | None, Path | None, int]] = []

    def copy_member(
        archive_path: Path, archive_type: str, member_name: str, destination
    ) -> None:
        assert archive_path == archive
        assert archive_type == "zip"
        assert member_name == member
        destination.write(b"archive text")

    def search_file(
        path: Path,
        pattern: re.Pattern[str],
        before: int,
        after: int,
        red: str,
        reset: str,
        matchlen: int | None,
        *,
        display_name: str | None = None,
        link_path: Path | None = None,
        max_hits: int,
    ) -> int:
        assert path.read_bytes() == b"archive text"
        search_calls.append((path, display_name, link_path, max_hits))
        return 1

    _prepare_cli(
        monkeypatch,
        "needle",
        str(archive),
        "--include-archives",
        "--max-hits",
        "2",
        "-e",
        "+.*",
    )
    monkeypatch.setattr(ldgrep, "collect_archives", lambda *args: [archive])
    monkeypatch.setattr(ldgrep, "archive_member_names", lambda path: ("zip", [member]))
    monkeypatch.setattr(ldgrep, "copy_archive_member", copy_member)
    monkeypatch.setattr(ldgrep, "search_file", search_file)

    assert ldgrep._run() == 0

    assert len(search_calls) == 1
    searched_path, display_name, link_path, max_hits = search_calls[0]
    assert searched_path.suffix == ".md"
    assert display_name == member
    assert link_path == archive
    assert max_hits == 2
    captured = capsys.readouterr()
    assert "Found 0 files, and 1 archives containing another 1 files..." in captured.out
    assert (
        "Searched 0 files, and 1 archives containing another 1 files." in captured.out
    )
    assert (
        "Excluded archive formats (from non-archive candidates): zip (1)"
        in captured.out
    )


def test_run_searches_zstandard_tar_archive(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    archive = Path(__file__).resolve().parents[1] / "data" / "Archive.tar.zst"
    search_calls: list[tuple[str | None, Path | None]] = []

    def search_file(
        path: Path,
        pattern: re.Pattern[str],
        before: int,
        after: int,
        red: str,
        reset: str,
        matchlen: int | None,
        *,
        display_name: str | None = None,
        link_path: Path | None = None,
        max_hits: int,
    ) -> int:
        assert path.read_bytes()
        search_calls.append((display_name, link_path))
        return 1

    _prepare_cli(
        monkeypatch, "needle", str(archive), "-a", "-e", "md", "--max-hits", "2"
    )
    monkeypatch.setattr(ldgrep, "search_file", search_file)

    assert ldgrep._run() == 0

    assert any(display_name == "moby-dick.md" for display_name, _ in search_calls)
    assert all(link_path == archive.resolve() for _, link_path in search_calls)
    assert (
        "Searched 0 files, and 1 archives containing another" in capsys.readouterr().out
    )


def test_run_searches_nested_zstandard_tar_archive(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    zstd_archive = Path(__file__).resolve().parents[1] / "data" / "Archive.tar.zst"
    zstd_data = zstd_archive.read_bytes()
    outer_archive = tmp_path / "outer.tar"
    with tarfile.open(outer_archive, "w") as archive:
        nested_info = tarfile.TarInfo("inner.tar.zst")
        nested_info.size = len(zstd_data)
        archive.addfile(nested_info, BytesIO(zstd_data))

    searched_documents: list[str | None] = []

    def search_file(
        path: Path,
        pattern: re.Pattern[str],
        before: int,
        after: int,
        red: str,
        reset: str,
        matchlen: int | None,
        *,
        display_name: str | None = None,
        link_path: Path | None = None,
        max_hits: int,
    ) -> int:
        assert path.read_bytes()
        searched_documents.append(display_name)
        return 1

    _prepare_cli(
        monkeypatch, "needle", str(outer_archive), "-a", "-e", "md", "--max-hits", "2"
    )
    monkeypatch.setattr(ldgrep, "search_file", search_file)

    assert ldgrep._run() == 0
    assert "inner.tar.zst!/moby-dick.md" in searched_documents


def test_run_searches_members_in_recursively_nested_archives(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    inner_archive = BytesIO()
    with zipfile.ZipFile(inner_archive, "w") as archive:
        archive.writestr("needle.md", "nested archive text")

    middle_archive = BytesIO()
    with zipfile.ZipFile(middle_archive, "w") as archive:
        archive.writestr("inner.zip", inner_archive.getvalue())

    outer_archive = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer_archive, "w") as archive:
        archive.writestr("middle.zip", middle_archive.getvalue())

    _prepare_cli(
        monkeypatch,
        "nested archive",
        str(outer_archive),
        "--include-archives",
        "--filename",
        r"^(outer|middle|inner)\.zip$|^needle\.md$",
    )

    assert ldgrep._run() == 0

    captured = capsys.readouterr()
    assert "<nested archive> text" in captured.out
    assert "!/middle.zip!/inner.zip!/needle.md" in captured.out
    assert (
        "Searched 0 files, and 1 archives containing another 1 files." in captured.out
    )


def test_run_warns_and_continues_when_archive_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    archive = tmp_path / "broken.zip"
    _prepare_cli(monkeypatch, "needle", str(archive), "--include-archives")
    monkeypatch.setattr(ldgrep, "collect_files", lambda *args: [])
    monkeypatch.setattr(ldgrep, "collect_archives", lambda *args: [archive])

    def fail_read(path: Path) -> tuple[str, list[str]]:
        raise OSError("broken archive")

    monkeypatch.setattr(ldgrep, "archive_member_names", fail_read)

    assert ldgrep._run() == 1

    captured = capsys.readouterr()
    assert f"cannot read archive {archive}: broken archive" not in captured.err
    assert f"cannot read archive {archive}: broken archive" not in captured.out
    assert (
        "Searched 0 files, and 1 archives containing another 0 files." in captured.out
    )


def test_main_returns_run_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ldgrep, "_run", lambda: 7)

    assert ldgrep.main() == 7


def test_main_reports_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    errors: list[str] = []

    def interrupt() -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(ldgrep, "_run", interrupt)
    monkeypatch.setattr(ldgrep, "print_error", errors.append)

    assert ldgrep.main() == 130
    assert errors == ["Interrupted by user"]
