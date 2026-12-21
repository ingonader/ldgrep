from io import StringIO
import logging
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from ldgrep import output


class TerminalStream(StringIO):
    def isatty(self) -> bool:
        return True


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("#f0a", "\033[38;2;255;0;170m"),
        ("#FF00AA", "\033[38;2;255;0;170m"),
        ("tomato", "\033[38;2;255;99;71m"),
        ("RebeccaPurple", "\033[38;2;102;51;153m"),
    ],
)
def test_parse_color_accepts_hex_and_css_names(
    value: str, expected: str
) -> None:
    assert output.parse_color(value) == expected


def test_parse_color_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="CSS color name"):
        output.parse_color("not-a-color")


def _enable_search_progress(
    monkeypatch: pytest.MonkeyPatch,
    stderr: StringIO,
    terminal_width: int,
) -> None:
    monkeypatch.setattr(output, "sys", SimpleNamespace(stderr=stderr))
    monkeypatch.setattr(output, "progress_enabled", lambda: True)
    monkeypatch.setattr(
        output.shutil,
        "get_terminal_size",
        lambda fallback: SimpleNamespace(columns=terminal_width),
    )


def test_progress_is_disabled_when_stderr_is_not_a_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        output,
        "sys",
        SimpleNamespace(stdout=StringIO(), stderr=StringIO()),
    )

    assert not output.progress_enabled()


def test_progress_is_enabled_when_stderr_is_a_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(logging.getLogger("ldgrep"), "level", logging.WARNING)
    monkeypatch.setattr(
        output,
        "sys",
        SimpleNamespace(stdout=TerminalStream(), stderr=TerminalStream()),
    )

    assert output.progress_enabled()


def test_progress_is_disabled_when_stdout_is_not_a_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        output,
        "sys",
        SimpleNamespace(stdout=StringIO(), stderr=TerminalStream()),
    )

    assert not output.progress_enabled()


@pytest.mark.parametrize("level", [logging.DEBUG, logging.INFO])
def test_progress_is_disabled_for_verbose_logging(
    monkeypatch: pytest.MonkeyPatch, level: int
) -> None:
    monkeypatch.setattr(
        output,
        "sys",
        SimpleNamespace(stdout=TerminalStream(), stderr=TerminalStream()),
    )
    monkeypatch.setattr(logging.getLogger("ldgrep"), "level", level)

    assert not output.progress_enabled()


def test_progress_is_disabled_for_ocr_logging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        output,
        "sys",
        SimpleNamespace(stdout=TerminalStream(), stderr=TerminalStream()),
    )
    monkeypatch.setattr(logging.getLogger("ldgrep"), "level", output.OCR_LOG_LEVEL)

    assert not output.progress_enabled()


def test_hyperlink_formats_path_as_terminal_uri(tmp_path: Path) -> None:
    path = tmp_path / "fake document.txt"

    assert output.hyperlink(path) == f"{path.resolve().as_uri()} "


def test_print_file_prints_separator_and_hyperlink(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "fake document.txt"
    monkeypatch.setattr(
        output.shutil,
        "get_terminal_size",
        lambda fallback: SimpleNamespace(columns=12),
    )

    output.print_file(path, "display name")

    assert capsys.readouterr().out == (
        "_" * 12
        + "\n"
        + f"\r\033[1m{output.hyperlink(path)[:-1]}\033[0m display name\n"
    )


def test_print_file_respects_disabled_color_for_path_marks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "marked.txt"
    monkeypatch.setattr(
        output.shutil,
        "get_terminal_size",
        lambda fallback: SimpleNamespace(columns=12),
    )
    monkeypatch.setattr(output, "MARKPATH_COLOR", "<file>")

    output.print_file(
        path,
        "",
        [re.compile("marked")],
        color_enabled=False,
        reset=">",
    )

    assert capsys.readouterr().out == (
        "_" * 12 + "\n" + f"\r\033[1m{output.hyperlink(path)[:-1]}\033[0m \n"
    )


def test_print_file_dims_common_search_path(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "marked.txt"
    monkeypatch.setattr(
        output.shutil,
        "get_terminal_size",
        lambda fallback: SimpleNamespace(columns=12),
    )

    output.print_file(path, "", common_path=str(tmp_path))

    uri_path = path.resolve().as_uri()[len("file://") :]
    common_uri_path = tmp_path.resolve().as_uri()[len("file://") :]
    common_uri_path_with_slash = common_uri_path + "/"
    remaining_uri_path = uri_path[len(common_uri_path_with_slash) :]
    captured = capsys.readouterr().out
    assert "\033[38;5;238m" + common_uri_path_with_slash in captured
    assert captured == (
        "_" * 12
        + "\n"
        + "\r"
        + "\033[1m"
        + "file://"
        + "\033[38;5;238m"
        + common_uri_path_with_slash
        + "\033[0m"
        + "\033[1m"
        + remaining_uri_path
        + " "
        + "\033[0m\n"
    )


def test_print_error_duplicates_to_redirected_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout = StringIO()
    stderr = TerminalStream()
    monkeypatch.setattr(output, "sys", SimpleNamespace(stdout=stdout, stderr=stderr))

    output.print_error("Warning: failed")

    assert stdout.getvalue() == "Warning: failed\n"
    assert stderr.getvalue() == "Warning: failed\n"


def test_print_error_does_not_duplicate_when_stderr_is_not_a_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout = StringIO()
    stderr = StringIO()
    monkeypatch.setattr(output, "sys", SimpleNamespace(stdout=stdout, stderr=stderr))

    output.print_error("Warning: failed")

    assert stdout.getvalue() == ""
    assert stderr.getvalue() == "Warning: failed\n"


def test_show_search_progress_writes_labeled_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr = StringIO()
    _enable_search_progress(monkeypatch, stderr, terminal_width=40)

    output.show_search_progress(1, 4, "file.txt", bar_width=4, label="scan:")

    assert stderr.getvalue() == ("\rscan:[#...]  25.0% file.txt").ljust(39)


def test_show_search_progress_handles_zero_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr = StringIO()
    _enable_search_progress(monkeypatch, stderr, terminal_width=30)

    output.show_search_progress(0, 0, 42, bar_width=4)

    assert stderr.getvalue() == ("\r[....]   0.0% 42").ljust(29)


def test_show_search_progress_truncates_long_filename_from_the_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr = StringIO()
    _enable_search_progress(monkeypatch, stderr, terminal_width=25)

    output.show_search_progress(1, 1, "abcdefghijklmno", bar_width=2)

    assert stderr.getvalue() == ("\r[##] 100.0% ...hijklmno").ljust(24)


def test_show_search_progress_clips_filename_on_narrow_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr = StringIO()
    _enable_search_progress(monkeypatch, stderr, terminal_width=16)

    output.show_search_progress(1, 1, "filename", bar_width=2)

    assert stderr.getvalue() == "\r[##] 100.0% fi"


def test_show_search_progress_writes_nothing_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr = StringIO()
    monkeypatch.setattr(output, "sys", SimpleNamespace(stderr=stderr))
    monkeypatch.setattr(output, "progress_enabled", lambda: False)

    output.show_search_progress(1, 1, "file.txt")

    assert stderr.getvalue() == ""


def test_pymupdf_native_diagnostics_follow_tool_message_policies(
    capsys: pytest.CaptureFixture[str],
) -> None:
    callbacks = {"error": lambda message: None, "warning": lambda message: None}
    old_error = callbacks["error"]
    old_warning = callbacks["warning"]
    mupdf = SimpleNamespace(
        set_error_callback_s=SimpleNamespace(printfn=old_error),
        set_warning_callback_s=SimpleNamespace(printfn=old_warning),
        fz_set_error_callback=lambda callback: callbacks.__setitem__("error", callback),
        fz_set_warning_callback=lambda callback: callbacks.__setitem__(
            "warning", callback
        ),
        fz_flush_warnings=lambda: None,
    )
    collector = output.ToolMessageCollector("condense", "digest")

    with collector.capture("document.pdf"):
        with output.capture_pymupdf_diagnostics(SimpleNamespace(mupdf=mupdf)):
            callbacks["error"]("PDF error: invalid layer config")
            callbacks["error"]("format error: cmsOpenProfileFromMem failed")
            callbacks["warning"]("invalid color profile")
            callbacks["warning"]("... repeated 4 times...")

    collector.print_summary()

    captured = capsys.readouterr()
    assert "Tool errors (digest):" in captured.out
    assert "pdf: PDF error: invalid layer config (1)" in captured.out
    assert (
        "pdf: MuPDF error: format error: cmsOpenProfileFromMem failed (1)"
        in captured.out
    )
    assert "Tool warnings (condense):" in captured.out
    assert "pdf: MuPDF warning: invalid color profile (4)" in captured.out
    assert "... repeated 4 times..." not in captured.out
    assert "document.pdf (4)" in captured.out
    assert callbacks["error"] is old_error
    assert callbacks["warning"] is old_warning


def test_tool_count_mode_groups_by_tool_or_document_type(
    capsys: pytest.CaptureFixture[str],
) -> None:
    collector = output.ToolMessageCollector("count", "count")
    diagnostics = [
        ("error", "MuPDF error: invalid PDF", "book.pdf", 3, "MuPDF"),
        ("error", "pypdf: invalid page", "book.pdf", 2, "pypdf"),
        ("error", "cannot read file", "report.docx", 1, None),
    ]

    for level, message, source, count, tool in diagnostics:
        with collector.capture(source):
            collector.add(level, message, source, count=count, tool=tool)

    collector.print_summary()

    assert capsys.readouterr().out == (
        "Tool errors: MuPDF (3), pypdf (2), docx (1)\n"
    )


def test_pymupdf_show_combines_repetition_notice_with_warning(
    capsys: pytest.CaptureFixture[str],
) -> None:
    callbacks = {"warning": lambda message: None}
    old_warning = callbacks["warning"]
    mupdf = SimpleNamespace(
        set_error_callback_s=SimpleNamespace(printfn=lambda message: None),
        set_warning_callback_s=SimpleNamespace(printfn=old_warning),
        fz_set_error_callback=lambda callback: None,
        fz_set_warning_callback=lambda callback: callbacks.__setitem__(
            "warning", callback
        ),
        fz_flush_warnings=lambda: None,
    )
    collector = output.ToolMessageCollector("show", "hide")

    with collector.capture("document.pdf"):
        with output.capture_pymupdf_diagnostics(SimpleNamespace(mupdf=mupdf)):
            callbacks["warning"]("invalid color profile")
            callbacks["warning"]("... repeated 4 times...")

    captured = capsys.readouterr()
    assert (
        captured.err
        == "WARNING: MuPDF warning: invalid color profile ... repeated 4 times...\n"
    )
    assert callbacks["warning"] is old_warning
