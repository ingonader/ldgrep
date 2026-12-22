import re
from collections import Counter
from pathlib import Path

import pytest

from ldgrep import file_discovery
from ldgrep.regex_utils import (
    DEFAULT_EXCLUDE_DIRS_SPEC,
    compile_exclude_patterns,
    compile_regex_list,
    is_excluded_directory_path,
)


def test_compile_regex_list_splits_and_strips_entries() -> None:
    patterns = compile_regex_list(" renv , venv ")

    assert [pattern.pattern for pattern in patterns] == ["renv", "venv"]


def test_default_exclusions_match_directory_segments() -> None:
    patterns = compile_regex_list(DEFAULT_EXCLUDE_DIRS_SPEC)

    assert is_excluded_directory_path("src/.git/hooks", patterns)
    assert is_excluded_directory_path("renv/library/R", patterns)
    assert not is_excluded_directory_path("src/targeted", patterns)
    assert is_excluded_directory_path("renv", [re.compile(r"^renv$")])


def test_compile_exclude_patterns_supports_default_modifiers() -> None:
    defaults = compile_exclude_patterns(None)
    assert is_excluded_directory_path(".git/hooks", defaults)
    assert is_excluded_directory_path("renv/library/R", defaults)

    replaced = compile_exclude_patterns("custom")
    assert not is_excluded_directory_path(".git/hooks", replaced)
    assert is_excluded_directory_path("custom", replaced)

    added = compile_exclude_patterns("+custom")
    assert is_excluded_directory_path(".git/hooks", added)
    assert is_excluded_directory_path("custom", added)

    removed = compile_exclude_patterns("^renv/library")
    assert is_excluded_directory_path(".git/hooks", removed)
    assert not is_excluded_directory_path("renv/library/R", removed)


def test_compile_exclude_patterns_compiles_one_expression_with_commas() -> None:
    patterns = compile_exclude_patterns("foo,bar|baz")

    assert len(patterns) == 1
    assert is_excluded_directory_path("foo,bar", patterns)
    assert is_excluded_directory_path("baz", patterns)
    assert not is_excluded_directory_path("foo", patterns)


def test_compile_pathname_patterns_has_no_defaults_or_modifiers() -> None:
    from ldgrep.regex_utils import compile_pathname_patterns

    patterns = compile_pathname_patterns("target,docs|source")

    assert [pattern.pattern for pattern in patterns] == ["target,docs|source"]
    assert patterns[0].search("target,docs")
    assert patterns[0].search("source")
    assert not patterns[0].search("target")
    assert compile_pathname_patterns(None) == []


def test_get_allowed_extensions_defaults_to_default_formats() -> None:
    allowed_extensions = file_discovery.get_allowed_extensions(None)

    assert file_discovery.is_allowed_extension(".md", allowed_extensions)
    assert file_discovery.is_allowed_extension(".Rmd", allowed_extensions)
    assert file_discovery.is_allowed_extension(".docbook", allowed_extensions)
    assert file_discovery.is_allowed_extension(".DOCX", allowed_extensions)
    assert file_discovery.is_allowed_extension(".RTF", allowed_extensions)
    assert not file_discovery.is_allowed_extension(".doc", allowed_extensions)
    assert not file_discovery.is_allowed_extension(".py", allowed_extensions)
    assert not file_discovery.is_allowed_extension(".png", allowed_extensions)


@pytest.mark.parametrize(
    "extension",
    [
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
    ],
)
def test_added_plain_text_extensions_are_defaults(extension: str) -> None:
    allowed_extensions = file_discovery.get_allowed_extensions(None)

    assert file_discovery.is_allowed_extension(extension, allowed_extensions)


@pytest.mark.parametrize("alias", ["allimg", "images", "allimages", "ALLIMAGES"])
def test_get_allowed_extensions_expands_image_aliases(alias: str) -> None:
    allowed_extensions = file_discovery.get_allowed_extensions(alias)

    assert {
        extension
        for extension in file_discovery.SUPPORTED_IMAGE_EXTENSIONS
        if file_discovery.is_allowed_extension(extension, allowed_extensions)
    } == file_discovery.SUPPORTED_IMAGE_EXTENSIONS
    assert not file_discovery.is_allowed_extension(".md", allowed_extensions)
    assert not file_discovery.is_allowed_extension(".txt", allowed_extensions)


def test_get_allowed_extensions_combines_image_aliases_with_other_patterns() -> None:
    only_text_and_images = file_discovery.get_allowed_extensions("txt,images")
    defaults_and_images = file_discovery.get_allowed_extensions("+allimg")

    assert file_discovery.is_allowed_extension(".txt", only_text_and_images)
    assert file_discovery.is_allowed_extension(".png", only_text_and_images)
    assert not file_discovery.is_allowed_extension(".md", only_text_and_images)
    assert file_discovery.is_allowed_extension(".md", defaults_and_images)
    assert file_discovery.is_allowed_extension(".webp", defaults_and_images)


def test_get_allowed_extensions_accepts_patterns_without_defaults() -> None:
    allowed_extensions = file_discovery.get_allowed_extensions("py, docx?")

    assert file_discovery.is_allowed_extension(".py", allowed_extensions)
    assert file_discovery.is_allowed_extension(".doc", allowed_extensions)
    assert file_discovery.is_allowed_extension(".docx", allowed_extensions)
    assert not file_discovery.is_allowed_extension(".md", allowed_extensions)


def test_get_allowed_extensions_adds_to_defaults() -> None:
    allowed_extensions = file_discovery.get_allowed_extensions("+py")

    assert file_discovery.is_allowed_extension(".md", allowed_extensions)
    assert file_discovery.is_allowed_extension(".py", allowed_extensions)


def test_get_allowed_extensions_removes_from_defaults() -> None:
    allowed_extensions = file_discovery.get_allowed_extensions("^md,pdf")

    assert file_discovery.is_allowed_extension(".txt", allowed_extensions)
    assert file_discovery.is_allowed_extension(".docx", allowed_extensions)
    assert not file_discovery.is_allowed_extension(".md", allowed_extensions)
    assert not file_discovery.is_allowed_extension(".pdf", allowed_extensions)
    assert not file_discovery.is_allowed_extension(".py", allowed_extensions)


def test_get_allowed_extensions_can_select_extensionless_files() -> None:
    allowed_extensions = file_discovery.get_allowed_extensions("txt,")

    assert file_discovery.is_allowed_extension("", allowed_extensions)
    assert file_discovery.is_allowed_extension(".txt", allowed_extensions)
    assert not file_discovery.is_allowed_extension(".md", allowed_extensions)


def test_get_allowed_extensions_rejects_invalid_regular_expressions() -> None:
    with pytest.raises(re.error):
        file_discovery.get_allowed_extensions("[")

    with pytest.raises(re.error):
        file_discovery.get_allowed_extensions("^[")


def test_collect_files_removes_default_extensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    markdown = tmp_path / "notes.md"
    text = tmp_path / "notes.txt"
    markdown.touch()
    text.touch()
    monkeypatch.setattr(file_discovery, "progress_enabled", lambda: False)

    found = file_discovery.collect_files([str(tmp_path)], formats="^md")

    assert found == [text.resolve()]


def test_collect_files_selects_all_image_extensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    images = [tmp_path / "scan.png", tmp_path / "scan.webp"]
    text = tmp_path / "notes.txt"
    for path in [*images, text]:
        path.touch()
    monkeypatch.setattr(file_discovery, "progress_enabled", lambda: False)

    found = file_discovery.collect_files([str(tmp_path)], formats="images")

    assert set(found) == {path.resolve() for path in images}


def test_collect_files_excludes_matching_directories_and_prunes_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    included = tmp_path / "source" / "notes.md"
    excluded = tmp_path / "renv" / "library" / "notes.md"
    included.parent.mkdir()
    excluded.parent.mkdir(parents=True)
    included.touch()
    excluded.touch()
    visited: list[Path] = []
    walk = file_discovery.os.walk

    def tracking_walk(root: str | Path):
        for current_root, dirnames, filenames in walk(root):
            visited.append(Path(current_root))
            yield current_root, dirnames, filenames

    monkeypatch.setattr(file_discovery.os, "walk", tracking_walk)
    monkeypatch.setattr(file_discovery, "progress_enabled", lambda: False)

    excluded_paths: set[str] = set()
    found = file_discovery.collect_files(
        [str(tmp_path)],
        exclude_patterns=[re.compile(r"/renv/library/")],
        excluded_paths=excluded_paths,
    )

    assert found == [included.resolve()]
    assert excluded.parent not in visited
    assert len(excluded_paths) == 1
    assert next(iter(excluded_paths)).endswith("renv/library")


def test_collect_files_excludes_a_matching_search_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    excluded_root = tmp_path / "venv"
    excluded_root.mkdir()
    (excluded_root / "notes.md").touch()
    monkeypatch.setattr(file_discovery, "progress_enabled", lambda: False)

    assert (
        file_discovery.collect_files(
            [str(excluded_root)],
            exclude_patterns=[re.compile("venv")],
        )
        == []
    )


def test_collect_files_excludes_explicit_files_in_matching_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    excluded = tmp_path / "renv" / "library" / "notes.md"
    excluded.parent.mkdir(parents=True)
    excluded.touch()
    monkeypatch.setattr(file_discovery, "progress_enabled", lambda: False)

    assert (
        file_discovery.collect_files(
            [str(excluded)],
            exclude_patterns=[re.compile("renv")],
        )
        == []
    )


def test_collect_files_excludes_matching_file_paths_and_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    excluded_by_path = tmp_path / "file.md"
    excluded_by_name = tmp_path / "somefile.txt"
    included = tmp_path / "included.md"
    for path in (excluded_by_path, excluded_by_name, included):
        path.touch()
    monkeypatch.setattr(file_discovery, "progress_enabled", lambda: False)

    path_pattern = re.compile(re.escape(str(excluded_by_path)))
    name_pattern = re.compile(r"/somefile\.txt$")
    excluded_paths: set[str] = set()
    excluded_path_patterns: dict[str, str] = {}

    found = file_discovery.collect_files(
        [str(tmp_path)],
        exclude_patterns=[path_pattern, name_pattern],
        excluded_paths=excluded_paths,
        excluded_path_patterns=excluded_path_patterns,
    )

    assert found == [included.resolve()]
    assert {Path(path).name for path in excluded_paths} == {
        "file.md",
        "somefile.txt",
    }
    assert {
        Path(path).name: pattern for path, pattern in excluded_path_patterns.items()
    } == {
        "file.md": path_pattern.pattern,
        "somefile.txt": name_pattern.pattern,
    }


def test_collect_files_includes_only_matching_directory_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    included = tmp_path / "target" / "notes.md"
    excluded = tmp_path / "source" / "notes.md"
    included.parent.mkdir()
    excluded.parent.mkdir()
    included.touch()
    excluded.touch()
    monkeypatch.setattr(file_discovery, "progress_enabled", lambda: False)

    found = file_discovery.collect_files(
        [str(tmp_path)],
        pathname_patterns=[re.compile(r"(^|/)target(/|$)")],
    )

    assert found == [included.resolve()]


def test_collect_files_recursively_filters_and_sorts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    paths = [
        tmp_path / "zeta.md",
        nested / "alpha.TXT",
        nested / "skip.py",
        nested / "draft-notes.md",
    ]
    for path in paths:
        path.touch()
    monkeypatch.setattr(file_discovery, "progress_enabled", lambda: False)

    found = file_discovery.collect_files(
        [str(tmp_path)],
        filename_pattern=re.compile(r"^(?!draft)"),
    )

    assert found == [paths[1].resolve(), paths[0].resolve()]


def test_collect_files_filename_pattern_includes_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    markdown = tmp_path / "report.md"
    text = tmp_path / "report.txt"
    markdown.touch()
    text.touch()
    monkeypatch.setattr(file_discovery, "progress_enabled", lambda: False)

    found = file_discovery.collect_files(
        [str(tmp_path)], filename_pattern=re.compile(r"^report\.md$")
    )

    assert found == [markdown.resolve()]


def test_collect_files_accepts_custom_extensions_and_extensionless_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain_text = tmp_path / "notes"
    script = tmp_path / "tool.py"
    excluded = tmp_path / "readme.md"
    for path in (plain_text, script, excluded):
        path.touch()
    monkeypatch.setattr(file_discovery, "progress_enabled", lambda: False)

    found = file_discovery.collect_files([str(tmp_path)], formats="py,")

    assert found == [plain_text.resolve(), script.resolve()]


def test_collect_files_excludes_archive_suffixes_matched_by_regex_recursively(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archives = [
        tmp_path / "nested" / "documents.zip",
        tmp_path / "nested" / "documents.tar.gz",
    ]
    for archive in archives:
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.touch()
    monkeypatch.setattr(file_discovery, "progress_enabled", lambda: False)
    excluded_formats: Counter[str] = Counter()

    found = file_discovery.collect_files(
        [str(tmp_path)],
        formats="+.*",
        excluded_archive_formats=excluded_formats,
    )

    assert found == []
    assert excluded_formats == Counter({"zip": 1, "tar.gz": 1})


@pytest.mark.parametrize(
    ("formats", "expected_name"),
    [("zip", "documents.zip"), ("tar.gz", "documents.tar.gz")],
)
def test_collect_files_includes_archives_selected_by_literal_suffix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    formats: str,
    expected_name: str,
) -> None:
    archives = [tmp_path / "documents.zip", tmp_path / "documents.tar.gz"]
    for archive in archives:
        archive.touch()
    monkeypatch.setattr(file_discovery, "progress_enabled", lambda: False)

    found = file_discovery.collect_files([str(tmp_path)], formats=formats)

    assert found == [(tmp_path / expected_name).resolve()]


def test_collect_files_deduplicates_overlapping_inputs_and_sorts_reverse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "a.md"
    second = tmp_path / "b.md"
    first.touch()
    second.touch()
    monkeypatch.setattr(file_discovery, "progress_enabled", lambda: False)

    found = file_discovery.collect_files([str(tmp_path), str(first)], sort_spec="ar")

    assert found == [second.resolve(), first.resolve()]


def test_collect_files_warns_for_missing_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(file_discovery, "progress_enabled", lambda: False)
    missing = tmp_path / "missing"

    assert file_discovery.collect_files([str(missing)]) == []

    assert capsys.readouterr().err == f"Warning: not found: {missing}\n"
