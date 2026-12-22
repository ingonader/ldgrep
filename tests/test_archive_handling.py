import bz2
import gzip
import lzma
import os
import re
from io import BytesIO
from pathlib import Path

import pytest

from ldgrep import archive_handling

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def sample(name: str) -> Path:
    return DATA_DIR / name


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("Archive.7z", ".7z"),
        ("Archive.tar", ".tar"),
        ("Archive.tar.bz2", ".tar.bz2"),
        ("Archive.tar.gz", ".tar.gz"),
        ("Archive.tar.xz", ".tar.xz"),
        ("Archive.tar.zst", ".tar.zst"),
        ("Archive.zip", ".zip"),
        ("Archive.tar.lz", None),
        ("Archive.tar.lzma", None),
        ("Archive.tar.Z", None),
        ("moby-dick.md", None),
    ],
)
def test_archive_suffix(filename: str, expected: str | None) -> None:
    assert archive_handling.archive_suffix(filename) == expected


def test_show_candidate_id_progress(capsys: pytest.CaptureFixture[str]) -> None:
    archive_handling.show_candidate_id_progress(3, "archives")

    captured = capsys.readouterr()
    assert captured.err == ""


@pytest.mark.parametrize(
    ("sort_spec", "expected"),
    [
        ("a", ["Archive.tar", "Archive.zip", "moby-dick.md"]),
        ("ar", ["moby-dick.md", "Archive.zip", "Archive.tar"]),
    ],
)
def test_sort_paths_by_name(
    tmp_path: Path, sort_spec: str, expected: list[str]
) -> None:
    paths = {tmp_path / name for name in expected}
    for path in paths:
        path.touch()

    assert [
        path.name for path in archive_handling.sort_paths(paths, sort_spec)
    ] == expected


def test_sort_paths_by_modification_time(tmp_path: Path) -> None:
    older = tmp_path / "older"
    newer = tmp_path / "newer"
    older.touch()
    newer.touch()
    os.utime(older, ns=(0, 1_000_000_000))
    os.utime(newer, ns=(0, 2_000_000_000))

    assert archive_handling.sort_paths({older, newer}, "t") == [newer, older]
    assert archive_handling.sort_paths({older, newer}, "tr") == [older, newer]


@pytest.mark.parametrize(
    ("suffix", "expected"),
    [
        (".md", True),
        ("md", True),
        (".MD", False),
        (".txt", True),
        (".pdf", False),
    ],
)
def test_is_allowed_extension(suffix: str, expected: bool) -> None:
    assert (
        archive_handling.is_allowed_extension(
            suffix, [re.compile(r"md"), re.compile(r"\.txt")]
        )
        is expected
    )


def test_collect_archives_finds_supported_archives_and_filters_filenames(
    capsys: pytest.CaptureFixture[str],
) -> None:
    archives = archive_handling.collect_archives(
        [str(DATA_DIR)], filename_pattern=re.compile(r"^Archive\..+$")
    )

    assert {path.name for path in archives} == {
        "Archive.7z",
        "Archive.tar",
        "Archive.tar.bz2",
        "Archive.tar.gz",
        "Archive.tar.xz",
        "Archive.tar.zst",
        "Archive.zip",
    }
    assert all(path.is_absolute() for path in archives)
    assert capsys.readouterr().err == ""


def test_collect_archives_filename_pattern_includes_complete_suffix() -> None:
    archives = archive_handling.collect_archives(
        [str(DATA_DIR)], filename_pattern=re.compile(r"^Archive\.tar\.gz$")
    )

    assert [path.name for path in archives] == ["Archive.tar.gz"]


def test_collect_archives_deduplicates_and_sorts_inputs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    archive = sample("Archive.zip")

    assert (
        archive_handling.collect_archives(
            [str(archive), str(DATA_DIR)], sort_spec="ar"
        )[0]
        == sample("Archive.zip").resolve()
    )
    assert archive_handling.collect_archives([str(archive), str(archive)]) == [
        archive.resolve()
    ]
    capsys.readouterr()


def test_collect_archives_excludes_matching_directories_and_prunes_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    included = tmp_path / "source" / "docs.zip"
    excluded = tmp_path / "node_modules" / "package" / "docs.zip"
    included.parent.mkdir()
    excluded.parent.mkdir(parents=True)
    included.touch()
    excluded.touch()
    visited: list[Path] = []
    walk = archive_handling.os.walk

    def tracking_walk(root: str | Path):
        for current_root, dirnames, filenames in walk(root):
            visited.append(Path(current_root))
            yield current_root, dirnames, filenames

    monkeypatch.setattr(archive_handling.os, "walk", tracking_walk)
    monkeypatch.setattr(archive_handling, "progress_enabled", lambda: False)

    excluded_paths: set[str] = set()
    found = archive_handling.collect_archives(
        [str(tmp_path)],
        exclude_patterns=[re.compile(r"/node_modules/")],
        excluded_paths=excluded_paths,
    )

    assert found == [included.resolve()]
    assert excluded.parent.parent not in visited
    assert next(iter(excluded_paths)).endswith("node_modules")


def test_collect_archives_excludes_matching_file_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    included = tmp_path / "included.zip"
    excluded = tmp_path / "somefile.zip"
    included.touch()
    excluded.touch()
    monkeypatch.setattr(archive_handling, "progress_enabled", lambda: False)

    pattern = re.compile(re.escape(str(excluded)))
    excluded_paths: set[str] = set()
    excluded_path_patterns: dict[str, str] = {}
    found = archive_handling.collect_archives(
        [str(tmp_path)],
        exclude_patterns=[pattern],
        excluded_paths=excluded_paths,
        excluded_path_patterns=excluded_path_patterns,
    )

    assert found == [included.resolve()]
    assert {Path(path).name for path in excluded_paths} == {"somefile.zip"}
    assert set(excluded_path_patterns.values()) == {pattern.pattern}


@pytest.mark.parametrize(
    ("filename", "container"),
    [
        ("Archive.zip", "zip"),
        ("Archive.tar", "tar"),
        ("Archive.tar.gz", "tar"),
        ("Archive.tar.bz2", "tar"),
        ("Archive.tar.xz", "tar"),
        ("Archive.tar.zst", "tar"),
        ("Archive.7z", "7z"),
    ],
)
def test_archive_member_names_lists_sample_documents(
    filename: str, container: str
) -> None:
    archive_type, members = archive_handling.archive_member_names(sample(filename))

    assert archive_type == container
    assert "moby-dick.md" in members
    assert "rime-of-the-ancient-mariner.md" in members


def test_archive_member_names_returns_empty_for_unsupported_file() -> None:
    assert archive_handling.archive_member_names(sample("moby-dick.md")) == ("", [])


@pytest.mark.parametrize(
    ("filename", "container"),
    [
        ("Archive.zip", "zip"),
        ("Archive.tar.gz", "tar"),
        ("Archive.tar.zst", "tar"),
        ("Archive.7z", "7z"),
    ],
)
def test_copy_archive_member_streams_sample_content(
    filename: str, container: str
) -> None:
    destination = BytesIO()

    archive_handling.copy_archive_member(
        sample(filename), container, "moby-dick.md", destination
    )

    assert destination.getvalue() == sample("moby-dick.md").read_bytes()


@pytest.mark.parametrize(
    ("suffix", "compress"),
    [
        (".gz", gzip.compress),
        (".bz2", bz2.compress),
        (".xz", lzma.compress),
    ],
)
def test_compressed_stream_lists_and_copies_sample_content(
    tmp_path: Path, suffix: str, compress
) -> None:
    source = sample("moby-dick.md").read_bytes()
    compressed_path = tmp_path / f"moby-dick.md{suffix}"
    compressed_path.write_bytes(compress(source))

    assert archive_handling.archive_member_names(compressed_path) == (
        "compressed",
        ["moby-dick.md"],
    )

    destination = BytesIO()
    archive_handling.copy_archive_member(
        compressed_path, "compressed", "moby-dick.md", destination
    )

    assert destination.getvalue() == source


@pytest.mark.parametrize(
    ("member_name", "allowed", "filename_pattern", "compressed", "expected"),
    [
        ("folder/moby-dick.md", [re.compile(r"\.md")], None, False, True),
        ("folder/moby-dick.MD", [re.compile(r"\.md")], None, False, True),
        ("folder/moby-dick.md", [re.compile(r"\.txt")], None, False, False),
        (
            "folder/moby-dick.md",
            [re.compile(r"\.md")],
            re.compile("moby"),
            False,
            True,
        ),
        (
            "folder/moby-dick.md",
            [re.compile(r"\.md")],
            re.compile("mariner"),
            False,
            False,
        ),
        (
            "folder/moby-dick.md",
            [re.compile(r"\.md")],
            re.compile(r"^moby-dick\.md$"),
            False,
            True,
        ),
        ("moby-dick", [re.compile(r"\.txt")], None, True, True),
        ("moby-dick", [re.compile(r"\.md")], None, True, False),
    ],
)
def test_is_searchable_archive_member(
    member_name: str,
    allowed: list[re.Pattern[str]],
    filename_pattern: re.Pattern[str] | None,
    compressed: bool,
    expected: bool,
) -> None:
    assert (
        bool(
            archive_handling.is_searchable_archive_member(
                member_name, allowed, filename_pattern, compressed
            )
        )
        is expected
    )


@pytest.mark.parametrize(
    ("member_name", "ignore_case", "expected"),
    [
        ("renv/library/moby-dick.md", False, False),
        ("RENV/library/moby-dick.md", False, True),
        ("RENV/library/moby-dick.md", True, False),
    ],
)
def test_is_searchable_archive_member_excludes_directories(
    member_name: str, ignore_case: bool, expected: bool
) -> None:
    flags = re.IGNORECASE if ignore_case else 0
    exclude_patterns = [re.compile(r"/renv/library/", flags)]

    assert archive_handling.is_searchable_archive_member(
        member_name,
        [re.compile(r"\.md")],
        None,
        exclude_patterns=exclude_patterns,
    ) is expected


def test_is_searchable_archive_member_excludes_matching_filename() -> None:
    excluded_paths: set[str] = set()
    excluded_path_patterns: dict[str, str] = {}
    pattern = re.compile(r"/somefile\.txt$")

    assert not archive_handling.is_searchable_archive_member(
        "docs/somefile.txt",
        [re.compile(r"\.txt")],
        None,
        exclude_patterns=[pattern],
        excluded_paths=excluded_paths,
        archive_path=Path("Archive.zip"),
        excluded_path_patterns=excluded_path_patterns,
    )

    assert excluded_paths == {"Archive.zip!/docs/somefile.txt"}
    assert excluded_path_patterns == {"Archive.zip!/docs/somefile.txt": pattern.pattern}


def test_is_searchable_archive_member_records_excluded_directory() -> None:
    excluded_paths: set[str] = set()
    excluded_path_patterns: dict[str, str] = {}

    assert not archive_handling.is_searchable_archive_member(
        "renv/library/moby-dick.md",
        [re.compile(r"\.md")],
        None,
        exclude_patterns=[re.compile(r"/renv/library/")],
        excluded_paths=excluded_paths,
        archive_path=Path("Archive.zip"),
        excluded_path_patterns=excluded_path_patterns,
    )

    assert excluded_paths == {"Archive.zip!/renv/library"}
    assert excluded_path_patterns == {
        "Archive.zip!/renv/library": r"/renv/library/"
    }


def test_is_searchable_archive_member_includes_only_matching_directory() -> None:
    assert archive_handling.is_searchable_archive_member(
        "target/nested/moby-dick.md",
        [re.compile(r"\.md")],
        None,
        pathname_patterns=[re.compile(r"target")],
    )
    assert not archive_handling.is_searchable_archive_member(
        "source/nested/moby-dick.md",
        [re.compile(r"\.md")],
        None,
        pathname_patterns=[re.compile(r"target")],
    )
