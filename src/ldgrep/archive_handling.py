import bz2
import gzip
import lzma
import os
import re
import shutil
import sys
import tarfile
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Iterator

from .output import progress_enabled
from .regex_utils import (
    find_excluded_directory_match,
    find_excluded_file_match,
    is_included_directory_path,
)

ARCHIVE_SUFFIXES = (
    ".tar.zst",
    ".tar.gz",
    ".tar.bz2",
    ".tar.xz",
    ".tgz",
    ".tbz2",
    ".txz",
    ".zip",
    ".jar",
    ".7z",
    ".tar",
    ".gz",
    ".bz2",
    ".xz",
)


def show_candidate_id_progress(cnt: int, candidate_name: str) -> None:
    """Report progress while discovering candidate files.

    Args:
        cnt: Number of matching candidates found so far.
        candidate_name: Human-readable label for the candidate type, such as
            "files" or "archives".
    """
    if not progress_enabled():
        return
    msg = f"Searching for candidate files: Found {str(cnt)} {candidate_name}..."
    print(f"\r{msg}", end="", file=sys.stderr, flush=True)


def sort_paths(paths: set[Path], sort_spec: str) -> list[Path]:
    """Sort candidate paths by the requested key and direction.

    Args:
        paths: Resolved filesystem paths to sort.
        sort_spec: Sort key (`a`, `c`, `t`, or `u`) with an optional `r` flag to
            reverse the result.

    Returns:
        Paths sorted alphabetically or by the selected timestamp attribute.
    """
    sort_key = next((option for option in sort_spec if option in "actu"), "a")
    reverse = "r" in sort_spec
    sorted_paths = sorted(paths)

    timestamp_attributes = {
        "c": "st_ctime",
        "t": "st_mtime",
        "u": "st_atime",
    }
    if sort_key in timestamp_attributes:
        timestamp_attribute = timestamp_attributes[sort_key]
        sorted_paths.sort(
            key=lambda path: getattr(path.stat(), timestamp_attribute),
            reverse=True,
        )

    if reverse:
        sorted_paths.reverse()

    return sorted_paths


def is_allowed_extension(
    suffix: str,
    allowed_extensions: list[re.Pattern[str]],
) -> bool:
    """Return whether a file suffix matches any selected extension pattern."""
    extension = suffix[1:] if suffix.startswith(".") else suffix
    return any(
        pattern.fullmatch(suffix) or pattern.fullmatch(extension)
        for pattern in allowed_extensions
    )


def archive_suffix(filename: str) -> str | None:
    """Identify a supported archive suffix in a filename.

    Compound suffixes such as `.tar.gz` are checked before simple suffixes
    to avoid treating them as generic compressed streams.

    Args:
        filename: Filename or path basename to inspect.

    Returns:
        The matching suffix in lowercase, or `None` when unsupported.
    """
    # ARCHIVE_SUFFIXES is ordered from compound to simple suffixes.
    filename = filename.lower()
    return next(
        (suffix for suffix in ARCHIVE_SUFFIXES if filename.endswith(suffix)),
        None,
    )


def decompress_zstd_archive(archive_path: Path, destination: BinaryIO) -> None:
    """Stream a Zstandard-compressed TAR archive into a binary destination.

    Args:
        archive_path: Path to the `.tar.zst` archive.
        destination: Writable destination for the decompressed TAR stream.
    """
    if sys.version_info >= (3, 14):
        from compression import zstd
    else:
        from backports import zstd

    with zstd.open(archive_path, "rb") as decompressed:
        shutil.copyfileobj(decompressed, destination)


@contextmanager
def _open_tar_archive(path: Path) -> Iterator[tarfile.TarFile]:
    """Open a TAR archive, decompressing Zstandard input when necessary.

    Args:
        path: Path to a supported TAR archive.

    Yields:
        An open TAR archive whose backing resources are closed on exit.
    """
    if archive_suffix(path.name) != ".tar.zst":
        with tarfile.open(path, "r:*") as archive:
            yield archive
        return

    with tempfile.TemporaryFile() as decompressed:
        decompress_zstd_archive(path, decompressed)
        decompressed.seek(0)
        with tarfile.open(fileobj=decompressed, mode="r:") as archive:
            yield archive


def _iter_archive_candidates(
    path: Path,
    exclude_patterns: list[re.Pattern[str]],
    excluded_paths: set[str] | None = None,
    excluded_path_patterns: dict[str, str] | None = None,
    pathname_patterns: list[re.Pattern[str]] | None = None,
) -> Iterator[Path]:
    """Yield files at a path or recursively beneath a directory.

    Excluded directories are skipped, and their subdirectories are not
    traversed. Paths that are neither files nor directories yield nothing.

    Args:
        path: File or directory to search.
        exclude_patterns: Compiled expressions matched against relative
            directory paths.
        excluded_paths: Optional set populated with paths excluded by these
            directory patterns.
        excluded_path_patterns: Optional mapping of excluded paths to the
            pattern that matched them.

    Yields:
        Candidate file paths that are not inside excluded directories.
    """
    if path.is_file():
        relative_path = Path(os.path.relpath(path.absolute(), Path.cwd()))
        excluded_match = find_excluded_directory_match(
            relative_path.parent, exclude_patterns
        )
        if (
            excluded_match is None
            and is_included_directory_path(
                relative_path.parent, pathname_patterns or []
            )
        ):
            yield path
        elif excluded_paths is not None:
            excluded_directory, exclude_pattern = excluded_match
            excluded_path = str(excluded_directory)
            if excluded_path not in excluded_paths:
                excluded_paths.add(excluded_path)
                if excluded_path_patterns is not None:
                    excluded_path_patterns[excluded_path] = exclude_pattern.pattern
        return

    if not path.is_dir():
        return

    search_root = path.absolute()
    excluded_root = find_excluded_directory_match(path.name, exclude_patterns)
    if excluded_root is not None:
        if excluded_paths is not None:
            _, exclude_pattern = excluded_root
            excluded_path = str(Path(os.path.relpath(search_root, Path.cwd())))
            if excluded_path not in excluded_paths:
                excluded_paths.add(excluded_path)
                if excluded_path_patterns is not None:
                    excluded_path_patterns[excluded_path] = exclude_pattern.pattern
        return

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
                        excluded_path_patterns[excluded_path] = exclude_pattern.pattern
        dirnames[:] = kept_dirnames
        for filename in filenames:
            candidate = current_path / filename
            relative_directory = current_path.relative_to(search_root)
            if is_included_directory_path(
                search_root.name
                if current_path == search_root
                else relative_directory,
                pathname_patterns or [],
            ):
                yield candidate


def collect_archives(
    inputs: list[str],
    filename_pattern: re.Pattern[str] | None = None,
    sort_spec: str = "t",
    exclude_patterns: list[re.Pattern[str]] | None = None,
    excluded_paths: set[str] | None = None,
    excluded_path_patterns: dict[str, str] | None = None,
    pathname_patterns: list[re.Pattern[str]] | None = None,
) -> list[Path]:
    """Find supported archives at the given paths, independently of documents.

    Directories are searched recursively, and the optional filename expression
    is matched against the archive filename, including its complete suffix.

    Args:
        inputs: File and directory paths to inspect.
        filename_pattern: Optional regular expression matched against archive
            filenames, including their complete suffixes.
        sort_spec: Sort key (`a`, `c`, `t`, or `u`) and optional reverse flag
            (`r`).
        exclude_patterns: Optional expressions matched against relative
            directory paths before they are traversed, and against archive
            file paths.
        excluded_paths: Optional set populated with paths excluded by these
            patterns.
        excluded_path_patterns: Optional mapping of excluded paths to the
            pattern that matched them.

    Returns:
        Resolved matching archive paths in the requested order.
    """
    # Deduplicate overlapping input paths before returning stable output.
    archives = set()
    exclude_patterns = exclude_patterns or []
    archive_cnt = 0
    show_candidate_id_progress(archive_cnt, "archives")

    for item in inputs:
        path = Path(item).expanduser()

        if not path.exists():
            continue

        for candidate in _iter_archive_candidates(
            path,
            exclude_patterns,
            excluded_paths,
            excluded_path_patterns,
            pathname_patterns,
        ):
            suffix = archive_suffix(candidate.name)
            if not candidate.is_file() or suffix is None:
                continue

            excluded_file_pattern = find_excluded_file_match(
                candidate.absolute(), exclude_patterns
            )
            if excluded_file_pattern is not None:
                if excluded_paths is not None:
                    excluded_path = str(
                        Path(os.path.relpath(candidate.absolute(), Path.cwd()))
                    )
                    if excluded_path not in excluded_paths:
                        excluded_paths.add(excluded_path)
                        if excluded_path_patterns is not None:
                            excluded_path_patterns[excluded_path] = (
                                excluded_file_pattern.pattern
                            )
                continue

            if filename_pattern is None or filename_pattern.search(candidate.name):
                archives.add(candidate.resolve())
                archive_cnt = len(archives)
                show_candidate_id_progress(archive_cnt, "archives")

    if progress_enabled():
        print("\r\033[K", end="", file=sys.stderr)
    return sort_paths(archives, sort_spec)


def archive_member_names(path: Path) -> tuple[str, list[str]]:
    """List searchable regular-file members and classify the archive container
    based on compression method.

    Args:
        path: Archive path to inspect.

    Returns:
        A pair of container type (`"zip"`, `"tar"`, `"7z"`, or
        `"compressed"`) and member names. Unsupported suffixes return an
        empty type and an empty list.

    Raises:
        RuntimeError: If 7z support is requested without py7zr.
    """
    # Resolve the format from the full suffix before choosing a container reader.
    suffix = archive_suffix(path.name)
    if suffix is None:
        return "", []

    if suffix in {".zip", ".jar"}:
        with zipfile.ZipFile(path) as archive:
            return "zip", [
                info.filename for info in archive.infolist() if not info.is_dir()
            ]

    if suffix in {
        ".tar",
        ".tar.zst",
        ".tar.gz",
        ".tar.bz2",
        ".tar.xz",
        ".tgz",
        ".tbz2",
        ".txz",
    }:
        with _open_tar_archive(path) as archive:
            return "tar", [
                member.name for member in archive.getmembers() if member.isfile()
            ]

    if suffix == ".7z":
        try:
            import py7zr
        except ImportError as exc:
            raise RuntimeError(
                "7z support requires: python -m pip install py7zr"
            ) from exc

        with py7zr.SevenZipFile(path, mode="r") as archive:
            return "7z", [
                item.filename for item in archive.list() if not item.is_directory
            ]

    member_name = path.name[: -len(suffix)]
    return "compressed", [member_name]


def copy_archive_member(
    archive_path: Path,
    archive_type: str,
    member_name: str,
    destination: BinaryIO,
) -> None:
    """Stream one archive member into a binary destination.

    The destination is supplied by the caller, allowing extracted data to be
    staged without writing archive-controlled paths to disk.

    Args:
        archive_path: Archive containing the member.
        archive_type: Container kind returned by :func:`archive_member_names`.
        member_name: Exact member path within the archive.
        destination: Writable binary file-like object.

    Raises:
        RuntimeError: If the member cannot be read safely or the format is
            unsupported.
    """
    if archive_type == "zip":
        # Stream ZIP members directly rather than extracting the whole archive.
        with zipfile.ZipFile(archive_path) as archive:
            with archive.open(member_name) as source:
                shutil.copyfileobj(source, destination)
        return

    if archive_type == "tar":
        with _open_tar_archive(archive_path) as archive:
            source = archive.extractfile(member_name)
            if source is None:
                raise RuntimeError(f"Cannot read archive member {member_name}")
            with source:
                shutil.copyfileobj(source, destination)
        return

    if archive_type == "7z":
        import py7zr

        # py7zr extracts to disk, so verify the resolved member remains in the
        # temporary root before opening it.
        with tempfile.TemporaryDirectory(prefix="ldgrep_7z_") as temp_dir:
            root = Path(temp_dir).resolve()
            with py7zr.SevenZipFile(archive_path, mode="r") as archive:
                archive.extract(path=root, targets=[member_name])

            extracted = (root / member_name).resolve()
            if not extracted.is_relative_to(root) or not extracted.is_file():
                raise RuntimeError(f"Cannot safely read archive member {member_name}")
            with extracted.open("rb") as source:
                shutil.copyfileobj(source, destination)
        return

    suffix = archive_suffix(archive_path.name)
    if suffix not in {".gz", ".bz2", ".xz"}:
        raise RuntimeError(f"Unsupported archive format: {archive_path}")

    open_compressed = {
        ".gz": gzip.open,
        ".bz2": bz2.open,
        ".xz": lzma.open,
    }[suffix]
    with open_compressed(archive_path, "rb") as source:
        shutil.copyfileobj(source, destination)


def is_searchable_archive_member(
    member_name: str,
    allowed_extensions: list[re.Pattern[str]],
    filename_pattern: re.Pattern[str] | None,
    compressed_stream: bool = False,
    exclude_patterns: list[re.Pattern[str]] | None = None,
    excluded_paths: set[str] | None = None,
    archive_path: Path | None = None,
    excluded_path_patterns: dict[str, str] | None = None,
    pathname_patterns: list[re.Pattern[str]] | None = None,
    archive_display_path: str | None = None,
) -> bool:
    """Check whether an archive member passes its search filters.

    A compressed stream has no internal filename, so it is treated as a text
    file for extension filtering.

    Args:
        member_name: Member path as stored in the archive.
        allowed_extensions: Regular expressions permitted to match the suffix.
        filename_pattern: Optional regular expression applied to the member
            filename, including its extension.
        compressed_stream: Whether the member represents a single compressed
            stream without a stored filename.
        exclude_patterns: Optional expressions matched against relative
            directory paths and member paths within the archive.
        excluded_paths: Optional set populated with excluded archive-member
            paths, qualified by their archive path.
        archive_path: Archive containing the member, used to qualify reported
            excluded directories.
        excluded_path_patterns: Optional mapping of excluded paths to the
            pattern that matched them.
        archive_display_path: Optional logical archive path for nested archives.

    Returns:
        `True` when the member should be searched.
    """
    # Compressed streams inherit a text extension because their inner name is absent.
    member_path = PurePosixPath(member_name.replace("\\", "/"))
    suffix = member_path.suffix.lower()

    if not suffix and compressed_stream:
        suffix = ".txt"

    excluded_match = find_excluded_directory_match(
        member_path.parent, exclude_patterns or []
    )
    if excluded_match is not None and excluded_paths is not None:
        excluded_directory, exclude_pattern = excluded_match
        excluded_path = str(excluded_directory)
        if archive_display_path is not None:
            excluded_path = f"{archive_display_path}!/{excluded_path}"
        elif archive_path is not None:
            relative_archive = Path(
                os.path.relpath(archive_path.absolute(), Path.cwd())
            )
            excluded_path = f"{relative_archive}!/{excluded_path}"
        if excluded_path not in excluded_paths:
            excluded_paths.add(excluded_path)
            if excluded_path_patterns is not None:
                excluded_path_patterns[excluded_path] = exclude_pattern.pattern
    excluded_file_pattern = (
        None
        if excluded_match is not None
        else find_excluded_file_match(member_path, exclude_patterns or [])
    )
    if excluded_file_pattern is not None and excluded_paths is not None:
        excluded_path = str(member_path)
        if archive_display_path is not None:
            excluded_path = f"{archive_display_path}!/{excluded_path}"
        elif archive_path is not None:
            relative_archive = Path(
                os.path.relpath(archive_path.absolute(), Path.cwd())
            )
            excluded_path = f"{relative_archive}!/{excluded_path}"
        if excluded_path not in excluded_paths:
            excluded_paths.add(excluded_path)
            if excluded_path_patterns is not None:
                excluded_path_patterns[excluded_path] = (
                    excluded_file_pattern.pattern
                )

    return (
        excluded_match is None
        and excluded_file_pattern is None
        and is_included_directory_path(
            member_path.parent, pathname_patterns or []
        )
        and is_allowed_extension(suffix, allowed_extensions)
        and (filename_pattern is None or filename_pattern.search(member_path.name))
    )
