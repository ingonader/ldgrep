# ldgrep

`ldgrep` searches text and document files for a regular expression. The tool can extract text from common formats. By default, files with the following extensions are searched:

* Plain-text formats: `.txt`, `.md`, `.markdown`, `.qmd`, `.Rmd`, `.mdx`, `.rst`, `.adoc`, `.asciidoc`, `.org`, `.textile`, `.wiki`, `.tex`, `.bib`, `.typ`, `.ipynb`, `.eml`, `.vtt`, `.srt`, `.ics`, `.djot`, `.mediawiki`, `.creole`, `.dokuwiki`, `.muse`, `.t2t`, `.opml`, `.jats`, and `.docbook`. These files are read as UTF-8 text without special extraction.
* `.pdf`: Portable document format files.
* `.docx`: Microsoft Office Word files.
* `.rtf`: Rich Text Format documents.
* `.odt`: Open Document Format document files (e.g., LibreOffice).
* `.odp`: Open Document Format presentation files (e.g., LibreOffice).
* `.pptx`: Powerpoint presentation files.

The tool can search a single file or recursively search directories, and optionally searches within supported archive files like `.zip`, `.7z`, and various `.tar` files.

Files with matches are displayed as `file:///path/to/file.ext`, which in some terminals (like KDE's `konsole`) is rendered as a link to open this file with the system's configured editor. This was my inital motiviation to write this tool, and also the name derives from it ("link to document grep" -- hard to find a *grep name that is not already in use...)
The shared search-path prefix in each displayed file label is shown in darker grey; `--markpath` highlights can still take precedence.

Matches are highlighted, and the tool can display context lines before/after matches, or limit the maximal line length around each match (useful for files with very long lines, to not clutter the results). Line numbers are right-aligned to the width needed for each document. Use `--raw` to omit line numbers and context markers while retaining range separators. Use `--max-docs N` to limit how many matching documents are returned, and `--max-hits N` to limit matches per document. Documents without matches do not count toward the document limit; ordinary files are searched before archive members. Context lines do not count toward the hit limit.

Searches operate on extracted lines. In regex mode, and without fuzzy matching, the search can span multiple lines when the expression contains one or more `\n` sequences. In that multiline mode, `^` and `$` match the beginning and end of any line, and `.` does not match line breaks.

Use `--fuzzy N` to allow up to `N` total insertions, deletions, or substitutions in the content pattern. Fuzzy matching supports regular expressions, including alternatives and character classes. It can span line boundaries even when the pattern contains no `\n`; a newline in the extracted text counts as an insertion error. Omitting `--fuzzy` or setting it to `0` keeps exact standard-library regex matching. Use `--re2` to use Google RE2 for the content pattern instead. RE2 does not support fuzzy matching, look-around assertions, or backreferences, but it does eguarantee linear-time matching with respect to input length, which makes it useful (faster!) for complicated search patterns, especially in multi-line searches. Other filename and path filters continue to use Python's standard regular-expression engine. Use `--fixed` (or `-F`) to treat the content pattern as literal text instead of a regular expression. In fixed mode, `\n` means a literal backslash followed by `n`; it does not represent a line break. To match across lines, include an actual newline in the pattern.

File names can also be filtered with a regular expression, and paths can be excluded as well (with sensible defaults for searching developer file trees).

Sort order of displayed results can be configured, and are sorted by modification time by default (last modified displayed first).

## Disclaimer

This tool has been developed for my own personal use. It was only tested on Linux, not other operating systems. Most (but not all) code has been written by AI, with human code reviews by myself. There is no guarantee that this tool works on any other system than my own, and I take no responsibility for any harm that might arise from installing or running the tool on your system.


## License

This project is licensed under the Mozilla Public License 2.0 (MPL-2.0). See [LICENSE](LICENSE) for the full text.


## Installation

`ldgrep` requires Python 3.12 or newer. The simplest way to run it without installing it permanently is with [`uv`](https://docs.astral.sh/uv/):

```bash
uvx ldgrep --help
```

`uvx` downloads and runs the published package in an isolated environment. Alternatively, install it as a persistent command-line tool:

```bash
uv tool install ldgrep
ldgrep --help
```

To run from a checkout of this repository, install the project dependencies and invoke its command with `uv`:

```bash
uv sync
uv run ldgrep --help
```

## Usage

```text
ldgrep [OPTIONS] PATTERN [PATH ...]
```

For example, search the default document types under a directory:

```bash
uvx ldgrep 'whale|sea' ./books
```

Search a particular file, ignoring case and showing two lines of context on each side:

```bash
uvx ldgrep -i -C 2 'chapter\s+[0-9]+' ./books/novel.txt
```

Allow one edit to match spelling variants such as “color” and “colour”:

```bash
uvx ldgrep --fuzzy 1 'color' ./documents
```

Allow a newline as an edit so a match can span adjacent lines:

```bash
uvx ldgrep --fuzzy 1 'end of line' ./documents
```

Search for a string containing regular-expression metacharacters literally:

```bash
uvx ldgrep -F 'price: $5.00' ./documents
```

In Bash, pass an actual newline in a fixed pattern to match across lines:

```bash
uvx ldgrep -F $'first\nsecond' ./documents
```

Search source files by extension (the extension selector also accepts regexes) and filter file names by a regular expression:

```bash
uvx ldgrep -e 'py|js' -f 'test|example' 'TODO|FIXME' ./project
```

Exclude dependency and generated-file directories while searching:

```bash
uvx ldgrep -x 'renv|venv' 'TODO|FIXME' ./project
```

Enable archive searching with `-a`:

```bash
uvx ldgrep -a 'search pattern' ./downloads
```

Search text in standalone image files (image OCR is automatic):

```bash
uvx ldgrep -e images 'search pattern' ./scans
```

`images`, `allimg`, and `allimages` are equivalent pseudo-extensions that select all supported image types. Individual image extensions can also be selected, such as `-e png,jpg`.

Use single quotes around patterns containing shell metacharacters such as `|`, `*`, parentheses, or spaces so the shell passes the complete regular expression to `ldgrep`. Expressions use Python's regular-expression syntax.

Enable OCR for inline, reference-style, and HTML local images in Markdown and Quarto (`.md`, `.markdown`, `.qmd`) files and R Markdown (`.Rmd`) files, including `include_graphics` calls, embedded images in supported Office, OpenDocument, and RTF files, and PDFs with `--ocr`. PDF text is extracted normally on every page. With OCR enabled, a page is OCRed as a whole when its extracted text contains fewer than 100 characters by default; otherwise only embedded images on that page are OCRed. Change this per-page threshold with `--ocr-min-text CHARS`. This flag controls OCR inside documents; standalone image files selected with `-e` are always OCRed. OCR requires the Tesseract executable. OCR for legacy `.doc`, `.ppt`, and `.xls` files also requires LibreOffice. The default OCR languages are English and German; use `--ocr-lang LANG` (for example, `eng` or `eng+fra`) to select installed Tesseract language data.

Logging is written to standard error. By default, only warnings and more serious messages are shown, so normal search output is unchanged. Set `--log-level INFO` for one summary per processed file (including archive members), or `--log-level DEBUG` for OCR decisions and document/image diagnostics. Use `--log-level OCR` for those details plus all text extracted by OCR. OCR-level logs may contain sensitive document text. Progress bars are disabled at INFO, DEBUG, and OCR.

Warnings and errors from document-processing tools are controlled separately with `--tool-warnings` and `--tool-errors`. Each accepts `show` (print messages as they occur), `condense` (summarize messages, counts, and affected files), `digest` (summarize messages and counts), `count` (a compact count by tool or document type), or `hide`. Warnings default to `hide`; errors default to `count`. Digest and condensed summaries include each document type. Summaries appear before the final searched file count. MuPDF repetition notices are combined with their original warning and counted as the number of repetitions reported by MuPDF. For example, count mode can print `Tool errors: MuPDF (3), pypdf (2), docx (1)`.

## Command-line options

Run `ldgrep --help` (or `uvx ldgrep --help`) to see the options in the terminal.

| Option | Short | Description |
| --- | --- | --- |
| `--config FILENAME` |  | Load option defaults from a TOML configuration file. Explicit command-line options take precedence. |
| `--output FILENAME` | `-o FILENAME` | Also write the search output to an HTML (`.html`, `.htm`) or Markdown (`.md`) file. May be specified multiple times to write multiple formats, e.g. `-o output.md -o output.html`. Markdown output uses standard links and `==` highlighting for `--markpath` matches, with HTML around the extracted text for content-match colors. |
| `PATTERN` |  | **Required.** Python regular expression searched in the extracted text, or literal text when `--fixed`/`-F` is used. In regex mode, `\n` can match across lines; in fixed mode, it matches a literal backslash and `n`, so include an actual newline to match across lines (via a `PATTERN` like `$'...\n...'`). Otherwise each line is searched independently. With `--fuzzy N`, up to `N` edit errors are allowed and matches may span lines, where a newline counts as an insertion. |
| `PATH ...` |  | Optional. One or more files or directories. Directories are searched recursively. Defaults to the current directory (`.`). |
| `--ext REGEXES` | `-e REGEXES` | Comma-separated regular expressions full-matched against file suffixes, with or without the leading dot. For example, `txt,md` selects `.txt` and `.md`, `py|js` selects `.py` and `.js`, and `docx?` selects `.doc` and `.docx`. Use `allimg`, `images`, or `allimages` to select all supported image types; image extensions are not included by default. By default, plain text formats, including `.markdown`, `.qmd`, `.Rmd`, `.mdx`, `.rst`, `.adoc`, `.asciidoc`, `.org`, `.textile`, `.wiki`, `.tex`, `.bib`, `.typ`, `.ipynb`, `.eml`, `.vtt`, `.srt`, `.ics`, `.djot`, `.mediawiki`, `.creole`, `.dokuwiki`, `.muse`, `.t2t`, `.opml`, `.jats`, and `.docbook`, are searched together with `.txt`, `.md`, `.pdf`, `.docx`, `.rtf`, `.odt`, `.odp`, and `.pptx`. Specifying this option replaces the defaults; prefix it with `+` (for example, `+py,R,sh`) to add patterns while keeping the defaults, or `^` (for example, `^pdf,docx`) to remove matching extensions from the defaults. An empty entry `,,` selects files without an extension; `,` searches only extensionless files, while `py,` searches `.py` and extensionless files. Archive files are not treated as ordinary files when selected only by a regex; literal archive extensions such as `zip,tar.gz` can select them as ordinary files. Excluded formats are reported in a separate `Excluded archive formats (from non-archive candidates): zip (N), ...` summary. |
| `--filename REGEX` | `-f REGEX` | Search only files whose full filename, including its extension, matches this regular expression. For archives, it is applied separately to the archive filename (including its complete suffix) and to each member filename. |
| `--markpath REGEX` |  | A regular expression matched against the fully qualified path in the displayed file label, excluding the `file://` prefix; use `|` for alternatives. Matching parts are colored separately from content matches. There are no default patterns. |
| `--markpathcolor COLOR` |  | Set the `--markpath` highlight color using a CSS color name or `#RGB`/`#RRGGBB` hexadecimal value. Default: terminal blue. |
| `--matchcolor COLOR` |  | Set the content-match color using a CSS color name or `#RGB`/`#RRGGBB` hexadecimal value. Default: terminal red. |
| `--pathname REGEX` | `-p REGEX` | A regular expression matched against relative directory paths; use `|` for alternatives. For archives, it is applied separately to the directory containing the archive and to directories within each member path; these paths are not combined. Matching directories and their contents are included. There are no default patterns, so all directory paths are included by default. |
| `--exclude REGEX` | `-x REGEX` | A regular expression matched against relative directory paths, file paths, and filenames; use `|` for alternatives. For archives, it is applied separately to the archive path and each member path. Matching files and directories (including their contents) are excluded; for example, `-x '/tmp/file\.md|/somefile\.txt'` excludes matching file paths or names. By default, `/.git/`, `/.svn/`, `/.hg/`, `/__pycache__/`, `/.pytest_cache/`, `/.mypy_cache/`, `/.ruff_cache/`, `/.tox/`, `/.nox/`, `/node_modules/`, `/.venv/`, `/venv/`, `/virtualenv/`, `/renv/library/`, `/renv/sandbox/`, `/.next/`, `/.nuxt/`, `/.terraform/`, `/target/`, and `/.gradle/` are excluded. Specifying an expression replaces the defaults; prefix it with `+` to add it to the defaults, or `^` to remove matching defaults (for example, `-x '^renv|venv'` will remove both `renv` defaults `/renv/library/` and `/renv/sandbox/` and both `venv` defaults `/venv/` and `/.venv/`). Exclusions are summarized by matching pattern by default. |
| `--list-excluded` |  | List each excluded file or directory path instead of showing the pattern summary. |
| `--ignore-case` | `-i` | Ignore case in the content pattern, file-name pattern, directory path patterns, and `--markpath` patterns. |
| `--fixed` | `-F` | Treat every character in the content pattern literally instead of interpreting it as a regular expression. `\n` is a literal backslash and `n`; include an actual newline in the pattern to match across lines. |
| `--fuzzy N` |  | Allow up to `N` total insertions, deletions, or substitutions (applies ot content pattern only). Fuzzy matching supports regular expressions and may cross line boundaries; newline characters count as insertions. Default: `0` (exact matching). |
| `--re2` |  | Use Google RE2 for the content pattern instead of Python's standard regex engine; incompatible with non-zero `--fuzzy`. RE2 does not support look-around assertions or backreferences, but is generally faster for complex multiline search patterns. |
| `--include-archives` | `-a` | Also inspect supported archive files found at the given paths and search eligible members. Archive pathname filters apply to the container's directory; member pathname filters apply separately inside it (so the pathname filter is applied twice for archives, for the container and the content). Ordinary files are searched first. |
| `--ocr` |  | Use Tesseract to extract text from inline, reference-style, and HTML local images in Markdown, Quarto (`.md`, `.markdown`, `.qmd`), and R Markdown (`.Rmd`) files, including `include_graphics` calls, and embedded images in Office, OpenDocument, and RTF files and PDFs. Standalone images selected with `-e` are OCRed automatically. For PDFs, OCR a whole page when its extracted text is below the configured threshold; otherwise OCR its embedded images. |
| `--ocr-min-text CHARS` |  | With `--ocr`, OCR each PDF page as a whole when its extracted text contains fewer than this many characters. Default: `100`; must be non-negative. |
| `--ocr-lang LANG` |  | Tesseract language code(s), joined with `+` (for example, `eng+deu`). Passed directly to `tesseract` command. Default: `eng+deu`. |
| `--before-context N` | `-B N` | Print up to `N` lines before each matching line. Default: `0`. |
| `--after-context N` | `-A N` | Print up to `N` lines after each matching line. Default: `0`. |
| `--context N` | `-C N` | Print up to `N` lines before and after each match. This overrides `-A` and `-B` if they are also supplied. |
| `--raw` |  | Print matching and context lines without line numbers or context markers; retain range separators. |
| `--matchlen N` | `-l N` | Limit displayed line excerpts to approximately `N` characters, centered on each match. A match longer than this value is kept whole. Context-only lines are shortened from the beginning. Must be a positive integer. |
| `--max-docs N` |  | Limit the total number of matching documents returned, including archive members. Documents without matches do not count toward this limit. Ordinary files are searched before archive members. Must be non-negative; without this option, all matching documents are returned. |
| `--max-hits N` |  | Limit the number of individual regex matches displayed per document. Context lines do not count toward this limit. Must be non-negative; without this option, all matches are displayed. |
| `--sort KEY[r]` |  | Sort ordinary files and archives before searching. `a` sorts alphabetically by fully resolved path; `c` sorts by change time; `t` by modification time (default); `u` by last access time. Time sorts place newest files first. Add `r` to reverse the selected order, e.g. `--sort tr` searches oldest-modified files first. `--sort r` reverses alphabetical order. |
| `--color MODE` | `-c MODE` | Set content and path-mark coloring to `auto`, `always`, or `never`. `auto` (the default) uses color when standard output is a terminal. Set content and path-mark colors separately with `--matchcolor` and `--markpathcolor`. |
| `--log-level LEVEL` |  | Set logging detail to `OCR`, `DEBUG`, `INFO`, `WARNING` (default), `ERROR`, or `CRITICAL`. Logs are written to standard error. INFO reports one summary per processed file; DEBUG includes OCR decisions and diagnostics; OCR also prints text extracted by OCR. Progress bars are disabled at INFO, DEBUG, and OCR. |
| `--tool-warnings MODE` |  | Control document-tool warnings: `show`, `condense`, `digest`, `count`, or `hide` (default). |
| `--tool-errors MODE` |  | Control document-tool errors: `show`, `condense`, `digest`, `count`, or `hide` (default: `count`). |
| `--help` | `-h` | Show the help text and exit. |

Context counts must be non-negative. The `-C` option takes precedence over `-A` and `-B`.

## TOML config file

The TOML file specified via the `--config` option can provide defaults for specific use cases. Configuration keys may use long option names with hyphens replaced by underscores, or short option names without the leading dash; short names are case-sensitive (`B` refers to `-B`). Boolean options use TOML booleans, numeric options use TOML integers, and other values use strings. The `output` option takes an array of filenames. Positional `PATTERN` and `PATH` arguments cannot be set in the configuration file. For example:

```toml
ignore_case = true
context = 2
color = "never"
output = ["output.md", "output.html"]
```

Use the file with `ldgrep --config settings.toml 'search pattern' ./documents`. Unknown keys, invalid values, unreadable files, and invalid TOML are reported as command-line errors.

## Supported files

The following document formats have dedicated text extraction:

| Extension | Extracted content |
| --- | --- |
| `.pdf` | Page text and markers, annotations, form fields, bookmarks, and title, subject, keywords, and description metadata. |
| `.docx` | Word paragraphs and tables, frames, footnotes, endnotes, comments, hyperlink URLs, and core metadata. |
| `.rtf` | Text, tables, headers, footers, footnotes, and embedded images (OCR with `--ocr`); extracted natively without external tools. |
| `.doc` | Legacy Word content with rich extraction through LibreOffice; falls back to `antiword` text when LibreOffice is unavailable. |
| `.pptx` | Slide text, tables, frames, speaker notes, comments, hyperlink URLs, and core metadata. |
| `.ppt` | Legacy PowerPoint content, converted to PPTX with LibreOffice first. |
| `.xlsx` | Worksheet rows, drawing text, comments, hyperlink URLs, and core metadata. |
| `.xls` | Legacy Excel rows and hyperlinks; LibreOffice adds comments, drawing text, and core metadata. |
| `.ods` | Spreadsheet rows, visible cell text and stored values, text outside cells, hyperlinks, and document metadata. |
| `.odt`, `.odp` | Text and headings, including tables, frames, notes, comments, and hyperlink URLs, plus document metadata. |

Standalone images can be searched using Tesseract automatically when selected. Supported image extensions are `.bmp`, `.gif`, `.jpeg`, `.jpg`, `.png`, `.tif`, `.tiff`, and `.webp`; they are not searched by default. Select individual types with `-e` (for example, `-e png,jpg`) or all image types with `-e images`, `-e allimg`, or `-e allimages`.

Other files selected by extension are read as UTF-8 text; invalid byte sequences are replaced. The default extension set is intentionally narrower than the formats supported by the extractors: `.doc`, `.ppt`, and `.xls` must be explicitly selected with `-e doc`, `-e ppt`, or `-e xls`.

Most document formats are handled by Python packages installed with `ldgrep`. Legacy formats use additional system programs where available:

* OCR requires Tesseract and the selected language data (on Debian or Ubuntu for the default English and German languages: `sudo apt install tesseract-ocr tesseract-ocr-deu`).
* `.doc` files use LibreOffice for rich extraction when available; without it, `antiword` provides basic document text (on Debian or Ubuntu: `sudo apt install antiword`).
* `.ppt` files require LibreOffice Impress (on Debian or Ubuntu: `sudo apt install libreoffice-impress`).
* `.xls` files use LibreOffice when available to extract comments, drawing text, and metadata in addition to worksheet data.
* OCR of embedded images in legacy `.doc`, `.ppt`, and `.xls` files requires LibreOffice.

## Archive searching

Archive search is opt-in: without `-a`, archives are not inspected. With `-a`, supported archives found at the supplied paths are discovered: ZIP/JAR (`.zip`, `.jar`), 7-Zip (`.7z`), TAR (`.tar`, `.tar.gz`, `.tgz`, `.tar.bz2`, `.tbz2`, `.tar.xz`, `.txz`, `.tar.zst`), and single-file compression (`.gz`, `.bz2`, `.xz`). An archive is considered only when its filesystem path passes the pathname and exclusion filters and its name passes `--filename`.

Filters apply at two separate path levels. For the archive container, `--pathname` and `--exclude` match the directory containing the archive, while `--exclude` also checks the archive file path and `--filename` matches the full archive filename, including its complete suffix. For each member, pathname and exclusion patterns match directories in the member's internal path; exclusion patterns also check the member path or name, while `--filename` matches the full member filename, including its extension, and `--ext` selects its extension. The container path is not prepended to the member path, so a member must pass its own internal-path filter even when its archive was included. For example, with `-p 'docs|src'`, an archive in `docs/` may be considered, and a member at `src/notes.md` may be searched; neither path pattern stands in for the other. Top-level members have no internal directory to match, so a non-empty `--pathname` pattern will not include them.

Only eligible members are searched; archive entries that are directories are skipped. A standalone compressed stream without an inner filename is treated as a `.txt` member. Members are read into temporary storage and searched using the same document extractors; they are not unpacked into the searched directory. Archives contained in other archives are recursively expanded. Nested archive files must pass the pathname, exclusion, and filename filters before their contents are searched; each contained member is then filtered independently, and results show the full nesting path (for example, `outer.zip!/inner.zip!/notes.md`).

## Development and Testing

To install the development dependencies and run the test suite:

```bash
uv sync --group dev
uv run pytest
```

To measure test coverage and show uncovered source lines, run:

```bash
uv run pytest --cov=ldgrep --cov-report=term-missing
```

To create a browsable HTML report instead, run:

```bash
uv run pytest --cov=ldgrep --cov-report=html
```

Open `htmlcov/index.html` to browse the report.

Coverage data (`.coverage`) is generated locally and should not be committed.

To keep a human-readable snapshot in Git for comparison, generate and commit a Markdown coverage report:

```bash
uv run pytest --cov=ldgrep --cov-report=term-missing \
  --cov-report=markdown:coverage-report.md
```

Commit `coverage-report.md` when you want to update the checked-in snapshot.

