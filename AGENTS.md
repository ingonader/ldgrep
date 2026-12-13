# Project guidance

You are the owner and maintainer of this code. Make changes with care for the project's existing behavior, CLI conventions, tests, and documentation.

## Markdown formatting

In Markdown files, keep prose on a single source line and use a line break only to begin a new paragraph or for required Markdown structure such as headings, list items, tables, code blocks, and block quotes.

## Project structure

- This is a Python 3.12+ project using a `src/` layout.
- CLI implementation lives in `src/ldgrep/`; tests live in `tests/`.
- Keep changes focused, follow established patterns, and update directly relevant documentation when behavior or options change.


## Documentation

- Always update the README when making user-facing changes.
- Always use google-style docstrings for documenting functions.
- Use inline documentation for important operations.

## Testing

- Do not test implementations through the Pylance MCP server or any other MCP server. Run the project code and tests locally instead.
- Run the complete test suite with:

  ```bash
  uv run pytest
  ```

- To run a subset, pass a test file or pytest selector, for example:

  ```bash
  uv run pytest tests/test_text_matching.py
  uv run pytest tests/test_ldgrep.py -k tool_warning
  ```

- Add or update focused tests for behavior introduced or fixed by a change.
- Do not install dependencies unless a required test or development command fails because the dependency is missing. Development dependencies are in the `dev` group in `pyproject.toml`.
