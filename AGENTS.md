cat << 'EOF' > AGENTS.md
# Project Rules
- Always use `uv` for Python package management and execution (never `pip`, `pip3`, or bare `python`).
- Add runtime dependencies with `uv add <pkg>` and test dependencies with `uv add --dev pytest`.
- Run scripts and tests via `uv run python ...` and `uv run pytest`.
- Keep code plain, minimal, and readable (>=3.11). Do not add unrequested frameworks.
- Never hardcode or invent deprecated model IDs.
EOF
