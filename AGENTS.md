# DatasetGuard development instructions

- Read README.md and the relevant implementation/tests before changing behavior.
- Run `python -m pytest -q` before and after core changes; add focused tests for new behavior and input boundaries.
- Keep uploaded/original datasets immutable. Preserve record IDs, sources, and extra fields in exports.
- Never remove a candidate without an explicit human duplicate decision. Review records must not store dataset text.
- Keep detection limitations and the local-only data-handling policy documented. Do not send datasets to external services.
- Report only tests and application workflows actually executed.
