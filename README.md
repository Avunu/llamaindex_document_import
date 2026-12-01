<!-- Copyright (c) 2026, Avunu LLC and contributors
For license information, please see license.txt-->

# LlamaIndex Document Import

Ingest documents from a monitored email account into ERPNext. An attachment that arrives on the account is classified and extracted with LlamaCloud, the extracted values are mapped onto a Draft document, and the source file is attached to that document for side-by-side review.

The design is in [docs/build-plan.md](docs/build-plan.md). The app was named `llamaindex_integration` until December 2026; its doctypes keep their module, _LlamaIndex Integration_, so no record moved.

## Versions

The major version is the Frappe major the app supports: 16.x.y runs on Frappe 16. release-please sets it from the commits on `develop`, and each release moves the `version-16` branch.

## Setup

1. Install the app on a site: `bench --site <site> install-app llamaindex_document_import`.
2. Open **LlamaIndex Settings**, save the LlamaCloud API key, choose the monitored Email Account, then tick **Enabled**. It is off until you do.
3. Add a **Document Rules** row for each target DocType, with a classification description.

## Behavior

- Documents are always created as Draft. Nothing is submitted in v1.
- Packet splitting is not implemented in v1.
- **Llama Document Log** records each ingested file, its state and the document it created. Failed and Needs Review logs can be retried from the form.
- Settings and logs are System Manager only. Logs hold raw personal and financial data.

## Development

- Tests run on the test site only: `bench --site test_site run-tests --app llamaindex_document_import`.
- Lint with the ruff on PATH: `ruff check` and `ruff format --check` from the app directory.
- The LlamaCloud client and the import's framework-free rules (schema selection, entity resolution, the pipeline's stages and retry rules, value parsing, fuzzy matching, file checks, idempotency keys, traceback sanitising) live in [Avunu/llamaindex-edi](https://github.com/Avunu/llamaindex-edi), shared with the Odoo addon. `pyproject.toml` pins it from a release tag until it is on PyPI. Change those rules there, and tests patch `llamaindex_edi.client` to stay off the network.
