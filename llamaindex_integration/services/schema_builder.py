# Copyright (c) 2026, Avunu LLC and contributors
# For license information, please see license.txt

"""Build the JSON Schema that LlamaCloud extraction uses for a target DocType (spec section 6, step 2).

The rules are llamaindex_edi.schema's, shared with the Odoo addon. That module reads a DocType's fields through a
backend, and FrappeBackend is this app's: frappe.get_meta's Meta needs no wrapper, and the excluded fields are
Frappe's. The default selection is the required fields of the target. Read-only, attachment, password, dynamic link,
button and layout fields are never part of it.
"""

from collections.abc import Mapping
from typing import Any

import frappe
from llamaindex_edi import schema
from llamaindex_edi.schema import RECONCILIATION_DESCRIPTION, SchemaError, parse_included_fields

__all__ = [
	"RECONCILIATION_DESCRIPTION",
	"FrappeBackend",
	"SchemaError",
	"build_json_schema_for_doctype",
	"parse_included_fields",
	"target_properties",
]


class FrappeBackend:
	"""The DocTypes of the current site, as llamaindex_edi.meta.Backend reads them."""

	# Never extracted, whatever the target: Frappe fills them itself.
	excluded_fieldnames = frozenset({"naming_series", "amended_from"})
	# Owned by the workflow of a submittable target. A target that is not submittable keeps them, so a required
	# status is extracted.
	workflow_fieldnames = frozenset({"status", "docstatus"})

	def get_meta(self, doctype: str) -> Any:
		"""frappe.get_meta. Raises frappe.DoesNotExistError for an unknown DocType.

		Typed Any because Frappe's Meta has is_submittable only at runtime, as a field of the DocType it describes, so
		a type checker cannot match it to llamaindex_edi.meta.Meta.
		"""
		return frappe.get_meta(doctype)


def build_json_schema_for_doctype(
	target_doctype: str,
	included_fields: list[str] | None = None,
	*,
	reconciliation_field: str | None = None,
	match_keys: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
	"""llamaindex_edi.schema.build_json_schema_for_doctype for a DocType of this site.

	Raises frappe.DoesNotExistError when the DocType is unknown, and SchemaError when a listed field is not on it or
	nothing is left to extract.
	"""
	return schema.build_json_schema_for_doctype(
		FrappeBackend(),
		target_doctype,
		included_fields,
		reconciliation_field=reconciliation_field,
		match_keys=match_keys,
	)


def target_properties(
	target_doctype: str,
	included_fields: list[str] | None = None,
	*,
	reconciliation_field: str | None = None,
) -> dict[str, Any]:
	"""llamaindex_edi.schema.target_properties for a DocType of this site."""
	return schema.target_properties(
		FrappeBackend(), target_doctype, included_fields, reconciliation_field=reconciliation_field
	)
