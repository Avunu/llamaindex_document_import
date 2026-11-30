# Copyright (c) 2026, Avunu LLC and contributors
# For license information, please see license.txt

"""Resolve the Link fields of the target doctype and of its child doctypes (spec section 6, step 4).

The matching order, the notes and auto-create are llamaindex_edi.resolver's, shared with the Odoo addon: exact name,
exact title (case-insensitive), identifier fields, the sender's Contact, fuzzy match on the title, then auto-create.
The rule for each linked doctype is its Llama Entity Match row in LlamaIndex Settings. FrappeResolverBackend is how it
reads and writes this site's records: disabled records are never matched, and a Contact is linked to its company by a
Dynamic Link. resolve_entities runs inside the savepoint that tasks.py opens. It does not open, release or commit
savepoints.
"""

from collections.abc import Mapping
from typing import Any, cast

import frappe
from frappe.query_builder.functions import Lower
from llamaindex_edi import resolver
from llamaindex_edi.resolver import RecordWritten, Resolution

from llamaindex_integration.services.schema_builder import FrappeBackend

__all__ = ["FrappeResolverBackend", "LinkedWriteError", "Resolution", "match_keys", "resolve_entities"]


class LinkedWriteError(frappe.ValidationError):
	"""A linked record was written and then failed, so the draft cannot be kept without it."""


class FrappeResolverBackend(FrappeBackend):
	"""The records of the current site, as llamaindex_edi.resolver.ResolverBackend reads and writes them."""

	sender_match = "the sender's Contact"
	doctype_noun = "DocType"
	create_fills_title = False

	def doctype_exists(self, doctype: str) -> bool:
		return bool(frappe.db.exists("DocType", doctype))

	def rule_filter(self, row: Any) -> None:
		"""A Llama Entity Match row sets no filter of its own."""
		return None

	def active_filter(self, meta: Any, rule_filter: Any) -> dict[str, Any]:
		"""The disabled check, which applies only when the doctype has a disabled field. Frappe rules set no filter."""
		del rule_filter
		return {"disabled": 0} if meta.has_field("disabled") else {}

	@staticmethod
	def _names(doctype: str, filters: dict[str, Any], limit: int = 2) -> list[str]:
		"""Names matching filters. At most limit names, which is enough to detect ambiguity."""
		return frappe.get_all(doctype, filters=filters, pluck="name", limit=limit)

	def name_ids(self, doctype: str, value: str, active: dict[str, Any]) -> list[str]:
		return self._names(doctype, {**active, "name": value}, limit=1)

	def title_ids(self, meta: Any, value: str, active: dict[str, Any]) -> list[str]:
		"""Names whose title equals value, ignoring case. Empty when the title falls back to name."""
		title_field = meta.get_title_field()
		if title_field == "name":
			return []
		table = frappe.qb.DocType(meta.name)
		query = frappe.qb.from_(table).select(table.name).where(Lower(table[title_field]) == value.lower())
		for fieldname, expected in active.items():
			query = query.where(table[fieldname] == expected)
		return query.limit(2).run(pluck=True)

	def field_ids(self, doctype: str, fieldname: str, value: str, active: dict[str, Any]) -> list[str]:
		return self._names(doctype, {**active, fieldname: value})

	def lookup_ids(
		self, doctype: str, value: str, source: Mapping[str, Any], active: dict[str, Any]
	) -> list[str]:
		"""A doctype has no lookup of its own here."""
		return []

	def sender_ids(self, doctype: str, sender: str, active: dict[str, Any]) -> list[str]:
		"""Active records of doctype that are Dynamic Linked to a Contact whose email is sender."""
		contacts = set(
			frappe.get_all(
				"Contact Email", filters={"parenttype": "Contact", "email_id": sender}, pluck="parent"
			)
		)
		contacts.update(frappe.get_all("Contact", filters={"email_id": sender}, pluck="name"))
		if not contacts:
			return []
		linked = frappe.get_all(
			"Dynamic Link",
			filters={"parenttype": "Contact", "parent": ["in", sorted(contacts)], "link_doctype": doctype},
			pluck="link_name",
		)
		if not linked:
			return []
		return self._names(doctype, {**active, "name": ["in", sorted(set(linked))]})

	def count(self, doctype: str, active: dict[str, Any]) -> int:
		return frappe.db.count(doctype, filters=active or None)

	def title_choices(self, meta: Any, active: dict[str, Any]) -> dict[str, str]:
		title_field = meta.get_title_field()
		rows = frappe.get_all(meta.name, filters=active, fields=list(dict.fromkeys(["name", title_field])))
		return {row["name"]: row.get(title_field) or row["name"] for row in rows}

	def create(self, doctype: str, values: dict[str, Any]) -> str:
		"""Insert the record. insert writes the parent row before after_insert and the post-save methods run, so a
		failure after that write raises RecordWritten: the row is in the savepoint, and only tasks.py can roll it back.
		"""
		doc = None
		try:
			doc = frappe.get_doc({**values, "doctype": doctype})
			doc.insert(ignore_permissions=True)
		except Exception as exc:
			if doc is not None and doc.name and frappe.db.exists(doctype, doc.name):
				raise RecordWritten(exc) from exc
			raise
		return cast(str, doc.name)

	def label(self, doctype: str, record_id: Any) -> str:
		return f"{doctype} {record_id}"


BACKEND = FrappeResolverBackend()


def resolve_entities(
	target_doctype: str, extracted: dict[str, Any], settings: Any, *, sender_email: str | None = None
) -> Resolution:
	"""llamaindex_edi.resolver.resolve_entities on this site. Never raises.

	May auto-create linked records when their Llama Entity Match row allows it. sender_email is the sender's address,
	with or without a display name. It is used for the Contact lookup. Called by tasks.py inside the
	llama_doc_creation savepoint.
	"""
	return resolver.resolve_entities(BACKEND, target_doctype, extracted, settings, sender_email=sender_email)


def match_keys(target_doctype: str, settings: Any) -> dict[str, dict[str, dict[str, Any]]]:
	"""llamaindex_edi.resolver.match_keys for target_doctype, with its Llama DocType Rule from settings."""
	rules = getattr(settings, "doctype_rules", None) or []
	rule = next((row for row in rules if getattr(row, "target_doctype", None) == target_doctype), None)
	return resolver.match_keys(BACKEND, target_doctype, settings, rule)
