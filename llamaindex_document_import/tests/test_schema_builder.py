# Copyright (c) 2026, Avunu LLC and contributors
# For license information, please see license.txt

"""Tests for services/schema_builder.py (spec section 8, item 1) and the LlamaIndex Settings validate().

The selection rules are llamaindex_edi.schema's, and the library tests them on fake metadata. These cases read the
real DocType metadata through FrappeBackend: Note and ToDo, and Purchase Invoice, which is skipped when ERPNext is not
installed on the test site. The settings validation cases call the real frappe.throw, so they need the test site.
"""

import json
import unittest
from unittest import mock

import frappe
from frappe.tests import IntegrationTestCase

from llamaindex_document_import.llamaindex_integration.doctype.llamaindex_settings.llamaindex_settings import (
	LlamaIndexSettings,
)
from llamaindex_document_import.services.schema_builder import (
	RECONCILIATION_DESCRIPTION,
	SchemaError,
	build_json_schema_for_doctype,
)


class TestNoteAndToDoSchema(IntegrationTestCase):
	"""Note has no status, no numeric field and one required field, so it shows the default and the listed selection."""

	def test_default_schema_is_the_required_title_only(self):
		props = build_json_schema_for_doctype("Note")["properties"]
		self.assertEqual(set(props), {"title"})
		self.assertEqual(props["title"], {"type": "string", "description": "Title"})

	def test_listed_fields_are_the_only_fields_extracted(self):
		props = build_json_schema_for_doctype("Note", ["public", "title"])["properties"]
		self.assertEqual(
			props,
			{
				"public": {"type": "boolean"},
				"title": {"type": "string", "description": "Title"},
			},
		)

	def test_listed_table_on_note_is_extracted_through_its_listed_column(self):
		props = build_json_schema_for_doctype("Note", ["seen_by", "user"])["properties"]
		self.assertEqual(set(props), {"seen_by"})
		self.assertEqual(set(props["seen_by"]["items"]["properties"]), {"user"})

	def test_listed_unsupported_fields_leave_nothing_to_extract(self):
		# seen_by_section is a Section Break, which is never extracted.
		with self.assertRaises(SchemaError):
			build_json_schema_for_doctype("Note", ["seen_by_section"])

	def test_non_numeric_reconciliation_field_on_note_is_ignored(self):
		props = build_json_schema_for_doctype("Note", reconciliation_field="title")["properties"]
		self.assertEqual(set(props), {"title"})
		self.assertEqual(props["title"], {"type": "string", "description": "Title"})

	def test_status_is_kept_on_a_target_that_is_not_submittable(self):
		props = build_json_schema_for_doctype("ToDo", ["status"])["properties"]
		self.assertEqual(set(props), {"status"})
		self.assertEqual(props["status"]["type"], "string")

	def test_match_key_keeps_the_select_options_and_the_date_format(self):
		props = build_json_schema_for_doctype(
			"ToDo",
			["description"],
			match_keys={
				"": {
					"level": {"fieldtype": "Select", "label": "Priority", "options": "Low\nHigh"},
					"day": {"fieldtype": "Date", "label": "Due", "options": None},
				}
			},
		)["properties"]
		self.assertIn("Low\nHigh", props["level"]["description"])
		self.assertIn("Used to match a record", props["level"]["description"])
		self.assertIn("YYYY-MM-DD", props["day"]["description"])
		self.assertEqual(props["day"]["format"], "date")

	def test_unknown_doctype_raises(self):
		with self.assertRaises(frappe.DoesNotExistError):
			build_json_schema_for_doctype("Llama Schema Test Missing Doctype")


class TestPurchaseInvoiceSchema(IntegrationTestCase):
	"""Purchase Invoice is the real ERPNext target for the Table and totals rules. Skipped without ERPNext."""

	@classmethod
	def setUpClass(cls):
		super().setUpClass()
		if "erpnext" not in frappe.get_installed_apps():
			raise unittest.SkipTest("ERPNext is not installed on the test site")

	def test_default_schema_includes_the_required_items_table(self):
		# items is required on Purchase Invoice, so it is extracted with no included_fields.
		schema = build_json_schema_for_doctype("Purchase Invoice")
		self.assertEqual(schema["type"], "object")
		props = schema["properties"]
		self.assertEqual(props["items"]["type"], "array")
		self.assertTrue({"qty", "rate"} <= set(props["items"]["items"]["properties"]))
		self.assertNotIn("grand_total", props)
		self.assertNotIn("amended_from", props)
		json.dumps(schema)

	def test_listed_items_table_gets_only_listed_columns(self):
		props = build_json_schema_for_doctype(
			"Purchase Invoice", ["supplier", "bill_no", "items", "item_code", "qty"]
		)["properties"]
		self.assertEqual(set(props), {"supplier", "bill_no", "items"})
		self.assertEqual(set(props["items"]["items"]["properties"]), {"item_code", "qty"})

	def test_row_fields_without_listed_items_table_are_rejected(self):
		with self.assertRaises(SchemaError):
			build_json_schema_for_doctype("Purchase Invoice", ["supplier", "item_code", "qty"])

	def test_unknown_listed_field_is_rejected(self):
		with self.assertRaises(SchemaError):
			build_json_schema_for_doctype("Purchase Invoice", ["supplier", "no_such_field"])

	def test_grand_total_is_added_only_when_it_is_the_reconciliation_field(self):
		without = build_json_schema_for_doctype("Purchase Invoice", ["supplier"])["properties"]
		self.assertNotIn("grand_total", without)

		props = build_json_schema_for_doctype(
			"Purchase Invoice", ["supplier"], reconciliation_field="grand_total"
		)["properties"]
		self.assertEqual(set(props), {"supplier", "grand_total"})
		self.assertEqual(props["grand_total"], {"type": "number", "description": RECONCILIATION_DESCRIPTION})

	def test_frappe_system_and_workflow_fields_are_excluded_on_a_submittable_target(self):
		listed = ["supplier", "status", "amended_from", "naming_series"]
		props = build_json_schema_for_doctype("Purchase Invoice", listed)["properties"]
		self.assertEqual(set(props), {"supplier"})


SETTINGS_DEFAULTS = {
	"enabled": 0,
	"fuzzy_match_threshold": 85,
	"min_classification_confidence": 0.8,
	"allowed_extensions": "pdf,png,jpg,jpeg,docx,xlsx",
	"doctype_rules": [],
}


def _rule_row(target):
	"""Return a Llama DocType Rule row as a dict. Settings.validate checks each row's target and keys."""
	return {"doctype": "Llama DocType Rule", "target_doctype": target}


ONE_RULE = [_rule_row("Purchase Invoice")]


def _settings(**values):
	"""Return an unsaved LlamaIndex Settings, built with frappe.get_doc so every field and child table is set.

	Only validate() runs, so nothing is written.
	"""
	return frappe.get_doc({"doctype": "LlamaIndex Settings", **SETTINGS_DEFAULTS, **values})


def _with_api_key(value):
	"""Patch get_password so the LlamaCloud key reads as value, or as missing when value is None."""
	return mock.patch.object(LlamaIndexSettings, "get_password", return_value=value)


class TestLlamaIndexSettingsValidate(IntegrationTestCase):
	def test_fuzzy_match_threshold_accepts_zero_and_one_hundred(self):
		for threshold in (0, 100):
			with self.subTest(threshold=threshold):
				_settings(fuzzy_match_threshold=threshold).validate()

	def test_fuzzy_match_threshold_outside_zero_to_one_hundred_is_rejected(self):
		for threshold in (-1, 101):
			with self.subTest(threshold=threshold), self.assertRaises(frappe.ValidationError):
				_settings(fuzzy_match_threshold=threshold).validate()

	def test_min_classification_confidence_accepts_zero_and_one(self):
		for confidence in (0, 1, 0.8):
			with self.subTest(confidence=confidence):
				_settings(min_classification_confidence=confidence).validate()

	def test_min_classification_confidence_outside_zero_to_one_is_rejected(self):
		for confidence in (-0.01, 1.01):
			with self.subTest(confidence=confidence), self.assertRaises(frappe.ValidationError):
				_settings(min_classification_confidence=confidence).validate()

	def test_allowed_extensions_are_lowercased_and_stripped(self):
		doc = _settings(allowed_extensions=" PDF, .Png ,jpg ,,PDF")
		doc.validate()
		self.assertEqual(doc.allowed_extensions, "pdf,png,jpg")

	def test_allowed_extensions_keep_the_default_list_unchanged(self):
		doc = _settings()
		doc.validate()
		self.assertEqual(doc.allowed_extensions, "pdf,png,jpg,jpeg,docx,xlsx")

	def test_allowed_extensions_with_a_dot_or_space_inside_are_rejected(self):
		for raw in ("p.df", "pdf png", "pdf,a.b"):
			with self.subTest(raw=raw), self.assertRaises(frappe.ValidationError):
				_settings(allowed_extensions=raw).validate()

	def test_empty_allowed_extensions_are_rejected(self):
		for raw in (None, "", " , ,"):
			with self.subTest(raw=raw), self.assertRaises(frappe.ValidationError):
				_settings(allowed_extensions=raw).validate()

	def test_enabled_requires_the_api_key(self):
		with _with_api_key(None) as get_password, self.assertRaises(frappe.ValidationError) as ctx:
			_settings(enabled=1, doctype_rules=ONE_RULE).validate()
		get_password.assert_called_once_with("llama_cloud_api_key", raise_exception=False)
		self.assertIn("API Key", str(ctx.exception))

	def test_enabled_requires_at_least_one_doctype_rule(self):
		with _with_api_key("test-key"), self.assertRaises(frappe.ValidationError) as ctx:
			_settings(enabled=1, doctype_rules=[]).validate()
		self.assertIn("Document Rule", str(ctx.exception))

	def test_enabled_with_key_and_a_rule_passes(self):
		with _with_api_key("test-key"):
			_settings(enabled=1, doctype_rules=ONE_RULE).validate()

	def test_disabled_skips_the_key_and_rule_requirements(self):
		with _with_api_key(None):
			_settings(enabled=0, doctype_rules=[]).validate()

	def test_error_messages_never_contain_the_api_key(self):
		secret = "test-key"
		with _with_api_key(secret), self.assertRaises(frappe.ValidationError) as ctx:
			_settings(enabled=1, doctype_rules=[]).validate()
		self.assertNotIn(secret, str(ctx.exception))
		with _with_api_key(secret), self.assertRaises(frappe.ValidationError) as ctx:
			_settings(enabled=1, doctype_rules=ONE_RULE, fuzzy_match_threshold=101).validate()
		self.assertNotIn(secret, str(ctx.exception))
