# Copyright (c) 2026, Avunu LLC and contributors
# For license information, please see license.txt

"""File.after_insert handler: turns a received email attachment into a Llama Document Log.

The handler only guards, creates the log and enqueues the job. Inline (Content-Id) status is
checked later, inside the job, against the final Communication content.
"""

from typing import Any, cast

import frappe
from llamaindex_edi.files import is_candidate_file

from llamaindex_document_import import tasks
from llamaindex_document_import.llamaindex_integration.doctype.llama_document_log.llama_document_log import (
	LlamaDocumentLog,
)
from llamaindex_document_import.llamaindex_integration.doctype.llamaindex_settings.llamaindex_settings import (
	get_settings,
)

LOG_DOCTYPE = "Llama Document Log"
# Data fields are varchar(140) unless they set a length. Longer values make the insert fail.
DATA_FIELD_LENGTH = 140
FAILURE_TITLE = "LlamaIndex: could not queue email attachment"


def _get_communication(name: str | None) -> Any:
	if not name:
		return None
	return frappe.db.get_value(
		"Communication",
		name,
		["communication_type", "sent_or_received", "email_account", "sender", "subject"],
		as_dict=True,
	)


def _fit_data(value: str | None) -> str | None:
	return value[:DATA_FIELD_LENGTH] if value else value


def _queue_attachment(doc: Any) -> None:
	if doc.attached_to_doctype != "Communication" or doc.is_folder:
		return

	settings = get_settings()
	if not settings.enabled:
		return

	comm = _get_communication(doc.attached_to_name)
	if comm is None:
		return
	if comm.communication_type != "Communication" or comm.sent_or_received != "Received":
		return
	# An empty monitored account must not match a Communication that has no email account.
	if not settings.monitored_email_account or comm.email_account != settings.monitored_email_account:
		return

	if not is_candidate_file(doc.file_name, settings.allowed_extensions):
		return

	if frappe.db.exists(LOG_DOCTYPE, {"source_file": doc.name, "status": ("!=", "Failed")}):
		return

	log = cast(
		LlamaDocumentLog,
		frappe.get_doc(
			{
				"doctype": LOG_DOCTYPE,
				"status": "Queued",
				"source_file": doc.name,
				"source_communication": doc.attached_to_name,
				"sender_email": _fit_data(comm.sender),
				"email_subject": _fit_data(comm.subject),
			}
		).insert(ignore_permissions=True),
	)

	try:
		tasks.enqueue_processing(cast(str, log.name), 0)
	except Exception:
		# A Queued log with no job would block a new log for this file and a manual retry.
		# Failed keeps it retryable, and the outer handler records the file name.
		log.set_status("Failed", error="Could not queue processing.")
		log.save(ignore_permissions=True)
		raise


def _report_failure(doc: Any) -> None:
	file_name = getattr(doc, "file_name", None) or ""
	try:
		frappe.log_error(title=FAILURE_TITLE, message=f"File: {file_name}")
	except Exception:
		frappe.logger("llamaindex_integration").error(
			"Could not record ingestion failure for file %s", file_name
		)


def handle_incoming_email_attachment(doc: Any, method: str | None = None) -> None:
	"""File.after_insert entry point. Never raises.

	Guards: attached_to_doctype is Communication and the file is not a folder. Settings are enabled.
	The Communication is Received, belongs to monitored_email_account, and has communication_type
	Communication. The extension is allowed. Then it creates the log with status Queued and calls
	tasks.enqueue_processing. The whole body runs inside try/except Exception, and only the file
	name is logged.
	"""
	try:
		_queue_attachment(doc)
	except Exception:
		_report_failure(doc)
