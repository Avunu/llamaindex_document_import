# Copyright (c) 2026, Avunu LLC and contributors
# For license information, please see license.txt

"""Background pipeline for one Llama Document Log (spec section 6, steps 2 to 5).

The stages, the checkpoints, the locks and the failure and retry rules are llamaindex_edi.pipeline's, shared with the
Odoo addon. FrappePipelineBackend is how they reach this site: the log is the document, the RQ job waits for each
LlamaCloud job, and the locks are redis keys.

Only this module opens, rolls back and releases the savepoint named llama_doc_creation. It wraps the resolver,
create_draft_document and attach_source_file. Stage 5 holds two redis locks from before the savepoint opens until after
the final commit: one per source file content_hash, then one per target doctype. Service functions never take them.
"""

import time
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, cast

import frappe
from frappe import _
from frappe.core.doctype.file.file import File
from frappe.utils import add_to_date, get_datetime, now_datetime
from frappe.utils.background_jobs import is_job_enqueued
from llamaindex_edi import client as llama_client
from llamaindex_edi import pipeline
from llamaindex_edi.files import is_small_image
from llamaindex_edi.pipeline import FILE_LOCK_PREFIX
from llamaindex_edi.resolver import Resolution
from llamaindex_edi.values import parse_duplicate_key_fields

from llamaindex_document_import.llamaindex_integration.doctype.llama_document_log.llama_document_log import (
	LlamaDocumentLog,
)
from llamaindex_document_import.llamaindex_integration.doctype.llamaindex_settings.llamaindex_settings import (
	get_settings,
)
from llamaindex_document_import.services import document_creator, locks
from llamaindex_document_import.services.entity_resolver import BACKEND as RESOLVER_BACKEND
from llamaindex_document_import.services.entity_resolver import FrappeResolverBackend

__all__ = [
	"FILE_LOCK_PREFIX",
	"FrappePipelineBackend",
	"enqueue_processing",
	"fail_stale_logs",
	"process_document_log",
]

LOG_DOCTYPE = "Llama Document Log"
JOB_PATH = "llamaindex_document_import.tasks.process_document_log"
# Waiting for both LlamaCloud jobs stays under it.
JOB_TIMEOUT_S = 1500
SAVEPOINT = "llama_doc_creation"
# The job is killed JOB_TIMEOUT_S after it starts, and stage 5 takes its locks after that start. So a lock key set with
# this TTL outlives the job that holds it, and it cannot expire while its holder is still running.
LOCK_TTL_S = JOB_TIMEOUT_S
# A live job is killed at JOB_TIMEOUT_S, so a log that has not changed for twice that is not being worked on.
STALE_AFTER_S = 2 * JOB_TIMEOUT_S
STALE_MESSAGE = "Processing stopped before it finished. Retry Ingestion to run it again."

DISABLED_MESSAGE = "LlamaIndex Settings is disabled. Enable it, then retry."
NO_API_KEY_MESSAGE = "The LlamaCloud API key is not set in LlamaIndex Settings."
NO_RULES_MESSAGE = "No Llama DocType Rule is configured in LlamaIndex Settings."

# llamaindex_edi.pipeline's statuses, as Llama Document Log stores them.
STATUSES = {
	pipeline.QUEUED: "Queued",
	pipeline.CLASSIFYING: "Classifying",
	pipeline.EXTRACTING: "Extracting",
	pipeline.RESOLVING: "Resolving Entities",
	pipeline.NEEDS_REVIEW: "Needs Review",
	pipeline.COMPLETED: "Completed",
	pipeline.FAILED: "Failed",
	pipeline.IGNORED: "Ignored",
}
IN_PROGRESS_STATUSES = tuple(STATUSES[status] for status in pipeline.IN_PROGRESS_STATUSES)
FILE_DUPLICATE_STATUSES = tuple(STATUSES[status] for status in pipeline.FILE_DUPLICATE_STATUSES)


def _job_id(log_name: str, attempt: int) -> str:
	return f"llama-log-{log_name}-a{attempt}"


def enqueue_processing(log_name: str, attempt: int = 0) -> str:
	"""Enqueue process_document_log on the long queue and return the job id.

	job_id is "llama-log-<log_name>-a<attempt>" with deduplicate=True. The attempt number keeps the
	id distinct, so a retry is not blocked by a STARTED job with the same id. The job receives the attempt
	and does nothing if the log has moved on to a newer one. Job timeout is 1500 s. The job is enqueued
	after the current transaction commits.
	"""
	job_id = _job_id(log_name, attempt)
	frappe.enqueue(
		JOB_PATH,
		queue="long",
		timeout=JOB_TIMEOUT_S,
		job_id=job_id,
		deduplicate=True,
		enqueue_after_commit=True,
		log_name=log_name,
		attempt=attempt,
	)
	return job_id


def _log(log_name: str, stage: str, **fields: object) -> None:
	"""Write one structured line. It carries the log name and metadata only, never payloads."""
	details = "".join(f" {key}={value}" for key, value in fields.items())
	frappe.logger("llamaindex_integration").info(f"log={log_name} stage={stage}{details}")


def _is_live_document(doctype: str, name: str) -> bool:
	"""True when the document exists and is not cancelled. Only submittable doctypes can be cancelled."""
	if frappe.get_meta(doctype).is_submittable:
		docstatus = frappe.db.get_value(doctype, name, "docstatus")
		return docstatus is not None and docstatus != 2
	return frappe.db.exists(doctype, name) is not None


class FrappePipelineBackend:
	"""The Llama Document Logs of the current site, as llamaindex_edi.pipeline.PipelineBackend reads and writes them."""

	rule_key: str = "target_doctype"
	# A required link that could not be matched and was left blank raises MandatoryError.
	review_errors: tuple[type[BaseException], ...] = (
		document_creator.DuplicateDocumentError,
		document_creator.TotalsMismatchError,
		frappe.MandatoryError,
	)
	retry_errors: tuple[type[BaseException], ...] = (locks.LockTimeoutError,)
	postpone_errors: tuple[type[BaseException], ...] = ()

	def settings(self) -> Any:
		return get_settings()

	def api_key(self, settings: Any) -> str:
		return settings.get_password("llama_cloud_api_key", raise_exception=False) or ""

	def message(self, code: str, doc: Any, **params: Any) -> str:
		if code == "rule_missing":
			return f"No Llama DocType Rule for {params['key']} in LlamaIndex Settings."
		return {
			"disabled": DISABLED_MESSAGE,
			"no_api_key": NO_API_KEY_MESSAGE,
			"no_rules": NO_RULES_MESSAGE,
			"stale": STALE_MESSAGE,
		}[code]

	def secrets(self) -> tuple[str, ...]:
		try:
			key = get_settings().get_password("llama_cloud_api_key", raise_exception=False)
		except Exception:
			return ()
		return (key,) if key else ()

	def log(self, doc: Any, stage: str, **fields: object) -> None:
		_log(doc.name, stage, **fields)

	def check(self, doc: Any, settings: Any) -> str | None:
		"""A log always has its source File."""
		del doc, settings
		return None

	def created(self, doc: Any) -> bool:
		return bool(doc.created_docname)

	def detected_key(self, doc: Any) -> str | None:
		return doc.detected_doctype or None

	def set_detected(self, doc: Any, key: str | None, rule: Any) -> None:
		del rule
		doc.detected_doctype = key or ""

	def set_status(self, doc: Any, status: str, *, error: str | None = None) -> None:
		doc.set_status(STATUSES[status], error=error)

	def set_created(self, doc: Any, target_doctype: str, record: Any) -> None:
		doc.created_doctype = target_doctype
		doc.created_docname = record

	def commit(self, doc: Any) -> None:
		doc.save(ignore_permissions=True)
		# A checkpoint: each paid LlamaCloud step is committed as soon as it is done (llamaindex_edi.pipeline).
		frappe.db.commit()  # nosemgrep: frappe-manual-commit

	def rollback(self, doc: Any) -> Any:
		frappe.db.rollback()
		return frappe.get_doc(LOG_DOCTYPE, doc.name)

	def enqueue_retry(self, doc: Any, attempt: int) -> None:
		enqueue_processing(doc.name, attempt=attempt)

	def is_inline_image(self, doc: Any) -> bool:
		"""True for a small image, or when the source File's URL appears in the final Communication content.

		Only the file_url is matched in the content. The file name is not, because a name such as INV-0042.pdf
		can appear in the body of an ordinary invoice email. Content-Id images are rewritten into the
		Communication after the File hook runs, so only the job can see them.
		"""
		source = frappe.db.get_value(
			"File", doc.source_file, ["file_name", "file_url", "file_size"], as_dict=True
		)
		if not source:
			return False
		if is_small_image(source.file_name, source.file_size):
			return True
		if not doc.source_communication or not source.file_url:
			return False
		content = frappe.db.get_value("Communication", doc.source_communication, "content")
		return bool(content) and source.file_url in content

	def scope(self, doc: Any) -> str:
		return f"{frappe.local.site}:{doc.name}"

	def upload(self, doc: Any, api_key: str) -> str:
		path = cast(File, frappe.get_doc("File", doc.source_file)).get_full_path()
		return llama_client.upload(api_key, path, external_file_id=f"{frappe.local.site}:{doc.source_file}")

	def source_hash(self, doc: Any) -> str | None:
		"""The source File's content_hash. Read before the Resolving Entities checkpoint commits, and never between that
		commit and the create lock.
		"""
		return frappe.db.get_value("File", doc.source_file, "content_hash") or None

	def wait(self, doc: Any, kind: str, api_key: str, job_id: str, timeout_s: int) -> Any:
		"""Block the RQ job until LlamaCloud finishes. CLASSIFY_TIMEOUT_S and EXTRACT_TIMEOUT_S stay under JOB_TIMEOUT_S."""
		del doc
		wait = llama_client.wait_classify if kind == "classify" else llama_client.wait_extract
		return wait(api_key, job_id, timeout_s=timeout_s)

	def forget_job(self, doc: Any, fieldname: str) -> None:
		frappe.db.rollback()
		frappe.db.set_value(LOG_DOCTYPE, doc.name, fieldname, None, update_modified=False)
		# A checkpoint: each paid LlamaCloud step is committed as soon as it is done (llamaindex_edi.pipeline).
		frappe.db.commit()  # nosemgrep: frappe-manual-commit
		doc.set(fieldname, "")

	def target_backend(self, doc: Any, settings: Any) -> FrappeResolverBackend:
		del doc, settings
		return RESOLVER_BACKEND

	@contextmanager
	def lock(self, key: str) -> Generator[None]:
		with locks.create_lock(key, ttl_s=LOCK_TTL_S):
			yield

	@contextmanager
	def savepoint(self, doc: Any) -> Generator[None]:
		"""llama_doc_creation. An error sent to review rolls back the whole transaction, not the savepoint: a savepoint
		rollback keeps the after-commit jobs that the rolled-back inserts queued, and the Needs Review checkpoint would
		run them. Everything before the savepoint was committed at the Resolving Entities checkpoint. Any other error
		rolls back the savepoint, and pipeline.record_failure then rolls back the rest.
		"""
		del doc
		frappe.db.savepoint(SAVEPOINT)
		try:
			yield
		except (*self.review_errors, pipeline.LinkedWriteError):
			frappe.db.rollback()
			raise
		except BaseException:
			frappe.db.rollback(save_point=SAVEPOINT)
			raise
		frappe.db.release_savepoint(SAVEPOINT)

	def check_file_duplicate(self, doc: Any) -> None:
		"""Raise DuplicateDocumentError when another log already created a live document from this file."""
		if not doc.content_hash:
			return
		earlier = frappe.get_all(
			LOG_DOCTYPE,
			filters={
				"content_hash": doc.content_hash,
				"name": ["!=", doc.name],
				"status": ["in", FILE_DUPLICATE_STATUSES],
				"created_docname": ["is", "set"],
			},
			fields=["name", "created_doctype", "created_docname"],
			order_by="creation asc",
		)
		for row in earlier:
			if row.created_doctype and _is_live_document(row.created_doctype, row.created_docname):
				raise document_creator.DuplicateDocumentError(
					_("This file was already processed by {0}, which created {1} {2}.").format(
						row.name, row.created_doctype, row.created_docname
					)
				)

	def sender_email(self, doc: Any) -> str | None:
		return doc.sender_email

	def draft_settings(self, rule: Any) -> dict[str, Any]:
		"""The create_draft_document keywords from the rule. Raises ValidationError for unreadable default values."""
		return {
			"duplicate_key_fields": parse_duplicate_key_fields(rule.duplicate_key_fields),
			"default_values": document_creator.parse_default_values(rule.default_values),
			"reconciliation_field": rule.reconciliation_field or None,
		}

	def insert_draft(
		self,
		doc: Any,
		target: Any,
		rule: Any,
		draft_settings: dict[str, Any],
		data: dict[str, Any],
		resolution: Resolution,
	) -> str:
		del target
		doctype = rule.target_doctype
		docname = document_creator.create_draft_document(doctype, data, resolution, **draft_settings)
		document_creator.attach_source_file(doc.source_file, doctype, docname)
		return docname

	def confirm(self, record: Any, method: str) -> list[str]:
		"""A Llama DocType Rule has no confirm method, so this is never called."""
		del record, method
		return []

	def rolled_back_label(self, doctype: str, record_id: Any) -> str:
		return f"{doctype} {record_id}"

	def error_text(self, exc: BaseException) -> str:
		return str(exc)

	def stale_documents(self) -> list[Any]:
		cutoff = add_to_date(now_datetime(), seconds=-STALE_AFTER_S)
		return frappe.get_all(
			LOG_DOCTYPE,
			filters={"status": ["in", IN_PROGRESS_STATUSES], "modified": ["<", cutoff]},
			fields=["name", "retry_count"],
		)

	def job_is_live(self, doc: Any) -> bool:
		return is_job_enqueued(_job_id(doc.name, doc.retry_count or 0))

	def fail_if_stale(self, doc: Any, message: str) -> bool:
		"""Lock the log, check it is still stale, and fail it."""
		cutoff: Any = add_to_date(now_datetime(), seconds=-STALE_AFTER_S)
		log = cast(LlamaDocumentLog, frappe.get_doc(LOG_DOCTYPE, doc.name, for_update=True))
		if log.status not in IN_PROGRESS_STATUSES or get_datetime(log.modified) >= cutoff:
			frappe.db.rollback()
			return False
		log.set_status("Failed", error=message)
		log.save(ignore_permissions=True)
		# A checkpoint: each paid LlamaCloud step is committed as soon as it is done (llamaindex_edi.pipeline).
		frappe.db.commit()  # nosemgrep: frappe-manual-commit
		return True


BACKEND = FrappePipelineBackend()


def process_document_log(log_name: str, attempt: int | None = None) -> None:
	"""llamaindex_edi.pipeline.process for one log. Never raises, so frappe's execute_job does not run it again.

	attempt is the retry_count the job was enqueued for. A job whose attempt is no longer the log's retry_count
	returns without doing anything. None skips that check, for jobs queued without an attempt.
	"""
	started = time.monotonic()
	try:
		log = cast(LlamaDocumentLog, frappe.get_doc(LOG_DOCTYPE, log_name))
	except frappe.DoesNotExistError:
		_log(log_name, "guard", outcome="skipped", reason="log not found")
		return
	pipeline.process(BACKEND, log, attempt)
	_log(log_name, "finished", elapsed=f"{time.monotonic() - started:.1f}s")


def fail_stale_logs() -> int:
	"""Scheduled sweep (every 15 minutes, see hooks.py): llamaindex_edi.pipeline.fail_stale_documents.

	A non-terminal log that has not changed for STALE_AFTER_S, and whose RQ job is no longer queued or started, is
	set to Failed.
	"""
	return pipeline.fail_stale_documents(BACKEND)
