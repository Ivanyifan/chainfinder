from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable

from . import pipeline


EVENT_STATUS_LABELS = {
    "announced_order": "Announced order (not completed delivery)",
    "supply_agreement": "Supply agreement (not completed delivery)",
    "completed_delivery": "Completed delivery",
    "ongoing_supply": "Ongoing supply",
    "proposed": "Proposed / conditional",
    "uncertain": "Uncertain event status",
}

VERIFICATION_BADGES = {
    "mock_supported": "Simulated verification",
    "llm_supported": "Evidence-supported candidate (LLM-supported)",
    "quarantined": "Quarantined candidate (not accepted)",
    "pending": "Pending verification",
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _safe_load_optional_list(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    data = _read_json(path)
    return data if isinstance(data, list) else []


def load_run_results(run_dir: str | Path) -> dict[str, Any]:
    run_path = Path(run_dir).resolve()
    base_result: dict[str, Any] = {
        "run_dir": str(run_path),
        "run_id": run_path.name,
        "state": "failed",
        "label_source": "unknown",
        "simulation": False,
        "is_precomputed": True,
        "integrity_ok": False,
        "error": None,
        "run_status": None,
        "models": {},
        "counts": {},
        "documents": [],
        "passages": [],
        "entities": [],
        "machine_relations": [],
        "quarantine": [],
    }

    if not run_path.is_dir():
        base_result["error"] = f"Run directory does not exist: {run_path}"
        return base_result

    try:
        run_status = pipeline.status(run_path)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        base_result["error"] = f"Failed to read run status: {exc}"
        return base_result

    base_result["run_status"] = run_status
    base_result["simulation"] = bool(run_status.get("simulation") or run_status.get("label_source") == "mock")
    base_result["label_source"] = "mock" if base_result["simulation"] else run_status["label_source"]
    base_result["run_id"] = run_status.get("run_id", run_path.name)
    base_result["integrity_ok"] = bool(run_status.get("integrity_ok"))
    base_result["counts"] = dict(run_status.get("counts") or {})

    manifest: dict[str, Any] = {}
    manifest_path = run_path / "manifest.json"
    if manifest_path.is_file():
        try:
            loaded_manifest = _read_json(manifest_path)
            if isinstance(loaded_manifest, dict):
                manifest = loaded_manifest
                stages_meta = manifest.get("stages") or {}
                base_result["models"] = {
                    "configured": manifest.get("models") or {},
                    "extraction_model_ids": (stages_meta.get("extraction") or {}).get("model_ids") or [],
                    "verification_model_ids": (stages_meta.get("verification") or {}).get("model_ids") or [],
                }
        except (OSError, json.JSONDecodeError):
            pass

    if not run_status.get("integrity_ok"):
        mismatches = run_status.get("hash_mismatches") or []
        base_result["state"] = "failed"
        base_result["error"] = f"Run integrity check failed; mismatched artifacts: {', '.join(mismatches)}"
        return base_result

    try:
        base_result["documents"] = _safe_load_optional_list(run_path / "documents.json")
        base_result["passages"] = _safe_load_optional_list(run_path / "passages.json")
        base_result["entities"] = _safe_load_optional_list(run_path / "entities.json")
    except (OSError, json.JSONDecodeError) as exc:
        base_result["state"] = "failed"
        base_result["error"] = f"Failed to read run snapshot files: {exc}"
        return base_result

    stages = run_status.get("stages") or {}
    verification_stage = stages.get("verification") or {}
    extraction_stage = stages.get("extraction") or {}
    verification_complete = (
        run_status.get("status") == "complete"
        and extraction_stage.get("recorded_status") == "complete"
        and verification_stage.get("recorded_status") == "complete"
        and bool(verification_stage.get("all_artifacts_present"))
    )

    if not verification_complete:
        base_result["state"] = "incomplete"
        return base_result

    try:
        machine_relations = _read_json(run_path / "machine_relations.json")
        quarantine = _read_json(run_path / "quarantine.json")
    except (OSError, json.JSONDecodeError) as exc:
        base_result["state"] = "failed"
        base_result["error"] = f"Failed to read verification artifacts: {exc}"
        return base_result

    if not isinstance(machine_relations, list) or not isinstance(quarantine, list):
        base_result["state"] = "failed"
        base_result["error"] = "machine_relations.json and quarantine.json must both be JSON arrays"
        return base_result

    if "buyer_review.json" in (manifest.get("artifacts") or {}):
        notes = _read_json(run_path / "buyer_review.json")
        candidates = {r["candidate_id"]: r for r in machine_relations + quarantine}
        if not isinstance(notes, dict) or not all(
            cid in candidates and isinstance(reason, str) and reason.strip()
            for cid, reason in notes.items()
        ):
            base_result["state"] = "failed"
            base_result["error"] = "Buyer review contains an unknown candidate or an empty reason"
            return base_result
        for candidate_id, reason in notes.items():
            row = candidates[candidate_id]
            row["buyer_review"] = reason
            row["verification_status"] = "quarantined"
            row["quarantine_reason"] = "direct_buyer_unconfirmed"
        quarantine.extend(row for row in machine_relations if row["candidate_id"] in notes)
        machine_relations = [row for row in machine_relations if row["candidate_id"] not in notes]

    base_result["machine_relations"] = machine_relations
    base_result["quarantine"] = quarantine
    base_result["state"] = "complete" if machine_relations else "complete_empty"
    return base_result


def _index_documents(documents: Iterable[dict[str, Any]] | dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if isinstance(documents, dict):
        return {str(k): v for k, v in documents.items() if isinstance(v, dict)}
    indexed: dict[str, dict[str, Any]] = {}
    for doc in documents:
        if isinstance(doc, dict) and doc.get("id"):
            indexed[str(doc["id"])] = doc
    return indexed


def make_relation_cards(
    relations: Iterable[dict[str, Any]],
    documents: Iterable[dict[str, Any]] | dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    docs_by_id = _index_documents(documents)
    cards: list[dict[str, Any]] = []

    for relation in relations:
        if not isinstance(relation, dict):
            continue
        doc_id = str(relation.get("doc_id") or "")
        snapshot_doc = docs_by_id.get(doc_id)
        provenance = relation.get("provenance") if isinstance(relation.get("provenance"), dict) else {}
        extraction = relation.get("extraction") if isinstance(relation.get("extraction"), dict) else {}
        verification = relation.get("verification") if isinstance(relation.get("verification"), dict) else {}
        verifier_prov = (
            verification.get("evidence_provenance")
            if isinstance(verification.get("evidence_provenance"), dict)
            else {}
        )

        if snapshot_doc is not None:
            source_url = str(snapshot_doc.get("url") or "")
            published_date = str(snapshot_doc.get("published_date") or "")
            source_title = str(snapshot_doc.get("title") or "")
            source_company = str(snapshot_doc.get("company") or "")
            source_type = str(snapshot_doc.get("source_type") or "")
            accessed_at = str(snapshot_doc.get("accessed_at") or "")
        else:
            source_url = str(provenance.get("url") or "")
            published_date = str(provenance.get("published_date") or "")
            source_title = str(provenance.get("title") or "")
            source_company = str(provenance.get("company") or "")
            source_type = str(provenance.get("source_type") or "")
            accessed_at = str(provenance.get("accessed_at") or "")

        supplier = str(relation.get("supplier") or "")
        customer = str(relation.get("customer") or "")
        relation_type = str(relation.get("relation_type") or "supply")
        event_status = str(relation.get("event_status") or "uncertain")
        event_status_label = EVENT_STATUS_LABELS.get(event_status, f"Event status: {event_status}")
        product = str(relation.get("product") or "")
        evidence_quote = str(relation.get("evidence_quote") or "")
        verification_status = str(relation.get("verification_status") or "pending")
        label_source = str(relation.get("label_source") or "llm")

        extractor_model_id = str(extraction.get("model_id") or "")
        verifier_model_id = str(verification.get("model_id") or "")
        same_model_used = bool(extractor_model_id and verifier_model_id and extractor_model_id == verifier_model_id)

        raw_passage_ids = provenance.get("passage_ids")
        passage_ids = list(dict.fromkeys(str(pid) for pid in raw_passage_ids)) if isinstance(raw_passage_ids, list) else []
        raw_verifier_pids = verifier_prov.get("passage_ids")
        verifier_passage_ids = (
            list(dict.fromkeys(str(pid) for pid in raw_verifier_pids))
            if isinstance(raw_verifier_pids, list)
            else []
        )

        card: dict[str, Any] = {
            "candidate_id": str(relation.get("candidate_id") or ""),
            "doc_id": doc_id,
            "supplier": supplier,
            "customer": customer,
            "direction_label": f"{supplier} → {customer}" if supplier and customer else "",
            "relation_type": relation_type,
            "event_status": event_status,
            "event_status_label": event_status_label,
            "product": product,
            "evidence_quote": evidence_quote,
            "evidence": evidence_quote,
            "char_start": provenance.get("char_start"),
            "char_end": provenance.get("char_end"),
            "passage_ids": passage_ids,
            "verifier_passage_ids": verifier_passage_ids,
            "source_url": source_url,
            "published_date": published_date,
            "source_title": source_title,
            "source_company": source_company,
            "source_type": source_type,
            "accessed_at": accessed_at,
            "label_source": label_source,
            "verification_status": verification_status,
            "display_badge": VERIFICATION_BADGES.get(verification_status, verification_status),
            "extractor_model_id": extractor_model_id,
            "verifier_model_id": verifier_model_id,
            "same_model_used": same_model_used,
            "verifier_verdict": str(verification.get("verdict") or ""),
            "verifier_reason": str(verification.get("reason") or ""),
            "verifier_evidence_quote": str(verification.get("evidence_quote") or ""),
            "quarantine_reason": relation.get("quarantine_reason"),
            "buyer_review": relation.get("buyer_review"),
            "is_precomputed": True,
        }
        cards.append(card)

    return cards


def _card_supported_by_hit(card: dict[str, Any], hit: dict[str, Any]) -> bool:
    hit_doc_id = str(hit.get("doc_id") or "")
    card_doc_id = str(card.get("doc_id") or "")
    if not hit_doc_id or hit_doc_id != card_doc_id:
        return False

    hit_passage_id = str(hit.get("id") or hit.get("passage_id") or "")
    passage_ids = card.get("passage_ids")
    if isinstance(passage_ids, list) and passage_ids:
        return bool(hit_passage_id and hit_passage_id in passage_ids)

    quote = str(card.get("evidence_quote") or "")
    hit_text = str(hit.get("text") or "")
    if not quote or quote not in hit_text:
        return False
    hit_start, hit_end = hit.get("char_start"), hit.get("char_end")
    card_start, card_end = card.get("char_start"), card.get("char_end")
    if all(isinstance(v, int) for v in (hit_start, hit_end, card_start, card_end)):
        return hit_start <= card_start and card_end <= hit_end
    return False


def attach_cards_to_hits(
    hits: Iterable[dict[str, Any]],
    cards: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    card_list = [copy.deepcopy(card) for card in cards if isinstance(card, dict)]
    cards_by_doc: dict[str, list[dict[str, Any]]] = {}
    for card in card_list:
        cards_by_doc.setdefault(str(card.get("doc_id") or ""), []).append(card)

    attached_hits: list[dict[str, Any]] = []
    for hit in hits:
        item = copy.deepcopy(hit)
        doc_id = str(item.get("doc_id") or "")
        doc_cards = cards_by_doc.get(doc_id, [])

        supported: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []
        other_doc_count = 0

        for card in doc_cards:
            if _card_supported_by_hit(card, item):
                if card.get("verification_status") == "quarantined":
                    quarantined.append(copy.deepcopy(card))
                else:
                    supported.append(copy.deepcopy(card))
            else:
                other_doc_count += 1

        item["relations"] = supported
        item["relation_cards"] = copy.deepcopy(supported)
        item["quarantined_relations"] = quarantined
        item["relation_source"] = "llm_run"
        item["other_document_relations_count"] = other_doc_count
        attached_hits.append(item)

    return attached_hits
