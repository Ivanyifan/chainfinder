"""Offline preparation and strict import of externally produced LLM responses.

This module makes no network requests and reads no environment variables or
credentials. It records machine labels, never human verification or ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .engine import SearchEngine, build_passages


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVENT_STATUSES = {
    "announced_order", "supply_agreement", "completed_delivery",
    "ongoing_supply", "proposed", "uncertain",
}
DOCUMENT_FIELDS = (
    "id", "title", "url", "published_date", "company", "source_type", "accessed_at",
)
RESOURCE_PATHS = {
    "extract_prompt": "pipeline/prompts/extract.md",
    "verify_prompt": "pipeline/prompts/verify.md",
    "extract_schema": "pipeline/schemas/extraction.schema.json",
    "verify_schema": "pipeline/schemas/verification.schema.json",
}
SNAPSHOT_PATHS = {
    "extract_prompt": "prompts/extract.md",
    "verify_prompt": "prompts/verify.md",
    "extract_schema": "schemas/extraction.schema.json",
    "verify_schema": "schemas/verification.schema.json",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_mock_model(model_id) -> bool:
    """Reserved identity prefix for scripted local fixtures, never real LLM calls."""
    return isinstance(model_id, str) and model_id.startswith("mock/")


def _json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _jsonl_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode("utf-8")


def _json(data: bytes):
    return json.loads(data.decode("utf-8-sig"))


def _read_json(path: Path):
    return _json(path.read_bytes())


def _object(value, label: str, keys: set[str] | None = None) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    if keys is not None and set(value) != keys:
        raise ValueError(f"{label} must have exactly these fields: {', '.join(sorted(keys))}")
    return value


def _string(value, label: str, nonempty: bool = True) -> str:
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise ValueError(f"{label} must be {'a nonempty' if nonempty else 'a'} string")
    return value


def _project_path(root: Path, value: str) -> Path:
    path = (root / _string(value, "project-relative path")).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Configured paths must remain within the project root")
    return path


def _document_input(document: dict, retrieved_passages: list[dict]) -> dict:
    # Original full text stays in the local snapshot, outside model context.
    return {
        "metadata": {key: document[key] for key in DOCUMENT_FIELDS},
        "text": "\n\n".join(passage["text"] for passage in retrieved_passages),
        "context_scope": "retrieved_passages",
    }


def _sanitize_documents(raw) -> list[dict]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("Corpus must be a nonempty list of documents")
    documents, seen = [], set()
    for index, item in enumerate(raw):
        _object(item, f"document {index}")
        document = {
            key: _string(item.get(key, ""), f"document {index}.{key}", key == "id")
            for key in DOCUMENT_FIELDS
        }
        document["text"] = _string(item.get("text"), f"document {index}.text")
        if document["id"] in seen:
            raise ValueError(f"Duplicate document id: {document['id']}")
        seen.add(document["id"])
        documents.append(document)
    return documents


def _sanitize_entities(raw) -> list[dict]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("Entities must be a nonempty list")
    entities, seen = [], set()
    for index, item in enumerate(raw):
        _object(item, f"entity {index}")
        name = _string(item.get("name"), f"entity {index}.name")
        if name in seen:
            raise ValueError(f"Duplicate canonical entity: {name}")
        aliases = item.get("aliases", [])
        if not isinstance(aliases, list):
            raise ValueError(f"Aliases for {name} must be a list")
        entity = {"name": name, "aliases": [_string(alias, "entity alias") for alias in aliases]}
        for key in ("id", "entity_type", "parent"):
            if key in item:
                entity[key] = _string(item[key], f"entity {index}.{key}")
        entities.append(entity)
        seen.add(name)
    return entities


def _retrieve(passages: list[dict], entities: list[dict], config) -> tuple[dict, list[dict], dict, dict]:
    """Run lexical retrieval before model jobs; never fall back to full text."""
    retrieval = _object(config, "retrieval")
    pooling = retrieval.get("pooling", "union_for_development_pilot")
    if pooling != "union_for_development_pilot":
        raise ValueError("retrieval.pooling must be 'union_for_development_pilot'")
    methods = retrieval.get("methods", ["bm25", "tfidf"])
    if not isinstance(methods, list) or not methods or any(method not in ("bm25", "tfidf") for method in methods):
        raise ValueError("retrieval.methods must be a nonempty list of bm25/tfidf")
    if len(set(methods)) != len(methods):
        raise ValueError("retrieval.methods must not contain duplicates")
    top_k = retrieval.get("top_k", 5)
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("retrieval.top_k must be a positive integer")
    raw_seeds = retrieval.get("seeds")
    if not isinstance(raw_seeds, list) or not raw_seeds:
        raise ValueError("retrieval.seeds must be a nonempty list; no full-document fallback")
    seeds, seen_ids = [], set()
    entity_names = {entity["name"] for entity in entities}
    for seed in raw_seeds:
        _object(seed, "retrieval seed")
        seed_id = _string(seed.get("id"), "retrieval seed id")
        query = _string(seed.get("query"), "retrieval seed query")
        company = seed.get("company")
        if company is not None:
            _string(company, "retrieval seed company")
            if company not in entity_names:
                raise ValueError("retrieval seed company must be a known canonical entity")
        if seed_id in seen_ids:
            raise ValueError(f"Duplicate retrieval seed id: {seed_id}")
        seen_ids.add(seed_id)
        seeds.append({"id": seed_id, "query": query, "company": company})
    engine = SearchEngine(passages, entities)
    results, selected, hits_by_doc = [], {}, {}
    for seed in seeds:
        for method in methods:
            hits = engine.search(seed["query"], method=method, limit=top_k, company=seed["company"])
            ranked = []
            for rank, passage in enumerate(hits, 1):
                selected[passage["id"]] = {
                    key: passage[key] for key in ("id", "doc_id", "text", "char_start", "char_end")
                }
                hit = {"query_id": seed["id"], "method": method, "rank": rank, "passage_id": passage["id"], "score": passage["score"]}
                hits_by_doc.setdefault(passage["doc_id"], []).append(hit)
                ranked.append({
                    **hit, "doc_id": passage["doc_id"], "char_start": passage["char_start"], "char_end": passage["char_end"],
                    "metadata": {key: passage.get(key, "") for key in DOCUMENT_FIELDS if key != "id"},
                })
            results.append({"query_id": seed["id"], "query": seed["query"], "company": seed["company"], "method": method, "top_k": top_k, "results": ranked})
    by_doc = {}
    for passage in selected.values():
        by_doc.setdefault(passage["doc_id"], []).append(passage)
    for group in by_doc.values():
        group.sort(key=lambda passage: (passage["char_start"], passage["id"]))
    return {"methods": methods, "top_k": top_k, "pooling": pooling, "seeds": seeds}, results, by_doc, hits_by_doc


def prepare(config_path: Path, run_id: str | None = None, project_root: Path = PROJECT_ROOT) -> dict:
    """Snapshot inputs, retrieve passages, and create excerpt-only model jobs."""
    root = Path(project_root).resolve()
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = root / config_path
    config_raw = config_path.read_bytes()
    config = _object(_json(config_raw), "config")
    run_id = run_id or config.get("run_id")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", run_id):
        raise ValueError("run_id must be 1-64 safe filename characters and start with a letter or number")
    if config.get("annotation_mode", "llm_only") != "llm_only":
        raise ValueError("This pipeline supports annotation_mode='llm_only'")
    execution = _object(config.get("execution", {}), "execution")
    if execution.get("network_enabled", False) is not False:
        raise ValueError("This offline pipeline requires network_enabled=false")
    extraction = _object(config.get("extraction", {}), "extraction")
    if extraction.get("unit", "retrieved_passages") != "retrieved_passages":
        raise ValueError("Extraction unit must be 'retrieved_passages'; full-document extraction is unsupported")
    max_characters = extraction.get("max_characters", 40000)
    if type(max_characters) is not int or max_characters <= 0:
        raise ValueError("extraction.max_characters must be a positive integer")
    models = _object(config.get("models", {}), "models")
    for role, model in models.items():
        _object(model, f"models.{role}")
        for key in ("provider", "model"):
            if model.get(key) is not None:
                _string(model[key], f"models.{role}.{key}")
    # Retain model identities, never arbitrary credential fields from config.
    models = {
        role: {key: model.get(key) for key in ("provider", "model")}
        for role, model in models.items()
    }

    paths = {
        "corpus": _project_path(root, config.get("corpus_path", "data/corpus.json")),
        "entities": _project_path(root, config.get("entities_path", "data/entities.json")),
        **{key: _project_path(root, value) for key, value in RESOURCE_PATHS.items()},
    }
    source_bytes = {key: path.read_bytes() for key, path in paths.items()}
    for key in ("extract_prompt", "verify_prompt"):
        _string(source_bytes[key].decode("utf-8-sig"), key)
    for key in ("extract_schema", "verify_schema"):
        _object(_json(source_bytes[key]), key)
    documents = _sanitize_documents(_json(source_bytes["corpus"]))
    entities = _sanitize_entities(_json(source_bytes["entities"]))
    chunking = _object(config.get("chunking", {}), "chunking")
    passages = build_passages(
        documents, max_words=chunking.get("max_words", 180),
        overlap_words=chunking.get("overlap_words", 25),
    )
    retrieval, retrieval_results, selected_by_doc, hits_by_doc = _retrieve(passages, entities, config.get("retrieval"))
    runs_dir = _project_path(root, config.get("runs_dir", "pipeline/runs"))
    max_model_calls = execution.get("max_model_calls", 100)
    max_retries = execution.get("max_retries", 2)
    if type(max_model_calls) is not int or max_model_calls <= 0:
        raise ValueError("execution.max_model_calls must be a positive integer")
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError("execution.max_retries must be a nonnegative integer")
    verification = _object(config.get("verification", {}), "verification")
    evaluation = _object(config.get("evaluation", {}), "evaluation")
    effective_config = {
        "pipeline_version": config.get("pipeline_version", "1.0"),
        "annotation_mode": "llm_only", "run_id": run_id,
        "corpus_path": paths["corpus"].relative_to(root).as_posix(),
        "entities_path": paths["entities"].relative_to(root).as_posix(),
        "runs_dir": runs_dir.relative_to(root).as_posix(),
        "chunking": {"max_words": chunking.get("max_words", 180), "overlap_words": chunking.get("overlap_words", 25)},
        "retrieval": retrieval,
        "extraction": {"unit": "retrieved_passages", "max_characters": max_characters, "temperature": extraction.get("temperature", 0)},
        "verification": {
            "blind_to_extractor_rationale": verification.get("blind_to_extractor_rationale", True),
            "require_exact_evidence": verification.get("require_exact_evidence", True),
        },
        "models": models,
        "execution": {"network_enabled": False, "max_model_calls": max_model_calls, "max_retries": max_retries},
        "evaluation": {key: evaluation[key] for key in (
            "target_queries", "pool_top_documents_per_method", "random_documents_per_query",
            "shuffle_seed", "label_source", "primary_methods", "unjudged_policy",
        ) if key in evaluation},
    }
    jobs = []
    for document in documents:
        selected = selected_by_doc.get(document["id"], [])
        if not selected:
            continue
        context = _document_input(document, selected)
        if len(context["text"]) > max_characters:
            raise ValueError(f"Retrieved context for {document['id']} exceeds extraction.max_characters; no silent truncation")
        jobs.append({
            "job_id": f"{document['id']}:extract", "stage": "extract", "doc_id": document["id"],
            "prompt_file": SNAPSHOT_PATHS["extract_prompt"],
            "input": {"document": context, "retrieved_passages": selected, "entities": entities},
            "retrieval_hits": hits_by_doc[document["id"]],
            "response_schema_file": SNAPSHOT_PATHS["extract_schema"],
        })
    files = {
        "config.json": _json_bytes(effective_config),
        "documents.json": _json_bytes(documents), "passages.json": _json_bytes(passages),
        "entities.json": _json_bytes(entities), "extract_jobs.jsonl": _jsonl_bytes(jobs),
        "retrieval_results.json": _json_bytes(retrieval_results),
        **{SNAPSHOT_PATHS[key]: source_bytes[key] for key in SNAPSHOT_PATHS},
    }
    simulation = any(model.get("provider") == "mock" or _is_mock_model(model.get("model")) for model in models.values())
    manifest = {
        "pipeline_version": config.get("pipeline_version", "1.0"), "run_id": run_id,
        "created_at": _now(), "status": "prepared", "annotation_mode": "llm_only",
        "pipeline_mode": "retrieval_first",
        "label_source": "mock" if simulation else "llm", "models": models,
        "simulation": simulation,
        "model_configuration_status": "configured" if all(
            models.get(role, {}).get("model") for role in ("extractor", "verifier")
        ) else "pending",
        "execution": {"network_enabled": False, "mode": "offline_prepare_and_import"},
        "source_hashes": {
            key: {"path": str(path.relative_to(root)), "sha256": _sha(source_bytes[key])}
            for key, path in paths.items()
        },
        "config_sha256": _sha(config_raw),
        "prompt_hashes": {key: _sha(source_bytes[key]) for key in ("extract_prompt", "verify_prompt")},
        "counts": {
            "documents": len(documents), "passages": len(passages), "extract_jobs": len(jobs),
            "retrieval_seeds": len(retrieval["seeds"]), "retrieval_searches": len(retrieval_results),
            "retrieved_passages": sum(len(group) for group in selected_by_doc.values()),
        },
        "stages": {"prepare": {"status": "complete"}, "extraction": {"status": "pending"}, "verification": {"status": "pending"}},
        "artifacts": {name: _sha(data) for name, data in files.items()},
    }
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = runs_dir / run_id
    run_dir.mkdir()  # Exclusive creation: an existing run is never overwritten.
    try:
        for name, data in {**files, "manifest.json": _json_bytes(manifest)}.items():
            target = run_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    except Exception:
        # Check resolved scope again immediately before recursive cleanup. Only
        # this invocation's newly created run may be removed, including Windows.
        cleanup_target = run_dir.resolve()
        if cleanup_target.parent != runs_dir.resolve() or not cleanup_target.is_relative_to(root):
            raise ValueError("Refusing cleanup outside the configured runs directory")
        shutil.rmtree(cleanup_target)
        raise
    return status(run_dir)


def _load_run(run_dir: Path) -> tuple[dict, list[dict], list[dict], list[dict]]:
    manifest = _object(_read_json(run_dir / "manifest.json"), "manifest")
    if manifest.get("pipeline_mode") != "retrieval_first":
        raise ValueError("Full-document runs are unsupported; prepare a new retrieval-first run")
    for name, expected_hash in manifest["artifacts"].items():
        path = (run_dir / name).resolve()
        if not path.is_relative_to(run_dir.resolve()):
            raise ValueError("Artifact path escapes run directory")
        if not path.is_file() or _sha(path.read_bytes()) != expected_hash:
            raise ValueError(f"Run artifact hash mismatch: {name}")
    return (
        manifest, _read_json(run_dir / "documents.json"),
        _read_json(run_dir / "passages.json"), _read_json(run_dir / "entities.json"),
    )


def _read_jsonl(data: bytes, label: str) -> list[dict]:
    rows = []
    for line_number, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(_object(json.loads(line), f"{label} line {line_number}"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {label} line {line_number}: {exc.msg}") from exc
    return rows


def _responses(raw: bytes, expected_ids: set[str]) -> dict[str, dict]:
    responses = {}
    for response in _read_jsonl(raw, "responses"):
        _object(response, "response", {"job_id", "model_id", "output"})
        job_id = _string(response["job_id"], "job_id")
        _string(response["model_id"], "model_id")
        _object(response["output"], "output")
        if job_id not in expected_ids:
            raise ValueError(f"Unknown response job_id: {job_id}")
        if job_id in responses:
            raise ValueError(f"Duplicate response job_id: {job_id}")
        responses[job_id] = response
    missing = expected_ids - responses.keys()
    if missing:
        raise ValueError(f"Missing responses for: {', '.join(sorted(missing))}")
    return responses


def _quote_provenance(
    quote: str, document: dict, passages: list[dict], retrieved_passages: list[dict],
    allow_empty: bool = False,
) -> dict:
    _string(quote, "evidence_quote", nonempty=not allow_empty)
    if not quote:
        return {"char_start": None, "char_end": None, "passage_ids": []}
    if quote not in document["text"]:
        raise ValueError(f"Evidence quote is not an exact substring of document {document['id']}")
    matching = next((passage for passage in retrieved_passages if quote in passage["text"]), None)
    if matching is None:
        raise ValueError("Evidence quote was not present in any retrieved passage supplied to this model job")
    start = matching["char_start"] + matching["text"].find(quote)
    end = start + len(quote)
    if document["text"][start:end] != quote:
        raise ValueError("Retrieved passage provenance does not match the original document")
    return {
        "char_start": start, "char_end": end,
        "passage_ids": [p["id"] for p in passages if p["doc_id"] == document["id"] and p["char_start"] < end and p["char_end"] > start],
    }


def _already_imported(manifest: dict, stage: str, responses_hash: str) -> bool:
    state = manifest["stages"][stage]
    if state["status"] == "complete":
        if state["responses_sha256"] != responses_hash:
            raise ValueError(f"{stage} already imported with different responses; create a new run")
        return True
    return False


def _commit_stage(run_dir: Path, manifest: dict, files: dict[str, bytes]) -> None:
    """Publish only fully validated new stage files, then update the manifest."""
    for name in files:
        if (run_dir / name).exists():
            raise ValueError(f"Refusing to overwrite existing stage artifact: {name}")
    manifest["artifacts"].update({name: _sha(data) for name, data in files.items()})
    written = []
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=run_dir) as temporary:
        temporary = Path(temporary)
        for name, data in {**files, "manifest.json": _json_bytes(manifest)}.items():
            (temporary / name).write_bytes(data)
        try:
            for name in files:
                os.replace(temporary / name, run_dir / name)
                written.append(run_dir / name)
            os.replace(temporary / "manifest.json", run_dir / "manifest.json")
        except OSError:
            for path in written:
                path.unlink(missing_ok=True)
            raise


def import_extractions(run_dir: Path, responses_file: Path) -> dict:
    run_dir = Path(run_dir).resolve()
    manifest, documents, passages, entities = _load_run(run_dir)
    raw = Path(responses_file).read_bytes()
    responses_hash = _sha(raw)
    if _already_imported(manifest, "extraction", responses_hash):
        return status(run_dir)
    jobs = _read_jsonl((run_dir / "extract_jobs.jsonl").read_bytes(), "extract jobs")
    responses = _responses(raw, {job["job_id"] for job in jobs})
    documents_by_id = {document["id"]: document for document in documents}
    entity_names = {entity["name"] for entity in entities}
    candidates, verification_jobs = [], []
    fields = {"supplier", "customer", "relation_type", "event_status", "product", "evidence_quote"}
    for job in jobs:
        response = responses[job["job_id"]]
        is_mock = manifest.get("simulation", False) or _is_mock_model(response["model_id"])
        output = _object(response["output"], "extraction output", {"relations"})
        if not isinstance(output["relations"], list):
            raise ValueError("output.relations must be a list")
        if len(output["relations"]) > 50:
            raise ValueError("output.relations exceeds the schema limit of 50")
        document = documents_by_id[job["doc_id"]]
        seen_relations = set()
        for index, relation in enumerate(output["relations"]):
            _object(relation, "relation", fields)
            for field in fields:
                _string(relation[field], f"relation.{field}", nonempty=field != "product")
            for field, limit in {"supplier": 300, "customer": 300, "product": 1000, "evidence_quote": 4000}.items():
                if len(relation[field]) > limit:
                    raise ValueError(f"relation.{field} exceeds schema length limit {limit}")
            signature = _json_bytes(relation)
            if signature in seen_relations:
                raise ValueError("output.relations must not contain duplicate objects")
            seen_relations.add(signature)
            if relation["supplier"] not in entity_names or relation["customer"] not in entity_names:
                raise ValueError("Supplier and customer must be known canonical entities")
            if relation["supplier"] == relation["customer"]:
                raise ValueError("Supplier and customer must differ")
            if relation["relation_type"] != "supply" or relation["event_status"] not in EVENT_STATUSES:
                raise ValueError("Invalid relation_type or event_status")
            quote_span = _quote_provenance(relation["evidence_quote"], document, passages, job["input"]["retrieved_passages"])
            candidate_id = f"{document['id']}:r{index:04d}"
            candidate = {
                "candidate_id": candidate_id, "doc_id": document["id"], **relation,
                "provenance": {
                    **{key: document[key] for key in DOCUMENT_FIELDS}, **quote_span,
                    "document_text_sha256": _sha(document["text"].encode("utf-8")),
                },
                "extraction": {"job_id": job["job_id"], "model_id": response["model_id"], "prompt_sha256": manifest["prompt_hashes"]["extract_prompt"]},
                "label_source": "mock" if is_mock else "llm", "verification_status": "pending",
            }
            candidates.append(candidate)
            verification_jobs.append({
                "job_id": f"{candidate_id}:verify", "stage": "verify", "candidate_id": candidate_id,
                "doc_id": document["id"], "prompt_file": SNAPSHOT_PATHS["verify_prompt"],
                "input": {
                    "document": job["input"]["document"],
                    "retrieved_passages": job["input"]["retrieved_passages"],
                    "candidate": {"candidate_id": candidate_id, "doc_id": document["id"], **relation},
                    "entities": entities,
                },
                "response_schema_file": SNAPSHOT_PATHS["verify_schema"],
            })
    if manifest.get("simulation", False) or any(_is_mock_model(r["model_id"]) for r in responses.values()):
        manifest.update(simulation=True, label_source="mock")
    manifest["status"] = "awaiting_verification"
    manifest["stages"]["extraction"] = {
        "status": "complete", "imported_at": _now(), "responses_sha256": responses_hash,
        "model_ids": sorted({r["model_id"] for r in responses.values()}),
    }
    manifest["counts"].update({"extraction_candidates": len(candidates), "verify_jobs": len(verification_jobs)})
    _commit_stage(run_dir, manifest, {
        "extraction_responses.jsonl": raw, "extractions.json": _json_bytes(candidates),
        "verify_jobs.jsonl": _jsonl_bytes(verification_jobs),
    })
    return status(run_dir)


def import_verifications(run_dir: Path, responses_file: Path) -> dict:
    run_dir = Path(run_dir).resolve()
    manifest, documents, passages, _ = _load_run(run_dir)
    if manifest["stages"]["extraction"]["status"] != "complete":
        raise ValueError("Import extractions before verification responses")
    raw = Path(responses_file).read_bytes()
    responses_hash = _sha(raw)
    if _already_imported(manifest, "verification", responses_hash):
        return status(run_dir)
    jobs = _read_jsonl((run_dir / "verify_jobs.jsonl").read_bytes(), "verify jobs")
    responses = _responses(raw, {job["job_id"] for job in jobs})
    documents_by_id = {document["id"]: document for document in documents}
    candidates = {item["candidate_id"]: item for item in _read_json(run_dir / "extractions.json")}
    accepted, quarantined = [], []
    fields = {"verdict", "direction_correct", "event_status_supported", "evidence_quote", "reason"}
    for job in jobs:
        response = responses[job["job_id"]]
        output = _object(response["output"], "verification output", fields)
        _string(output["verdict"], "verification verdict")
        if output["verdict"] not in {"supported", "contradicted", "uncertain"}:
            raise ValueError("Invalid verification verdict")
        for field in ("direction_correct", "event_status_supported"):
            if type(output[field]) is not bool:
                raise ValueError(f"{field} must be a boolean")
        _string(output["reason"], "verification reason")
        if len(output["reason"]) > 600:
            raise ValueError("verification reason exceeds schema length limit 600")
        _string(output["evidence_quote"], "verification evidence_quote", nonempty=False)
        if len(output["evidence_quote"]) > 4000:
            raise ValueError("verification evidence_quote exceeds schema length limit 4000")
        supported = output["verdict"] == "supported"
        if supported and not (output["direction_correct"] and output["event_status_supported"]):
            raise ValueError("A supported verdict requires correct direction and supported event status")
        document = documents_by_id[job["doc_id"]]
        quote_span = _quote_provenance(
            output["evidence_quote"], document, passages, job["input"]["retrieved_passages"],
            allow_empty=not supported,
        )
        candidate = candidates[job["candidate_id"]]
        is_mock = manifest.get("simulation", False) or candidate.get("label_source") == "mock" or _is_mock_model(response["model_id"])
        accepted_status = candidate["event_status"] not in {"proposed", "uncertain"}
        row = {
            **candidate, "label_source": "mock" if is_mock else "llm",
            "verification_status": ("mock_supported" if is_mock else "llm_supported") if supported and accepted_status else "quarantined",
            "verification": {
                **output, "job_id": job["job_id"], "model_id": response["model_id"],
                "prompt_sha256": manifest["prompt_hashes"]["verify_prompt"],
                "evidence_provenance": quote_span,
            },
        }
        if supported and accepted_status:
            accepted.append(row)
        else:
            row["quarantine_reason"] = (
                f"event_status_{candidate['event_status']}_not_accepted" if not accepted_status
                else f"verifier_{output['verdict']}"
            )
            quarantined.append(row)
    if manifest.get("simulation", False) or any(row["label_source"] == "mock" for row in accepted + quarantined):
        manifest.update(simulation=True, label_source="mock")
    manifest["status"] = "complete"
    manifest["stages"]["verification"] = {
        "status": "complete", "imported_at": _now(), "responses_sha256": responses_hash,
        "model_ids": sorted({r["model_id"] for r in responses.values()}),
    }
    manifest["counts"].update({"machine_relations": len(accepted), "quarantined": len(quarantined)})
    _commit_stage(run_dir, manifest, {
        "verification_responses.jsonl": raw, "machine_relations.json": _json_bytes(accepted),
        "quarantine.json": _json_bytes(quarantined),
    })
    return status(run_dir)


def status(run_dir: Path) -> dict:
    """Report both recorded stage state and actual artifact presence/integrity."""
    run_dir = Path(run_dir).resolve()
    manifest = _read_json(run_dir / "manifest.json")
    stage_files = {
        "prepare": ["config.json", "documents.json", "passages.json", "entities.json", "retrieval_results.json", "extract_jobs.jsonl"],
        "extraction": ["extractions.json", "verify_jobs.jsonl", "extraction_responses.jsonl"],
        "verification": ["machine_relations.json", "quarantine.json", "verification_responses.jsonl"],
    }
    stages = {}
    for stage, names in stage_files.items():
        artifacts = {name: (run_dir / name).is_file() for name in names}
        stages[stage] = {
            "recorded_status": manifest["stages"][stage]["status"],
            "artifacts": artifacts, "all_artifacts_present": all(artifacts.values()),
        }
    mismatches = []
    for name, expected in manifest["artifacts"].items():
        path = (run_dir / name).resolve()
        if not path.is_relative_to(run_dir):
            mismatches.append(name)
        elif not path.is_file() or _sha(path.read_bytes()) != expected:
            mismatches.append(name)
    return {
        "run_dir": str(run_dir), "run_id": manifest["run_id"], "status": manifest["status"],
        "network_enabled": False, "model_configuration_status": manifest["model_configuration_status"],
        "simulation": manifest.get("simulation", False), "label_source": manifest.get("label_source", "llm"),
        "counts": manifest["counts"], "stages": stages,
        "integrity_ok": not mismatches, "hash_mismatches": mismatches,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="ChainFinder offline LLM pipeline; no API calls or secret access")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="Snapshot inputs and prepare extraction jobs")
    prepare_parser.add_argument("--config", type=Path, required=True)
    prepare_parser.add_argument("--run-id")
    for name in ("import-extractions", "import-verifications"):
        command = commands.add_parser(name, help="Validate and import completed JSONL responses")
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--responses", type=Path, required=True)
    status_parser = commands.add_parser("status", help="Show stage artifacts and integrity")
    status_parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(args.config, args.run_id)
        elif args.command == "import-extractions":
            result = import_extractions(args.run_dir, args.responses)
        elif args.command == "import-verifications":
            result = import_verifications(args.run_dir, args.responses)
        else:
            result = status(args.run_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
