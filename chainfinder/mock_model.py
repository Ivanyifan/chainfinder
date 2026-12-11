"""Scripted offline model substitute for integration debugging, not evaluation.

Real retrieved passages enter the existing schema/import pipeline; only five
preselected document fixtures return a candidate. All other jobs return the
scripted empty response, which says nothing about actual relation absence.
No API client, credential access, or network requests are used.
"""
import argparse
import json
import re
from pathlib import Path

from .pipeline import PROJECT_ROOT, prepare, import_extractions, import_verifications, status

EXTRACTOR = "mock/scripted-extractor-v1"
VERIFIER = "mock/scripted-verifier-v1"
FIXTURES = {
    "gev_cityutilities_20250328": ("GE Vernova", "Springfield City Utilities", "LM6000VELOX gas turbine packages", "announced_order", "secured an order from"),
    "gev_tva_20240506": ("GE Vernova", "Tennessee Valley Authority", "LM6000VELOX gas turbine packages", "announced_order", "secured an order for 16"),
    "hitachi_ntpc_20221019": ("Hitachi Energy India Limited", "NTPC Renewable Energy Limited", "power transformers", "announced_order", "has been awarded a contract by"),
    "schneider_digitalrealty_20251119": ("Schneider Electric", "Digital Realty", "UPS, low voltage switchgear and prefabricated skids", "supply_agreement", "has signed a $373 million"),
    "schneider_switch_20251119": ("Schneider Electric", "Switch", "prefabricated power modules and chillers", "supply_agreement", "two-phase supply capacity agreement"),
}
SCENARIOS = ("normal", "empty", "uncertain", "invalid-quote", "timeout")


def respond_extract(job, scenario="normal"):
    """Return the production response envelope, with an unmistakable mock ID."""
    if scenario not in SCENARIOS:
        raise ValueError("Unknown mock scenario")
    if scenario == "timeout":
        raise TimeoutError("MOCK: simulated API timeout; no API request occurred")
    relations = []
    fixture = FIXTURES.get(job["doc_id"])
    if fixture and scenario != "empty":
        supplier, customer, product, event_status, marker = fixture
        names = {entity["name"] for entity in job["input"]["entities"]}
        if supplier not in names or customer not in names:
            raise ValueError("Mock fixture entities are not in this run's vocabulary")
        quote = next((line for passage in job["input"]["retrieved_passages"]
                      for line in passage["text"].splitlines()
                      if marker in line and 0 < len(line) <= 4000), None)
        if quote is None:
            raise ValueError("Mock fixture quote not present in retrieved context; update the fixture explicitly")
        if scenario == "invalid-quote":
            quote = "MOCK fabricated quote deliberately absent from the provided evidence."
        relations.append(dict(supplier=supplier, customer=customer, relation_type="supply",
                              event_status=event_status, product=product, evidence_quote=quote))
    return {"job_id": job["job_id"], "model_id": EXTRACTOR, "output": {"relations": relations}}


def respond_verify(job, scenario="normal"):
    """A fixture verdict, NOT an independent reasoning or factual validation."""
    uncertain = scenario == "uncertain" or (scenario == "normal" and job["doc_id"] == "schneider_switch_20251119")
    quote = job["input"]["candidate"]["evidence_quote"]
    output = dict(verdict="uncertain" if uncertain else "supported",
                  direction_correct=not uncertain, event_status_supported=not uncertain,
                  evidence_quote=quote,
                  reason="MOCK: scripted uncertain response to exercise quarantine." if uncertain else
                         "MOCK: scripted supported fixture; not independent LLM verification.")
    return {"job_id": job["job_id"], "model_id": VERIFIER, "output": output}


def _read_jobs(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def run_demo(run_id="mock-pilot-001", scenario="normal", config_path=None, project_root=PROJECT_ROOT):
    """Create a fresh isolated mock run and use the real strict importers."""
    root = Path(project_root).resolve()
    mock_root = root / "student_tasks/mock_runs"
    mock_root.mkdir(parents=True, exist_ok=True)
    config_path = Path(config_path) if config_path else root / "materials/source_pack_2026-11-22/config.pilot.json"
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    config.update(run_id=run_id, runs_dir="student_tasks/mock_runs")
    config["models"] = {"extractor": {"provider": "mock", "model": EXTRACTOR},
                        "verifier": {"provider": "mock", "model": VERIFIER}}
    config.setdefault("execution", {})["network_enabled"] = False
    # Exclusive config creation makes reruns reviewable and never overwrites one.
    config_file = mock_root / (run_id + ".config.json")
    if not isinstance(run_id, str) or not re.fullmatch(r"mock-[A-Za-z0-9][A-Za-z0-9._-]{0,57}", run_id):
        raise ValueError("Use a safe run ID starting with mock-")
    with config_file.open("x", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    prepared = prepare(config_file, project_root=root)
    run_dir = Path(prepared["run_dir"])
    notice = {"simulation": True, "scenario": scenario, "api_calls": 0,
              "not_for_evaluation": True,
              "warning": "MOCK scripted fixtures on retrieved text. Not real extraction quality, coverage, or independent verification."}
    _write_json(run_dir / "MOCK_ONLY.json", notice)
    try:
        jobs = _read_jobs(run_dir / "extract_jobs.jsonl")
        responses = [respond_extract(job, scenario) for job in jobs]
        extraction_file = run_dir / "extractor_responses.jsonl"
        _write_jsonl(extraction_file, responses)
        import_extractions(run_dir, extraction_file)
        verify_jobs = _read_jobs(run_dir / "verify_jobs.jsonl")
        verification_file = run_dir / "verifier_responses.jsonl"
        _write_jsonl(verification_file, [respond_verify(job, scenario) for job in verify_jobs])
        final = import_verifications(run_dir, verification_file)
        summary = {**notice, "outcome": "completed_mock_workflow", "simulated_extraction_responses": len(jobs),
                   "simulated_verification_responses": len(verify_jobs), "pipeline": final}
        rows = json.loads((run_dir / "machine_relations.json").read_text(encoding="utf-8"))
        report = ["# MOCK 模拟流程结果", "", "这是预设测试响应，不是真实LLM抽取或正式评估。", "",
                  f"场景：{scenario}；抽取任务 {len(jobs)}；核验任务 {len(verify_jobs)}；API调用 0。", "",
                  f"脚本支持的演示结果 {len(rows)}；隔离结果 {final['counts']['quarantined']}。", "",
                  "未配置fixture的文档返回空数组，不表示原公告没有关系。", ""]
        for row in rows:
            report.extend([f"## MOCK：{row['supplier']} → {row['customer']}", "",
                           f"产品：{row['product']}；状态：{row['event_status']}；标签：{row['label_source']}。", "",
                           f"来源：{row['provenance']['url']}", "", row['evidence_quote'], ""])
        (run_dir / "DEMO_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    except (ValueError, TimeoutError) as error:
        summary = {**notice, "outcome": "mock_error", "error_type": type(error).__name__,
                   "error": str(error), "pipeline": status(run_dir)}
    _write_json(run_dir / "MOCK_SUMMARY.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="mock-pilot-001")
    parser.add_argument("--scenario", choices=SCENARIOS, default="normal")
    args = parser.parse_args()
    result = run_demo(args.run_id, args.scenario)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["outcome"] == "mock_error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
