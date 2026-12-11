from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from chainfinder.llm_runner import (
    ModelAPIError,
    ModelConfigError,
    ModelInvalidJSONError,
    ModelRefusalError,
    ModelRunnerError,
    ModelTimeoutError,
    call_model as _call_model,
    execute_jobs as _execute_jobs,
    make_cache_key as _make_cache_key,
)


def make_cache_key(job, model_config, prompt_text, schema):
    return _make_cache_key(job, model_config, prompt_text, schema)


def call_model(job, model_config, prompt_text, schema, api_key):
    return _call_model(job, model_config, prompt_text, schema, api_key)


def execute_jobs(run_dir, jobs_file, response_file, role, model_config, budget):
    return _execute_jobs(run_dir, jobs_file, response_file, role, model_config, budget)
