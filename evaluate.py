"""Two-stage query rewrite evaluation.

Run the stages independently:

    python evaluate.py generate
    python evaluate.py retrieve

The first command calls the LLM and writes a generated-query artifact. The
second command reads that artifact, calls only the retrieval service, and
writes retrieval traces and Recall@K metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from model_request import DEFAULT_MODEL_TYPE, MODEL_TYPES
from gen_query import (
    CUSTOM_METHODS,
    SUPPORTED_QUERY_METHODS,
    LLMConfig,
    MultiQueryGenerator,
    QueryGenerator,
    create_query_generator,
    normalize_query_method,
)
from search import DEFAULT_RETRIEVAL_URL, RetrievalRequestError, test_retrieval


METRIC_CUTOFFS = (1, 3, 5, 10)
TOP_KEY_PATTERN = re.compile(r"^top(\d+)$", re.IGNORECASE)
QUERY_ARTIFACT_TYPE = "generated_queries"
RETRIEVAL_ARTIFACT_TYPE = "retrieval_evaluation"
TWO_ROUND_ARTIFACT_TYPE = "two_round_retrieval_evaluation"


class Retriever(Protocol):
    """Retrieval dependency used by the second stage."""

    def retrieve(self, query: str) -> Mapping[str, Any]:
        """Return the raw retrieval response for one query."""


@dataclass(frozen=True)
class DialogueSample:
    """A source dialogue, including any error isolated during input parsing."""

    index: int
    call_sno: str | None
    dialogue: str | None
    expected_case_id: str | None
    input_error: str | None = None


@dataclass(frozen=True)
class GeneratedQueryRecord:
    """The portable result of query generation for one input sample."""

    sample_index: int
    call_sno: str | None
    expected_case_id: str | None
    query: str | None
    status: str
    error: str | None
    chat_content: str | None = None
    queries: list[str] | None = None


@dataclass(frozen=True)
class RetrievedCase:
    """Safe, compact retrieval trace retained in result artifacts."""

    rank: int
    case_id: str
    case_title: str
    score: float | None = None


@dataclass(frozen=True)
class QueryGenerationConfig:
    """Resolved settings for the LLM-backed query-generation stage."""

    input_path: str
    output_path: str
    llm: LLMConfig
    method: str
    concurrency: int
    prompt_file: str | None = None


@dataclass(frozen=True)
class RetrievalConfig:
    """Resolved settings for the retrieval and metric-calculation stage."""

    input_path: str
    output_path: str
    url: str
    timeout: float
    concurrency: int
    fusion_method: str
    top_k: int


class SearchRetriever:
    """Adapter that makes the existing ``search.py`` endpoint injectable."""

    def __init__(self, url: str = DEFAULT_RETRIEVAL_URL, timeout: float = 30.0) -> None:
        self._url = url
        self._timeout = timeout

    def retrieve(self, query: str) -> Mapping[str, Any]:
        return test_retrieval(query, url=self._url, timeout=self._timeout)


def _print_progress(
    stage: str,
    completed: int,
    total: int,
    successful: int,
    failed: int,
) -> None:
    """Render one in-place progress update without adding a dependency on tqdm."""

    percentage = 100.0 if total == 0 else completed / total * 100
    print(
        f"\r[{stage}] {completed}/{total} ({percentage:5.1f}%) "
        f"success={successful} failed={failed}",
        end="",
        file=sys.stderr,
        flush=True,
    )
    if completed >= total:
        print(file=sys.stderr)


def _load_json(path: str | Path, description: str) -> Any:
    source_path = Path(path)
    try:
        return json.loads(source_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"{description} does not exist: {source_path}") from exc
    except OSError as exc:
        raise ValueError(f"could not read {description}: {source_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{description} is not valid JSON: {source_path}: {exc}") from exc


def load_retrieval_result(
    path: str | Path, *, after_exclusion: bool = False
) -> Mapping[str, Any]:
    """Read a retrieval result, using the pre-exclusion ranking by default."""

    payload = _load_json(path, "result file")
    if not isinstance(payload, Mapping):
        raise ValueError(f"result file root must be a JSON object: {path}")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"result artifact 'records' must be an array: {path}")

    artifact_type = payload.get("artifact_type")
    if artifact_type == RETRIEVAL_ARTIFACT_TYPE:
        if after_exclusion:
            raise ValueError("--after-exclusion requires a two-round final result")
        return payload

    config = payload.get("configuration")
    legacy = (
        artifact_type is None
        and isinstance(config, Mapping)
        and "second_round_retrieval" in config
        and "before_exclusion_metrics" in payload
        and "after_exclusion_metrics" in payload
    )
    if artifact_type != TWO_ROUND_ARTIFACT_TYPE and not legacy:
        raise ValueError(f"input is not a retrieval evaluation artifact: {path}")

    if after_exclusion != legacy:
        variant = "after_exclusion" if after_exclusion else "before_exclusion"
        selected_records = []
        for position, record in enumerate(records):
            view = record.get(variant) if isinstance(record, Mapping) else None
            if not isinstance(view, Mapping):
                raise ValueError(f"record {position} in {path} has no {variant} result")
            selected_records.append({**record, **view})
        records = selected_records
    return {**payload, "artifact_type": TWO_ROUND_ARTIFACT_TYPE, "records": records}


def _normalise_optional_string(value: Any) -> str | None:
    if value is None:
        return None
    normalised = str(value).strip()
    return normalised or None


def load_dialogue_samples(path: str | Path) -> list[DialogueSample]:
    """Load source data and isolate malformed entries rather than aborting a run."""

    payload = _load_json(path, "input file")
    if not isinstance(payload, list):
        raise ValueError("input JSON must be a list of dialogue objects")

    samples: list[DialogueSample] = []
    for index, item in enumerate(payload):
        if not isinstance(item, Mapping):
            samples.append(
                DialogueSample(
                    index=index,
                    call_sno=None,
                    dialogue=None,
                    expected_case_id=None,
                    input_error="InvalidInput: sample must be a JSON object",
                )
            )
            continue

        dialogue = item.get("chat_content")
        case_id = _normalise_optional_string(item.get("caseID"))
        errors: list[str] = []
        if not isinstance(dialogue, str) or not dialogue.strip():
            dialogue = None
            errors.append("empty or missing 'chat_content'")
        if case_id is None:
            errors.append("empty or missing 'caseID'")
        samples.append(
            DialogueSample(
                index=index,
                call_sno=_normalise_optional_string(item.get("call_sno")),
                dialogue=dialogue,
                expected_case_id=case_id,
                input_error=f"InvalidInput: {'; '.join(errors)}" if errors else None,
            )
        )
    return samples


class QueryGenerationRunner:
    """First-stage runner that produces a query artifact without retrieval."""

    def __init__(self, generator: QueryGenerator) -> None:
        self._generator = generator

    def generate_sample(self, sample: DialogueSample) -> GeneratedQueryRecord:
        if sample.input_error:
            return GeneratedQueryRecord(
                sample_index=sample.index,
                call_sno=sample.call_sno,
                expected_case_id=sample.expected_case_id,
                query=None,
                status="failed",
                error=sample.input_error,
                chat_content=sample.dialogue,
            )

        try:
            queries: list[str] | None = None
            if isinstance(self._generator, MultiQueryGenerator):
                generated = self._generator.generate_queries(sample.dialogue or "")
                if not generated or not isinstance(generated[0], str) or not generated[0].strip():
                    raise ValueError("query generator returned an empty query")
                queries = [item.strip() for item in generated if isinstance(item, str) and item.strip()]
                query = queries[0]
            else:
                query = self._generator.generate(sample.dialogue or "")
                if not isinstance(query, str) or not query.strip():
                    raise ValueError("query generator returned an empty query")
            return GeneratedQueryRecord(
                sample_index=sample.index,
                call_sno=sample.call_sno,
                expected_case_id=sample.expected_case_id,
                query=query.strip(),
                status="success",
                error=None,
                chat_content=sample.dialogue,
                queries=queries,
            )
        except Exception as exc:  # A model failure must not stop other samples.
            return GeneratedQueryRecord(
                sample_index=sample.index,
                call_sno=sample.call_sno,
                expected_case_id=sample.expected_case_id,
                query=None,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                chat_content=sample.dialogue,
            )

    def generate(
        self,
        samples: Sequence[DialogueSample],
        concurrency: int = 1,
        *,
        progress: bool = False,
    ) -> list[GeneratedQueryRecord]:
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        total = len(samples)
        completed = 0
        successful = 0
        failed = 0
        if concurrency == 1:
            records: list[GeneratedQueryRecord] = []
            for sample in samples:
                record = self.generate_sample(sample)
                records.append(record)
                completed += 1
                successful += record.status == "success"
                failed += record.status != "success"
                if progress:
                    _print_progress("generate", completed, total, successful, failed)
            return records

        records: list[GeneratedQueryRecord] = []
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(self.generate_sample, sample) for sample in samples]
            for future in as_completed(futures):
                record = future.result()
                records.append(record)
                completed += 1
                successful += record.status == "success"
                failed += record.status != "success"
                if progress:
                    _print_progress("generate", completed, total, successful, failed)
        return sorted(records, key=lambda record: record.sample_index)


def calculate_stage_summary(records: Sequence[GeneratedQueryRecord]) -> dict[str, int]:
    """Summarise first-stage records without treating failures as successes."""

    successful = sum(record.status == "success" for record in records)
    return {
        "total_samples": len(records),
        "successful_samples": successful,
        "failed_samples": len(records) - successful,
    }


def build_query_artifact(
    records: Sequence[GeneratedQueryRecord],
    *,
    input_path: str | Path,
    model_name: str,
    concurrency: int,
    method: str = "baseline",
    prompt_file: str | None = None,
    model_type: str = DEFAULT_MODEL_TYPE,
) -> dict[str, Any]:
    """Build the first-stage artifact, deliberately excluding dialogue and keys."""

    canonical_method = normalize_query_method(method)
    return {
        "schema_version": 1,
        "artifact_type": QUERY_ARTIFACT_TYPE,
        "created_at": datetime.now(UTC).isoformat(),
        "configuration": {
            # ``generator`` is retained for compatibility with earlier query
            # artifacts; ``method`` makes the configured prompt explicit.
            "generator": canonical_method,
            "method": canonical_method,
            "model_name": model_name,
            "model_type": model_type,
            "input_path": str(input_path),
            "concurrency": concurrency,
            "prompt_file": prompt_file,
        },
        "summary": calculate_stage_summary(records),
        "records": [asdict(record) for record in records],
    }


def load_generated_query_records(path: str | Path) -> list[GeneratedQueryRecord]:
    """Load a query artifact and isolate malformed records for the next stage."""

    payload = _load_json(path, "query artifact")
    if not isinstance(payload, Mapping):
        raise ValueError("query artifact root must be a JSON object")
    if payload.get("artifact_type") != QUERY_ARTIFACT_TYPE:
        raise ValueError(f"input is not a '{QUERY_ARTIFACT_TYPE}' artifact")
    raw_records = payload.get("records")
    if not isinstance(raw_records, list):
        raise ValueError("query artifact 'records' must be a JSON array")

    records: list[GeneratedQueryRecord] = []
    for position, item in enumerate(raw_records):
        if not isinstance(item, Mapping):
            records.append(
                GeneratedQueryRecord(
                    sample_index=position,
                    call_sno=None,
                    expected_case_id=None,
                    query=None,
                    status="failed",
                    error="InvalidQueryArtifact: record must be a JSON object",
                    chat_content=None,
                )
            )
            continue

        raw_index = item.get("sample_index")
        sample_index = raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else position
        expected_case_id = _normalise_optional_string(item.get("expected_case_id"))
        query = item.get("query")
        query = query.strip() if isinstance(query, str) and query.strip() else None
        raw_queries = item.get("queries")
        queries: list[str] | None = None
        if isinstance(raw_queries, list):
            cleaned = [value.strip() for value in raw_queries if isinstance(value, str) and value.strip()]
            queries = cleaned or None
        source_status = item.get("status")
        source_error = _normalise_optional_string(item.get("error"))
        errors: list[str] = []
        if source_status != "success":
            errors.append(source_error or "query generation did not succeed")
        if query is None:
            errors.append("missing or empty query")
        if expected_case_id is None:
            errors.append("missing expected_case_id")
        records.append(
            GeneratedQueryRecord(
                sample_index=sample_index,
                call_sno=_normalise_optional_string(item.get("call_sno")),
                expected_case_id=expected_case_id,
                query=query,
                status="failed" if errors else "success",
                error="; ".join(dict.fromkeys(errors)) or None,
                chat_content=_normalise_optional_string(item.get("chat_content")),
                queries=queries,
            )
        )
    return records


def extract_retrieval_trace(response: Mapping[str, Any]) -> list[RetrievedCase]:
    """Extract every numbered ``top*`` entry in numeric rank order."""

    retrieval_result = response.get("retrieval_result")
    if not isinstance(retrieval_result, Mapping):
        raise ValueError("retrieval response has no object-valued 'retrieval_result'")

    numbered_cases: list[tuple[int, Mapping[str, Any]]] = []
    for key, value in retrieval_result.items():
        match = TOP_KEY_PATTERN.fullmatch(str(key))
        if match and isinstance(value, Mapping):
            numbered_cases.append((int(match.group(1)), value))

    trace: list[RetrievedCase] = []
    for rank, case in sorted(numbered_cases, key=lambda item: item[0]):
        case_id = case.get("case_id")
        if case_id is None:
            continue
        raw_score = case.get("score")
        score = float(raw_score) if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool) else None
        trace.append(
            RetrievedCase(
                rank=rank,
                case_id=str(case_id),
                case_title=str(case.get("case_title") or ""),
                score=score,
            )
        )
    return trace


def _matched_rank(expected_case_id: str, trace: Sequence[RetrievedCase]) -> int | None:
    for case in trace:
        if case.case_id == expected_case_id:
            return case.rank
    return None


def fuse_round_robin(traces: Sequence[Sequence[RetrievedCase]], top_k: int) -> list[RetrievedCase]:
    """Interleave per-query traces in their original rank order, deduplicated by case_id."""

    seen: set[str] = set()
    fused: list[RetrievedCase] = []
    cursors = [0] * len(traces)
    remaining = True
    while remaining and len(fused) < top_k:
        remaining = False
        for trace_index, trace in enumerate(traces):
            cursor = cursors[trace_index]
            while cursor < len(trace):
                case = trace[cursor]
                cursor += 1
                if case.case_id in seen:
                    continue
                seen.add(case.case_id)
                fused.append(case)
                remaining = True
                break
            cursors[trace_index] = cursor
            if len(fused) >= top_k:
                break
    return [replace(case, rank=index + 1) for index, case in enumerate(fused[:top_k])]


def fuse_by_score(traces: Sequence[Sequence[RetrievedCase]], top_k: int) -> list[RetrievedCase]:
    """Deduplicate by case_id keeping the highest score, then sort by score descending."""

    best: dict[str, RetrievedCase] = {}
    for trace in traces:
        for case in trace:
            current = best.get(case.case_id)
            if current is None or (case.score or float("-inf")) > (current.score or float("-inf")):
                best[case.case_id] = case
    ordered = sorted(best.values(), key=lambda case: case.score if case.score is not None else float("-inf"), reverse=True)
    return [replace(case, rank=index + 1) for index, case in enumerate(ordered[:top_k])]


FUSION_METHODS = {
    "round_robin": fuse_round_robin,
    "score": fuse_by_score,
}
DEFAULT_FUSION_METHOD = "round_robin"
DEFAULT_TOP_K = 10


class RetrievalEvaluator:
    """Second-stage runner that consumes generated queries without using an LLM."""

    def __init__(
        self,
        retriever: Retriever,
        *,
        fusion_method: str = DEFAULT_FUSION_METHOD,
        top_k: int = DEFAULT_TOP_K,
        parallel_queries: bool = True,
    ) -> None:
        if fusion_method not in FUSION_METHODS:
            supported = ", ".join(sorted(FUSION_METHODS))
            raise ValueError(f"unsupported fusion method '{fusion_method}'; supported methods: {supported}")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        self._retriever = retriever
        self._fusion_method = fusion_method
        self._top_k = top_k
        self._parallel_queries = parallel_queries

    def _retrieve_many(self, queries: Sequence[str]) -> tuple[list[list[RetrievedCase]], list[str]]:
        """Retrieve every query for one sample, tolerating partial failure."""

        if not self._parallel_queries:
            traces: list[list[RetrievedCase]] = []
            errors: list[str] = []
            for query in queries:
                try:
                    traces.append(extract_retrieval_trace(self._retriever.retrieve(query)))
                except Exception as exc:
                    errors.append(f"{query!r}: {type(exc).__name__}: {exc}")
            return traces, errors

        results: list[list[RetrievedCase] | None] = [None] * len(queries)
        errors: list[str] = []
        with ThreadPoolExecutor(max_workers=len(queries)) as executor:
            future_to_index = {
                executor.submit(self._retriever.retrieve, query): index for index, query in enumerate(queries)
            }
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    results[index] = extract_retrieval_trace(future.result())
                except Exception as exc:
                    errors.append(f"{queries[index]!r}: {type(exc).__name__}: {exc}")
        traces = [trace for trace in results if trace is not None]
        return traces, errors

    def evaluate_query(self, query_record: GeneratedQueryRecord) -> dict[str, Any]:
        record: dict[str, Any] = {
            "sample_index": query_record.sample_index,
            "call_sno": query_record.call_sno,
            "expected_case_id": query_record.expected_case_id,
            "chat_content": query_record.chat_content,
            "gt_case_title": None,
            "query": query_record.query,
            # Preserve every generated query in the retrieval artifact.  The
            # first query remains in ``query`` for compatibility with older
            # consumers, while multi-query badcase reports can inspect the
            # complete generation output.
            "queries": query_record.queries,
            "query_status": query_record.status,
            "query_error": query_record.error,
            "retrieval_status": "skipped",
            "retrieval_error": None,
            "retrieval_trace": [],
            "matched_rank": None,
            "union_matched_rank": None,
            "union_top_k": {str(k): False for k in sorted({*METRIC_CUTOFFS, self._top_k})},
            "per_query_traces": [],
            "status": "failed",
            "error": query_record.error,
        }
        if query_record.status != "success" or not query_record.query or not query_record.expected_case_id:
            record["retrieval_error"] = "not attempted because query generation did not succeed"
            return record

        queries = query_record.queries
        try:
            if queries and len(queries) > 1:
                traces, retrieval_errors = self._retrieve_many(queries)
                if not traces:
                    raise RetrievalRequestError(f"all queries failed: {'; '.join(retrieval_errors)}")
                trace = FUSION_METHODS[self._fusion_method](traces, self._top_k)
                retrieval_status = "partial_success" if retrieval_errors else "success"
                retrieval_error = "; ".join(retrieval_errors) or None
            else:
                trace = extract_retrieval_trace(self._retriever.retrieve(query_record.query))
                traces = [trace]
                retrieval_status = "success"
                retrieval_error = None
            # Keep ranks from each original query, before fusion/truncation.
            union_rank = min(
                (case.rank for per_query in traces for case in per_query
                 if case.case_id == query_record.expected_case_id),
                default=None,
            )
            record.update({
                "per_query_traces": [[asdict(case) for case in per_query] for per_query in traces],
                "union_matched_rank": union_rank,
                "union_top_k": {str(k): union_rank is not None and union_rank <= k
                                for k in sorted({*METRIC_CUTOFFS, self._top_k})},
            })
            gt_case_title = next(
                (case.case_title for case in trace if case.case_id == query_record.expected_case_id),
                None,
            )
            record.update(
                {
                    "retrieval_status": retrieval_status,
                    "retrieval_error": retrieval_error,
                    "retrieval_trace": [asdict(case) for case in trace],
                    "matched_rank": _matched_rank(query_record.expected_case_id, trace),
                    "gt_case_title": gt_case_title,
                    "status": "success",
                    "error": None,
                }
            )
        except Exception as exc:  # One retrieval failure must not stop other queries.
            error = f"{type(exc).__name__}: {exc}"
            record.update(
                {
                    "retrieval_status": "failed",
                    "retrieval_error": error,
                    "error": error,
                }
            )
        return record

    def evaluate(
        self,
        query_records: Sequence[GeneratedQueryRecord],
        concurrency: int = 1,
        *,
        progress: bool = False,
    ) -> list[dict[str, Any]]:
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        total = len(query_records)
        completed = 0
        successful = 0
        failed = 0
        if concurrency == 1:
            records: list[dict[str, Any]] = []
            for query_record in query_records:
                record = self.evaluate_query(query_record)
                records.append(record)
                completed += 1
                successful += record.get("status") == "success"
                failed += record.get("status") != "success"
                if progress:
                    _print_progress("retrieve", completed, total, successful, failed)
            return records

        records: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(self.evaluate_query, record) for record in query_records]
            for future in as_completed(futures):
                record = future.result()
                records.append(record)
                completed += 1
                successful += record.get("status") == "success"
                failed += record.get("status") != "success"
                if progress:
                    _print_progress("retrieve", completed, total, successful, failed)
        return sorted(records, key=lambda record: int(record["sample_index"]))


class Evaluator:
    """Compatibility helper for in-process callers that want both stages.

    CLI use should prefer the separate ``generate`` and ``retrieve`` commands,
    which persist the query artifact between the two API-bound operations.
    """

    def __init__(
        self,
        generator: QueryGenerator,
        retriever: Retriever,
        *,
        fusion_method: str = DEFAULT_FUSION_METHOD,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._query_runner = QueryGenerationRunner(generator)
        self._retrieval_evaluator = RetrievalEvaluator(retriever, fusion_method=fusion_method, top_k=top_k)

    def evaluate_sample(self, sample: DialogueSample) -> dict[str, Any]:
        return self._retrieval_evaluator.evaluate_query(self._query_runner.generate_sample(sample))

    def evaluate(self, samples: Sequence[DialogueSample], concurrency: int = 1) -> list[dict[str, Any]]:
        generated_queries = self._query_runner.generate(samples, concurrency=concurrency)
        return self._retrieval_evaluator.evaluate(generated_queries, concurrency=concurrency)


def calculate_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Calculate Recall@K using every query-artifact record as the denominator."""

    total = len(records)
    successful = sum(record.get("status") == "success" for record in records)
    metrics: dict[str, Any] = {
        "total_samples": total,
        "successful_samples": successful,
        "failed_samples": total - successful,
    }
    for cutoff in METRIC_CUTOFFS:
        hits = sum(
            record.get("status") == "success"
            and isinstance(record.get("matched_rank"), int)
            and record["matched_rank"] <= cutoff
            for record in records
        )
        metrics[f"recall_at_{cutoff}"] = hits / total if total else 0.0
        metrics[f"hits_at_{cutoff}"] = hits
    return metrics


def summarize_latency(
    records: Sequence[Mapping[str, Any]], *fields: str
) -> dict[str, dict[str, int | float]]:
    summary: dict[str, dict[str, int | float]] = {}
    for field in fields:
        durations = [record[field] for record in records if type(record.get(field)) in (int, float)]
        total = sum(durations)
        summary[field] = {
            "completed_samples": len(durations),
            "total_seconds": total,
            "average_seconds": total / len(durations) if durations else 0.0,
        }
    return summary


def _generate_with_latency(
    runner: QueryGenerationRunner, sample: DialogueSample
) -> tuple[GeneratedQueryRecord, float | None]:
    started = time.perf_counter()
    record = runner.generate_sample(sample)
    elapsed = time.perf_counter() - started
    return record, None if sample.input_error else elapsed


def _retrieve_with_latency(
    evaluator: RetrievalEvaluator, query: GeneratedQueryRecord
) -> dict[str, Any]:
    started = time.perf_counter()
    record = evaluator.evaluate_query(query)
    elapsed = time.perf_counter() - started
    record["retrieval_only_time_sec"] = None if record["retrieval_status"] == "skipped" else elapsed
    return record


def _attach_query_latency(artifact: dict[str, Any], durations: Sequence[float | None]) -> None:
    for record, duration in zip(artifact["records"], durations, strict=True):
        record["query_generation_time_sec"] = duration
    artifact["latency"] = summarize_latency(artifact["records"], "query_generation_time_sec")


def calculate_annotated_metrics(
    records: Sequence[Mapping[str, Any]], samples: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Rescore saved traces against annotations without calling any service.

    Recall retains the existing sample-hit definition: any acceptable case in
    top K counts once. Failed samples remain in the selected denominator.
    """
    if not isinstance(samples, list) or any(not isinstance(s, Mapping) for s in samples):
        raise ValueError("annotated dataset must be a JSON array of objects")
    seen = set()
    original, multi, retrievable, multi_retrievable = [], [], [], []
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("retrieval records must be objects")
        index = record.get("sample_index")
        if type(index) is not int or not 0 <= index < len(samples) or index in seen:
            raise ValueError(f"invalid, duplicate or out-of-range sample_index: {index}")
        seen.add(index)
        sample = samples[index]
        gt = _normalise_optional_string(sample.get("caseID"))
        if not gt or gt != _normalise_optional_string(record.get("expected_case_id")):
            raise ValueError(f"sample {index}: caseID does not match retrieval result")
        for field in ("chat_content", "call_sno"):
            if record.get(field) is not None and _normalise_optional_string(record[field]) != _normalise_optional_string(sample.get(field)):
                raise ValueError(f"sample {index}: {field} does not match retrieval result")
        ids = sample.get("m_caseID")
        if not isinstance(ids, list) or any(not isinstance(cid, str) or not cid.strip() for cid in ids):
            raise ValueError(f"sample {index}: m_caseID must be an array of nonempty case IDs")
        if type(sample.get("can_retrieve")) is not bool:
            raise ValueError(f"sample {index}: can_retrieve must be a JSON boolean")
        accepted = {gt, *(cid.strip() for cid in ids)}
        trace = record.get("retrieval_trace")
        if not isinstance(trace, list) or any(
            not isinstance(c, Mapping) or type(c.get("rank")) is not int or c["rank"] < 1
            or not isinstance(c.get("case_id"), str) for c in trace
        ):
            raise ValueError(f"sample {index}: invalid retrieval_trace")
        original_rank = min((c["rank"] for c in trace if c["case_id"] == gt), default=None)
        multi_rank = min((c["rank"] for c in trace if c["case_id"] in accepted), default=None)
        original_record = {**record, "matched_rank": original_rank}
        multi_record = {**record, "matched_rank": multi_rank}
        original.append(original_record)
        multi.append(multi_record)
        if sample["can_retrieve"]:
            retrievable.append(original_record)
            multi_retrievable.append(multi_record)
    return {
        "original": calculate_metrics(original),
        "multi_case": calculate_metrics(multi),
        "retrievable_only": calculate_metrics(retrievable),
        "multi_case_retrievable_only": calculate_metrics(multi_retrievable),
        "coverage": {"dataset_samples": len(samples), "evaluated_samples": len(records),
                     "dataset_samples_without_results": len(samples) - len(seen),
                     "excluded_can_retrieve_false": len(original) - len(retrievable)},
    }


def _attach_annotated_metrics(artifact: dict[str, Any], dataset_path: str) -> None:
    artifact["annotated_metrics"] = calculate_annotated_metrics(
        artifact["records"], _load_json(dataset_path, "annotated dataset"),
    )
    artifact.setdefault("configuration", {})["annotated_dataset_path"] = str(dataset_path)


def _print_annotated_metrics(metrics: Mapping[str, Any]) -> None:
    for name in ("original", "multi_case", "retrievable_only", "multi_case_retrievable_only"):
        group = metrics[name]
        recalls = " ".join(f"R@{k}={group[f'recall_at_{k}']:.4f}" for k in METRIC_CUTOFFS)
        print(f"{name}: total={group['total_samples']} failed={group['failed_samples']} {recalls}")
    print("Coverage: " + json.dumps(metrics["coverage"], ensure_ascii=False))


def _print_union_metrics(artifact: Mapping[str, Any]) -> None:
    metrics = artifact["union_top_k"]
    cutoffs = sorted({*METRIC_CUTOFFS, artifact["configuration"]["top_k"]})
    print("Union Top-K (any query): " + " ".join(
        f"R@{k}={metrics[f'recall_at_{k}']:.4f}" for k in cutoffs
    ))


def _run_metrics(args: argparse.Namespace) -> int:
    if not args.input or not args.output or not args.dataset:
        raise ValueError("metrics requires --input, --dataset and --output")
    if Path(args.output).resolve() in {Path(args.input).resolve(), Path(args.dataset).resolve()}:
        raise ValueError("metrics output must not overwrite the input artifact or dataset")
    artifact = _load_json(args.input, "retrieval artifact")
    if not isinstance(artifact, dict) or artifact.get("artifact_type") != RETRIEVAL_ARTIFACT_TYPE or not isinstance(artifact.get("records"), list):
        raise ValueError("metrics input must be a retrieval_evaluation artifact with records")
    _attach_annotated_metrics(artifact, args.dataset)
    write_json_atomically(artifact, args.output)
    _print_annotated_metrics(artifact["annotated_metrics"])
    print(f"Metrics saved to {args.output}")
    return 0


def build_retrieval_artifact(
    records: Sequence[Mapping[str, Any]],
    *,
    input_path: str | Path,
    retrieval_url: str,
    timeout: float,
    concurrency: int,
    fusion_method: str = DEFAULT_FUSION_METHOD,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Build the final artifact containing traces and recall metrics."""

    artifact = {
        "schema_version": 1,
        "artifact_type": RETRIEVAL_ARTIFACT_TYPE,
        "created_at": datetime.now(UTC).isoformat(),
        "configuration": {
            "source_query_path": str(input_path),
            "retrieval_url": retrieval_url,
            "timeout": timeout,
            "concurrency": concurrency,
            "fusion_method": fusion_method,
            "top_k": top_k,
        },
        "metrics": calculate_metrics(records),
        "records": list(records),
    }
    artifact["union_top_k"] = calculate_union_metrics(records, top_k)
    return artifact


def calculate_union_metrics(records: Sequence[Mapping[str, Any]], top_k: int) -> dict[str, Any]:
    union_records = [{**record, "matched_rank": record.get("union_matched_rank")}
                     for record in records]
    union_metrics = calculate_metrics(union_records)
    # Include the configured cutoff even when it is not a standard metric K.
    hits = sum(record.get("status") == "success"
               and type(record.get("union_matched_rank")) is int
               and 1 <= record["union_matched_rank"] <= top_k for record in records)
    union_metrics[f"hits_at_{top_k}"] = hits
    union_metrics[f"recall_at_{top_k}"] = hits / len(records) if records else 0.0
    return union_metrics


def write_json_atomically(payload: Mapping[str, Any], output_path: str | Path) -> None:
    """Write a complete artifact, leaving no partial JSON after interruption."""

    target = Path(output_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            json.dump(payload, temporary_file, ensure_ascii=False, indent=2)
            temporary_file.write("\n")
            temporary_path = Path(temporary_file.name)
        temporary_path.replace(target)
    except OSError as exc:
        raise RuntimeError(f"could not write result file: {target}: {exc}") from exc


def load_config_file(path: str | Path) -> Mapping[str, Any]:
    """Read a JSON configuration file and ensure its root is an object."""

    payload = _load_json(path, "configuration file")
    if not isinstance(payload, Mapping):
        raise ValueError("configuration file root must be a JSON object")
    return payload


def _config_section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    section = config.get(name, {})
    if not isinstance(section, Mapping):
        raise ValueError(f"configuration section '{name}' must be an object")
    return section


def _first_defined(*values: Any) -> Any:
    for value in values:
        if value is not None and value != "":
            return value
    return None


def _string_setting(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or invalid configuration value: {name}")
    return value.strip()


def _integer_setting(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"configuration value '{name}' must be an integer greater than zero")
    return value


def _positive_number_setting(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"configuration value '{name}' must be a number greater than zero")
    return float(value)


def _temperature_setting(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 2:
        raise ValueError(f"configuration value '{name}' must be between 0 and 2")
    return float(value)


def _fusion_method_setting(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"configuration value '{name}' must be a non-empty string")
    normalized = value.strip().lower()
    if normalized not in FUSION_METHODS:
        supported = ", ".join(sorted(FUSION_METHODS))
        raise ValueError(f"configuration value '{name}' must be one of: {supported}")
    return normalized


def _resolve_llm_config(args: argparse.Namespace, config: Mapping[str, Any]) -> LLMConfig:
    llm_section = _config_section(config, "llm")
    configured_key_env = llm_section.get("api_key_env")
    if configured_key_env is not None and (
        not isinstance(configured_key_env, str) or not configured_key_env.strip()
    ):
        raise ValueError("configuration value 'llm.api_key_env' must be a non-empty string")
    configured_key = os.getenv(configured_key_env.strip()) if configured_key_env else None
    return LLMConfig(
        model_type=_first_defined(getattr(args, "model_type", None), llm_section.get("model_type"), DEFAULT_MODEL_TYPE),
        base_url=_string_setting(
            "llm.base_url",
            _first_defined(args.base_url, llm_section.get("base_url"), os.getenv("OPENAI_BASE_URL")),
        ),
        model_name=_string_setting(
            "llm.model_name",
            _first_defined(args.model, llm_section.get("model_name"), os.getenv("OPENAI_MODEL")),
        ),
        temperature=_temperature_setting(
            "llm.temperature",
            _first_defined(args.temperature, llm_section.get("temperature"), 0.0),
        ),
        api_key=_string_setting(
            "llm.api_key",
            _first_defined(args.api_key, llm_section.get("api_key"), configured_key, os.getenv("OPENAI_API_KEY")),
        ),
    )


def resolve_query_generation_config(args: argparse.Namespace) -> QueryGenerationConfig:
    """Resolve settings for ``generate`` with CLI taking precedence over JSON."""

    config = load_config_file(args.config)
    generation_section = _config_section(config, "query_generation")
    method = normalize_query_method(
        _first_defined(args.method, generation_section.get("method"), "baseline")
    )
    prompt_file = _first_defined(args.prompt_file, generation_section.get("prompt_file"))
    if method in CUSTOM_METHODS and not prompt_file:
        raise ValueError(f"query_generation.prompt_file is required when method is '{method}'")
    return QueryGenerationConfig(
        input_path=_string_setting(
            "query_generation.input_path",
            _first_defined(args.input, generation_section.get("input_path")),
        ),
        output_path=_string_setting(
            "query_generation.output_path",
            _first_defined(args.output, generation_section.get("output_path")),
        ),
        llm=_resolve_llm_config(args, config),
        method=method,
        concurrency=_integer_setting(
            "query_generation.concurrency",
            _first_defined(args.concurrency, generation_section.get("concurrency"), 1),
        ),
        prompt_file=prompt_file,
    )


def resolve_retrieval_config(args: argparse.Namespace) -> RetrievalConfig:
    """Resolve settings for ``retrieve`` with CLI taking precedence over JSON."""

    config = load_config_file(args.config)
    retrieval_section = _config_section(config, "retrieval")
    return RetrievalConfig(
        input_path=_string_setting(
            "retrieval.input_path",
            _first_defined(args.input, retrieval_section.get("input_path")),
        ),
        output_path=_string_setting(
            "retrieval.output_path",
            _first_defined(args.output, retrieval_section.get("output_path")),
        ),
        url=_string_setting(
            "retrieval.url",
            _first_defined(args.retrieval_url, retrieval_section.get("url"), DEFAULT_RETRIEVAL_URL),
        ),
        timeout=_positive_number_setting(
            "retrieval.timeout",
            _first_defined(args.timeout, retrieval_section.get("timeout"), 30.0),
        ),
        concurrency=_integer_setting(
            "retrieval.concurrency",
            _first_defined(args.concurrency, retrieval_section.get("concurrency"), 1),
        ),
        fusion_method=_fusion_method_setting(
            "retrieval.fusion_method",
            _first_defined(args.fusion_method, retrieval_section.get("fusion_method"), DEFAULT_FUSION_METHOD),
        ),
        top_k=_integer_setting(
            "retrieval.top_k",
            _first_defined(args.top_k, retrieval_section.get("top_k"), DEFAULT_TOP_K),
        ),
    )


def add_test_num_argument(parser: argparse.ArgumentParser) -> None:
    def sample_count(value: str) -> int:
        count = int(value)
        if count < 0:
            raise argparse.ArgumentTypeError("must be zero or a positive integer")
        return count

    parser.add_argument("--test-num", type=sample_count, default=0, metavar="N",
                        help="Evaluate the first N samples in input order (0 means all)")


def parse_args(
    argv: Sequence[str] | None = None,
    *,
    forced_stage: str | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one stage of query-rewrite evaluation.")
    if forced_stage is None:
        parser.add_argument("stage", choices=("generate", "retrieve", "all", "metrics"), help="Stage to run")
    parser.add_argument("--dataset", help="Annotated source dataset with m_caseID and can_retrieve; required for metrics, optional for retrieve/all")
    parser.add_argument("--config", default="config.json", help="Run configuration JSON (default: config.json)")
    parser.add_argument("--input", help="Override the current stage input path")
    parser.add_argument("--output", help="Override the current stage output path")
    parser.add_argument(
        "--retry-errors", metavar="RESULT_JSON",
        help="In retrieve mode, retry retrieval errors from this previous result and merge all records",
    )
    parser.add_argument("--internal-time", type=float, help="Wait this many seconds between retrieval-error retries until none remain (retrieve/all)")
    parser.add_argument("--concurrency", type=int, help="Override the current stage concurrency")
    parser.add_argument("--latency", action="store_true",
                        help="Measure per-sample latency with serial samples and parallel queries within a sample")
    add_test_num_argument(parser)
    parser.add_argument("--query-input", help="Override query_generation.input_path in all mode")
    parser.add_argument("--query-output", help="Override query_generation.output_path in all mode")
    parser.add_argument(
        "--query-concurrency",
        type=int,
        help="Override query_generation.concurrency in all mode",
    )
    parser.add_argument("--retrieval-input", help="Override retrieval.input_path in all mode")
    parser.add_argument("--retrieval-output", help="Override retrieval.output_path in all mode")
    parser.add_argument(
        "--retrieval-concurrency",
        type=int,
        help="Override retrieval.concurrency in all mode",
    )
    parser.add_argument("--base-url", help="Override llm.base_url for the generate stage")
    parser.add_argument("--model-type", choices=MODEL_TYPES, help="Thinking control for query generation (default: qwen3.5)")
    parser.add_argument("--model", help="Override llm.model_name for the generate stage")
    parser.add_argument("--api-key", help="Override llm.api_key for the generate stage")
    parser.add_argument("--temperature", type=float, help="Override llm.temperature (0 to 2) for the generate stage")
    parser.add_argument(
        "--method",
        type=normalize_query_method,
        choices=SUPPORTED_QUERY_METHODS,
        help=(
            "Override query_generation.method for the generate stage "
            "(baseline, method_v1, multi_query, custom, or custom_multi)"
        ),
    )
    parser.add_argument(
        "--prompt-file",
        help="Path to a custom prompt template (required when --method custom or custom_multi is used)",
    )
    parser.add_argument("--retrieval-url", help="Override retrieval.url for the retrieve stage")
    parser.add_argument("--timeout", type=float, help="Override retrieval.timeout for the retrieve stage")
    parser.add_argument(
        "--fusion-method",
        choices=sorted(FUSION_METHODS),
        help="Override retrieval.fusion_method for the retrieve stage (round_robin or score)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        help="Override retrieval.top_k for the retrieve stage",
    )
    args = parser.parse_args(argv)
    if forced_stage is not None:
        args.stage = forced_stage
    if args.latency and args.stage == "metrics":
        parser.error("--latency requires generate, retrieve, or all")
    if args.test_num and args.stage == "metrics":
        parser.error("--test-num requires generate, retrieve, or all")
    if args.retry_errors and args.stage != "retrieve":
        parser.error("--retry-errors is only supported in retrieve mode")
    if args.internal_time is not None:
        if args.stage not in ("retrieve", "all"):
            parser.error("--internal-time is only supported in retrieve/all mode")
        if not math.isfinite(args.internal_time) or args.internal_time <= 0:
            parser.error("--internal-time must be a finite number greater than zero")
    return args


def _run_generate(args: argparse.Namespace) -> int:
    config = resolve_query_generation_config(args)
    config.llm.validate()
    runner = QueryGenerationRunner(create_query_generator(config.llm, config.method, prompt_file=config.prompt_file))
    samples = load_dialogue_samples(config.input_path)[:args.test_num or None]
    if args.latency:
        config = replace(config, concurrency=1)
        records, durations = [], []
        successful = 0
        for sample in samples:
            record, elapsed = _generate_with_latency(runner, sample)
            records.append(record)
            durations.append(elapsed)
            successful += record.status == "success"
            _print_progress("generate", len(records), len(samples), successful, len(records) - successful)
    else:
        records = runner.generate(samples, concurrency=config.concurrency, progress=True)
    artifact = build_query_artifact(
        records,
        input_path=config.input_path,
        model_name=config.llm.model_name,
        model_type=config.llm.model_type,
        concurrency=config.concurrency,
        method=config.method,
        prompt_file=config.prompt_file,
    )
    if args.latency:
        _attach_query_latency(artifact, durations)
    write_json_atomically(artifact, config.output_path)
    summary = artifact["summary"]
    print(
        "Query generation complete: "
        f"method={config.method} "
        f"total={summary['total_samples']} success={summary['successful_samples']} "
        f"failed={summary['failed_samples']} output={config.output_path}"
    )
    return 0


def _run_retrieve(args: argparse.Namespace) -> int:
    config = resolve_retrieval_config(args)
    if args.latency:
        config = replace(config, concurrency=1)
    queries = load_generated_query_records(config.input_path)
    source_limit = 0
    previous_records = None
    if getattr(args, "retry_errors", None):
        previous = _load_json(args.retry_errors, "previous retrieval result")
        if not isinstance(previous, Mapping) or previous.get("artifact_type") != RETRIEVAL_ARTIFACT_TYPE:
            raise ValueError("--retry-errors requires a retrieval evaluation artifact")
        previous_records = previous.get("records")
        if not isinstance(previous_records, list) or any(not isinstance(r, Mapping) for r in previous_records):
            raise ValueError("previous retrieval records must be an array of objects")
        previous_config = previous.get("configuration")
        previous_limit = previous_config.get("test_num") if isinstance(previous_config, Mapping) else None
        if type(previous_limit) is int and previous_limit > 0:
            source_limit = previous_limit
            queries = queries[:source_limit]
        query_by_index = {q.sample_index: q for q in queries}
        indices = [r.get("sample_index") for r in previous_records]
        if len(set(indices)) != len(indices) or len(query_by_index) != len(queries) or set(indices) != set(query_by_index):
            raise ValueError("previous results and query input must have matching unique sample indices")
        for record in previous_records:
            query = query_by_index[record["sample_index"]]
            if any(record.get(key) != getattr(query, key) for key in ("query", "queries", "expected_case_id", "call_sno")):
                raise ValueError(f"previous result differs from query input for sample {query.sample_index}")
        queries = [query_by_index[r["sample_index"]] for r in previous_records
                   if r.get("retrieval_status") in ("failed", "partial_success")
                   or (r.get("retrieval_error") and r.get("retrieval_status") != "skipped")]
        queries = queries[:args.test_num or None]
        print(f"Retrying retrieval errors: {len(queries)}/{len(previous_records)} samples")
    else:
        source_limit = args.test_num
        queries = queries[:source_limit or None]
    evaluator = RetrievalEvaluator(
        SearchRetriever(config.url, config.timeout),
        fusion_method=config.fusion_method,
        top_k=config.top_k,
    )
    if args.latency:
        records = []
        successful = 0
        for query in queries:
            record = _retrieve_with_latency(evaluator, query)
            records.append(record)
            successful += record["status"] == "success"
            _print_progress("retrieve", len(records), len(queries), successful, len(records) - successful)
    else:
        records = evaluator.evaluate(queries, concurrency=config.concurrency, progress=True)
    if previous_records is not None:
        replacements = {r["sample_index"]: r for r in records}
        if args.latency:
            for previous_record in previous_records:
                replacement = replacements.get(previous_record["sample_index"])
                if replacement is None:
                    continue
                replacement["retry_retrieval_time_sec"] = replacement.pop("retrieval_only_time_sec")
                for field in ("query_generation_time_sec", "retrieval_only_time_sec", "time_to_retrieval_sec"):
                    if field in previous_record:
                        replacement[field] = previous_record[field]
        records = [replacements.get(r["sample_index"], r) for r in previous_records]
    artifact = build_retrieval_artifact(
        records,
        input_path=config.input_path,
        retrieval_url=config.url,
        timeout=config.timeout,
        concurrency=config.concurrency,
        fusion_method=config.fusion_method,
        top_k=config.top_k,
    )
    if source_limit:
        artifact["configuration"]["test_num"] = source_limit
    if args.latency:
        current_field = "retry_retrieval_time_sec" if previous_records is not None else "retrieval_only_time_sec"
        fields = [current_field]
        fields.extend(
            field for field in ("query_generation_time_sec", "retrieval_only_time_sec", "time_to_retrieval_sec")
            if field != current_field and any(field in record for record in records)
        )
        artifact["latency"] = summarize_latency(records, *fields)
    if args.dataset:
        _attach_annotated_metrics(artifact, args.dataset)
    write_json_atomically(artifact, config.output_path)
    if args.dataset:
        _print_annotated_metrics(artifact["annotated_metrics"])
    _print_union_metrics(artifact)
    metrics = artifact["metrics"]
    print(
        "Retrieval evaluation complete: "
        f"total={metrics['total_samples']} success={metrics['successful_samples']} "
        f"R@1={metrics['recall_at_1']:.4f} "
        f"R@3={metrics['recall_at_3']:.4f} "
        f"R@5={metrics['recall_at_5']:.4f} "
        f"R@10={metrics['recall_at_10']:.4f} output={config.output_path}"
    )
    return 0


def _run_all(args: argparse.Namespace) -> int:
    """Run generation followed immediately by retrieval using both configs."""

    generation_args = argparse.Namespace(**vars(args))
    generation_args.input = args.query_input if args.query_input is not None else args.input
    generation_args.output = args.query_output
    generation_args.concurrency = (
        args.query_concurrency if args.query_concurrency is not None else args.concurrency
    )
    generation_config = resolve_query_generation_config(generation_args)
    generation_config.llm.validate()
    runner = QueryGenerationRunner(
        create_query_generator(
            generation_config.llm, generation_config.method, prompt_file=generation_config.prompt_file
        )
    )
    samples = load_dialogue_samples(generation_config.input_path)[:args.test_num or None]

    # In all-in-one mode the freshly generated artifact is the source of truth
    # for retrieval, even if retrieval.input_path still points to an older file.
    retrieval_args = argparse.Namespace(**vars(args))
    retrieval_args.input = generation_config.output_path
    retrieval_args.output = args.retrieval_output if args.retrieval_output is not None else args.output
    retrieval_args.concurrency = (
        args.retrieval_concurrency if args.retrieval_concurrency is not None else args.concurrency
    )
    retrieval_config = resolve_retrieval_config(retrieval_args)
    evaluator = RetrievalEvaluator(
        SearchRetriever(retrieval_config.url, retrieval_config.timeout),
        fusion_method=retrieval_config.fusion_method,
        top_k=retrieval_config.top_k,
    )
    if args.latency:
        generation_config = replace(generation_config, concurrency=1)
        retrieval_config = replace(retrieval_config, concurrency=1)
        generated_records, retrieval_records = [], []
        successful = 0
        for sample in samples:
            started = time.perf_counter()
            query, generation_time = _generate_with_latency(runner, sample)
            record = _retrieve_with_latency(evaluator, query)
            elapsed = time.perf_counter() - started
            record["query_generation_time_sec"] = generation_time
            record["time_to_retrieval_sec"] = (
                elapsed if record["retrieval_only_time_sec"] is not None else None
            )
            generated_records.append(query)
            retrieval_records.append(record)
            successful += record["status"] == "success"
            _print_progress("all", len(retrieval_records), len(samples), successful,
                            len(retrieval_records) - successful)
    else:
        generated_records = runner.generate(samples, concurrency=generation_config.concurrency, progress=True)

    query_artifact = build_query_artifact(
        generated_records,
        input_path=generation_config.input_path,
        model_name=generation_config.llm.model_name,
        model_type=generation_config.llm.model_type,
        concurrency=generation_config.concurrency,
        method=generation_config.method,
        prompt_file=generation_config.prompt_file,
    )
    if args.latency:
        _attach_query_latency(query_artifact, [record["query_generation_time_sec"] for record in retrieval_records])
    write_json_atomically(query_artifact, generation_config.output_path)
    if not args.latency:
        retrieval_records = evaluator.evaluate(
            load_generated_query_records(retrieval_config.input_path),
            concurrency=retrieval_config.concurrency,
            progress=True,
        )
    retrieval_artifact = build_retrieval_artifact(
        retrieval_records,
        input_path=retrieval_config.input_path,
        retrieval_url=retrieval_config.url,
        timeout=retrieval_config.timeout,
        concurrency=retrieval_config.concurrency,
        fusion_method=retrieval_config.fusion_method,
        top_k=retrieval_config.top_k,
    )
    if args.latency:
        retrieval_artifact["latency"] = summarize_latency(
            retrieval_records, "query_generation_time_sec", "retrieval_only_time_sec", "time_to_retrieval_sec"
        )
    if args.dataset:
        _attach_annotated_metrics(retrieval_artifact, args.dataset)
    write_json_atomically(retrieval_artifact, retrieval_config.output_path)
    _print_union_metrics(retrieval_artifact)
    if args.dataset:
        _print_annotated_metrics(retrieval_artifact["annotated_metrics"])

    generation_summary = query_artifact["summary"]
    retrieval_metrics = retrieval_artifact["metrics"]
    print(
        "All stages complete: "
        f"method={generation_config.method} "
        f"generated={generation_summary['successful_samples']}/{generation_summary['total_samples']} "
        f"retrieved={retrieval_metrics['successful_samples']}/{retrieval_metrics['total_samples']} "
        f"R@1={retrieval_metrics['recall_at_1']:.4f} "
        f"R@3={retrieval_metrics['recall_at_3']:.4f} "
        f"R@5={retrieval_metrics['recall_at_5']:.4f} "
        f"R@10={retrieval_metrics['recall_at_10']:.4f} "
        f"query_output={generation_config.output_path} "
        f"result_output={retrieval_config.output_path}"
    )
    return 0


def _retry_until_success(args: argparse.Namespace) -> int:
    """Retry only retrieval errors, persisting merged results after every round."""
    retry_args = argparse.Namespace(**vars(args))
    retry_args.stage = "retrieve"
    if args.stage == "all":
        generation_args = argparse.Namespace(**vars(args))
        generation_args.input = args.query_input if args.query_input is not None else args.input
        generation_args.output = args.query_output
        generation_args.concurrency = args.query_concurrency if args.query_concurrency is not None else args.concurrency
        generation = resolve_query_generation_config(generation_args)
        retry_args.input = generation.output_path
        retry_args.output = args.retrieval_output if args.retrieval_output is not None else args.output
        retry_args.concurrency = args.retrieval_concurrency if args.retrieval_concurrency is not None else args.concurrency
    config = resolve_retrieval_config(retry_args)
    retry_args.retry_errors = config.output_path
    while True:
        artifact = _load_json(config.output_path, "retrieval result")
        pending = sum(record.get("retrieval_status") in ("failed", "partial_success")
                      or bool(record.get("retrieval_error") and record.get("retrieval_status") != "skipped")
                      for record in artifact["records"])
        if not pending:
            print("No retrieval errors remain.", flush=True)
            return 0
        print(f"{pending} samples have retrieval errors; retrying in {args.internal_time:g} seconds.", flush=True)
        time.sleep(args.internal_time)
        _run_retrieve(retry_args)



def main(argv: Sequence[str] | None = None, *, forced_stage: str | None = None) -> int:
    args = parse_args(argv, forced_stage=forced_stage)
    try:
        if args.stage == "metrics":
            return _run_metrics(args)
        if args.stage == "generate":
            return _run_generate(args)
        result = _run_retrieve(args) if args.stage == "retrieve" else _run_all(args)
        if result or args.internal_time is None:
            return result
        return _retry_until_success(args)
    except (ValueError, RuntimeError) as exc:
        print(f"{args.stage.capitalize()} stage failed to start or save results: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
