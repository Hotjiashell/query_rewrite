"""Generate and retrieve twice, with one joint selection and rewrite in round two."""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import evaluate as base
from gen_query import (
    _call_model,
    build_openai_client,
    create_query_generator,
    extract_queries,
    load_prompt_template,
)
from model_request import MODEL_TYPES


PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
TWO_ROUND_ARTIFACT_TYPE = "two_round_retrieval_evaluation"
DEFAULT_FIRST_PROMPTS = {
    "single": PROMPT_DIR / "two_round_query_single.txt",
    "multi": PROMPT_DIR / "two_round_query_multi.txt",
}
DEFAULT_SECOND_PROMPTS = {
    "single": PROMPT_DIR / "two_round_selection.txt",
    "multi": PROMPT_DIR / "two_round_selection_multi.txt",
}
CASE_FIELDS = ("rank", "case_id", "case_title", "score")
PROMPT_MARKERS = re.compile(r"\{(?:dialogue|candidates|first_round_queries)\}")
METADATA_FIELDS = ("sample_index", "call_sno", "expected_case_id", "chat_content")


def retrieve_queries(queries, retriever):
    """Keep each response trace tied to its query, including failed requests."""
    results = []
    for query in dict.fromkeys(queries):
        result = {"query": query, "status": "success", "error": None, "cases": []}
        try:
            response = retriever.retrieve(query)
            trace = base.extract_retrieval_trace(response)
            raw_cases = {
                int(match.group(1)): value
                for key, value in response["retrieval_result"].items()
                if (match := base.TOP_KEY_PATTERN.fullmatch(str(key))) and isinstance(value, dict)
            }
            result["cases"] = [
                {**asdict(case), "content": raw_cases[case.rank].get("content", "")}
                for case in trace
            ]
        except Exception as exc:
            result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        results.append(result)
    return results


def fuse_results(traces, fusion_method, top_k):
    cases = [
        [base.RetrievedCase(**{key: case.get(key) for key in CASE_FIELDS}) for case in trace]
        for trace in traces
    ]
    return [asdict(case) for case in base.FUSION_METHODS[fusion_method](cases, top_k)]


def retrieval_details(queries, retriever):
    results = retrieve_queries(queries, retriever)
    traces = [item["cases"] for item in results if item["status"] == "success"]
    errors = [f'{item["query"]!r}: {item["error"]}' for item in results if item["error"]]
    if traces:
        status = "partial_success" if errors else "success"
    else:
        status = "failed" if results else "skipped"
    return {
        "retrieval_status": status,
        "retrieval_error": "\n".join(errors) or None,
        "per_query_results": results,
        "per_query_traces": traces,
    }


def ranked_record(record, trace, successful, error):
    match = next((case for case in trace if case["case_id"] == record["expected_case_id"]), None)
    return {
        **record,
        "retrieval_trace": trace,
        "matched_rank": match["rank"] if match else None,
        "gt_case_title": match["case_title"] if match else None,
        "status": "success" if successful else "failed",
        "error": error,
    }


def first_retrieval(query, *, retriever, fusion_method, top_k):
    record = asdict(query)
    record["query_status"] = record.pop("status")
    record["query_error"] = record.pop("error")
    queries = (query.queries or [query.query]) if query.status == "success" else []
    details = retrieval_details(queries, retriever)
    traces = details["per_query_traces"]
    # Match evaluate.py's standalone ranking, including the raw ranks for a single query.
    trace = fuse_results(traces, fusion_method, top_k) if len(queries) > 1 else next(iter(traces), [])
    union_rank = min(
        (case["rank"] for items in traces for case in items if case["case_id"] == query.expected_case_id),
        default=None,
    )
    return ranked_record(
        {**record, **details, "union_matched_rank": union_rank},
        trace,
        bool(traces),
        query.error or (details["retrieval_error"] if not traces else None),
    )


def numbered_candidates(record):
    traces = record.get("per_query_traces") or [record.get("retrieval_trace", [])]
    cases = {}
    for trace in traces:
        for case in trace:
            case_id = str(case["case_id"])
            if case_id not in cases:
                cases[case_id] = {
                    "number": len(cases) + 1,
                    "case_id": case_id,
                    "case_title": case.get("case_title") or "",
                    "content": case.get("content") or "",
                }
            else:
                for field in ("case_title", "content"):
                    if not cases[case_id][field] and case.get(field):
                        cases[case_id][field] = case[field]
    return list(cases.values())


def parse_second_response(response, candidate_count, mode):
    if not isinstance(response, str):
        raise ValueError("second-round model returned no text")
    try:
        payload = json.loads(response)
    except json.JSONDecodeError:
        fenced = re.search(r"```json\b\s*(.*?)```", response, re.IGNORECASE | re.DOTALL)
        if fenced is None:
            fenced = re.fullmatch(r"\s*```\s*(.*?)```\s*", response, re.DOTALL)
        if fenced is None:
            raise
        payload = json.loads(fenced.group(1))
    numbers = payload.get("selected_numbers") if isinstance(payload, dict) else None
    if not isinstance(numbers, list) or any(
        type(number) is not int or not 1 <= number <= candidate_count for number in numbers
    ):
        raise ValueError("selected_numbers must contain valid candidate numbers")
    if len(numbers) != len(set(numbers)):
        raise ValueError("selected_numbers contains duplicates")
    raw_query = payload.get("query")
    if mode == "single" and not isinstance(raw_query, str):
        raise ValueError("single mode requires a query string")
    if mode == "multi" and not isinstance(raw_query, list):
        raise ValueError("multi mode requires a query array")
    return numbers, extract_queries(json.dumps(payload, ensure_ascii=False))


def select_and_rewrite(first, *, llm, client, template, mode):
    record = {
        **{key: first.get(key) for key in METADATA_FIELDS},
        "candidate_cases": numbered_candidates(first),
        "selected_numbers": [],
        "selected_cases": [],
        "query": None,
        "queries": [],
        "model_response": None,
        "query_status": "failed",
        "query_error": None,
    }
    if not record["chat_content"]:
        record["query_error"] = "missing chat_content; provide the original dataset with --input"
        return record
    first_queries = first.get("queries") or [first.get("query")]
    fields = {
        "{dialogue}": record["chat_content"],
        "{first_round_queries}": "\n".join(
            query for query in first_queries if isinstance(query, str) and query.strip()
        ),
        "{candidates}": "\n".join(
            f'{case["number"]}. {" ".join(case["case_title"].split())}'
            for case in record["candidate_cases"]
        ),
    }
    prompt = PROMPT_MARKERS.sub(lambda match: fields[match.group()], template)
    record["model_prompt"] = prompt
    try:
        response = _call_model(client, llm.model_name, prompt, llm.temperature, llm.model_type)
    except Exception as exc:
        record["query_error"] = f"{type(exc).__name__}: {exc}"
        return record
    record["model_response"] = response
    try:
        numbers, queries = parse_second_response(response, len(record["candidate_cases"]), mode)
    except Exception as exc:
        record["query_error"] = f"{type(exc).__name__}: {exc}"
        record["query_error_stage"] = "parse"
        return record
    record.update(
        selected_numbers=numbers,
        selected_cases=[record["candidate_cases"][number - 1] for number in numbers],
        query=queries[0],
        queries=queries,
        query_status="success",
    )
    return record


def fuse_final_cases(selected, traces, excluded_ids, fusion_method, top_k):
    blocked_ids = {case["case_id"] for case in selected} | excluded_ids
    traces = [
        [case for case in trace if case["case_id"] not in blocked_ids]
        for trace in traces
    ]
    selected_trace = [
        {**case, "source": "round1_selected"}
        for case in selected
    ]
    remaining = top_k - len(selected_trace)
    new_trace = fuse_results(traces, fusion_method, remaining) if remaining else []
    trace = selected_trace + [{**case, "source": "round2_retrieval"} for case in new_trace]
    return [{**case, "rank": rank} for rank, case in enumerate(trace, 1)]


def second_retrieval(record, *, retriever, fusion_method, top_k):
    details = retrieval_details(record["queries"], retriever)
    traces = details["per_query_traces"]
    selected = record["selected_cases"][:top_k]
    selected_numbers = set(record["selected_numbers"])
    excluded_case_ids = [
        case["case_id"] for case in record["candidate_cases"]
        if record["query_status"] == "success" and case["number"] not in selected_numbers
    ]
    successful = bool(selected or traces)
    error = record["query_error"] or (details["retrieval_error"] if not traces else None)
    trace = fuse_final_cases(selected, traces, set(), fusion_method, top_k)
    after_exclusion = ranked_record(
        {"expected_case_id": record["expected_case_id"]},
        fuse_final_cases(selected, traces, set(excluded_case_ids), fusion_method, top_k)
        if excluded_case_ids else trace,
        successful,
        error,
    )
    return ranked_record(
        {
            **{key: record[key] for key in (*METADATA_FIELDS, "query", "queries", "query_status",
                                           "query_error", "selected_numbers", "selected_cases")},
            **details,
            "excluded_case_ids": excluded_case_ids,
            "after_exclusion": after_exclusion,
        },
        trace,
        successful,
        error,
    )


def load_first_result(path, input_path):
    artifact = base._load_json(path, "first-round retrieval result")
    if not isinstance(artifact, dict) or artifact.get("artifact_type") != base.RETRIEVAL_ARTIFACT_TYPE:
        raise ValueError("--first-result requires a retrieval_evaluation artifact from evaluate.py or this script")
    records = artifact.get("records")
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        raise ValueError("first-round result must contain a records array of objects")
    if input_path:
        samples = {sample.index: sample for sample in base.load_dialogue_samples(input_path)}
        for record in records:
            sample = samples.get(record.get("sample_index"))
            if (
                not sample
                or sample.expected_case_id != record.get("expected_case_id")
                or sample.call_sno != record.get("call_sno")
                or (record.get("chat_content") and record["chat_content"] != sample.dialogue)
            ):
                raise ValueError(f"--input differs from the first-round result at sample {record.get('sample_index')}")
            if not record.get("chat_content"):
                record["chat_content"] = sample.dialogue
    return artifact


def run_batch(stage, worker, records, concurrency):
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = []
        successful = 0
        for result in pool.map(worker, records):
            results.append(result)
            successful += result.get("status", result.get("query_status")) == "success"
            if stage == "round2_selection" and result["query_error"]:
                error = result["query_error"]
                if result.get("query_error_stage") == "parse":
                    error += f"\n[{stage}] model_response={result['model_response']!r}"
                print(
                    f"\n[{stage}] sample_index={result['sample_index']} "
                    f"call_sno={result['call_sno']!r}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
            base._print_progress(stage, len(results), len(records), successful, len(results) - successful)
    return results


def recall_metrics(records, top_k):
    metrics = base.calculate_metrics(records)
    hits = sum(
        record["status"] == "success"
        and type(record.get("matched_rank")) is int
        and 1 <= record["matched_rank"] <= top_k
        for record in records
    )
    metrics[f"hits_at_{top_k}"] = hits
    metrics[f"recall_at_{top_k}"] = hits / len(records) if records else 0.0
    return metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json", help="Existing evaluate.py configuration")
    parser.add_argument("--input", help="Dialogue dataset, or original dialogue data when reusing results")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--first-result", help="Reuse an existing retrieval_evaluation JSON file")
    parser.add_argument("--first-only", action="store_true", help="Save only the first-round artifacts and recall")
    parser.add_argument("--first-mode", choices=("single", "multi"), default="single")
    parser.add_argument("--second-mode", choices=("single", "multi"), default="single")
    parser.add_argument("--first-prompt-file", type=Path,
                        help="Complete template containing {dialogue}; defaults to a file for --first-mode")
    parser.add_argument("--second-prompt-file", type=Path,
                        help="Template with {dialogue}, {candidates}, and optional {first_round_queries}")
    parser.add_argument("--concurrency", type=int, help="Override both query generation and retrieval concurrency")
    parser.add_argument("--retrieval-url")
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--fusion-method", choices=base.FUSION_METHODS)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--base-url")
    parser.add_argument("--model-type", choices=MODEL_TYPES)
    parser.add_argument("--model")
    parser.add_argument("--api-key")
    parser.add_argument("--temperature", type=float)
    return parser.parse_args(argv)


def run(args):
    config = base.load_config_file(args.config)
    retrieval = base._config_section(config, "retrieval")
    generation = base._config_section(config, "query_generation")
    configured = base._first_defined
    query_concurrency = base._integer_setting(
        "query_generation.concurrency", configured(args.concurrency, generation.get("concurrency"), 1)
    )
    retrieval_concurrency = base._integer_setting(
        "retrieval.concurrency", configured(args.concurrency, retrieval.get("concurrency"), 1)
    )
    top_k = base._integer_setting("top_k", configured(args.top_k, retrieval.get("top_k"), base.DEFAULT_TOP_K))
    fusion_method = base._fusion_method_setting(
        "fusion_method",
        configured(args.fusion_method, retrieval.get("fusion_method"), base.DEFAULT_FUSION_METHOD)
    )
    url = configured(args.retrieval_url, retrieval.get("url"), base.DEFAULT_RETRIEVAL_URL)
    timeout = base._positive_number_setting("timeout", configured(args.timeout, retrieval.get("timeout"), 30.0))
    retriever = base.SearchRetriever(url, timeout)
    retrieval_settings = {
        "retrieval_url": url, "timeout": timeout, "concurrency": retrieval_concurrency,
        "fusion_method": fusion_method, "top_k": top_k,
    }
    paths = {
        name: args.output_dir / f"{name}.json"
        for name in ("round1_queries", "round1_retrieval", "round2_selection", "round2_retrieval", "final_results")
    }
    input_path = args.input if args.first_result else configured(args.input, generation.get("input_path"))
    first_prompt_file = args.first_prompt_file or DEFAULT_FIRST_PROMPTS[args.first_mode]
    second_prompt_file = args.second_prompt_file or DEFAULT_SECOND_PROMPTS[args.second_mode]
    source_paths = [args.config, input_path, args.first_result, first_prompt_file, second_prompt_file]
    reuse_in_place = bool(
        args.first_result and Path(args.first_result).resolve() == paths["round1_retrieval"].resolve()
    )
    output_names = [] if reuse_in_place else ["round1_retrieval"]
    if not args.first_result:
        output_names.append("round1_queries")
    if not args.first_only:
        output_names.extend(("round2_selection", "round2_retrieval", "final_results"))
    if {paths[name].resolve() for name in output_names} & {
        Path(path).resolve() for path in source_paths if path
    }:
        raise ValueError("output files must not overwrite input files; choose a different --output-dir")
    llm = None
    if not args.first_result or not args.first_only:
        llm = base._resolve_llm_config(args, config)
    if not args.first_only:
        template = load_prompt_template(str(second_prompt_file))
        if "{candidates}" not in template:
            raise ValueError("second-round prompt must contain {candidates}")

    if args.first_result:
        first = load_first_result(args.first_result, input_path)
        first["reused_from"] = args.first_result
    else:
        method = "custom_multi" if args.first_mode == "multi" else "custom"
        generator = create_query_generator(llm, method, prompt_file=str(first_prompt_file))
        queries = base.QueryGenerationRunner(generator).generate(
            base.load_dialogue_samples(base._string_setting("input", input_path)),
            concurrency=query_concurrency, progress=True,
        )
        query_artifact = base.build_query_artifact(
            queries, input_path=input_path, model_name=llm.model_name, model_type=llm.model_type,
            concurrency=query_concurrency, method=method, prompt_file=str(first_prompt_file),
        )
        base.write_json_atomically(query_artifact, paths["round1_queries"])
        worker = partial(first_retrieval, retriever=retriever, fusion_method=fusion_method, top_k=top_k)
        first_records = run_batch("round1_retrieval", worker, queries, retrieval_concurrency)
        first = base.build_retrieval_artifact(
            first_records, input_path=paths["round1_queries"], **retrieval_settings
        )

    first_top_k = first.get("configuration", {}).get("top_k", base.DEFAULT_TOP_K)
    first["metrics"] = recall_metrics(first["records"], first_top_k)
    if not reuse_in_place:
        base.write_json_atomically(first, paths["round1_retrieval"])
    print("Round 1 recall", json.dumps(first["metrics"]), flush=True)
    if args.first_only:
        return

    client = build_openai_client(llm)
    worker = partial(select_and_rewrite, llm=llm, client=client, template=template, mode=args.second_mode)
    selections = run_batch("round2_selection", worker, first["records"], query_concurrency)
    base.write_json_atomically({
        "configuration": {
            "source_result": str(paths["round1_retrieval"]), "mode": args.second_mode,
            "prompt_file": str(second_prompt_file), "model_name": llm.model_name,
            "model_type": llm.model_type, "temperature": llm.temperature, "concurrency": query_concurrency,
        },
        "records": selections,
    }, paths["round2_selection"])
    worker = partial(second_retrieval, retriever=retriever, fusion_method=fusion_method, top_k=top_k)
    results = run_batch("round2_retrieval", worker, selections, retrieval_concurrency)
    base.write_json_atomically({
        "configuration": retrieval_settings,
        "records": [
            {key: value for key, value in record.items()
             if key not in ("retrieval_trace", "matched_rank", "gt_case_title", "after_exclusion")}
            for record in results
        ],
    }, paths["round2_retrieval"])
    final_metrics = recall_metrics(results, top_k)
    after_exclusion_metrics = recall_metrics([record["after_exclusion"] for record in results], top_k)
    base.write_json_atomically({
        "schema_version": 1,
        "artifact_type": TWO_ROUND_ARTIFACT_TYPE,
        "configuration": {
            **retrieval_settings,
            "first_round_top_k": first_top_k,
            "first_round_result": str(paths["round1_retrieval"]),
            "second_round_selection": str(paths["round2_selection"]),
            "second_round_retrieval": str(paths["round2_retrieval"]),
        },
        "first_round_metrics": first["metrics"],
        "before_exclusion_metrics": final_metrics,
        "after_exclusion_metrics": after_exclusion_metrics,
        "final_metrics": final_metrics,
        "records": [
            {
                **{key: value for key, value in record.items() if key != "per_query_results"},
                "per_query_traces": [
                    [{key: case[key] for key in CASE_FIELDS} for case in trace]
                    for trace in record["per_query_traces"]
                ],
                "first_round_query": first_record.get("query"),
                "first_round_queries": first_record.get("queries"),
                "first_round_matched_rank": first_record.get("matched_rank"),
            }
            for first_record, record in zip(first["records"], results, strict=True)
        ],
    }, paths["final_results"])
    print("Final recall (before exclusion)", json.dumps(final_metrics), flush=True)
    print("After exclusion recall", json.dumps(after_exclusion_metrics), flush=True)


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except (ValueError, RuntimeError) as exc:
        print(f"Two-round evaluation failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
