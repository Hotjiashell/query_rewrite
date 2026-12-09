"""Measure a two-round evaluation whose second round only selects first-round cases."""

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import evaluate as base
from evaluate_two_rounds import (
    DEFAULT_FIRST_PROMPTS,
    ROUND1_LATENCY_FIELDS,
    first_retrieval,
    load_first_result,
    parse_selection_response,
    print_selection_error,
    run_first_with_latency,
    select_candidates,
)
from gen_query import build_openai_client, create_query_generator, load_prompt_template
from model_request import MODEL_TYPES


def parse_selection_only(response, candidate_count):
    _, numbers = parse_selection_response(response, candidate_count)
    return numbers, {}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--input", help="Dialogue dataset, or original data for a reused result")
    parser.add_argument("--first-result", help="Reuse a saved round1_retrieval.json")
    parser.add_argument("--first-mode", choices=("single", "multi"), default="single")
    parser.add_argument("--first-prompt-file", type=Path)
    parser.add_argument("--second-prompt-file", type=Path, required=True,
                        help="Selection-only template with {dialogue} and {candidates}")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--retrieval-url")
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--fusion-method", choices=base.FUSION_METHODS)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--base-url")
    parser.add_argument("--model-type", choices=MODEL_TYPES)
    parser.add_argument("--model")
    parser.add_argument("--api-key")
    parser.add_argument("--temperature", type=float)
    base.add_test_num_argument(parser)
    return parser.parse_args(argv)


def run(args):
    config = base.load_config_file(args.config)
    template = load_prompt_template(str(args.second_prompt_file))
    if "{candidates}" not in template:
        raise ValueError("second-round prompt must contain {candidates}")
    llm = base._resolve_llm_config(args, config)
    output_path = args.output_dir / "round2_selection_only.json"
    configuration = {
        "model_name": llm.model_name,
        "model_type": llm.model_type,
        "temperature": llm.temperature,
        "second_prompt_file": str(args.second_prompt_file),
        "sample_concurrency": 1,
    }
    input_path = args.input
    first_prompt = None
    runner = None
    retrieve_first = None
    if args.first_result:
        inputs = load_first_result(args.first_result, input_path, args.test_num)["records"]
        configuration["first_round_result"] = args.first_result
    else:
        generation = base._config_section(config, "query_generation")
        retrieval = base._config_section(config, "retrieval")
        input_path = base._string_setting("input", base._first_defined(input_path, generation.get("input_path")))
        inputs = base.load_dialogue_samples(input_path)[:args.test_num or None]
        first_prompt = args.first_prompt_file or DEFAULT_FIRST_PROMPTS[args.first_mode]
        method = "custom_multi" if args.first_mode == "multi" else "custom"
        runner = base.QueryGenerationRunner(create_query_generator(llm, method, prompt_file=str(first_prompt)))
        top_k = base._integer_setting(
            "top_k", base._first_defined(args.top_k, retrieval.get("top_k"), base.DEFAULT_TOP_K)
        )
        fusion_method = base._fusion_method_setting(
            "fusion_method",
            base._first_defined(args.fusion_method, retrieval.get("fusion_method"), base.DEFAULT_FUSION_METHOD),
        )
        url = base._first_defined(args.retrieval_url, retrieval.get("url"), base.DEFAULT_RETRIEVAL_URL)
        timeout = base._positive_number_setting(
            "timeout", base._first_defined(args.timeout, retrieval.get("timeout"), 30.0)
        )
        retrieve_first = partial(first_retrieval, retriever=base.SearchRetriever(url, timeout),
                                 fusion_method=fusion_method, top_k=top_k, parallel_queries=True)
        configuration.update(first_mode=args.first_mode, first_prompt_file=str(first_prompt),
                             retrieval_url=url, timeout=timeout, top_k=top_k, fusion_method=fusion_method)
    configuration["input"] = input_path
    source_paths = (args.config, input_path, args.first_result, first_prompt, args.second_prompt_file)
    if output_path.resolve() in {Path(path).resolve() for path in source_paths if path}:
        raise ValueError("output file must not overwrite an input file; choose a different --output-dir")

    client = build_openai_client(llm)
    records = []
    successful = 0
    for position, item in enumerate(inputs, start=1):
        started = time.perf_counter()
        first = item
        if runner is not None:
            _, first = run_first_with_latency(item, runner, retrieve_first)
        selection_started = time.perf_counter()
        record = select_candidates(first, llm=llm, client=client, template=template, parse_response=parse_selection_only)
        finished = time.perf_counter()
        attempted = record.get("round2_model_request_time_sec") is not None
        record["round2_selection_time_sec"] = finished - selection_started if attempted else None
        if runner is not None:
            record.update({field: first[field] for field in ROUND1_LATENCY_FIELDS})
            record["time_to_round2_selection_sec"] = finished - started if attempted else None
        records.append(record)
        successful += record["query_status"] == "success"
        print_selection_error(record)
        base._print_progress("round2_selection", position, len(inputs), successful, position - successful)

    latency_fields = ("round2_model_request_time_sec", "round2_selection_time_sec")
    if runner is not None:
        latency_fields = (*ROUND1_LATENCY_FIELDS, *latency_fields, "time_to_round2_selection_sec")
    latency = base.summarize_latency(records, *latency_fields)
    base.write_json_atomically({"configuration": configuration, "latency": latency, "records": records}, output_path)
    print(json.dumps(latency, indent=2), flush=True)
    print(f"Saved {output_path}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except (ValueError, RuntimeError) as exc:
        print(f"Selection-only evaluation failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
