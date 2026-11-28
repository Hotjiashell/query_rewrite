"""Parallel, checkpointed badcase -> query augmentation knowledge pipeline."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import glob
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
import unicodedata

if __package__:
    from .clustering import validate_partition, fuse
    from .embedding import precluster
else:
    from clustering import validate_partition, fuse
    from embedding import precluster

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if not __package__:
    sys.path.insert(0, str(ROOT))


from model_request import DEFAULT_MODEL_TYPE, MODEL_TYPES, non_thinking_request, validate_model_type


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    """Atomic replacement, including checkpoints written by independent workers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".writing-", delete=False) as f:
        temporary = Path(f.name)
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
    temporary.replace(path)


def load_prompts(path):
    """Read editable Markdown sections without formatting literal JSON braces."""
    content = Path(path).read_text(encoding="utf-8")
    sections = re.split(r"^## (keywords|describe|merge|filter|extract|feedback_review|feedback_revise|research)\s*$", content, flags=re.M)
    templates = {}
    for stage, body in zip(sections[1::2], sections[2::2]):
        if stage in templates:
            raise ValueError(f"提示词阶段重复：{stage}")
        if body.count("{input}") != 1:
            raise ValueError(f"提示词 {stage} 必须包含且仅包含一个 {{input}} 占位符")
        templates[stage] = body.strip()
    missing = {"keywords", "describe", "merge", "filter", "extract"} - templates.keys()
    if missing:
        raise ValueError(f"提示词文件缺少阶段：{', '.join(sorted(missing))}")
    return templates


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def canonical(value):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value)).strip().casefold()


def text(value):
    return value.strip() if isinstance(value, str) else ""


def diverse(records, limit):
    """Round robin over GT cases; deterministic and never more than limit."""
    buckets = {}
    for row in records:
        buckets.setdefault(row["expected_case_id"], []).append(row)
    result = []
    for i in range(max((len(v) for v in buckets.values()), default=0)):
        for bucket in buckets.values():
            if i < len(bucket):
                result.append(bucket[i])
                if len(result) == limit:
                    return result
    return result


def load_records(paths, cases=None, dialogues=None):
    records, issues, seen = [], [], {}
    for path in paths:
        try:
            payload = read_json(path)
            if not isinstance(payload, dict) or payload.get("artifact_type") != "badcase_report" or not isinstance(payload.get("records"), list):
                raise ValueError("需要 collect_badcases.py 生成的 badcase_report / records")
        except (OSError, ValueError) as exc:
            issues.append({"source": str(path), "error": str(exc)})
            continue
        for index, raw in enumerate(payload["records"]):
            source = {"file": str(path), "record_index": index}
            try:
                if not isinstance(raw, dict):
                    raise ValueError("记录必须是对象")
                case_id = str(raw.get("expected_case_id") or "").strip()
                dialogue = text(raw.get("chat_content"))
                if not dialogue and dialogues:
                    dialogue = dialogues.get(str(raw.get("call_sno")), "")
                title = text(raw.get("gt_case_title"))
                if not title and cases:
                    entry = cases.get(case_id, {})
                    title = text(entry.get("case_name")) if isinstance(entry, dict) else ""
                entry = cases.get(case_id, {}) if isinstance(cases, dict) else {}
                content = text(entry.get("text")) if isinstance(entry, dict) else ""
                content = content or text(raw.get("gt_case_content"))
                if not content:
                    raise ValueError("缺少 GT 案例正文，请配置 cases 文件（case_id -> {case_name, text}）")
                if not case_id or not dialogue or not title:
                    raise ValueError("缺少 GT ID、对话或 GT 标题；可用 --cases / --dialogues 补齐")
                queries = list(dict.fromkeys([text(raw.get("query"))] + [text(q) for q in (raw.get("queries") or []) if isinstance(q, str)]))
                queries = [q for q in queries if q]
                # Same dialogue from multiple evaluation runs is counted once;
                # all queries and provenance remain available.
                key = digest([case_id, dialogue])
                if key in seen:
                    old = seen[key]
                    old["sources"].append(source)
                    old["queries"] = list(dict.fromkeys(old["queries"] + queries))
                    continue
                row = {"id": key, "call_sno": raw.get("call_sno"), "expected_case_id": case_id,
                       "gt_case_title": title, "gt_case_content": content, "chat_content": dialogue, "queries": queries, "sources": [source]}
                seen[key] = row
                records.append(row)
            except (ValueError, TypeError) as exc:
                issues.append({**source, "error": str(exc)})
    return records, issues


def validate(stage, obj):
    if not isinstance(obj, dict):
        raise ValueError("模型必须输出 JSON 对象")
    if stage == "research":
        if obj.get("action") == "search":
            if not text(obj.get("query")):
                raise ValueError("research search 需要 query")
        elif obj.get("action") == "summarize":
            if not text(obj.get("desc")) or not isinstance(obj.get("relations"), list):
                raise ValueError("research summarize 需要 desc 和 relations")
            for r in obj['relations']:
                if not isinstance(r, dict) or any(not text(r.get(k)) for k in ('source', 'target', 'description')):
                    raise ValueError("关联需要 source/target/description")
        else:
            raise ValueError("research action 必须为 search/summarize")
    elif stage == "feedback_query":
        queries = obj.get("queries")
        if not isinstance(queries, list) or not 1 <= len(queries) <= 3 or any(not text(q) for q in queries):
            raise ValueError("queries 需要1～3条非空字符串")
    elif stage == "feedback_review":
        if type(obj.get("approved")) is not bool or not text(obj.get("reason")):
            raise ValueError("评审需要 approved 布尔值和非空 reason")
    elif stage == "keywords":
        items = obj.get("keywords")
        if isinstance(items, str):
            if not text(obj.get("reason")):
                raise ValueError("关键词需要非空 reason")
            return {"keywords": [{"keyword": items.strip(), "reason": obj["reason"]}] if items.strip() else []}
        if not isinstance(items, list):
            raise ValueError("keywords 必须为数组")
        if len(items) > 1:
            raise ValueError("每个 GT 案例最多抽取一个关键词")
        for item in items:
            if not isinstance(item, dict) or not text(item.get("keyword")) or not text(item.get("reason")):
                raise ValueError("每个关键词必须包含非空 keyword / reason")
    elif stage == "describe":
        if not text(obj.get("desc")):
            raise ValueError("描述解释需要非空 desc")
    elif stage == "merge":
        if not isinstance(obj.get("groups"), list):
            raise ValueError("融合结果需要 groups 数组")
    elif stage == "filter":
        if type(obj.get("covered")) is not bool or not text(obj.get("reason")):
            raise ValueError("过滤结果需要 covered 布尔值及 reason")
        if obj["covered"] and not text(obj.get("matched_knowledge")):
            raise ValueError("已覆盖必须引用 matched_knowledge")
    else:
        for name in ("knowledge",):
            if not text(obj.get(name)):
                raise ValueError(f"抽取缺少非空字符串 {name}")
        if "reason" in obj and not text(obj["reason"]):
            raise ValueError("抽取 reason 如提供必须为非空字符串")
    return obj


def parse_result(stage, raw, data):
    """Stages permitting analysis use the last fenced JSON as the final answer."""
    if stage in ("keywords", "merge", "extract", "feedback_query", "feedback_review", "feedback_revise", "research"):
        blocks = re.findall(r"```(?:json)?[ \t]*\r?\n(.*?)```", raw, flags=re.I | re.S)
        content = blocks[-1].strip() if blocks else raw.strip()
    else:
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    if stage == "feedback_query":
        from gen_query import extract_queries
        return validate(stage, {"queries": extract_queries(raw)})
    result = validate(stage, json.loads(content))
    if stage == "research":
        if result['action'] == 'search' and not data['can_search']:
            raise ValueError('调研预算耗尽，必须 summarize')
        known = {canonical(w) for w in data['known_keywords']}
        for r in result.get('relations', []):
            if canonical(r['source']) != canonical(data['keyword']) or canonical(r['target']) not in known or canonical(r['source']) == canonical(r['target']):
                raise ValueError('关联 source 须为当前词，target 须为其他已抽取关键词')
    if stage == "merge":
        validate_partition(result, data["keywords"])
    return result


def model_input(stage, data):
    """Whitelist semantic fields at the model boundary; retain metadata locally."""
    def example(row):
        return {name: row[name] for name in ("chat_content", "gt_case_title", "queries")}

    if stage == "research":
        return {'keyword': data['keyword'], 'known_keywords': data['known_keywords'],
                'cases': [{k: c[k] for k in ('title', 'content')} for c in data['cases']],
                'previous_queries': data['previous_queries'], 'can_search': data['can_search']}
    if stage.startswith("feedback_"):
        fields = {
            "feedback_query": ("knowledge", "chat_content"),
            "feedback_review": ("knowledge", "examples"),
            "feedback_revise": ("keyword", "desc", "relations", "relation_members", "knowledge", "existing_knowledge", "examples", "review", "retrieval_failures"),
        }[stage]
        payload = {k: data[k] for k in fields if k in data}
        for name in ("examples", "retrieval_failures"):
            if name in payload:
                allowed = ("chat_content", "gt_case_title")
                if stage == "feedback_revise":
                    allowed += ("queries",)
                if name == "retrieval_failures":
                    allowed += ("queries", "retrieved_titles")
                payload[name] = [{k: r[k] for k in allowed if k in r} for r in payload[name]]
        return payload
    if stage == "keywords":
        return {"gt_case_title": data.get("gt_case_title", ""),
                "records": [{name: row[name] for name in ("chat_content", "queries")}
                            for row in data.get("records", [])]}
    if stage == "describe":
        return {name: data[name] for name in ("gt_case_title", "gt_case_content", "keyword")}
    if stage == "merge":
        return {"keywords": data["keywords"]}
    if stage == "filter":
        payload = {name: data[name] for name in ("keyword", "desc", "existing_knowledge", "aliases", "concepts", "relations", "relation_members") if name in data}
        if data.get("desc"):
            payload["keyword"] = data["keyword"] + "：" + data["desc"]
        return payload
    if stage == "extract":
        return {**{name: data[name] for name in ("keyword", "desc", "aliases", "concepts", "relations", "relation_members") if name in data},
                "examples": [example(row) for row in data["examples"]]}
    raise ValueError(f"未知模型阶段：{stage}")


class Model:
    def __init__(self, args, llm):
        from openai import OpenAI
        self.args = args
        self.templates = load_prompts(args.prompts_file)
        if getattr(args, "feedback", {}).get("enabled"):
            missing = {"feedback_review", "feedback_revise"} - self.templates.keys()
            if missing:
                raise ValueError(f"提示词文件缺少反馈阶段：{', '.join(sorted(missing))}")
        if getattr(args, 'research', {}).get('enabled') and 'research' not in self.templates:
            raise ValueError('提示词文件缺少 research 阶段')
        self.model = llm["model_name"]
        model_type = llm.get("model_type", DEFAULT_MODEL_TYPE)
        validate_model_type(model_type)
        self.client = OpenAI(base_url=llm["base_url"], api_key=llm["api_key"],
                             timeout=args.timeout, max_retries=0)
        self.identity = {k: llm[k] for k in ("base_url", "model_name", "temperature")}
        if model_type != DEFAULT_MODEL_TYPE:
            self.identity["model_type"] = model_type

    def task(self, stage, data):
        data = model_input(stage, data)
        templates = self.templates
        if stage == "feedback_query":
            # Bind both placeholders in one pass so user data cannot become template syntax.
            prompt = re.sub(r"\{(knowledge|dialogue)\}",
                            lambda m: data['knowledge'] if m[1] == 'knowledge' else data['chat_content'],
                            self.feedback_query_template)
        else:
            prompt = templates[stage].replace("{input}", json.dumps(data, ensure_ascii=False))
        request = non_thinking_request(prompt, self.identity.get("model_type", DEFAULT_MODEL_TYPE))
        prompt = request["messages"][0]["content"]
        key = digest([stage, prompt, self.identity, self.args.max_tokens])
        path = Path(self.args.output_dir) / "calls" / stage / f"{key}.json"
        if self.args.resume and path.exists():
            try:
                cached = read_json(path)
                if cached["status"] == "success":
                    cached["result"] = validate(stage, cached["result"])
                    if stage == 'research':
                        # Recheck budget and entity constraints on cached responses as well.
                        parse_result(stage, json.dumps(cached['result'], ensure_ascii=False), data)
                    if stage == "merge":
                        validate_partition(cached["result"], data["keywords"])
                    return {**cached, "cached": True}
            except (OSError, ValueError, KeyError, TypeError):
                pass
        trace = {"stage": stage, "key": key, "prompt": prompt, "input": data,
                 "configuration": self.identity, "attempts": [], "status": "failed"}
        for attempt in range(self.args.retries + 1):
            raw = None
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.identity["temperature"], max_tokens=self.args.max_tokens,
                    **request)
                raw = response.choices[0].message.content
                if response.choices[0].finish_reason == "length":
                    raise ValueError("模型输出被截断，调大 --max-tokens")
                if not isinstance(raw, str):
                    raise ValueError("模型返回空内容")
                result = parse_result(stage, raw, data)
                trace["result"] = result
                trace["status"] = "success"
                trace["attempts"].append({"response": raw})
                save(path, trace)
                return trace
            except Exception as exc:
                # Never retain exception messages that may include credentials/HTTP bodies.
                trace["attempts"].append({"response": raw, "error_type": type(exc).__name__,
                                          "error": str(exc) if isinstance(exc, ValueError) else "模型调用失败"})
                save(path, trace)
                if attempt < self.args.retries:
                    time.sleep(min(20, 2 ** attempt) + random.random())
        return trace


def parallel(stage, tasks, model, concurrency, output):
    results = [None] * len(tasks)
    failed = cached = completed = 0
    print(f"[{stage}] 0/{len(tasks)}", file=sys.stderr, flush=True)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(model.task, stage, task): i for i, task in enumerate(tasks)}
        for future in as_completed(futures):
            i = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"status": "failed", "error_type": type(exc).__name__, "input": tasks[i]}
            results[i] = result
            completed += 1
            failed += result["status"] != "success"
            cached += bool(result.get("cached"))
            print(f"\r[{stage}] {completed}/{len(tasks)} 成功={completed-failed} 失败={failed} 缓存={cached}",
                  end="\n" if completed == len(tasks) else "", file=sys.stderr, flush=True)
    save(output, results)
    return results


def run(args, llm):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    knowledge = Path(args.knowledge).read_text(encoding="utf-8")
    cases = read_json(args.cases) if args.cases else None
    dialogues = None
    if args.dialogues:
        dialogues = {str(r.get("call_sno")): text(r.get("chat_content")) for r in read_json(args.dialogues) if isinstance(r, dict)}
    paths = sorted({str(Path(p).resolve()) for p in args.badcases})
    records, issues = load_records(paths, cases, dialogues)
    save(out / "01_records.json", records)
    save(out / "input_issues.json", issues)
    if not records:
        raise ValueError("没有有效 badcase，详见 input_issues.json")
    save(out / "existing_knowledge.json", {"source": args.knowledge, "content": knowledge})
    groups = {}
    for row in records:
        groups.setdefault(row["expected_case_id"], []).append(row)
    gt_groups = [{"case_id": k, "count": len(v), "records": v} for k, v in sorted(groups.items())]
    save(out / "02_gt_clusters.json", gt_groups)
    model = Model(args, llm)
    save(out / "prompt_templates.json", model.templates)
    tasks = []
    for group in gt_groups:
        selected = group["records"]
        if len(selected) > args.keyword_batch_size:
            selected = random.Random(digest([group["case_id"], selected])).sample(selected, args.keyword_batch_size)
        tasks.append({"case_id": group["case_id"], "gt_case_title": group["records"][0]["gt_case_title"],
                      "records": selected})
    save(out / "02_keyword_tasks.json", tasks)
    keyword_results = parallel("keywords", tasks, model, args.concurrency, out / "03_keyword_results.json")
    describe_tasks = []
    for task, response in zip(tasks, keyword_results):
        if response["status"] != "success":
            continue
        for item in response["result"]["keywords"]:
            row = groups[task["case_id"]][0]
            describe_tasks.append({"case_id": task["case_id"], "keyword": item["keyword"],
                                   "reason": item["reason"], "gt_case_title": row["gt_case_title"],
                                   "gt_case_content": row["gt_case_content"]})
    save(out / "03_description_tasks.json", describe_tasks)
    research_results = {}
    research_config = getattr(args, 'research', {})
    if research_config.get('enabled'):
        if __package__:
            from .research import enrich
        else:
            from research import enrich
        if __package__:
            from .embedding import embed_texts
        else:
            from embedding import embed_texts
        from threading import Lock
        embedding_lock = Lock()
        def research_embed(texts):
            # Batch concurrency is shared across all active research keywords.
            with embedding_lock:
                vectors, failures = embed_texts(texts, args, save, read_json, digest,
                                               namespace='research_embedding')
            if failures or any(t not in vectors for t in texts):
                raise ValueError('research candidate embedding failed')
            return vectors
        research_results = enrich(describe_tasks, groups, model, research_config, canonical, save, out,
                                  embed=research_embed)
    # Research succeeds once per normalized keyword; others use the ordinary GT definition.
    ordinary = [task for task in describe_tasks
                if research_results.get(canonical(task['keyword']), {}).get('status') != 'success']
    ordinary_results = parallel('describe', ordinary, model, args.concurrency, out / '03_ordinary_description_results.json')
    by_task = {id(task): response for task, response in zip(ordinary, ordinary_results)}
    description_results = []
    for task in describe_tasks:
        researched = research_results.get(canonical(task['keyword']))
        if researched and researched['status'] == 'success':
            description_results.append({'status': 'success', 'result': {'desc': researched['result']['desc']},
                                        'description_method': 'research'})
        else:
            description_results.append(by_task[id(task)])
    save(out / '03_description_results.json', description_results)
    relations = [r for response in research_results.values() if response['status'] == 'success'
                 for r in response['result']['relations']]
    save(out / '03_keyword_relations.json', relations)
    clusters = {}
    rejected = []
    for task, response in zip(describe_tasks, description_results):
        if response["status"] != "success":
            continue
        item = {"keyword": task["keyword"], "reason": task["reason"], "desc": response["result"]["desc"]}
        keyword = text(item["keyword"])
        # Model wording may differ from the title; associate the whole GT group.
        matching = groups[task["case_id"]]
        key = canonical(keyword)
        cluster = clusters.setdefault(key, {"keyword": keyword, "records": {}, "descriptions": [], "keyword_evidence": []})
        if item["desc"] not in cluster["descriptions"]:
            cluster["descriptions"].append(item["desc"])
        cluster["keyword_evidence"].append({"case_id": task["case_id"], "desc": item["desc"],
                                            "dialogue_count": len(matching), "reason": item["reason"]})
        for row in matching:
            cluster["records"][row["id"]] = row
    ordered = []
    for key, cluster in clusters.items():
        evidence = cluster["keyword_evidence"]
        max_count = max(item["dialogue_count"] for item in evidence)
        candidates = [item for item in evidence if item["dialogue_count"] == max_count]
        # Stable random tie-breaking avoids changing downstream caches on resume.
        selected = random.Random(digest([key, candidates])).choice(candidates)
        cluster["desc"] = selected["desc"]
        cluster["description_source"] = {"case_id": selected["case_id"], "dialogue_count": max_count}
        cluster["concept"] = cluster["keyword"] + "：" + cluster["desc"]
        cluster["records"] = list(cluster["records"].values())
        cluster["count"] = len(cluster["records"])
        cluster["gt_case_count"] = len({r["expected_case_id"] for r in cluster["records"]})
        cluster["id"] = digest(key)[:16]
        ordered.append(cluster)
    ordered.sort(key=lambda c: (-c["count"], canonical(c["keyword"])))
    save(out / "04_keyword_clusters.json", ordered)
    save(out / "rejected_keywords.json", rejected)
    precluster_config = {"method": "embedding", "similarity_threshold": args.precluster_similarity_threshold}
    args.output_dir = Path(args.output_dir)
    candidate_groups, edges, embedding_failures = precluster(ordered, args, save, read_json, digest)
    save(out / "04_merge_candidates.json", {"configuration": precluster_config, "groups": candidate_groups, "edges": edges})
    merge_tasks = [{"keywords": words} for words in candidate_groups]
    merged_results = parallel("merge", merge_tasks, model, args.concurrency, out / "04_merge_results.json")
    merged = fuse(ordered, merge_tasks, merged_results, digest)
    save(out / "04_merged_keyword_clusters.json", merged)
    if research_config.get('enabled'):
        if __package__:
            from .research import expand
        else:
            from research import expand
        merged = expand(merged, relations, canonical, digest)
        save(out / '04_relation_clusters.json', merged)
    eligible = [c for c in merged if c["count"] > args.min_cluster_size]
    low_frequency = [{**c, "discard_reason": f"count <= min_cluster_size ({args.min_cluster_size}) after merge"}
                     for c in merged if c["count"] <= args.min_cluster_size]
    save(out / "low_frequency_clusters.json", low_frequency)
    save(out / "04_eligible_keyword_clusters.json", eligible)
    print(f"[cluster-size after merge] total={len(merged)} retained={len(eligible)} "
          f"discarded={len(low_frequency)} threshold={args.min_cluster_size}", file=sys.stderr)
    filters = parallel("filter", [{"keyword": c["keyword"], "desc": c["desc"], "aliases": c["aliases"], "concepts": c["concepts"], **{k: c[k] for k in ("relations", "relation_members") if k in c}, "existing_knowledge": knowledge} for c in eligible],
                       model, args.concurrency, out / "05_filter_results.json")
    kept, excluded, unresolved = [], [], []
    for cluster, response in zip(eligible, filters):
        if response["status"] != "success":
            unresolved.append(cluster)
        elif response["result"]["covered"]:
            excluded.append({**cluster, "filter": response["result"]})
        else:
            kept.append(cluster)
    save(out / "06_retained_clusters.json", kept)
    save(out / "covered_clusters.json", excluded)
    save(out / "filter_failed_clusters.json", unresolved)
    extract_tasks = [{"cluster_id": c["id"], "keyword": c["keyword"], "desc": c["desc"], "aliases": c["aliases"], "concepts": c["concepts"],
                      **{k: c[k] for k in ("relations", "relation_members") if k in c}, "examples": diverse(c["records"], args.max_examples)} for c in kept]
    extracted = parallel("extract", extract_tasks, model, args.concurrency, out / "07_extraction_results.json")
    entries = []
    for cluster, task, response in zip(kept, extract_tasks, extracted):
        if response["status"] == "success":
            result = response["result"]
            entries.append({**result, "keyword": cluster["keyword"], "cluster_id": cluster["id"],
                            "desc": cluster["desc"], "concepts": cluster["concepts"], "aliases": cluster["aliases"], "cluster_count": cluster["count"], "gt_case_count": cluster["gt_case_count"],
                            **{k: cluster[k] for k in ("relations", "relation_members") if k in cluster}, "example_ids": [r["id"] for r in task["examples"]]})
    feedback_rejected = feedback_errors = feedback_selected = feedback_skipped = 0
    feedback = getattr(args, "feedback", {})
    if feedback.get("enabled"):
        if __package__:
            from .feedback import refine
        else:
            from feedback import refine
        reviewer = Model(args, args.review_llm)
        query_model = Model(args, args.feedback_query_llm)
        save(out / "feedback_prompt_templates.json", {k: model.templates[k] for k in ("feedback_review", "feedback_revise")})
        save(out / "knowledge_initial.json", entries)
        limit = feedback.get('max_entries', 0)
        feedback_selected = min(limit, len(entries)) if limit else len(entries)
        feedback_skipped = len(entries) - feedback_selected
        entries, feedback_rejected, feedback_errors = refine(
            entries, kept, model, reviewer, feedback, knowledge, save, out, query_model=query_model)
    save(out / "knowledge.json", entries)
    (out / "knowledge.txt").write_text("\n".join(f"{i}. {r['knowledge'].strip()}" for i, r in enumerate(entries, 1)) + "\n", encoding="utf-8")
    failures = sum(r['status'] != 'success' or r.get('candidate_embedding_failed', False)
                   for r in research_results.values()) + feedback_errors + embedding_failures + sum(r["status"] != "success" for r in keyword_results + description_results + merged_results + filters + extracted)
    summary = {"created_at": datetime.now(timezone.utc).isoformat(), "input_files": paths,
               "record_count": len(records), "input_issue_count": len(issues), "gt_cluster_count": len(groups),
               "description_task_count": len(describe_tasks), "keyword_cluster_count": len(ordered), "covered_cluster_count": len(excluded),
               "merge_candidate_group_count": len(merge_tasks), "merged_keyword_cluster_count": len(merged),
               "min_cluster_size": args.min_cluster_size, "low_frequency_cluster_count": len(low_frequency),
               "eligible_keyword_cluster_count": len(eligible),
               "retained_cluster_count": len(kept), "knowledge_count": len(entries),
               "feedback_selected_count": feedback_selected, "feedback_skipped_count": feedback_skipped,
               "failed_model_tasks": failures, "feedback_rejected_count": feedback_rejected, "feedback_enabled": bool(feedback.get("enabled")), "partial": bool(failures or issues or feedback_rejected),
               "concurrency": args.concurrency, "max_examples": args.max_examples,
               "precluster": precluster_config, "failed_embedding_batches": embedding_failures,
               "llm": model.identity}
    save(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"知识条目：{out / 'knowledge.txt'}")
    return 1 if summary["partial"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("badcases", nargs="*", help="一个或多个 collect_badcases.py 输出文件（支持 shell 通配符）")
    parser.add_argument("--feedback-prompt-file", help="反馈验证的 query 提示词模板，含 {knowledge}，可含 {dialogue}")
    parser.add_argument("--feedback-knowledge-file", help="反馈验证时使用的已有知识文本")
    parser.add_argument("--feedback-max-entries", type=int, help="仅对排名前 N 条知识执行反馈验证，0 表示全部")
    parser.add_argument("--knowledge", help="只包含已有知识条目的独立文本文件，可为空")
    parser.add_argument("--prompts-file", help="包含四个阶段提示词的 Markdown 文件")
    parser.add_argument("--cases", help="案例映射 JSON，按 GT ID 读取 case_name 和 text 正文")
    parser.add_argument("--dialogues", help="可选的原始对话 JSON，按 call_sno 补齐对话")
    parser.add_argument("--output-dir")
    parser.add_argument("--config", default=str(HERE / "config.json"), help="配置文件，默认 extract_knowledge/config.json")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--model-type", choices=MODEL_TYPES, help="思考控制方式，未配置时用 qwen3.5，显式指定 default 时沿用服务端设置")
    parser.add_argument("--api-key")
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--retries", type=int, default=None, help="首次失败后的重试次数")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--keyword-batch-size", type=int, default=None)
    parser.add_argument("--precluster-similarity-threshold", type=float)
    parser.add_argument("--min-cluster-size", type=int, help="丢弃去重 badcase 数小于等于此值的关键词簇，默认 1；0 表示不丢弃")
    parser.add_argument("--max-examples", type=int, choices=range(1, 11), default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=None, help="复用相同输入/提示词/模型配置的成功调用，重试失败调用")
    args = parser.parse_args(argv)
    try:
        config = read_json(args.config)
        if not isinstance(config, dict):
            raise ValueError("配置文件必须是 JSON 对象")
        settings = config.get("extract_knowledge", {})
        if not isinstance(settings, dict):
            raise ValueError("extract_knowledge 配置节必须是对象")
        defaults = {"prompts_file": str(HERE / "prompts.md"), "knowledge": str(HERE / "existing_knowledge.txt"),
                    "cases": None, "dialogues": None, "output_dir": None,
                    "concurrency": 16, "timeout": 120, "retries": 2,
                    "max_tokens": 4096, "keyword_batch_size": 10,
                    "max_examples": 10, "min_cluster_size": 1, "resume": False,
                    "precluster_similarity_threshold": 0.85}
        allowed = set(defaults) | {"badcases"}
        unknown = set(settings) - allowed
        if unknown:
            raise ValueError(f"未知 extract_knowledge 配置项：{', '.join(sorted(unknown))}")
        for name, default in defaults.items():
            if getattr(args, name) is None:
                value = settings.get(name, default)
                if name in {"prompts_file", "knowledge", "cases", "dialogues", "output_dir"} and value is not None:
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"{name} 必须是非空路径字符串或 null")
                    value = str(ROOT / value) if not Path(value).is_absolute() else value
                setattr(args, name, value)
        if not args.badcases:
            patterns = settings.get("badcases", [])
            if not isinstance(patterns, list) or any(not isinstance(v, str) or not v.strip() for v in patterns):
                raise ValueError("badcases 必须是非空路径字符串的数组")
            args.badcases = []
            for pattern in patterns:
                absolute = str(ROOT / pattern) if not Path(pattern).is_absolute() else pattern
                matches = sorted(glob.glob(absolute))
                if not matches:
                    raise ValueError(f"badcases 路径或通配符未匹配到文件：{pattern}")
                args.badcases.extend(matches)
        if not args.badcases or not args.output_dir:
            raise ValueError("请在配置文件 extract_knowledge 中填写 badcases 和 output_dir")
        for name in ("concurrency", "retries", "max_tokens", "keyword_batch_size", "max_examples", "min_cluster_size"):
            if type(getattr(args, name)) is not int:
                raise ValueError(f"{name} 必须是整数")
        value = args.precluster_similarity_threshold
        if type(value) not in (int, float) or not math.isfinite(value) or not -1 <= value <= 1:
            raise ValueError("precluster_similarity_threshold 必须为 -1～1 的有限数值")
        if args.min_cluster_size < 0:
            raise ValueError("min_cluster_size 不能为负")
        if not 1 <= args.max_examples <= 10:
            raise ValueError("max_examples 必须在 1～10 之间")
        if type(args.resume) is not bool:
            raise ValueError("resume 必须为布尔值")
        if type(args.timeout) not in (int, float):
            raise ValueError("timeout 必须为数值")
        if min(args.concurrency, args.keyword_batch_size, args.max_tokens) < 1 or args.retries < 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("并发/批大小/token/超时必须为正数，重试次数不能为负")
        section = config.get("llm", {})
        llm = {"base_url": args.base_url or section.get("base_url") or os.getenv("OPENAI_BASE_URL"),
               "model_name": args.model or section.get("model_name") or os.getenv("OPENAI_MODEL"),
               "api_key": args.api_key or section.get("api_key") or os.getenv(section.get("api_key_env") or "OPENAI_API_KEY"),
               "temperature": section.get("temperature", 0.0),
               "model_type": args.model_type or section.get("model_type", DEFAULT_MODEL_TYPE)}
        validate_model_type(llm["model_type"])
        for key in ("base_url", "model_name", "api_key"):
            if not isinstance(llm[key], str) or not llm[key].strip():
                raise ValueError(f"缺少模型配置：{key}")
        embedding = config.get("embedding", {})
        if not isinstance(embedding, dict):
            raise ValueError("embedding 必须为对象")
        args.embedding = {
            "base_url": embedding.get("base_url") or os.getenv("EMBEDDING_BASE_URL"),
            "model_name": embedding.get("model_name") or os.getenv("EMBEDDING_MODEL"),
            "api_key": embedding.get("api_key") or os.getenv(embedding.get("api_key_env") or "EMBEDDING_API_KEY") or llm["api_key"],
            "batch_size": embedding.get("batch_size", 32), "concurrency": embedding.get("concurrency", 4),
            "timeout": embedding.get("timeout", args.timeout), "retries": embedding.get("retries", args.retries)}
        for name in ("base_url", "model_name", "api_key"):
            if not isinstance(args.embedding[name], str) or not args.embedding[name].strip():
                raise ValueError(f"缺少 embedding 配置：{name}")
        for name in ("batch_size", "concurrency", "retries"):
            value = args.embedding[name]
            if type(value) is not int or value < (0 if name == "retries" else 1):
                raise ValueError(f"embedding.{name} 数值无效")
        value = args.embedding["timeout"]
        if type(value) not in (int,float) or not math.isfinite(value) or value <= 0:
            raise ValueError("embedding.timeout 必须为正有限数值")
        research = config.get('research', {})
        if not isinstance(research, dict) or type(research.get('enabled', False)) is not bool:
            raise ValueError('research.enabled 必须为布尔值')
        args.research = {'enabled': False, 'top_k': 5, 'max_searches': 3, 'min_dialogues': 10,
                         'concurrency': 4, 'timeout': 30, **research}
        if args.research['enabled']:
            from search import DEFAULT_RETRIEVAL_URL
            args.research.setdefault('retrieval_url', DEFAULT_RETRIEVAL_URL)
            if not isinstance(args.research['retrieval_url'], str) or not args.research['retrieval_url'].strip():
                raise ValueError('research.retrieval_url 不能为空')
            for key in ('top_k', 'max_searches', 'concurrency', 'min_dialogues'):
                value = args.research[key]
                if type(value) is not int or value < (0 if key == 'min_dialogues' else 1):
                    raise ValueError(f'research.{key} 数值无效')
            if type(args.research['timeout']) not in (int, float) or not math.isfinite(args.research['timeout']) or args.research['timeout'] <= 0:
                raise ValueError('research.timeout 数值无效')
        feedback = config.get("feedback", {})
        if not isinstance(feedback, dict) or type(feedback.get("enabled", False)) is not bool:
            raise ValueError("feedback 必须为对象，enabled 必须为布尔值")
        review_config = config.get("review_llm", {})
        if not isinstance(review_config, dict):
            raise ValueError("review_llm 必须为对象")
        query_config = config.get("feedback_query_llm", {})
        if not isinstance(query_config, dict):
            raise ValueError("feedback_query_llm 必须为对象")
        args.feedback = {"enabled": False, "max_entries": 0, "max_rounds": 3, "top_k": 10, "min_recall": 1.0,
                         "timeout": 30, "concurrency": args.concurrency, **feedback}
        if args.feedback_max_entries is not None:
            args.feedback['max_entries'] = args.feedback_max_entries
        if type(args.feedback['max_entries']) is not int or args.feedback['max_entries'] < 0:
            raise ValueError('feedback.max_entries 必须为非负整数，0 表示全部')
        if args.feedback["enabled"]:
            from search import DEFAULT_RETRIEVAL_URL
            from evaluate import FUSION_METHODS
            for name, override, default in (
                ('prompt_file', args.feedback_prompt_file, str(HERE / 'eval_prompt_template.txt')),
                ('knowledge_file', args.feedback_knowledge_file, args.knowledge)):
                value = override or args.feedback.get(name) or default
                path = Path(value)
                if not override and not path.is_absolute():
                    path = ROOT / path
                args.feedback[name] = str(path)
                content = path.read_text(encoding='utf-8')
                if name == 'prompt_file' and '{knowledge}' not in content:
                    raise ValueError('反馈提示词模板必须包含 {knowledge}')
            if args.feedback.get('fusion_method', 'round_robin') not in FUSION_METHODS:
                raise ValueError('feedback.fusion_method 无效')
            args.feedback.setdefault("retrieval_url", DEFAULT_RETRIEVAL_URL)
            for name in ("max_rounds", "top_k", "concurrency"):
                if type(args.feedback[name]) is not int or args.feedback[name] < 1:
                    raise ValueError(f"feedback.{name} 必须为正整数")
            for name, lower, upper in (("min_recall", 0, 1), ("timeout", 0, float("inf"))):
                value = args.feedback[name]
                if type(value) not in (int, float) or not math.isfinite(value) or not lower < value <= upper:
                    raise ValueError(f"feedback.{name} 数值无效")
            if not isinstance(args.feedback["retrieval_url"], str) or not args.feedback["retrieval_url"].strip():
                raise ValueError("feedback.retrieval_url 不能为空")
            review = review_config
            if not isinstance(review, dict):
                raise ValueError("review_llm 必须为对象")
            args.review_llm = {**llm, **{k: v for k, v in review.items() if k in llm and v}}
            args.review_llm["api_key"] = review.get("api_key") or os.getenv(review.get("api_key_env") or "OPENAI_API_KEY") or llm["api_key"]
            args.feedback_query_llm = {
                **llm,
                **{key: query_config[key] for key in ("base_url", "model_name", "model_type") if query_config.get(key)},
                "temperature": query_config.get("temperature", llm["temperature"]),
                "api_key": query_config.get("api_key") or os.getenv(query_config.get("api_key_env") or "") or llm["api_key"],
            }
            validate_model_type(args.feedback_query_llm["model_type"])
        return run(args, llm)
    except KeyboardInterrupt:
        print("\n运行中断。已落盘的调用可通过 --resume 复用。", file=sys.stderr)
        return 130
    except (OSError, ValueError, TypeError, AttributeError, ImportError) as exc:
        print(f"启动或保存失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
