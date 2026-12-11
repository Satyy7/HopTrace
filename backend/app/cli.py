"""The ``hoptrace`` command-line entry point (run with ``uv run hoptrace ...``)."""

import argparse
import asyncio
import json
import ssl
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx2
import truststore

from app.agent.prompts import get_check_prompt, get_decompose_prompt
from app.artifacts import create_run_dir, write_run_artifact, write_run_text
from app.config import Settings, get_settings
from app.data import download
from app.data.chunking import MAX_TOKENS, Chunk, load_tokenizer, tokenizer_file
from app.data.chunkset import (
    ChunksetNotFoundError,
    build_chunkset,
    chunk_inputs,
    chunkset_dir,
    load_chunks,
)
from app.data.download import ChecksumError
from app.data.multihop import Query, load_dataset, validate
from app.data.splits import (
    LockedSplitError,
    Split,
    SplitIntegrityError,
    halve,
    load_split,
    make_splits,
    type_counts,
    write_splits,
)
from app.data.stats import dataset_stats, sample_queries
from app.eval.compare import (
    IncomparableRunsError,
    RunNotFoundError,
    compare_runs,
    find_run,
    format_p_value,
    load_run,
)
from app.eval.config import Agent, DenseRetrieval, Generation, RunConfig, load_config
from app.eval.failures import NotDiagnosableError, diagnose_run
from app.eval.holm import holm_table, load_family
from app.eval.indexes import (
    ModelsDirNotSetError,
    dense_index_inputs,
    load_config_index,
    models_dir,
    upload_index,
)
from app.eval.judge import (
    JUDGE_PROMPTS,
    JUDGED_SPLITS,
    KAPPA_MIN,
    PRECHECK_RULE,
    AnswerPool,
    Judge,
    calibration,
    collect_answers,
    judge_all,
    precheck,
    stratified_sample,
)
from app.eval.judged import (
    JudgeMismatchError,
    judge_info,
    judged_rows,
    pending_items,
    write_judged_run,
)
from app.eval.labels import (
    LABEL_COUNT,
    LABEL_SETS,
    LabelSet,
    label_items,
    label_sample,
    load_labels,
)
from app.eval.pareto import ParetoInputError, load_pareto, pareto_table
from app.eval.pareto_chart import render_markdown, render_svg
from app.eval.pipelines import (
    DenseInputs,
    StagePendingError,
    UpstreamNotCachedError,
    build_pipeline,
)
from app.eval.report import format_accuracy, render_report, select_runs
from app.eval.routed import RouteMismatchError, compose, load_router, write_routed_run
from app.eval.runner import (
    DatasetMismatchError,
    RunInputs,
    load_run_inputs,
    run_eval,
    start_run,
)
from app.eval.store import METRICS, RunStore
from app.gateway.budget import CAPS_USD, HARD_STOP_USD, BudgetError, Category
from app.gateway.client import (
    Gateway,
    OutOfCreditsError,
    RunApprovalRequiredError,
    UncachedCallError,
    build_gateway,
)
from app.gateway.ledger import Ledger
from app.gateway.models import APPROVED, EMBEDDER, GENERATOR, JUDGE, RERANKERS
from app.gateway.pricing import PreflightReport, fetch_snapshot
from app.gateway.smoke import run_smoke
from app.gateway.tracing import Tracer, build_tracer
from app.generation.prompts import get_prompt
from app.live import (
    LIVE_RUN_ID,
    ROUTER,
    SYSTEMS,
    LiveAnswerer,
    UnknownSystemError,
    check_run,
    load_corpus,
    recorded_queries,
    system_of,
)
from app.local_models import LOCAL_EMBEDDER, LOCAL_RERANKER, resolve_snapshot
from app.retrieval.bench import run_benchmark, write_artifact
from app.retrieval.index import (
    IndexNotFoundError,
    build_index,
    index_exists,
    index_id,
    load_index,
    save_index,
)
from app.retrieval.local import LocalEmbedder, LocalReranker
from app.retrieval.passages import passage_texts
from app.retrieval.qdrant import QdrantError, QdrantStore, collection_name
from app.retrieval.remote import QWEN3_NAME, GatewayEmbedder

Status = Literal["OK", "WARN", "FAIL"]


class ReplayNotCachedError(RuntimeError):
    """An eval with --replay needs calls that are not in the response cache."""


def _check_replay(replay: bool, reports: Mapping[Category, PreflightReport]) -> None:
    uncached = sum(r.calls - r.cached_calls for r in reports.values())
    if replay and uncached:
        raise ReplayNotCachedError(
            f"{uncached} calls are not cached; --replay re-runs only a fully cached "
            "configuration (run it without --replay first)"
        )


_EXPECTED_ERRORS = (
    BudgetError,
    IncomparableRunsError,
    JudgeMismatchError,
    RunNotFoundError,
    ChecksumError,
    ChunksetNotFoundError,
    DatasetMismatchError,
    LockedSplitError,
    IndexNotFoundError,
    ModelsDirNotSetError,
    NotDiagnosableError,
    ReplayNotCachedError,
    RouteMismatchError,
    ParetoInputError,
    OutOfCreditsError,
    QdrantError,
    RunApprovalRequiredError,
    SplitIntegrityError,
    UnknownSystemError,
    UpstreamNotCachedError,
)


def probe_qdrant(url: str, timeout: float = 3.0) -> tuple[Status, str]:
    """Check that Qdrant at ``url`` is ready and report its server version."""
    base = url.rstrip("/")
    try:
        # urlopen raises HTTPError for any non-2xx status, so reaching the next line means ready.
        urllib.request.urlopen(f"{base}/readyz", timeout=timeout).close()
        with urllib.request.urlopen(f"{base}/", timeout=timeout) as info:
            version = json.load(info).get("version", "unknown")
    except urllib.error.HTTPError as exc:
        return "FAIL", f"Qdrant at {base} not ready (HTTP {exc.code})"
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return "FAIL", f"Qdrant unreachable at {base} ({exc}); run: docker compose up -d"
    return "OK", f"Qdrant {version} ready at {base}"


def run_checks(settings: Settings) -> list[tuple[Status, str]]:
    """Check the local environment and return ``(status, message)`` pairs.

    FAIL means work cannot proceed; WARN means a later step will need it.
    Secret values are never printed, only whether they are set.
    """
    checks: list[tuple[Status, str]] = []

    version = ".".join(map(str, sys.version_info[:3]))
    checks.append(("OK" if sys.version_info[:2] == (3, 13) else "FAIL", f"Python {version}"))

    if settings.models_dir is None:
        checks.append(("FAIL", "HOPTRACE_MODELS_DIR is not set"))
    else:
        for repo_id in (LOCAL_EMBEDDER, LOCAL_RERANKER):
            try:
                snapshot = resolve_snapshot(settings.models_dir, repo_id)
                checks.append(("OK", f"{repo_id} -> {snapshot}"))
            except FileNotFoundError as exc:
                checks.append(("FAIL", str(exc)))

    checks.append(probe_qdrant(settings.qdrant_url))

    for name, value in (
        ("OPENROUTER_API_KEY", settings.openrouter_api_key),
        ("LANGSMITH_API_KEY", settings.langsmith_api_key),
    ):
        is_set = value is not None and bool(value.get_secret_value())
        checks.append(("OK" if is_set else "WARN", f"{name} {'set' if is_set else 'not set'}"))

    return checks


def _prices(_: argparse.Namespace) -> int:
    settings = get_settings()
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with httpx2.Client(verify=context, timeout=30.0) as client:
        snapshot = fetch_snapshot(APPROVED, client, settings.openrouter_base_url)
    path = snapshot.save(settings.data_dir / "gateway" / "prices")
    for model, price in snapshot.prices.items():
        print(
            f"{model:34} {price.endpoint_tag:18} in ${price.prompt * 1e6:.4f}/M "
            f"out ${price.completion * 1e6:.4f}/M"
        )
    print(f"saved {path}")
    return 0


def _spend(_: argparse.Namespace) -> int:
    ledger = Ledger(get_settings().data_dir / "gateway" / "ledger.sqlite")
    spent = ledger.spent_by_category()
    ledger.close()
    for category, cap in CAPS_USD.items():
        print(f"{category:11} ${spent[category]:.6f} / ${cap:.2f}  ({spent[category] / cap:6.1%})")
    total = sum(spent.values())
    print(
        f"{'total':11} ${total:.6f} / ${HARD_STOP_USD:.2f} hard stop ({total / HARD_STOP_USD:6.1%})"
    )
    return 0


def _smoke(args: argparse.Namespace) -> int:
    settings = get_settings()

    async def run() -> list[str]:
        tracer = build_tracer(settings)
        try:
            async with build_gateway(settings, run_id="smoke") as gateway:
                return await run_smoke(gateway, tracer, send=args.send)
        finally:
            tracer.close()

    for line in asyncio.run(run()):
        print(line)
    return 0


def _bench_local(args: argparse.Namespace) -> int:
    settings = get_settings()
    if settings.models_dir is None:
        print("HOPTRACE_MODELS_DIR is not set")
        return 1
    embedder = LocalEmbedder(settings.models_dir, threads=args.threads)
    reranker = LocalReranker(settings.models_dir, threads=args.threads)
    bench_settings = {
        "threads": args.threads,
        "n_chunks": args.chunks,
        "n_pairs": args.pairs,
        "repeats": args.repeats,
        "batch_size": 32,
        "embedder_snapshot": embedder.snapshot.name,
        "reranker_snapshot": reranker.snapshot.name,
    }
    results = run_benchmark(
        embedder, reranker, n_chunks=args.chunks, n_pairs=args.pairs, repeats=args.repeats
    )
    run_id, path = write_artifact(results, settings.runs_dir, bench_settings)

    def rate(stats: dict[str, float]) -> str:
        return (
            f"{stats['median_per_sec']:.1f}/s "
            f"[{stats['min_per_sec']:.1f}-{stats['max_per_sec']:.1f}]"
        )

    for r in results:
        print(
            f"~{r['target_tokens']} tok (mean {r['mean_tokens']:.0f}): "
            f"embed {rate(r['embed'])} chunks | rerank {rate(r['rerank'])} pairs"
        )
    print(f"run_id {run_id} -> {path}")
    return 0


def _raw_dir(settings: Settings) -> Path:
    return settings.data_dir / "raw" / "multihop-rag"


def _data_download(_: argparse.Namespace) -> int:
    settings = get_settings()
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with httpx2.Client(verify=context, timeout=60.0) as client:
        for line in download.fetch(client, _raw_dir(settings)):
            print(line)
    return 0


def _format_sample(query: Query) -> list[str]:
    lines = [f"[{query.question_type}] {query.qid}", f"  Q: {query.query}", f"  A: {query.answer}"]
    for evidence in query.evidence_list:
        lines.append(f'  - {evidence.source}, {evidence.published_at:%Y-%m-%d}, "{evidence.title}"')
        lines.append(f"    fact: {evidence.fact}")
    return lines


def _data_validate(_: argparse.Namespace) -> int:
    settings = get_settings()
    raw_dir = _raw_dir(settings)
    dataset = load_dataset(raw_dir)
    problems = validate(dataset)
    for problem in problems:
        print(f"[FAIL] {problem}")
    stats = dataset_stats(dataset)
    samples = sample_queries(dataset)
    payload = {
        "source": {
            "huggingface": f"{download.HF_REPO}@{download.HF_REVISION}",
            "license": download.LICENSE,
            "sha256": {f.name: download.sha256_file(raw_dir / f.name) for f in download.FILES},
        },
        "problems": problems,
        "stats": stats,
        "samples": [q.model_dump(mode="json") | {"qid": q.qid} for q in samples],
    }
    run_id, path = write_run_artifact(settings.runs_dir, "data", "data-validate", payload)

    corpus = stats["corpus"]
    print(
        f"{corpus['articles']} articles, {corpus['sources']} sources, "
        f"{corpus['published_min'][:10]} to {corpus['published_max'][:10]}, "
        f"body words median {corpus['body_words']['median']:.0f} "
        f"(p90 {corpus['body_words']['p90']:.0f}, max {corpus['body_words']['max']})"
    )
    print(f"{stats['queries']['total']} queries:")
    for name, t in stats["queries"]["by_type"].items():
        print(
            f"  {name:17} n={t['n']:4}  evidence/query {t['evidence_per_query']}  "
            f"docs/query {t['docs_per_query']}  yes/no {t['yes_no_share']:.0%}  "
            f"distinct answers {t['distinct_answers']}"
        )
    print(f"evidence: {stats['evidence']}")
    for query in samples:
        print()
        print("\n".join(_format_sample(query)))
    print(f"\nrun_id {run_id} -> {path}")
    return 1 if problems else 0


def _data_chunk(args: argparse.Namespace) -> int:
    settings = get_settings()
    if settings.models_dir is None:
        print("HOPTRACE_MODELS_DIR is not set (the chunker counts tokens with the local tokenizer)")
        return 1
    raw_dir = _raw_dir(settings)
    file_sha256 = {f.name: download.sha256_file(raw_dir / f.name) for f in download.FILES}
    tok_path = tokenizer_file(settings.models_dir)
    inputs = chunk_inputs(file_sha256, download.sha256_file(tok_path), args.max_tokens)
    set_id, path, built = build_chunkset(
        load_dataset(raw_dir), load_tokenizer(tok_path), settings.data_dir / "processed", inputs
    )
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    payload = {"chunkset_id": set_id, "built": built, **manifest}
    run_id, artifact = write_run_artifact(settings.runs_dir, "data", "data-chunk", payload)
    print(f"{set_id} {'built' if built else 'already present'} at {path}")
    for key, value in manifest["summary"].items():
        print(f"  {key}: {value}")
    print(f"run_id {run_id} -> {artifact}")
    return 0


def _data_split(_: argparse.Namespace) -> int:
    settings = get_settings()
    dataset = load_dataset(_raw_dir(settings))
    splits_dir = settings.data_dir / "splits"
    splits = make_splits(dataset.queries)
    for line in write_splits(splits, splits_dir):
        print(line)
    for split in (Split.DEV, Split.SMOKE, Split.PILOT):  # round trip through the hash check
        if load_split(split, splits_dir) != splits[split]:
            raise SplitIntegrityError(f"{split}: reloaded split differs from the computed one")
    counts = {str(s): type_counts(dataset.queries, qids) for s, qids in splits.items()}
    for split, by_type in counts.items():
        print(f"  {split:5} {by_type}")
    payload = {
        "splits_dir": str(splits_dir),
        "sizes": {str(s): len(q) for s, q in splits.items()},
        "type_counts": counts,
        "sha256": {
            str(s): (splits_dir / f"{s}.txt.sha256").read_text(encoding="utf-8").split()[0]
            for s in splits
        },
    }
    run_id, path = write_run_artifact(settings.runs_dir, "data", "data-split", payload)
    print(f"run_id {run_id} -> {path}")
    return 0


def _with_ci(estimate: dict[str, Any]) -> str:
    low, high = estimate["ci95"]
    return f"{estimate['mean']:.3f} [{low:.3f}, {high:.3f}]"


def _generation_manifest(generation: Generation, report: PreflightReport) -> dict[str, Any]:
    prompt = get_prompt(generation.prompt)
    return {
        "generation": {
            "model": GENERATOR.model,
            "provider": GENERATOR.provider,
            "reasoning": dict(GENERATOR.reasoning or {}),
            "prompt": prompt.name,
            "prompt_sha256": prompt.sha256(),
            "max_tokens": generation.max_tokens,
            "context_k": generation.context_k,
            "preflight": _preflight_dict(report),
        }
    }


def _print_preflight(what: str, report: PreflightReport) -> None:
    print(
        f"pre-flight ({what}): {report.calls} calls, {report.cached_calls} cached, "
        f"estimate ${report.estimate_usd:.4f}"
    )


def _preflight_dict(report: PreflightReport) -> dict[str, Any]:
    return {
        "calls": report.calls,
        "cached_calls": report.cached_calls,
        "estimate_usd": report.estimate_usd,
    }


def _preflight_calls(
    gateway: Gateway,
    calls: Sequence[tuple[Category, dict[str, Any]]],
    approved_usd: float | None,
    stage: str = "",
    committed_usd: float = 0.0,
) -> dict[Category, PreflightReport]:
    """Pre-flight ``calls`` as one run and print each category.

    Approval applies to the run's total: these calls plus ``committed_usd``, the estimates
    of the run's stages already sent.
    """
    planned: dict[Category, list[dict[str, Any]]] = defaultdict(list)
    for category, body in calls:
        planned[category].append(body)
    reports = gateway.preflight_run(planned, approved_usd=approved_usd, committed_usd=committed_usd)
    for category, report in reports.items():
        label = f"{stage}: {category}" if stage else str(category)
        if category is Category.GENERATION:
            label += ", upper bound: full max_tokens output"
        _print_preflight(label, report)
    return reports


def _agent_manifest(agent: Agent) -> dict[str, Any]:
    prompt = get_decompose_prompt(agent.decompose_prompt)
    manifest: dict[str, Any] = {
        "decompose_prompt": prompt.name,
        "decompose_prompt_sha256": prompt.sha256(),
        "model": GENERATOR.model,
        "provider": GENERATOR.provider,
        "reasoning": dict(GENERATOR.reasoning or {}),
        "max_claims": agent.max_claims,
        "max_tokens": agent.max_tokens,
        "include_question": agent.include_question,
        "question_lead": agent.question_lead,
    }
    if (loop := agent.correction) is not None:
        check = get_check_prompt(loop.check_prompt)
        manifest["correction"] = {
            **loop.model_dump(mode="json"),
            "check_prompt_sha256": check.sha256(),
        }
    return manifest


async def _dense_inputs(
    store: QdrantStore,
    settings: Settings,
    config: RunConfig,
    retrieval: DenseRetrieval,
    inputs: RunInputs,
    chunks: Sequence[Chunk],
    embedder: GatewayEmbedder | None,
) -> tuple[DenseInputs, dict[str, Any], float | None]:
    """Load the index into Qdrant and embed the split's queries (API embedder if given).

    Returns the dense inputs, the index manifest and what the query embeddings cost (None
    for the local embedder).
    """
    index = await load_config_index(
        store, settings, config.chunkset, retrieval, chunks, inputs.articles
    )
    queries = [q.query for q in inputs.queries]
    cost = None
    if embedder is None:
        vectors = LocalEmbedder(models_dir(settings)).embed_queries(queries)
    else:
        vectors, cost = await embedder.embed_queries_with_cost(queries)
    qids = [q.qid for q in inputs.queries]
    collection = collection_name(index.index_id)
    dense = DenseInputs(store, collection, dict(zip(qids, vectors, strict=True)))
    manifest = {"id": index.index_id, **index.manifest["inputs"], "collection": collection}
    return dense, manifest | {"exact_search": True}, cost


async def _run_eval(
    args: argparse.Namespace,
    settings: Settings,
    config: RunConfig,
    inputs: RunInputs,
    chunks: Sequence[Chunk],
) -> tuple[str, Path, dict[str, Any]] | None:
    generation = config.generation
    retrieval = config.retrieval
    api_embedder = isinstance(retrieval, DenseRetrieval) and retrieval.embedder == QWEN3_NAME
    paid_stages = any(x is not None for x in (generation, config.rerank, config.agent))
    if not paid_stages and not api_embedder and args.dry_run:
        print("pre-flight: no paid calls")
        return None
    async with AsyncExitStack() as stack:
        extra: dict[str, Any] = {}
        dense = gateway = tracer = embedder = None
        if paid_stages or api_embedder:
            gateway = await stack.enter_async_context(build_gateway(settings, replay=args.replay))
            if args.replay:
                extra["cost_basis"] = "replay: full price of the cached calls; latency not measured"
        if api_embedder and gateway is not None:
            # Query embeddings are needed to plan reranking and generation, so a dry run of
            # such a config sends them (about $0.001 for the dev split).
            embedder = GatewayEmbedder(gateway)
            report = gateway.preflight(
                Category.EMBEDDINGS,
                embedder.query_bodies([q.query for q in inputs.queries]),
                approved_usd=args.approve_usd,
            )
            _print_preflight("query embeddings", report)
            _check_replay(args.replay, {Category.EMBEDDINGS: report})
            extra["query_embeddings"] = {"preflight": _preflight_dict(report)}
            if args.dry_run and not paid_stages:
                print("dry run: nothing sent")
                return None
        if isinstance(retrieval, DenseRetrieval):
            store = await stack.enter_async_context(QdrantStore(settings.qdrant_url))
            dense, extra["index"], query_cost = await _dense_inputs(
                store, settings, config, retrieval, inputs, chunks, embedder
            )
            if query_cost is not None:  # batched, so not in any query's row cost
                extra["query_embeddings"]["cost_usd"] = query_cost
        if generation is not None:
            tracer = build_tracer(settings)
            stack.callback(tracer.close)
        pipeline = build_pipeline(
            config,
            chunks,
            inputs.gold,
            gateway=gateway,
            tracer=tracer,
            dense=dense,
            articles=inputs.articles,
        )
        run: tuple[str, Path] | None = None
        if gateway is not None and paid_stages:
            committed = 0.0
            while True:
                try:
                    calls = await pipeline.planned_calls(inputs.queries)
                except StagePendingError as pending:
                    report = _preflight_calls(
                        gateway, pending.calls, args.approve_usd, pending.stage, committed
                    )
                    _check_replay(args.replay, report)
                    committed += sum(r.estimate_usd for r in report.values())
                    extra.setdefault("stages", {})[pending.stage] = {
                        str(c): _preflight_dict(r) for c, r in report.items()
                    }
                    if args.dry_run:
                        print("dry run: nothing sent (later calls are estimated after this stage)")
                        return None
                    if run is None:
                        run = start_run(settings.runs_dir, config)
                        gateway.bind_run(run[0])
                    await pending.send()
                    continue
                break
            reports = _preflight_calls(gateway, calls, args.approve_usd, committed_usd=committed)
            _check_replay(args.replay, reports)
            if args.dry_run:
                print("dry run: nothing sent")
                return None
            if config.rerank is not None:
                spec = RERANKERS[config.rerank.model]
                extra["rerank"] = {
                    "model": spec.model,
                    "provider": spec.provider,
                    "depth": config.rerank.depth,
                    "preflight": _preflight_dict(reports[Category.RERANK]),
                }
            if config.agent is not None:
                extra["agent"] = _agent_manifest(config.agent)
            if generation is not None:
                extra |= _generation_manifest(generation, reports[Category.GENERATION])
        if run is None:
            run = start_run(settings.runs_dir, config)
            if gateway is not None:
                gateway.bind_run(run[0])
        run_id, run_dir = run
        metrics = await run_eval(
            config, Path(args.config), inputs, pipeline, run_dir, settings.concurrency, extra
        )
        return run_id, run_dir, metrics


async def _embed_with_api(
    args: argparse.Namespace,
    settings: Settings,
    chunks: Sequence[Chunk],
    texts: Sequence[str],
    root: Path,
    inputs: dict[str, Any],
) -> bool:
    """Embed ``texts`` (one per chunk) through the gateway and save them; False on a dry run."""
    async with build_gateway(settings) as gateway:
        embedder = GatewayEmbedder(gateway)
        report = gateway.preflight(
            Category.EMBEDDINGS, embedder.document_bodies(texts), approved_usd=args.approve_usd
        )
        _print_preflight("document embeddings", report)
        if args.dry_run:
            print("dry run: nothing sent")
            return False
        started = time.perf_counter()
        vectors = await embedder.embed_documents(texts)
    save_index(chunks, vectors, root, inputs, time.perf_counter() - started)
    return True


def _index(args: argparse.Namespace) -> int:
    settings = get_settings()
    config = load_config(Path(args.config))
    retrieval = config.retrieval
    if not isinstance(retrieval, DenseRetrieval):
        print(f"error: {args.config} does not use dense retrieval", file=sys.stderr)
        return 2
    chunks = load_chunks(chunkset_dir(settings.data_dir / "processed", config.chunkset))
    inputs = dense_index_inputs(settings, config.chunkset, retrieval)
    articles = {a.doc_id: a for a in load_dataset(_raw_dir(settings)).articles}
    texts = passage_texts(chunks, articles, retrieval.headers)
    root = settings.data_dir / "indexes"
    target = index_id(inputs)
    if retrieval.embedder == QWEN3_NAME:
        built = False
        if not index_exists(root, inputs):
            print(f"embedding {len(chunks)} chunks into {target} ({EMBEDDER.model}, paid)")
            if not asyncio.run(_embed_with_api(args, settings, chunks, texts, root, inputs)):
                return 0
            built = True
        idx, path = target, root / target
    else:
        if args.dry_run:
            print("pre-flight: no paid calls (local embedder)")
            return 0
        if not index_exists(root, inputs):
            print(f"embedding {len(chunks)} chunks into {target} (local CPU, one-time)")
        embedder = LocalEmbedder(models_dir(settings))

        def progress(done: int, total: int) -> None:
            print(f"  {done}/{total} chunks", flush=True)

        idx, path, built = build_index(chunks, embedder, root, inputs, progress, texts)
    index = load_index(root, idx)

    async def load() -> bool:
        async with QdrantStore(settings.qdrant_url) as store:
            return await upload_index(store, index, chunks, articles)

    uploaded = asyncio.run(load())
    print(f"{idx}: {'built' if built else 'already built'} at {path}")
    collection = collection_name(idx)
    print(f"  Qdrant collection {collection}: {'loaded' if uploaded else 'already loaded'}")
    payload = {"index": index.manifest, "built": built, "qdrant_loaded": uploaded}
    run_id, artifact = write_run_artifact(settings.runs_dir, "index", "index", payload)
    print(f"run_id {run_id} -> {artifact}")
    return 0


def _print_answers(answers: dict[str, Any]) -> None:
    print(
        f"  answer accuracy   {format_accuracy(answers)}; "
        f"false abstentions {_ratio(answers['false_abstention_rate'])}"
    )
    for name, block in answers["by_type"].items():
        if block["answerable"]:
            print(f"  {name:17} n={block['answerable']:4}  accuracy {format_accuracy(block)}")
        else:
            print(
                f"  {name:17} n={block['null']:4}  correct abstentions "
                f"{_ratio(block['abstention_recall'])}"
            )


def _ratio(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _eval(args: argparse.Namespace) -> int:
    settings = get_settings()
    config = load_config(Path(args.config))
    inputs, set_dir = load_run_inputs(
        settings.data_dir,
        config.chunkset,
        Split(args.split),
        allow_test=settings.allow_test_split,
    )
    outcome = asyncio.run(_run_eval(args, settings, config, inputs, load_chunks(set_dir)))
    if outcome is None:
        return 0
    run_id, run_dir, metrics = outcome
    retrieval = metrics["retrieval"]
    print(
        f"{config.name} on {args.split}: {metrics['queries']} queries, {metrics['errors']} errors"
    )
    if retrieval["overall"]:
        overall = retrieval["overall"]
        for key in ("doc_complete@10", "doc_recall@10", "chunk_complete@10", "doc_mrr"):
            print(f"  {key:17} {_with_ci(overall[key])}")
        for name, values in retrieval["by_type"].items():
            headline = _with_ci(values["doc_complete@10"])
            print(f"  {name:17} n={values['n']:4}  doc_complete@10 {headline}")
    if metrics["answers"]:
        _print_answers(metrics["answers"])
    print(f"  cost ${metrics['cost_usd']:.6f}")
    print(f"run_id {run_id} -> {run_dir}")
    return 1 if metrics["errors"] else 0


def _diff_line(name: str, entry: dict[str, Any]) -> str:
    low, high = entry["diff_ci95"]
    line = (
        f"  {name:17} {entry['a']:.3f} -> {entry['b']:.3f}  "
        f"diff {entry['diff']:+.3f} [{low:+.3f}, {high:+.3f}]"
    )
    if "mcnemar_p" in entry:
        p_value = format_p_value(entry["mcnemar_p"])
        line += f"  McNemar p={p_value} ({entry['only_a']} vs {entry['only_b']})"
    return line


def _dev_halves(settings: Settings) -> dict[str, list[str]]:
    """Cut dev into the half router rules are written on and the held-out half."""
    queries = load_dataset(_raw_dir(settings)).queries
    design, held_out = halve(queries, load_split(Split.DEV, settings.data_dir / "splits"))
    return {"design": design, "held-out": held_out}


def _compare(args: argparse.Namespace) -> int:
    settings = get_settings()
    run_dirs = [find_run(settings.runs_dir, run) for run in (args.run_a, args.run_b)]
    qids = set(_dev_halves(settings)[args.half]) if args.half else None
    result = compare_runs(*run_dirs, half=args.half, qids=qids)
    if args.half and not result["queries"]:
        print(f"error: the runs have no queries in the {args.half} half of dev", file=sys.stderr)
        return 2
    where = f"{result['split']} ({args.half} half)" if args.half else result["split"]
    print(
        f"{result['b']} vs {result['a']} on {where}: {result['queries']} queries, "
        f"{result['excluded_errors']} excluded for errors"
    )
    for name, entry in (result["retrieval"] or {}).items():
        print(_diff_line(name, entry))
    for name, entry in (result["retrieval_by_type"] or {}).items():
        print(_diff_line(name, entry))
    if result["answers"]:
        print(_diff_line("answer correct", result["answers"]))
        print(_diff_line("if pending right", result["answers_upper"]))
    run_id, path = write_run_artifact(settings.runs_dir, "compare", "compare", result)
    print(f"run_id {run_id} -> {path}")
    return 0


def _route(args: argparse.Namespace) -> int:
    settings = get_settings()
    config_path = Path(args.config)
    queries = {q.qid: q for q in load_dataset(_raw_dir(settings)).queries}
    runs = [load_run(find_run(settings.runs_dir, run)) for run in dict.fromkeys(args.runs)]
    design = set(_dev_halves(settings)["design"])
    manifest, rows = compose(load_router(config_path), runs, queries, design)
    for part in ("design", "held-out"):
        routing = manifest["routing"][part]
        if not routing["n"]:
            continue
        print(f"{part}: {routing['n']} queries, {routing['expected_shape']:.1%} expected shape")
        for question_type, shapes in routing["shapes_by_type"].items():
            print(f"  {question_type:17}" + "".join(f" {s} {n:4}" for s, n in shapes.items()))
    run_id, run_dir = write_routed_run(settings.runs_dir, config_path, (manifest, rows))
    print(f"run_id {run_id} -> {run_dir}")
    return 0


def _pareto(args: argparse.Namespace) -> int:
    settings = get_settings()
    config = load_pareto(Path(args.config))
    qids = set(_dev_halves(settings)[config.half]) if config.half else None
    table = pareto_table(settings.runs_dir, config, qids)
    print(f"{config.name}: {table['queries']} queries; * on the frontier")
    for row in table["systems"]:
        low, high = row["accuracy_ci95"]
        print(
            f"  {'*' if row['frontier'] else ' '} {row['label']:30.30} "
            f"${row['cost_per_1k_usd']:.4f}/1k  {row['accuracy']:.3f} [{low:.3f}, {high:.3f}]"
        )
    run_id, path = write_run_artifact(settings.runs_dir, "pareto", config.name, table)
    if args.export:
        folder = Path(args.export)
        folder.mkdir(parents=True, exist_ok=True)
        for suffix, text in (
            ("svg", render_svg(config, table, run_id)),
            ("md", render_markdown(config, table, run_id)),
        ):
            (folder / f"{config.name}.{suffix}").write_bytes(text.encode("utf-8"))
            print(f"wrote {folder / config.name}.{suffix}")
    print(f"run_id {run_id} -> {path}")
    return 0


def _holm(args: argparse.Namespace) -> int:
    settings = get_settings()
    result = holm_table(settings.runs_dir, load_family(Path(args.family)))
    print(f"{result['family']}: {len(result['tests'])} tests, Holm at alpha {result['alpha']}")
    print("  * significant under every bound; ? significant on the judged answers only")
    for row in result["tests"]:
        low, high = row["diff_ci95"]
        mark = "*" if row["significant_all_bounds"] else "?" if row["significant"] else " "
        line = (
            f"  {mark} {row['label'][:44]:44s} {row['metric']:17s} {row['diff']:+.3f} "
            f"[{low:+.3f}, {high:+.3f}]  p={format_p_value(row['p']):>8s}  "
            f"Holm p={format_p_value(row['p_holm']):>8s}"
        )
        if row["bounds"]:
            line += (
                f"  bounds {row['bounds']['diff_lower']:+.3f}..{row['bounds']['diff_upper']:+.3f}"
                f" Holm p {format_p_value(row['p_holm_lower'])}"
                f"..{format_p_value(row['p_holm_upper'])}"
            )
        print(line)
    run_id, path = write_run_artifact(settings.runs_dir, "holm", "holm", result)
    print(f"run_id {run_id} -> {path}")
    return 0


def _runs(args: argparse.Namespace) -> int:
    with RunStore(get_settings().runs_dir) as store:
        rows = store.runs(split=args.split, metric=args.metric)
    if not rows:
        print("no eval runs yet; run: uv run hoptrace eval <config>")
        return 0
    print(
        f"{'run_id':34} {'split':5} {'status':8} {'dirty':5} {'n':>5} {'err':>3} {args.metric:>17}"
    )
    for r in rows:
        mean = "-" if r["mean"] is None else f"{r['mean']:.3f}"
        print(
            f"{r['run_id']:34} {r['split']:5} {r['status']:8} {r['git_dirty']!s:5} "
            f"{r['queries']:5} {r['errors']:3} {mean:>17}"
        )
    return 0


def _report(args: argparse.Namespace) -> int:
    settings = get_settings()
    records = select_runs(settings.runs_dir, split=args.split, run_ids=args.runs)
    text = render_report(records, generated_at=datetime.now(UTC), baseline=args.baseline)
    run_id, path = write_run_text(settings.runs_dir, "reports", "report", ".md", text)
    print(text)
    print(f"run_id {run_id} -> {path}")
    return 0


def _failures(args: argparse.Namespace) -> int:
    settings = get_settings()
    run_dir = find_run(settings.runs_dir, args.run_id)
    payload = diagnose_run(run_dir, settings.data_dir, allow_test=settings.allow_test_split)
    dist = payload["distribution"]
    overall = dist["overall"]
    outcomes = dist["outcomes"]
    print(
        f"{args.run_id}: {overall['failures']} failures in {dist['queries']} queries "
        f"(ok {outcomes.get('ok', 0)}, unscored {outcomes.get('unscored', 0)}, "
        f"errors {outcomes.get('error', 0)}); evidence = facts in top {payload['context_k']}"
    )
    types = list(dist["by_type"])
    header = "".join(f"{t.removesuffix('_query'):>12}" for t in types)
    print(f"  {'cause':18} {'n':>4}  {'share of failures':22}{header}")
    for cause, entry in overall["causes"].items():
        per_type = "".join(
            f"{dist['by_type'][t]['causes'].get(cause, {}).get('n', 0):>12}" for t in types
        )
        print(f"  {cause:18} {entry['n']:>4}  {_with_ci(entry):22}{per_type}")
    print("  flags: " + ", ".join(f"{k} {v}" for k, v in dist["flags"].items()))
    run_id, path = write_run_artifact(settings.runs_dir, "failures", "failures", payload)
    print(f"run_id {run_id} -> {path}")
    return 0


def _labels_path(settings: Settings, label_set: LabelSet) -> Path:
    return settings.data_dir / "labels" / f"judge-labels-{label_set}.jsonl"


def _answer_pool(settings: Settings) -> AnswerPool:
    queries = {q.qid: q for q in load_dataset(_raw_dir(settings)).queries}
    return collect_answers(settings.runs_dir / "eval", queries)


def _label(args: argparse.Namespace) -> int:
    settings = get_settings()
    path = _labels_path(settings, args.set)
    if args.recheck:
        calibration_file = settings.runs_dir / "judge" / args.recheck / "calibration.json"
        if not calibration_file.exists():
            print(f"error: no judge calibration run {args.recheck!r}", file=sys.stderr)
            return 2
        result = json.loads(calibration_file.read_text(encoding="utf-8"))
        if result.get("hand_label_set") != args.set:
            print(f"error: {args.recheck} did not score the {args.set} set", file=sys.stderr)
            return 2
        keys = {(d["qid"], d["prediction"]) for d in result["hand_labels"]["disagreements"]}
        sample = [item for item, _ in load_labels(path) if item.key in keys]
        what = f"labeled answers to re-check ({args.set} set; the earlier label is not shown)"
    else:
        sample = label_sample(_answer_pool(settings), args.set, args.count)
        what = f"answers the rules could not score ({args.set} set)"
    print(
        f"{len(sample)} {what}; label each against the reference answer by the rules below "
        f"(saved after every label to {path}; q stops, running again continues)"
    )
    labeled = label_items(sample, path, recheck_of=args.recheck)
    print(f"\nlabeled {labeled} now, {len(load_labels(path))} in total -> {path}")
    return 0


def _print_agreement(name: str, result: dict[str, Any] | None, label_set: str = "") -> None:
    if result is None:
        print(f"  {name:13} none yet (run: uv run hoptrace label --set {label_set})")
        return
    low, high = result["kappa_ci95"]
    print(
        f"  {name:13} n={result['n']:4}  kappa {result['kappa']:.3f} [{low:.3f}, {high:.3f}]  "
        f"agreement {result['agreement']:.3f}  unreadable {result['unreadable']}  "
        f"{'pass' if result['passed'] else 'FAIL'}"
    )


def _judge_calibrate(args: argparse.Namespace) -> int:
    return asyncio.run(_calibrate(args, get_settings()))


async def _calibrate(args: argparse.Namespace, settings: Settings) -> int:
    pool = _answer_pool(settings)
    decided = [item for item, _ in pool.decided.values()]
    rules = [
        (item, pool.decided[item.key][1])
        for item in stratified_sample(
            decided, args.size, cell=lambda i: (i.question_type, pool.decided[i.key][1])
        )
    ]
    labels_path = _labels_path(settings, args.labels)
    hand = load_labels(labels_path)
    items = list({item.key: item for item, _ in [*rules, *hand]}.values())
    prompt = JUDGE_PROMPTS[args.prompt]
    async with build_gateway(settings) as gateway:
        judge = Judge(gateway, prompt)
        calls = [(Category.JUDGE, judge.body(i)) for i in items if precheck(i) is None]
        reports = _preflight_calls(gateway, calls, args.approve_usd)
        if args.dry_run:
            print("dry run: nothing sent")
            return 0
        run_id, run_dir = create_run_dir(settings.runs_dir, "judge", "judge-calibrate")
        gateway.bind_run(run_id)
        judged, cost = await judge_all(judge, items)
    result: dict[str, Any] = {
        "run_id": run_id,
        "judge": {
            "model": JUDGE.model,
            "provider": JUDGE.provider,
            "reasoning": dict(JUDGE.reasoning or {}),
            "prompt": prompt.name,
            "prompt_sha256": prompt.sha256(),
            "precheck": PRECHECK_RULE,
        },
        "kappa_min": KAPPA_MIN,
        "answer_runs": list(pool.runs),
        "hand_label_set": args.labels,
        "hand_label_file": labels_path.name,
        "preflight": {str(c): _preflight_dict(r) for c, r in reports.items()},
        "rule_decided": calibration(rules, judged),
        "hand_labels": calibration(hand, judged) if hand else None,
        "cost_usd": cost,
    }
    result["passed"] = result["rule_decided"]["passed"] and bool(
        result["hand_labels"] and result["hand_labels"]["passed"]
    )
    path = run_dir / "calibration.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"judge {JUDGE.model} with {prompt.name}; kappa must reach {KAPPA_MIN}")
    _print_agreement("rule-decided", result["rule_decided"])
    _print_agreement(f"{args.labels} labels", result["hand_labels"], args.labels)
    print(f"  {'passed' if result['passed'] else 'not passed'}; cost ${cost:.6f}")
    print(f"run_id {run_id} -> {path}")
    return 0


def _judge_apply(args: argparse.Namespace) -> int:
    return asyncio.run(_apply(args, get_settings()))


async def _apply(args: argparse.Namespace, settings: Settings) -> int:
    calibrations = []
    for run_id in args.calibration:
        path = settings.runs_dir / "judge" / run_id / "calibration.json"
        if not path.exists():
            print(f"error: no judge calibration run {run_id!r}", file=sys.stderr)
            return 2
        calibrations.append(json.loads(path.read_text(encoding="utf-8")))
    judge_config = judge_info(calibrations, JUDGE.model)
    parents = []
    for run_id in dict.fromkeys(args.runs):
        manifest, rows = load_run(find_run(settings.runs_dir, run_id))
        if manifest["split"] not in JUDGED_SPLITS or "judged_from" in manifest:
            print(f"error: {run_id} is a judged copy or not on a judged split", file=sys.stderr)
            return 2
        parents.append((manifest, rows))
    queries = {q.qid: q for q in load_dataset(_raw_dir(settings)).queries}
    items = list({i.key: i for _, rows in parents for i in pending_items(rows, queries)}.values())
    async with build_gateway(settings) as gateway:
        judge = Judge(gateway, JUDGE_PROMPTS[judge_config["prompt"]])
        calls = [(Category.JUDGE, judge.body(i)) for i in items if precheck(i) is None]
        reports = _preflight_calls(gateway, calls, args.approve_usd)
        if args.dry_run:
            print(f"dry run: {len(items)} pending answers in {len(parents)} runs; nothing sent")
            return 0
        apply_id, apply_dir = create_run_dir(settings.runs_dir, "judge", "judge-apply")
        gateway.bind_run(apply_id)
        judged, cost = await judge_all(judge, items)
    written = []
    for manifest, rows in parents:
        new_rows, pending = judged_rows(rows, queries, judged)
        run_id, _ = write_judged_run(settings.runs_dir, manifest, new_rows, judge_config, apply_id)
        written.append({"parent": manifest["run_id"], "judged": run_id, "still_pending": pending})
        print(f"  {manifest['run_id']} -> {run_id} ({pending} still pending)")
    result = {
        "run_id": apply_id,
        "judge": judge_config,
        "answers": len(items),
        "prechecked": sum(precheck(i) is not None for i in items),
        "preflight": {str(c): _preflight_dict(r) for c, r in reports.items()},
        "runs": written,
        "cost_usd": cost,
    }
    path = apply_dir / "apply.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"judged {len(items)} distinct pending answers; cost ${cost:.6f}")
    print(f"run_id {apply_id} -> {path}")
    return 0


async def _open_live(
    stack: AsyncExitStack, settings: Settings, *, replay: bool
) -> tuple[LiveAnswerer, Callable[[str], str]]:
    """Open the live systems on ``stack``; also return the config name -> system lookup."""
    store = await stack.enter_async_context(QdrantStore(settings.qdrant_url))
    gateway = await stack.enter_async_context(
        build_gateway(settings, run_id=LIVE_RUN_ID, replay=replay)
    )
    tracer = build_tracer(settings) if not replay else Tracer(None, None, "replay")
    stack.callback(tracer.close)
    corpus = await load_corpus(settings, store)
    recorded = await recorded_queries(settings, gateway) if replay else None
    answerer = LiveAnswerer(corpus, gateway, tracer, recorded=recorded)
    return answerer, lambda config_name: system_of(config_name, corpus)


def _ask(args: argparse.Namespace) -> int:
    async def answer() -> int:
        async with AsyncExitStack() as stack:
            answerer, _ = await _open_live(stack, get_settings(), replay=args.replay)
            cost = 0.0
            try:
                async for step in answerer.ask(args.question, args.system):
                    cost += step.cost_usd
                    print(f"[{step.name}] {step.latency_ms:.0f} ms, ${step.cost_usd:.6f}")
                    for key, value in step.data.items():
                        if key == "sources":
                            for s in value:
                                day = s["published_at"][:10]
                                print(f"  {s['rank']:2}. {s['source']}, {day}: {s['title']}")
                        elif key != "ranking":
                            print(f"  {key}: {value}")
            except UncachedCallError:
                print(
                    "error: this question is not recorded; ask it without --replay", file=sys.stderr
                )
                return 2
            print(f"total ${cost:.6f}")
        return 0

    return asyncio.run(answer())


def _live_check(args: argparse.Namespace) -> int:
    settings = get_settings()
    manifest, rows = load_run(find_run(settings.runs_dir, args.run_id))
    questions = {q.qid: q.query for q in load_dataset(_raw_dir(settings)).queries}

    async def check() -> dict[str, Any]:
        async with AsyncExitStack() as stack:
            answerer, system_for = await _open_live(stack, settings, replay=True)
            system = system_for(manifest["config"]["name"])
            return await check_run(answerer, system, rows, questions, settings.concurrency)

    result = asyncio.run(check())
    print(
        f"{args.run_id}: {result['identical']} of {result['questions']} answered identically live"
    )
    for qid, keys in list(result["different"].items())[:10]:
        print(f"  {qid} differs in {', '.join(keys)}")
    payload = {"eval_run_id": args.run_id, **result}
    run_id, path = write_run_artifact(settings.runs_dir, "live", "live-check", payload)
    print(f"run_id {run_id} -> {path}")
    return 1 if result["different"] else 0


def _doctor(_: argparse.Namespace) -> int:
    checks = run_checks(get_settings())
    for status, message in checks:
        print(f"[{status:<4}] {message}")
    return 1 if any(status == "FAIL" for status, _ in checks) else 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with all subcommands."""
    parser = argparse.ArgumentParser(prog="hoptrace", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="check Python, local models, Qdrant and API keys")
    doctor.set_defaults(func=_doctor)
    prices = sub.add_parser("prices", help="save a snapshot of pinned-provider prices (free)")
    prices.set_defaults(func=_prices)
    spend = sub.add_parser("spend", help="show ledger spend by category vs cap")
    spend.set_defaults(func=_spend)
    smoke = sub.add_parser("smoke", help="pre-flight (and with --send, run) a tiny live check")
    smoke.add_argument("--send", action="store_true", help="make the paid calls (~$0.000002)")
    smoke.set_defaults(func=_smoke)
    bench = sub.add_parser("bench-local", help="benchmark local embedder/reranker CPU throughput")
    bench.add_argument("--threads", type=int, default=None, help="ONNX threads (default: auto)")
    bench.add_argument("--chunks", type=int, default=128, help="chunks embedded per repeat")
    bench.add_argument("--pairs", type=int, default=64, help="pairs reranked per repeat")
    bench.add_argument("--repeats", type=int, default=3, help="timed repeats after warm-up")
    bench.set_defaults(func=_bench_local)
    data = sub.add_parser("data", help="download and validate the MultiHop-RAG dataset (free)")
    data_sub = data.add_subparsers(dest="data_command", required=True)
    data_sub.add_parser(
        "download", help="fetch the pinned dataset files into data/raw and verify SHA-256"
    ).set_defaults(func=_data_download)
    data_sub.add_parser(
        "validate", help="check integrity, print stats and samples, write a run artifact"
    ).set_defaults(func=_data_validate)
    chunk = data_sub.add_parser(
        "chunk", help="build the content-hashed chunk set and gold mapping (if missing)"
    )
    chunk.add_argument(
        "--max-tokens",
        type=int,
        choices=range(32, 1025),
        default=MAX_TOKENS,
        metavar="N",
        help=f"most tokens per chunk, 32 to 1024 (default {MAX_TOKENS})",
    )
    chunk.set_defaults(func=_data_chunk)
    data_sub.add_parser(
        "split", help="write the dev/test/smoke splits and hashes (or verify existing ones)"
    ).set_defaults(func=_data_split)
    run = sub.add_parser(
        "eval", help="evaluate a run config on a split (writes runs/eval/<run_id>/)"
    )
    run.add_argument("config", help="path to a TOML run config, e.g. configs/oracle.toml")
    run.add_argument(
        "--split",
        choices=[str(s) for s in Split],
        default=str(Split.SMOKE),
        help="query split (test is refused unless HOPTRACE_ALLOW_TEST_SPLIT=1)",
    )
    run.add_argument(
        "--approve-usd",
        type=float,
        default=None,
        metavar="USD",
        help="allow a paid run whose pre-flight estimate exceeds $0.25, up to this amount",
    )
    run.add_argument(
        "--dry-run", action="store_true", help="print the pre-flight estimate and stop"
    )
    run.add_argument(
        "--replay",
        action="store_true",
        help="re-run from the response cache only ($0); rows state each query's full price",
    )
    run.set_defaults(func=_eval)
    index = sub.add_parser(
        "index", help="embed the chunk set and load it into Qdrant (only what is missing)"
    )
    index.add_argument("config", help="a dense-retrieval run config, e.g. configs/dense-bge.toml")
    index.add_argument(
        "--approve-usd",
        type=float,
        default=None,
        metavar="USD",
        help="allow API embedding whose pre-flight estimate exceeds $0.25, up to this amount",
    )
    index.add_argument(
        "--dry-run", action="store_true", help="print the pre-flight estimate and stop"
    )
    index.set_defaults(func=_index)
    compare = sub.add_parser("compare", help="paired comparison of two eval runs (b vs a)")
    compare.add_argument("run_a", help="baseline run_id (folder name under runs/eval)")
    compare.add_argument("run_b", help="candidate run_id")
    compare.add_argument(
        "--half",
        choices=("design", "held-out"),
        help="only this half of dev (router rules are written on design, scored on held-out)",
    )
    compare.set_defaults(func=_compare)
    route = sub.add_parser(
        "route", help="compose a routed run from one finished run per route (free)"
    )
    route.add_argument("config", help="a router TOML, e.g. configs/routers/rag-routed.toml")
    route.add_argument(
        "--runs", nargs="+", required=True, metavar="RUN_ID", help="one eval run per routed config"
    )
    route.set_defaults(func=_route)
    holm = sub.add_parser(
        "holm", help="Holm-corrected p-values for a declared family of compare results"
    )
    holm.add_argument("family", help="family TOML, e.g. configs/families/dev-ablations.toml")
    holm.set_defaults(func=_holm)
    pareto = sub.add_parser(
        "pareto", help="cost against accuracy for a declared set of judged runs, and the frontier"
    )
    pareto.add_argument("config", help="a Pareto TOML, e.g. configs/pareto/dev-held-out.toml")
    pareto.add_argument(
        "--export", metavar="DIR", help="also write the chart (SVG) and its table (markdown) here"
    )
    pareto.set_defaults(func=_pareto)
    runs = sub.add_parser("runs", help="list eval runs with one metric (reads runs/ via DuckDB)")
    runs.add_argument("--split", choices=[str(s) for s in Split], default=None)
    runs.add_argument("--metric", choices=METRICS, default="doc_complete@10")
    runs.set_defaults(func=_runs)
    failures = sub.add_parser(
        "failures", help="classify each failed query of a RAG run by primary cause"
    )
    failures.add_argument("run_id", help="eval run that retrieves and generates")
    failures.set_defaults(func=_failures)
    report = sub.add_parser(
        "report", help="write a markdown table of all runs on a split to runs/reports/"
    )
    chosen = report.add_mutually_exclusive_group()
    chosen.add_argument(
        "--split",
        choices=[str(s) for s in Split],
        default=str(Split.DEV),
        help="report every run on this split (default: dev)",
    )
    chosen.add_argument("--runs", nargs="+", metavar="RUN_ID", help="report exactly these runs")
    report.add_argument("--baseline", metavar="RUN_ID", help="add paired diffs against this run")
    report.set_defaults(func=_report)
    judge = sub.add_parser("judge", help="LLM judge for the answers the rules cannot score")
    judge_sub = judge.add_subparsers(dest="judge_command", required=True)
    calibrate = judge_sub.add_parser(
        "calibrate",
        help="judge a stratified sample of rule-decided answers and the hand labels; kappa",
    )
    calibrate.add_argument(
        "--size", type=int, default=300, help="rule-decided answers to judge (default 300)"
    )
    calibrate.add_argument("--prompt", choices=list(JUDGE_PROMPTS), default="judge-correct-v3")
    calibrate.add_argument(
        "--labels",
        choices=LABEL_SETS,
        default="tune",
        help="hand-label set to score (default tune; holdout only with a frozen prompt)",
    )
    calibrate.add_argument(
        "--approve-usd",
        type=float,
        default=None,
        metavar="USD",
        help="allow a judge run whose pre-flight estimate exceeds $0.25, up to this amount",
    )
    calibrate.add_argument(
        "--dry-run", action="store_true", help="print the pre-flight estimate and stop"
    )
    calibrate.set_defaults(func=_judge_calibrate)
    apply = judge_sub.add_parser(
        "apply",
        help="judge the pending answers of answer runs; write judged copies as new eval runs",
    )
    apply.add_argument("runs", nargs="+", metavar="RUN_ID", help="answer runs (dev, pilot, smoke)")
    apply.add_argument(
        "--calibration",
        nargs="+",
        required=True,
        metavar="RUN_ID",
        help="calibration runs of the judge to apply (recorded with their kappas)",
    )
    apply.add_argument(
        "--approve-usd",
        type=float,
        default=None,
        metavar="USD",
        help="allow a judge run whose pre-flight estimate exceeds $0.25, up to this amount",
    )
    apply.add_argument("--dry-run", action="store_true", help="print the pre-flight and stop")
    apply.set_defaults(func=_judge_apply)
    ask = sub.add_parser("ask", help="answer any question live, printing each step")
    ask.add_argument("question")
    ask.add_argument("--system", choices=[ROUTER, *SYSTEMS], default=ROUTER)
    ask.add_argument(
        "--replay", action="store_true", help="recorded questions only: $0, no API call"
    )
    ask.set_defaults(func=_ask)
    live_check = sub.add_parser(
        "live-check", help="re-answer an eval run with the live system ($0) and count differences"
    )
    live_check.add_argument("run_id", help="a run of an offered system, e.g. rag-routed-...")
    live_check.set_defaults(func=_live_check)
    label = sub.add_parser(
        "label", help="hand-label answers the rules cannot score (judge calibration)"
    )
    label.add_argument("--set", choices=LABEL_SETS, default="tune", help="label set (default tune)")
    label.add_argument(
        "--count",
        type=int,
        default=LABEL_COUNT,
        help=f"answers in the label sample (default {LABEL_COUNT})",
    )
    label.add_argument(
        "--recheck",
        metavar="RUN_ID",
        help="re-label, blind, the answers a judge calibration run disagreed on",
    )
    label.set_defaults(func=_label)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv`` and run the chosen subcommand; return the exit code."""
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except _EXPECTED_ERRORS as exc:
        # Known, actionable failures get one line saying what to do instead of a traceback.
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
