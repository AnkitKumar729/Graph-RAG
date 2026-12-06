"""
GraphRAG command-line interface (run from the backend/ folder).

    python -m app.cli status
    python -m app.cli ingest ../data/documents
    python -m app.cli ask "Who manages the person who designed the RMA Portal AI search feature?"
    python -m app.cli ask "Which application uses Django?" --mode compare
    python -m app.cli entities
    python -m app.cli neighbors "Rahul Sharma"
    python -m app.cli evaluate --top-k 3
    python -m app.cli retrieval --top-k 3
    python -m app.cli reset --yes

Add --save-svg FILE to any command to export its output as a terminal screenshot (SVG).
"""
import re
import sys
import json
import time
import logging
import argparse
from pathlib import Path
from typing import Dict, List

from rich import box
from rich.console import Console
from rich.columns import Columns
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from app.core.config import settings
from app.generation.llm import LLMError, is_refusal
from app.graph.normalize import entity_key
from app.ingestion.loaders import SUPPORTED_EXTENSIONS

console = Console()

TYPE_STYLES = {
    "Person": "bright_cyan", "Organization": "bright_magenta", "Product": "bright_yellow",
    "Technology": "bright_green", "Concept": "grey70", "Location": "bright_blue", "Event": "bright_red",
}
VIA_STYLES = {"vector": "blue", "graph": "magenta", "vector+graph": "bold green"}

# Systems compared by `evaluate`: the plain vector baseline, the first GraphRAG prototype and the final version
SYSTEMS = {
    "vector": {"mode": "vector", "FACT_RANKING": "similarity", "STRICT_PROMPT": False, "ANSWER_CHECK": False},
    "hybrid-v1": {"mode": "hybrid", "FACT_RANKING": "similarity", "STRICT_PROMPT": False, "ANSWER_CHECK": False},
    "hybrid": {"mode": "hybrid", "FACT_RANKING": "chain", "STRICT_PROMPT": True, "ANSWER_CHECK": True},
}
SYSTEM_TITLES = {"vector": "Vector RAG", "hybrid-v1": "GraphRAG v1", "hybrid": "GraphRAG final"}


# ------------------------------------------------------------------ helpers

def _entity(name: str, entity_type: str = None) -> Text:
    return Text(name, style=TYPE_STYLES.get(entity_type or "Concept", "white"))

def _fact_text(fact) -> Text:
    text = _entity(fact.source, fact.source_type)
    text.append(f" ─[{fact.relationship}]→ ", style="dim")
    text.append_text(_entity(fact.target, fact.target_type))
    return text

def _services():
    from app.services import dependencies
    return dependencies

def _short_path(path: str) -> str:
    """Data paths are shown relative to the backend folder when they live inside it."""
    from app.core.config import BACKEND_DIR
    resolved = Path(settings.resolve_path(path))
    try:
        return "backend/" + str(resolved.relative_to(BACKEND_DIR))
    except ValueError:
        return str(resolved)

def _highlight_citations(answer: str) -> Text:
    text = Text(answer)
    text.highlight_regex(r"\[(?:F|S)\d+\]", "bold yellow")
    text.highlight_regex(r"\*\*[^*]+\*\*", "bold")
    return text


# ----------------------------------------------------------------- commands

def cmd_status(args):
    deps = _services()
    status = deps.system_status()
    llm = status["llm"]
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    ready = "[green]✓ local model, no API key needed[/]" if llm["local"] else "[green]✓ configured[/]"
    grid.add_row("LLM", f"{llm['model']}  [dim]via {llm['provider']}[/]  "
                        + (ready if llm["configured"] else "[red]✗ no API key (mock mode)[/]"))
    answering = status["answering"]
    grid.add_row("Answering", f"fact ranking: [bold]{answering['fact_ranking']}[/] · strict prompt: "
                              f"[bold]{'on' if answering['strict_prompt'] else 'off'}[/] · answer check: "
                              f"[bold]{'on' if answering['answer_check'] else 'off'}[/]")
    embedder = deps.get_embedder()
    grid.add_row("Embeddings", f"{status['embedding_model']}  [dim]({len(embedder.embed_text('x'))}-d, "
                               f"{embedder.max_tokens}-token window)[/]")
    grid.add_row("Vector store", f"ChromaDB  [dim]{_short_path(settings.CHROMA_PATH)}[/]")
    backend = "Neo4j  [dim]" + settings.NEO4J_URI if status["graph_backend"] == "neo4j" else \
        "Local graph (NetworkX)  [dim]" + _short_path(settings.LOCAL_GRAPH_PATH)
    grid.add_row("Graph store", backend + "[/]")
    grid.add_row("Corpus", f"[bold]{status['documents']}[/] documents · [bold]{status['chunks']}[/] chunks · "
                           f"[bold]{status['entities']}[/] entities · [bold]{status['relationships']}[/] relationships")
    console.print(Panel(grid, title="[bold]GraphRAG status", border_style="cyan", expand=False))

    documents = deps.get_vector_store().list_documents()
    if documents:
        table = Table(box=box.SIMPLE_HEAD, title="Ingested documents", title_justify="left")
        table.add_column("Document")
        table.add_column("Type")
        table.add_column("Pages", justify="right")
        table.add_column("Chunks", justify="right")
        table.add_column("Id", style="dim")
        for doc in documents:
            table.add_row(doc["filename"], doc["file_type"], str(doc["pages"]), str(doc["chunks"]), doc["document_id"])
        console.print(table)


def _collect_files(paths: List[str]) -> List[Path]:
    files = []
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            files.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS))
        elif path.exists():
            files.append(path)
        else:
            console.print(f"[red]Not found:[/] {path}")
    return files


def cmd_ingest(args):
    deps = _services()
    service = deps.get_ingestion_service()
    files = _collect_files(args.paths)
    if not files:
        console.print("[red]No supported files found[/] (supported: " + ", ".join(sorted(SUPPORTED_EXTENSIONS)) + ")")
        return 1

    console.print(f"Graph store: [bold]{deps.get_graph_store().backend}[/] · LLM: [bold]{settings.LLM_MODEL}[/]\n")
    summary = Table(box=box.ROUNDED, title="Ingestion summary", title_justify="left", header_style="bold cyan")
    for column in ("Document", "Pages", "Chunks", "Entities", "Relationships", "Time", "Status"):
        summary.add_column(column, justify="left" if column in ("Document", "Status") else "right")

    triples = []
    aliases = {}
    for file in files:
        extractions = []
        with Progress(SpinnerColumn(), TextColumn("[bold]{task.description}"), BarColumn(),
                      MofNCompleteColumn(), TimeElapsedColumn(), console=console, transient=True,
                      disable=console.record) as progress:  # no bar in saved screenshots
            task = progress.add_task(f"Extracting graph from {file.name}", total=None)

            def on_progress(done, total, extraction):
                progress.update(task, total=total, completed=done)
                extractions.append(extraction)

            try:
                result = service.ingest(file.read_bytes(), file.name, force=args.force, on_progress=on_progress)
            except Exception as e:
                summary.add_row(file.name, "-", "-", "-", "-", "-", f"[red]failed: {e}[/]")
                continue

        if result.get("skipped"):
            summary.add_row(file.name, "-", "-", "-", "-", "-", "[yellow]unchanged – skipped[/]")
            continue
        status = "[green]✓ ingested[/]" if not result["failed_chunks"] else \
            f"[yellow]✓ ({result['failed_chunks']} chunk(s) failed)[/]"
        summary.add_row(file.name, str(result["documents_extracted"]), str(result["chunks_created"]),
                        str(result["entities_extracted"]), str(result["relationships_extracted"]),
                        f"{result['seconds']:.1f}s", status)
        aliases.update(result.get("aliases", {}))
        for extraction in extractions:
            types = {e.name: e.type for e in extraction.entities}
            for rel in extraction.relationships:
                triples.append((file.name, rel, types))

    console.print(summary)

    if triples and args.show_triples:
        table = Table(box=box.SIMPLE_HEAD, title=f"Extracted knowledge-graph triples (showing {min(len(triples), args.show_triples)} of {len(triples)})",
                      title_justify="left", header_style="bold")
        table.add_column("Subject")
        table.add_column("Relationship", style="dim")
        table.add_column("Object")
        table.add_column("Source", style="dim")
        for filename, rel, types in triples[:args.show_triples]:
            table.add_row(_entity(rel.source, types.get(rel.source)), rel.relationship,
                          _entity(rel.target, types.get(rel.target)), filename)
        console.print(table)

    if aliases:
        merged = " · ".join(f"{short} → [bold]{full}[/]" for short, full in aliases.items())
        console.print(f"[bold]Merged names (entity resolution):[/] {merged}")

    status = deps.system_status()
    console.print(f"[bold]Corpus:[/] {status['documents']} documents · {status['chunks']} chunks · "
                  f"{status['entities']} entities · {status['relationships']} relationships "
                  f"[dim](graph store: {status['graph_backend']})[/]")
    return 0


def _print_answer(response, question: str, show_context: bool = True, show_answer: bool = True):
    if response.mode == "hybrid" and show_context:
        if response.entities:
            line = Text("Linked entities: ", style="bold")
            for i, name in enumerate(response.entities):
                if i:
                    line.append(" · ", style="dim")
                node = next((n["data"] for n in response.graph if n["data"].get("label") == name), {})
                line.append_text(_entity(name, node.get("type")))
            console.print(line)
        else:
            console.print("[bold]Linked entities:[/] [dim]none – graph not used for this question[/]")

        if response.graph_facts:
            # Facts cited in the answer first (★), then the highest-ranked remaining ones
            cited = set(re.findall(r"\b(F\d+)\b", response.answer))
            ordered = sorted(response.graph_facts, key=lambda f: (f.label not in cited, int(f.label[1:])))
            facts = Table(box=box.SIMPLE_HEAD, title_justify="left", header_style="bold magenta", pad_edge=False,
                          min_width=72, title=f"Knowledge-graph facts · {len(response.graph_facts)} retrieved · ★ cited in the answer")
            facts.add_column("#", style="yellow")
            facts.add_column("Fact")
            facts.add_column("Hop", justify="right", style="dim")
            for fact in ordered[:10]:
                label = f"★ {fact.label}" if fact.label in cited else f"  {fact.label}"
                facts.add_row(label, _fact_text(fact), str(fact.hop))
            if len(ordered) > 10:
                facts.add_row("", Text(f"… {len(ordered) - 10} more facts in the context", style="dim"), "")
            console.print(facts)

    if show_context and response.sources:
        sources = Table(box=box.SIMPLE_HEAD, title="Retrieved passages (Sim. = cosine similarity to the question)",
                        title_justify="left", header_style="bold blue", pad_edge=False)
        sources.add_column("#", style="yellow")
        sources.add_column("Document", no_wrap=True)
        sources.add_column("Retrieved via", no_wrap=True)
        sources.add_column("Sim.", justify="right")
        sources.add_column("Excerpt", style="dim", overflow="ellipsis", no_wrap=True, max_width=44)
        for src in response.sources:
            sources.add_row(src.label, src.document, Text(src.retrieval, style=VIA_STYLES.get(src.retrieval, "")),
                            f"{src.score:.2f}" if src.score is not None else "–", src.snippet.replace("\n", " "))
        console.print(sources)

    if not show_answer:
        return
    t = response.timings
    timing = f"{t.get('total_ms', 0) / 1000:.2f} s"
    parts = [f"retrieval {t.get('vector_retrieval_ms', 0) + t.get('graph_retrieval_ms', 0):.0f} ms"]
    if "generation_ms" in t:
        parts.append(f"LLM {t['generation_ms']:.0f} ms")
    if "check_ms" in t:
        parts.append(f"check {t['check_ms']:.0f} ms")
    console.print(Panel(_highlight_citations(response.answer),
                        title=f"[bold]Answer[/] · {response.mode}", subtitle=f"[dim]{timing} ({', '.join(parts)})",
                        border_style="green" if response.mode == "hybrid" else "blue", padding=(1, 2)))
    _print_check(response)


def _print_check(response):
    check = response.check
    if check is None:
        return
    if check.supported:
        console.print("[green]✓ Answer check:[/] every claim is supported by the retrieved context")
        return
    console.print(f"[yellow]⚠ Answer check removed an unsupported claim:[/] {check.problem}")
    console.print(Text("  Before the check: ", style="dim").append(check.original_answer or "", style="dim strike"))


def cmd_ask(args):
    deps = _services()
    service = deps.get_hybrid_service()
    deps.get_embedder().embed_text("warm-up")  # model start-up should not count as retrieval time
    if args.top_k:
        settings.VECTOR_TOP_K = args.top_k
        settings.CONTEXT_MAX_CHUNKS = args.top_k
    title = "Question" + (f" · chunk budget top-{args.top_k}" if args.top_k else "")
    console.print(Panel(Text(args.question, style="bold"), title=title, border_style="cyan", expand=False))
    if args.mode == "compare":
        vector = service.answer_question(args.question, mode="vector")
        hybrid = service.answer_question(args.question, mode="hybrid")
        _print_answer(hybrid, args.question, show_context=True, show_answer=False)
        console.print(Columns([
            Panel(_highlight_citations(vector.answer), title="[bold blue]Vector RAG (baseline)",
                  subtitle=f"[dim]{vector.timings['total_ms'] / 1000:.2f} s", border_style="blue", width=62),
            Panel(_highlight_citations(hybrid.answer), title="[bold green]Hybrid GraphRAG",
                  subtitle=f"[dim]{hybrid.timings['total_ms'] / 1000:.2f} s", border_style="green", width=62),
        ]))
    else:
        response = service.answer_question(args.question, mode=args.mode)
        _print_answer(response, args.question, show_context=not args.quiet)
    return 0


def cmd_entities(args):
    rows = _services().get_graph_store().list_entities(args.limit)
    table = Table(box=box.SIMPLE_HEAD, title=f"Knowledge-graph entities ({len(rows)})", title_justify="left",
                  header_style="bold")
    table.add_column("Entity")
    table.add_column("Type")
    table.add_column("Relationships", justify="right")
    table.add_column("Mentioned in chunks", justify="right")
    for row in rows:
        table.add_row(_entity(row["name"], row["type"]), row["type"], str(row["degree"]), str(row["mentions"]))
    console.print(table)


def cmd_neighbors(args):
    from app.graph.normalize import entity_key
    store = _services().get_graph_store()
    known = store.entities()
    key = entity_key(args.entity)
    if key not in known:
        matches = [k for k in known if key and key in k]
        if not matches:
            console.print(f"[red]Entity not found:[/] {args.entity}")
            return 1
        key = min(matches, key=len)
    facts = store.expand([key], args.depth, 60)
    table = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False,
                  title=f"Neighbourhood of {known[key]['name']} (≤ {args.depth} hops)", title_justify="left")
    table.add_column("Hop", justify="right", style="dim")
    table.add_column("Fact")
    for fact in facts:
        table.add_row(str(fact.hop), _fact_text(fact))
    console.print(table)
    return 0


def _score(question: Dict, answer: str) -> bool:
    if question["category"] == "unanswerable":
        return is_refusal(answer)
    return all(expected.lower() in answer.lower() for expected in question["expected"])


def _use_system(name: str) -> str:
    """Switches the answer settings to one of the compared systems and returns its retrieval mode."""
    config = SYSTEMS[name]
    for key, value in config.items():
        if key != "mode":
            setattr(settings, key, value)
    return config["mode"]


def _summary_rows(results: List[Dict]) -> List[tuple]:
    """(label, rows) groups shown in the accuracy table: each category, the trap questions and overall."""
    groups = [(c, [r for r in results if r["category"] == c]) for c in dict.fromkeys(r["category"] for r in results)]
    traps = [r for r in results if r.get("trap")]
    if traps:
        groups.append(("  of which traps", traps))
    groups.append(("overall", results))
    return groups


def cmd_evaluate(args):
    deps = _services()
    service = deps.get_hybrid_service()
    deps.get_embedder().embed_text("warm-up")
    spec = json.loads(Path(args.questions).read_text())
    questions = spec["questions"]
    if args.only:
        questions = [q for q in questions if q["id"] in args.only.split(",")]
    if args.limit:
        questions = questions[:args.limit]
    systems = [m.strip() for m in args.systems.split(",")]
    unknown = [m for m in systems if m not in SYSTEMS]
    if unknown:
        console.print(f"[red]Unknown system(s):[/] {', '.join(unknown)} (choose from {', '.join(SYSTEMS)})")
        return 1
    if args.top_k:
        settings.VECTOR_TOP_K = args.top_k
        settings.CONTEXT_MAX_CHUNKS = args.top_k

    console.print(f"[bold]{spec.get('name', 'Evaluation')}[/] · {len(questions)} questions · "
                  f"systems: {', '.join(SYSTEM_TITLES[m] for m in systems)} · "
                  f"retrieval budget: top-{settings.VECTOR_TOP_K} chunks · LLM: {settings.LLM_MODEL}\n")
    results = []
    stopped = None
    with Progress(SpinnerColumn(), TextColumn("[bold]{task.description}"), BarColumn(), MofNCompleteColumn(),
                  TimeElapsedColumn(), console=console, transient=True, disable=console.record) as progress:
        task = progress.add_task("Evaluating", total=len(questions) * len(systems))
        for q in questions:
            row = {**q, "answers": {}, "correct": {}, "latency_ms": {}, "checked": {}}
            for name in systems:
                progress.update(task, description=f"{q['id']} · {SYSTEM_TITLES[name]}")
                mode = _use_system(name)
                response = None
                for attempt in range(2):   # one extra try after a pause, for rate limits
                    try:
                        response = service.answer_question(q["question"], mode=mode)
                        break
                    except LLMError as e:
                        if attempt == 0:
                            progress.update(task, description=f"{q['id']} · rate limited, waiting 60 s")
                            time.sleep(60)
                        else:
                            stopped = str(e)
                if response is None:
                    break
                row["answers"][name] = response.answer
                row["correct"][name] = _score(q, response.answer)
                row["latency_ms"][name] = response.timings.get("total_ms", 0)
                if response.check is not None:
                    row["checked"][name] = response.check.model_dump()
                # The same system without the answer check (= the answer before the check changed it)
                before = response.check.original_answer if response.check and not response.check.supported else response.answer
                row["correct"][f"{name}:no-check"] = _score(q, before)
                progress.advance(task)
            if stopped:
                break
            results.append(row)

    if stopped:
        console.print(f"[red]Stopped early:[/] {stopped}\n[dim]Answers are cached, so running the same command "
                      f"again continues where it stopped.[/]")
    if not results:
        return 1

    table = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False)
    table.add_column("ID", style="dim")
    table.add_column("Category")
    table.add_column("Question", overflow="ellipsis", no_wrap=True, max_width=58)
    table.add_column("Expected", overflow="ellipsis", no_wrap=True, max_width=20)
    for name in systems:
        table.add_column(SYSTEM_TITLES[name], justify="center")
    for row in results:
        expected = ", ".join(row["expected"]) or ("(refuse – trap)" if row.get("trap") else "(refuse)")
        marks = ["[green]✓[/]" if row["correct"][m] else "[red]✗[/]" for m in systems]
        table.add_row(row["id"], row["category"], row["question"], expected, *marks)
    console.print(table)

    columns = list(systems)
    if "hybrid" in systems and SYSTEMS["hybrid"]["ANSWER_CHECK"]:
        columns.insert(columns.index("hybrid"), "hybrid:no-check")
    titles = {**SYSTEM_TITLES, "hybrid:no-check": "Final, no check"}
    summary = Table(box=box.ROUNDED, title="Accuracy by question type", title_justify="left", header_style="bold cyan")
    summary.add_column("Category")
    summary.add_column("n", justify="right")
    for column in columns:
        summary.add_column(titles[column], justify="right")
    for label, rows in _summary_rows(results):
        cells = []
        for column in columns:
            correct = sum(r["correct"][column] for r in rows)
            cells.append(f"{correct}/{len(rows)} ({100 * correct / len(rows):.0f}%)")
        summary.add_row(label, str(len(rows)), *cells,
                        style="bold" if label == "overall" else ("dim" if label.startswith(" ") else None))
    latency = [f"{sum(r['latency_ms'][c] for r in results) / len(results) / 1000:.2f} s" if c in systems else ""
               for c in columns]
    summary.add_row("avg. latency", "", *latency, style="dim")
    console.print(summary)
    if "hybrid" in systems:
        changed = sum(1 for r in results if not r["checked"].get("hybrid", {}).get("supported", True))
        console.print(f"[dim]The answer check changed {changed} of {len(results)} final answers.[/]")

    stem = Path(args.questions).stem
    out = Path(args.out) if args.out else Path("eval/results") / f"{stem}_top{settings.VECTOR_TOP_K}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"settings": {"top_k": settings.VECTOR_TOP_K, "model": settings.LLM_MODEL,
                                            "graph_backend": deps.get_graph_store().backend,
                                            "systems": {m: SYSTEMS[m] for m in systems}},
                               "complete": not stopped,
                               "results": results}, indent=2))
    console.print(f"[dim]Saved detailed results to {out}[/]")
    return 0


def cmd_retrieval(args):
    """
    Retrieval-only evaluation (no LLM calls, so it is fast and free):
      - answer in context: does the context given to the LLM contain the expected answer at all?
      - chain found: for multi-hop questions, are all the facts of the needed chain among the first N facts?
    """
    deps = _services()
    service = deps.get_hybrid_service()
    retriever = deps.get_graph_retriever()
    deps.get_embedder().embed_text("warm-up")
    spec = json.loads(Path(args.questions).read_text())
    questions = [q for q in spec["questions"] if q["category"] != "unanswerable"]
    if args.top_k:
        settings.VECTOR_TOP_K = args.top_k
        settings.CONTEXT_MAX_CHUNKS = args.top_k
    budgets = [int(b) for b in args.fact_budgets.split(",")]

    def contains_answer(q, context):
        return context is not None and all(e.lower() in context.lower() for e in q["expected"])

    hits = {name: [] for name in SYSTEMS}
    for q in questions:
        for name in SYSTEMS:
            mode = _use_system(name)
            _, context = service._retrieve(q["question"], mode)
            hits[name].append(contains_answer(q, context))

    table = Table(box=box.ROUNDED, header_style="bold cyan", title_justify="left",
                  title=f"Answer contained in the context given to the LLM (top-{settings.VECTOR_TOP_K} chunks"
                        f" + up to {settings.GRAPH_MAX_FACTS} graph facts)")
    table.add_column("Category")
    table.add_column("n", justify="right")
    for name in SYSTEMS:
        table.add_column(SYSTEM_TITLES[name], justify="right")
    for category in list(dict.fromkeys(q["category"] for q in questions)) + ["overall"]:
        idx = [i for i, q in enumerate(questions) if category in ("overall", q["category"])]
        table.add_row(category, str(len(idx)), *[f"{sum(hits[n][i] for i in idx)}/{len(idx)}" for n in SYSTEMS],
                      style="bold" if category == "overall" else None)
    console.print(table)

    saved = {"top_k": settings.VECTOR_TOP_K, "max_facts": settings.GRAPH_MAX_FACTS,
             "answer_in_context": {name: {q["id"]: hit for q, hit in zip(questions, hits[name])} for name in SYSTEMS},
             "fact_ranks": {}, "chain_found": {}}

    # Fact selection: where do the facts of the needed chain end up in the ranking?
    chains = [q for q in questions if q.get("path")]
    if not chains:
        return 0
    found = {(m, b): 0 for m in ("similarity", "chain") for b in budgets}
    detail = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False,
                   title="Rank of each needed fact (– = not reachable in the graph)", title_justify="left")
    detail.add_column("ID", style="dim")
    detail.add_column("Question", overflow="ellipsis", no_wrap=True, max_width=56)
    detail.add_column("Candidates", justify="right")
    detail.add_column("v1 (similarity)")
    detail.add_column("final (chain)")
    for q in chains:
        linked = retriever.link_entities(q["question"])
        candidates = retriever.graph.expand(list(linked), settings.GRAPH_MAX_DEPTH, settings.GRAPH_MAX_FACTS * 8)
        ranks = {}
        for method in ("similarity", "chain"):
            settings.FACT_RANKING = method
            ranked = retriever._rank_facts(q["question"], candidates)
            positions = [_fact_rank(ranked, a, b) for a, b in q["path"]]
            ranks[method] = positions
            saved["fact_ranks"].setdefault(q["id"], {})[method] = positions
            for budget in budgets:
                found[(method, budget)] += all(p is not None and p <= budget for p in positions)
        detail.add_row(q["id"], q["question"], str(len(candidates)),
                       *[", ".join("–" if p is None else str(p) for p in ranks[m]) for m in ("similarity", "chain")])
    if args.details:
        console.print(detail)

    summary = Table(box=box.ROUNDED, header_style="bold cyan", title_justify="left",
                    title=f"Multi-hop questions whose whole chain is in the first N facts ({len(chains)} questions)")
    summary.add_column("Fact budget N", justify="right")
    summary.add_column("GraphRAG v1 (similarity)", justify="right")
    summary.add_column("GraphRAG final (chain)", justify="right")
    for budget in budgets:
        summary.add_row(str(budget), *[f"{found[(m, budget)]}/{len(chains)}" for m in ("similarity", "chain")])
    console.print(summary)
    settings.FACT_RANKING = SYSTEMS["hybrid"]["FACT_RANKING"]
    if args.out:
        saved["chain_found"] = {m: {str(b): found[(m, b)] for b in budgets} for m in ("similarity", "chain")}
        saved["chain_questions"] = len(chains)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(saved, indent=1))
        console.print(f"[dim]Saved retrieval results to {args.out}[/]")
    return 0


def _fact_rank(ranked, a: str, b: str):
    """1-based position of the first fact that connects entities a and b (in either direction)."""
    pair = {entity_key(a), entity_key(b)}
    return next((i for i, f in enumerate(ranked, start=1) if {entity_key(f.source), entity_key(f.target)} == pair), None)


def cmd_reset(args):
    if not args.yes:
        answer = console.input("[bold red]Delete all ingested documents, embeddings and graph data?[/] [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            console.print("Aborted.")
            return 1
    deps = _services()
    deps.get_vector_store().reset()
    deps.get_graph_store().reset()
    console.print("[green]✓[/] Vector store and knowledge graph cleared.")
    return 0


# --------------------------------------------------------------------- main

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description="GraphRAG: hybrid knowledge-graph + vector RAG")
    parser.add_argument("--save-svg", metavar="FILE", help="export the command output as a terminal screenshot (SVG)")
    parser.add_argument("--width", type=int, default=None, help="console width in columns")
    parser.add_argument("-v", "--verbose", action="store_true", help="show log messages")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="show configuration and corpus statistics").set_defaults(func=cmd_status)

    p = sub.add_parser("ingest", help="ingest files or folders (.pdf, .txt, .docx, .md)")
    p.add_argument("paths", nargs="+")
    p.add_argument("--force", action="store_true", help="re-process files that were already ingested")
    p.add_argument("--show-triples", type=int, default=15, metavar="N", help="print N extracted triples (0 = none)")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question")
    p.add_argument("--mode", choices=["hybrid", "vector", "compare"], default="hybrid")
    p.add_argument("--top-k", type=int, default=None, help="chunk budget (default: VECTOR_TOP_K)")
    p.add_argument("--quiet", action="store_true", help="only print the answer")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("entities", help="list knowledge-graph entities")
    p.add_argument("--limit", type=int, default=100)
    p.set_defaults(func=cmd_entities)

    p = sub.add_parser("neighbors", help="show the multi-hop neighbourhood of an entity")
    p.add_argument("entity")
    p.add_argument("--depth", type=int, default=2)
    p.set_defaults(func=cmd_neighbors)

    p = sub.add_parser("evaluate", help="compare vector RAG, GraphRAG v1 and the final GraphRAG on a question set")
    p.add_argument("--questions", default="eval/technova_extended.json")
    p.add_argument("--systems", default="vector,hybrid-v1,hybrid", help="any of: " + ", ".join(SYSTEMS))
    p.add_argument("--top-k", type=int, default=None, help="chunk budget for every system (default: VECTOR_TOP_K)")
    p.add_argument("--limit", type=int, default=None, help="only the first N questions")
    p.add_argument("--only", default=None, help="comma-separated question ids, e.g. M2,U3")
    p.add_argument("--out", default=None, help="where to save the JSON results")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("retrieval", help="retrieval-only evaluation (no LLM calls)")
    p.add_argument("--questions", default="eval/technova_extended.json")
    p.add_argument("--top-k", type=int, default=None, help="chunk budget (default: VECTOR_TOP_K)")
    p.add_argument("--fact-budgets", default="5,10,20,30", help="fact budgets N for the chain check")
    p.add_argument("--details", action="store_true", help="show the rank of every needed fact")
    p.add_argument("--out", default=None, help="save the results as JSON")
    p.set_defaults(func=cmd_retrieval)

    p = sub.add_parser("reset", help="delete all ingested data")
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    p.set_defaults(func=cmd_reset)
    return parser


def main(argv: List[str] = None) -> int:
    global console
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR,
                        format="%(levelname)s %(name)s - %(message)s")
    console = Console(record=bool(args.save_svg), width=args.width)
    if args.save_svg:
        shown = " ".join(f'"{a}"' if " " in a else a for a in argv if a not in _svg_args(argv))
        console.print(f"[bold green]❯[/] [bold]python -m app.cli {shown}[/]")
    started = time.perf_counter()
    try:
        code = args.func(args) or 0
    except KeyboardInterrupt:
        code = 130
    if args.save_svg:
        console.save_svg(args.save_svg, title=f"GraphRAG — {args.command} ({time.perf_counter() - started:.1f}s)")
    return code


def _svg_args(argv: List[str]) -> List[str]:
    """The --save-svg/--width options are not echoed in the screenshot's command line."""
    hidden = []
    for i, arg in enumerate(argv):
        if arg in ("--save-svg", "--width") and i + 1 < len(argv):
            hidden += [arg, argv[i + 1]]
    return hidden


if __name__ == "__main__":
    sys.exit(main())
