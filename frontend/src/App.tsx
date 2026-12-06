import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Send, Upload, Database, Network, Sparkles, Search, Loader2, FileText, CheckCircle2, AlertTriangle, Cpu } from 'lucide-react';
import GraphView from './components/GraphView';
import AnswerCard from './components/AnswerCard';
import { api } from './api';
import type { DocumentInfo, GraphElement, Mode, SystemStatus, Turn } from './types';

const EXAMPLE_QUESTIONS = [
  'Who manages the person who designed the RMA Portal AI search feature?',
  'Which database is used by the application whose backend was designed by Arjun Singh?',
  'Which team is managed by the manager Rahul reports to?',
  'Which cloud provider hosts the RMA Portal?',
];

type GraphTab = 'answer' | 'full' | 'explore';

export default function App() {
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [backendError, setBackendError] = useState('');
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [showDocs, setShowDocs] = useState(false);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [query, setQuery] = useState('');
  const [mode, setMode] = useState<Mode>('hybrid');
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<{ text: string; kind: 'info' | 'ok' | 'error' } | null>(null);
  const [graphTab, setGraphTab] = useState<GraphTab>('full');
  const [selectedTurn, setSelectedTurn] = useState<number | null>(null);
  const [fullGraph, setFullGraph] = useState<GraphElement[]>([]);
  const [explore, setExplore] = useState<{ entity: string; elements: GraphElement[]; error?: string } | null>(null);
  const [exploreQuery, setExploreQuery] = useState('');
  const nextId = useRef(1);
  const transcriptRef = useRef<HTMLDivElement>(null);

  const refresh = useCallback(async () => {
    try {
      const [s, docs, graph] = await Promise.all([api.status(), api.documents(), api.fullGraph()]);
      setStatus(s);
      setDocuments(docs);
      setFullGraph(graph);
      setBackendError('');
    } catch {
      setBackendError('Backend not reachable. Start it in backend/ with:  uvicorn app.main:app --port 8000');
    }
  }, []);

  useEffect(() => { refresh(); }, [refresh]);

  // Demo links: /?ask=<question>&mode=vector asks the question as soon as the page opens
  const asked = useRef(false);
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const question = params.get('ask');
    if (!question || asked.current) return;
    asked.current = true;
    if (params.get('mode') === 'vector') setMode('vector');
    ask(question, params.get('mode') === 'vector' ? 'vector' : 'hybrid');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    transcriptRef.current?.scrollTo({ top: transcriptRef.current.scrollHeight, behavior: 'smooth' });
  }, [turns]);

  const ask = async (question: string, askMode: Mode = mode) => {
    const q = question.trim();
    if (!q) return;
    const id = nextId.current++;
    const turnMode = askMode;
    setTurns((all) => [...all, { id, question: q, mode: turnMode, loading: true }]);
    setQuery('');
    const update = (change: (t: Turn) => Turn) => setTurns((all) => all.map((t) => (t.id === id ? change(t) : t)));
    try {
      // The answer streams in: sources and graph first, then the answer piece by piece
      await api.askStream(q, turnMode, (event) => {
        if (event.type === 'context') {
          update((t) => ({ ...t, loading: false, streaming: true, response: event.response }));
          if (event.response.graph.length > 0) {
            setSelectedTurn(id);
            setGraphTab('answer');
          }
        } else if (event.type === 'token') {
          update((t) => (t.response ? { ...t, response: { ...t.response, answer: t.response.answer + event.text } } : t));
        } else if (event.type === 'done') {
          update((t) => ({ ...t, loading: false, streaming: false, response: event.response }));
        } else {
          update((t) => ({ ...t, loading: false, streaming: false, error: event.message }));
        }
      });
    } catch (err) {
      update((t) => ({ ...t, loading: false, streaming: false, error: (err as Error).message }));
    }
  };

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    e.target.value = '';
    if (files.length === 0) return;

    setUploading(true);
    const results: string[] = [];
    let failed = false;
    for (const [i, file] of files.entries()) {
      setUploadStatus({ text: `Processing ${file.name} (${i + 1}/${files.length}): extracting entities & relationships…`, kind: 'info' });
      try {
        const r = await api.upload(file);
        results.push(r.skipped
          ? `${file.name}: already ingested`
          : `${file.name}: ${r.chunks_created} chunks, ${r.entities_extracted} entities, ${r.relationships_extracted} relationships`
            + (r.failed_chunks ? ` – ${r.failed_chunks} chunk(s) missing from the graph (LLM error). Retry with: python -m app.cli ingest "${file.name}" --force` : ''));
        if (r.failed_chunks) failed = true;
      } catch (err) {
        failed = true;
        results.push(`${file.name}: ${(err as Error).message}`);
      }
    }
    setUploadStatus({ text: results.join(' · '), kind: failed ? 'error' : 'ok' });
    setUploading(false);
    refresh();
  };

  const exploreEntity = async (name: string) => {
    const entity = name.trim();
    if (!entity) return;
    setGraphTab('explore');
    try {
      const elements = await api.subgraph(entity);
      setExplore({ entity, elements, error: elements.length ? undefined : `No entity matching "${entity}" in the graph.` });
    } catch (err) {
      setExplore({ entity, elements: [], error: (err as Error).message });
    }
  };

  const selected = turns.find((t) => t.id === selectedTurn);
  // Memoised so the graph is only laid out again when its content changes
  const graphElements = useMemo<GraphElement[]>(() => {
    if (graphTab === 'full') return fullGraph;
    if (graphTab === 'explore') return explore?.elements ?? [];
    const response = selected?.response;
    if (!response) return [];
    // Edges whose fact is cited in the answer ([F3]) form the visible reasoning path
    const cited = new Set(response.answer.match(/\bF\d+\b/g) ?? []);
    return response.graph.map((el) =>
      el.data.source && el.data.fact && cited.has(el.data.fact) ? { data: { ...el.data, cited: true } } : el);
  }, [graphTab, fullGraph, explore, selected]);

  const graphEmptyText =
    graphTab === 'answer' ? 'Ask a question in Hybrid mode. The entities it mentions and the multi-hop facts used to answer it will be drawn here.' :
    graphTab === 'full' ? 'The knowledge graph is empty. Upload documents to build it.' :
    explore?.error || 'Search for an entity (e.g. "Rahul Sharma") to explore its neighbourhood.';

  return (
    <div className="h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Header */}
      <header className="bg-white border-b border-slate-200 px-5 py-3 flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-2.5 mr-2">
          <div className="w-9 h-9 rounded-lg bg-indigo-600 flex items-center justify-center">
            <Network className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="text-base font-bold leading-tight">GraphRAG</h1>
            <p className="text-[11px] text-slate-500 leading-tight">Hybrid knowledge-graph + vector retrieval</p>
          </div>
        </div>

        {status && (
          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <span className="flex items-center gap-1 px-2 py-1 rounded-full bg-slate-100 text-slate-700">
              <Database className="w-3 h-3" /> Graph: <b>{status.graph_backend === 'neo4j' ? 'Neo4j' : 'Local (NetworkX)'}</b>
            </span>
            <span className={`flex items-center gap-1 px-2 py-1 rounded-full ${status.llm.configured ? 'bg-slate-100 text-slate-700' : 'bg-amber-100 text-amber-800'}`}>
              <Cpu className="w-3 h-3" /> LLM: <b>{status.llm.model}</b>{status.llm.local && ' (local)'}{!status.llm.configured && ' (mock, no API key)'}
            </span>
            <div className="relative">
              <button onClick={() => setShowDocs(!showDocs)} className="flex items-center gap-1 px-2 py-1 rounded-full bg-indigo-50 text-indigo-700 hover:bg-indigo-100">
                <FileText className="w-3 h-3" />
                <b>{status.documents}</b> docs · <b>{status.chunks}</b> chunks · <b>{status.entities}</b> entities · <b>{status.relationships}</b> relations
              </button>
              {showDocs && (
                <div className="absolute z-20 mt-1 w-80 bg-white border border-slate-200 rounded-lg shadow-lg p-2">
                  {documents.length === 0 && <p className="text-xs text-slate-500 p-2">No documents ingested yet.</p>}
                  {documents.map((doc) => (
                    <div key={doc.document_id} className="flex items-center gap-2 px-2 py-1.5 text-xs rounded hover:bg-slate-50">
                      <FileText className="w-3.5 h-3.5 text-slate-400" />
                      <span className="font-medium text-slate-700 truncate">{doc.filename}</span>
                      <span className="ml-auto text-slate-400 shrink-0">{doc.chunks} chunks</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        <label className={`ml-auto cursor-pointer px-3.5 py-2 rounded-lg text-sm font-medium flex items-center gap-2 transition-colors ${uploading ? 'bg-slate-100 text-slate-400' : 'bg-indigo-600 text-white hover:bg-indigo-700'}`}>
          {uploading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Upload className="w-4 h-4" />}
          {uploading ? 'Processing…' : 'Upload documents'}
          <input type="file" className="hidden" multiple disabled={uploading} onChange={handleUpload} accept=".pdf,.txt,.docx,.md" />
        </label>
      </header>

      {(backendError || uploadStatus) && (
        <div className={`px-5 py-2 text-xs flex items-center gap-2 border-b ${
          backendError || uploadStatus?.kind === 'error' ? 'bg-red-50 text-red-700 border-red-100' :
          uploadStatus?.kind === 'ok' ? 'bg-emerald-50 text-emerald-800 border-emerald-100' : 'bg-indigo-50 text-indigo-800 border-indigo-100'
        }`}>
          {backendError || uploadStatus?.kind === 'error' ? <AlertTriangle className="w-3.5 h-3.5" /> :
            uploadStatus?.kind === 'ok' ? <CheckCircle2 className="w-3.5 h-3.5" /> : <Loader2 className="w-3.5 h-3.5 animate-spin" />}
          {backendError || uploadStatus?.text}
        </div>
      )}

      {/* Main Content */}
      <main className="flex-1 min-h-0 flex flex-col lg:flex-row">
        {/* Left: Chat Area */}
        <section className="lg:w-[46%] min-h-0 flex flex-col border-r border-slate-200">
          <div ref={transcriptRef} className="flex-1 min-h-0 overflow-y-auto p-5 space-y-5">
            {turns.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-center px-6">
                <Sparkles className="w-8 h-8 text-indigo-400 mb-3" />
                <h2 className="font-semibold text-slate-700">Ask a question about your documents</h2>
                <p className="text-sm text-slate-500 mt-1 max-w-md">
                  Hybrid mode links the question to knowledge-graph entities, follows their relationships across documents
                  and combines them with semantic search. Compare it with plain vector RAG using the toggle below.
                </p>
                {status && status.documents > 0 && (
                  <div className="mt-5 flex flex-col gap-2 w-full max-w-md">
                    {EXAMPLE_QUESTIONS.map((q) => (
                      <button key={q} onClick={() => ask(q)} className="text-left text-sm px-3 py-2 rounded-lg border border-slate-200 bg-white hover:border-indigo-300 hover:bg-indigo-50 text-slate-700">
                        {q}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              turns.map((turn) => (
                <AnswerCard
                  key={turn.id}
                  turn={turn}
                  selected={graphTab === 'answer' && selectedTurn === turn.id}
                  onShowGraph={() => { setSelectedTurn(turn.id); setGraphTab('answer'); }}
                />
              ))
            )}
          </div>

          <div className="p-4 border-t border-slate-200 bg-white space-y-2.5">
            <div className="flex items-center gap-2 text-xs">
              <span className="text-slate-500">Retrieval:</span>
              <div className="inline-flex rounded-lg bg-slate-100 p-0.5">
                {(['hybrid', 'vector'] as Mode[]).map((m) => (
                  <button
                    key={m}
                    onClick={() => setMode(m)}
                    className={`px-3 py-1 rounded-md font-medium transition-colors ${mode === m ? 'bg-white shadow-sm text-indigo-700' : 'text-slate-500 hover:text-slate-700'}`}
                  >
                    {m === 'hybrid' ? 'Hybrid GraphRAG' : 'Vector RAG only'}
                  </button>
                ))}
              </div>
            </div>
            <div className="relative">
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && ask(query)}
                placeholder="Ask about your documents…"
                className="w-full pl-4 pr-12 py-3 border border-slate-300 rounded-xl shadow-sm focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-indigo-500 bg-white text-sm"
              />
              <button
                onClick={() => ask(query)}
                disabled={!query.trim()}
                className="absolute right-2 top-1.5 p-2 bg-indigo-600 text-white rounded-lg hover:bg-indigo-700 transition-colors disabled:opacity-40"
                aria-label="Send"
              >
                <Send className="w-4 h-4" />
              </button>
            </div>
          </div>
        </section>

        {/* Right: Graph Area */}
        <section className="flex-1 min-h-[420px] p-4 flex flex-col gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-semibold text-slate-700 flex items-center gap-1.5 mr-2">
              <Network className="w-4 h-4 text-indigo-600" /> Knowledge graph
            </h2>
            <div className="inline-flex rounded-lg bg-slate-200/70 p-0.5 text-xs">
              {([['answer', 'Answer reasoning'], ['full', 'Full graph'], ['explore', 'Explore entity']] as [GraphTab, string][]).map(([tab, label]) => (
                <button
                  key={tab}
                  onClick={() => setGraphTab(tab)}
                  className={`px-3 py-1 rounded-md font-medium ${graphTab === tab ? 'bg-white shadow-sm text-indigo-700' : 'text-slate-600 hover:text-slate-800'}`}
                >
                  {label}
                </button>
              ))}
            </div>
            <form
              className="ml-auto relative"
              onSubmit={(e) => { e.preventDefault(); exploreEntity(exploreQuery); }}
            >
              <Search className="w-3.5 h-3.5 absolute left-2.5 top-2 text-slate-400" />
              <input
                value={exploreQuery}
                onChange={(e) => setExploreQuery(e.target.value)}
                placeholder="Explore an entity…"
                className="pl-8 pr-3 py-1.5 text-xs border border-slate-300 rounded-lg bg-white w-48 focus:outline-none focus:ring-2 focus:ring-indigo-500"
              />
            </form>
          </div>

          {graphTab === 'answer' && selected?.response && (
            <p className="text-xs text-slate-500 -mt-1">
              Reasoning subgraph for: <span className="text-slate-700 font-medium">"{selected.question}"</span>
            </p>
          )}
          {graphTab === 'explore' && explore && !explore.error && (
            <p className="text-xs text-slate-500 -mt-1">Neighbourhood (2 hops) of <span className="text-slate-700 font-medium">{explore.entity}</span></p>
          )}

          <div className="flex-1 min-h-0 bg-white rounded-xl shadow-sm border border-slate-200 p-1">
            {graphElements.length > 0 ? (
              <GraphView elements={graphElements} />
            ) : (
              <div className="h-full flex items-center justify-center text-slate-400 text-sm text-center px-10">
                {graphEmptyText}
              </div>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
