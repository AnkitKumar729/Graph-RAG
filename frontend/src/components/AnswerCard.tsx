import { useState } from 'react';
import { ChevronDown, ChevronRight, FileText, GitBranch, Loader2, Network, AlertTriangle, Clock, ShieldCheck } from 'lucide-react';
import { TYPE_COLORS, type GraphFact, type Turn } from '../types';

const VIA_STYLES: Record<string, string> = {
  'vector': 'bg-blue-50 text-blue-700 border-blue-200',
  'graph': 'bg-fuchsia-50 text-fuchsia-700 border-fuchsia-200',
  'vector+graph': 'bg-emerald-50 text-emerald-700 border-emerald-200',
};

/** Renders **bold** and [F1]/[S2] citation markers of the LLM answer. */
function AnswerText({ text, streaming = false }: { text: string; streaming?: boolean }) {
  const parts = text.split(/(\*\*[^*]+\*\*|\[(?:[FS]\d+(?:,\s*)?)+\])/g);
  return (
    <p className="text-slate-800 leading-relaxed whitespace-pre-wrap">
      {parts.map((part, i) => {
        if (/^\*\*[^*]+\*\*$/.test(part)) return <strong key={i}>{part.slice(2, -2)}</strong>;
        if (/^\[(?:[FS]\d+(?:,\s*)?)+\]$/.test(part)) {
          return part.slice(1, -1).split(/,\s*/).map((label) => (
            <span
              key={`${i}-${label}`}
              className={`inline-block mx-0.5 px-1.5 py-px rounded text-[11px] font-semibold align-middle ${
                label.startsWith('F') ? 'bg-fuchsia-100 text-fuchsia-800' : 'bg-blue-100 text-blue-800'
              }`}
            >
              {label}
            </span>
          ));
        }
        return <span key={i}>{part}</span>;
      })}
      {streaming && <span className="inline-block w-1.5 h-4 ml-0.5 align-text-bottom bg-indigo-400 animate-pulse" />}
    </p>
  );
}

/** Result of the second LLM call that checks every claim of the answer against the context. */
function CheckNote({ check }: { check: NonNullable<Turn['response']>['check'] }) {
  const [showOriginal, setShowOriginal] = useState(false);
  if (!check) return null;
  if (check.supported) {
    return (
      <p className="flex items-center gap-1.5 text-[12px] text-emerald-700">
        <ShieldCheck className="w-3.5 h-3.5" /> Answer check: every claim is supported by the retrieved context
      </p>
    );
  }
  return (
    <div className="text-[12px] bg-amber-50 border border-amber-200 rounded-lg px-2.5 py-1.5 text-amber-900">
      <p className="flex items-start gap-1.5">
        <AlertTriangle className="w-3.5 h-3.5 mt-px shrink-0" />
        <span>Answer check removed an unsupported claim: {check.problem}</span>
        {check.original_answer && (
          <button onClick={() => setShowOriginal(!showOriginal)} className="ml-auto shrink-0 underline">
            {showOriginal ? 'hide' : 'show'} first answer
          </button>
        )}
      </p>
      {showOriginal && <p className="mt-1 text-amber-800/80 line-through">{check.original_answer}</p>}
    </div>
  );
}

function Entity({ name, type }: { name: string; type: string | null }) {
  return (
    <span className="font-medium">
      <span className="inline-block w-2 h-2 rounded-full mr-1 align-middle" style={{ backgroundColor: TYPE_COLORS[type || 'Concept'] || TYPE_COLORS.Concept }} />
      {name}
    </span>
  );
}

function FactRow({ fact, cited }: { fact: GraphFact; cited: boolean }) {
  return (
    <li className={`flex items-start gap-2 text-[13px] leading-snug rounded px-1 py-0.5 ${cited ? 'bg-fuchsia-50' : ''}`}>
      <span className="shrink-0 w-10 text-[11px] font-semibold text-fuchsia-700 mt-px">{cited ? '★ ' : ''}{fact.label}</span>
      <span className="text-slate-700">
        <Entity name={fact.source} type={fact.source_type} />
        <span className="mx-1.5 text-[11px] font-mono text-slate-500">—{fact.relationship}→</span>
        <Entity name={fact.target} type={fact.target_type} />
      </span>
      <span className="ml-auto shrink-0 text-[11px] text-slate-400">hop {fact.hop}</span>
    </li>
  );
}

interface AnswerCardProps {
  turn: Turn;
  selected: boolean;
  onShowGraph: () => void;
}

export default function AnswerCard({ turn, selected, onShowGraph }: AnswerCardProps) {
  const [showFacts, setShowFacts] = useState(true);
  const [showSources, setShowSources] = useState(false);
  const r = turn.response;
  const factsShown = 8;
  // Facts cited in the answer ([F3]) are listed first and highlighted
  const cited = new Set(r ? r.answer.match(/\bF\d+\b/g) ?? [] : []);
  const facts = r ? [...r.graph_facts].sort((a, b) =>
    Number(!cited.has(a.label ?? '')) - Number(!cited.has(b.label ?? '')) ||
    Number((a.label ?? 'F0').slice(1)) - Number((b.label ?? 'F0').slice(1))) : [];

  return (
    <div className="space-y-2">
      {/* Question */}
      <div className="flex justify-end">
        <div className="max-w-[85%] bg-indigo-600 text-white rounded-2xl rounded-br-sm px-4 py-2.5 text-sm shadow-sm">
          {turn.question}
        </div>
      </div>

      {/* Answer */}
      <div className={`bg-white border rounded-2xl rounded-bl-sm p-4 shadow-sm ${selected ? 'border-indigo-300 ring-2 ring-indigo-100' : 'border-slate-200'}`}>
        {turn.loading && (
          <div className="flex items-center gap-2 text-sm text-slate-500">
            <Loader2 className="w-4 h-4 animate-spin" />
            {turn.mode === 'hybrid' ? 'Linking entities, traversing the knowledge graph and generating…' : 'Retrieving chunks and generating…'}
          </div>
        )}

        {turn.error && (
          <div className="flex items-start gap-2 text-sm text-red-700">
            <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0" />
            {turn.error}
          </div>
        )}

        {r && (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2 text-[11px]">
              <span className={`px-2 py-0.5 rounded-full font-semibold border ${r.mode === 'hybrid' ? 'bg-indigo-50 text-indigo-700 border-indigo-200' : 'bg-slate-100 text-slate-700 border-slate-200'}`}>
                {r.mode === 'hybrid' ? 'Hybrid GraphRAG' : 'Vector RAG'}
              </span>
              {turn.streaming ? (
                <span className="flex items-center gap-1 text-slate-500">
                  <Loader2 className="w-3 h-3 animate-spin" /> writing…
                </span>
              ) : (
                <span className="flex items-center gap-1 text-slate-500">
                  <Clock className="w-3 h-3" />
                  {((r.timings.total_ms ?? 0) / 1000).toFixed(2)} s
                </span>
              )}
              {r.entities.length > 0 && (
                <span className="text-slate-500">linked: <span className="text-slate-700 font-medium">{r.entities.join(', ')}</span></span>
              )}
              {r.graph.length > 0 && (
                <button onClick={onShowGraph} className="ml-auto flex items-center gap-1 text-indigo-600 hover:text-indigo-800 font-medium">
                  <Network className="w-3.5 h-3.5" /> {selected ? 'Shown in graph' : 'Show reasoning graph'}
                </button>
              )}
            </div>

            <AnswerText text={r.answer} streaming={turn.streaming} />
            {!turn.streaming && <CheckNote check={r.check} />}

            {r.graph_facts.length > 0 && (
              <div className="border-t border-slate-100 pt-2">
                <button onClick={() => setShowFacts(!showFacts)} className="flex items-center gap-1 text-xs font-semibold text-slate-500 uppercase tracking-wide hover:text-slate-700">
                  {showFacts ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                  <GitBranch className="w-3.5 h-3.5" /> Knowledge-graph facts ({r.graph_facts.length}{cited.size > 0 ? `, ★ ${cited.size} cited` : ''})
                </button>
                {showFacts && (
                  <ul className="mt-2 space-y-0.5">
                    {facts.slice(0, factsShown).map((fact) => (
                      <FactRow key={fact.label} fact={fact} cited={cited.has(fact.label ?? '')} />
                    ))}
                    {r.graph_facts.length > factsShown && (
                      <li className="text-[12px] text-slate-400 pl-10">+ {r.graph_facts.length - factsShown} more facts in the context</li>
                    )}
                  </ul>
                )}
              </div>
            )}

            {r.sources.length > 0 && (
              <div className="border-t border-slate-100 pt-2">
                <button onClick={() => setShowSources(!showSources)} className="flex items-center gap-1 text-xs font-semibold text-slate-500 uppercase tracking-wide hover:text-slate-700">
                  {showSources ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                  <FileText className="w-3.5 h-3.5" /> Sources ({r.sources.length})
                </button>
                {showSources ? (
                  <ul className="mt-2 space-y-2">
                    {r.sources.map((src) => (
                      <li key={src.chunk_id} className="bg-slate-50 rounded-lg p-2.5 text-[13px]">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-semibold text-blue-800">{src.label}</span>
                          <span className="font-medium text-slate-700">{src.document}{src.page ? ` · p. ${src.page}` : ''}</span>
                          <span className={`px-1.5 py-px rounded border text-[10px] font-semibold ${VIA_STYLES[src.retrieval]}`}>{src.retrieval}</span>
                          {src.score !== null && <span className="ml-auto text-[11px] text-slate-400">similarity {src.score.toFixed(2)}</span>}
                        </div>
                        {src.snippet && <p className="mt-1 text-slate-500 line-clamp-2">{src.snippet}</p>}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <div className="mt-1.5 flex flex-wrap gap-1.5">
                    {r.sources.map((src) => (
                      <span key={src.chunk_id} className={`px-2 py-0.5 rounded border text-[11px] ${VIA_STYLES[src.retrieval]}`}>
                        {src.label} · {src.document}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
