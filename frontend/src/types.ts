export type Mode = 'hybrid' | 'vector';

export interface Source {
  document: string;
  page: number | null;
  chunk_id: string;
  label: string | null;
  retrieval: 'vector' | 'graph' | 'vector+graph';
  score: number | null;
  snippet: string | null;
}

export interface GraphFact {
  source: string;
  relationship: string;
  target: string;
  source_type: string | null;
  target_type: string | null;
  hop: number;
  chunk_ids: string[];
  label: string | null;
}

export interface GraphElement {
  data: {
    id: string;
    label: string;
    type?: string;
    seed?: boolean;
    source?: string;
    target?: string;
    hop?: number;
    fact?: string | null;  // citation label of the fact behind an edge, e.g. "F3"
    cited?: boolean;       // edge is cited in the answer (set by the UI)
  };
}

export interface AnswerCheck {
  supported: boolean;
  problem: string;
  original_answer: string | null;  // the answer before the unsupported claim was removed
}

export interface ChatResponse {
  answer: string;
  sources: Source[];
  mode: Mode;
  entities: string[];
  graph_facts: GraphFact[];
  graph: GraphElement[];
  timings: Record<string, number>;
  check?: AnswerCheck | null;
}

/** Events of the streaming endpoint POST /api/v1/chat/stream */
export type StreamEvent =
  | { type: 'context'; response: ChatResponse }  // sources and graph facts, before the answer
  | { type: 'token'; text: string }              // the next piece of the answer
  | { type: 'done'; response: ChatResponse }     // final answer (after the answer check)
  | { type: 'error'; message: string };

export interface Turn {
  id: number;
  question: string;
  mode: Mode;
  loading: boolean;
  streaming?: boolean;
  response?: ChatResponse;
  error?: string;
}

export interface SystemStatus {
  llm: { configured: boolean; model: string; provider: string; local?: boolean };
  embedding_model: string;
  graph_backend: 'neo4j' | 'local';
  documents: number;
  chunks: number;
  entities: number;
  relationships: number;
}

export interface DocumentInfo {
  document_id: string;
  filename: string;
  file_type: string;
  chunks: number;
  pages: number;
}

export interface UploadResult {
  filename: string;
  skipped: boolean;
  chunks_created?: number;
  entities_extracted?: number;
  relationships_extracted?: number;
  failed_chunks?: number;
  seconds?: number;
}

export const TYPE_COLORS: Record<string, string> = {
  Person: '#0ea5e9',
  Organization: '#a855f7',
  Product: '#f59e0b',
  Technology: '#10b981',
  Concept: '#94a3b8',
  Location: '#3b82f6',
  Event: '#ef4444',
};
