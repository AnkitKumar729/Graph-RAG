import type { ChatResponse, DocumentInfo, GraphElement, Mode, StreamEvent, SystemStatus, UploadResult } from './types';

const API = '/api/v1';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, init);
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = body?.detail;
    const message = typeof detail === 'string' ? detail : Array.isArray(detail) ? detail[0]?.msg : null;
    throw new Error(message || `Request failed (HTTP ${res.status})`);
  }
  return body as T;
}

export const api = {
  status: () => request<SystemStatus>('/status'),
  documents: () => request<DocumentInfo[]>('/documents'),
  fullGraph: () => request<GraphElement[]>('/graph/full'),
  subgraph: (entity: string) => request<GraphElement[]>(`/graph/subgraph/${encodeURIComponent(entity)}`),
  ask: (query: string, mode: Mode) =>
    request<ChatResponse>(`/chat/${mode}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query }),
    }),
  /** Streams the answer: calls onEvent for every Server-Sent Event while the model writes. */
  askStream: async (query: string, mode: Mode, onEvent: (event: StreamEvent) => void) => {
    const res = await fetch(`${API}/chat/stream?mode=${mode}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query }),
    });
    if (!res.ok || !res.body) {
      const body = await res.json().catch(() => null);
      throw new Error(typeof body?.detail === 'string' ? body.detail : `Request failed (HTTP ${res.status})`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      // Events are separated by a blank line; each one is "data: {json}"
      const events = buffer.split('\n\n');
      buffer = events.pop() ?? '';
      for (const event of events) {
        const data = event.split('\n').find((line) => line.startsWith('data: '));
        if (data) onEvent(JSON.parse(data.slice(6)) as StreamEvent);
      }
    }
  },
  upload: (file: File) => {
    const form = new FormData();
    form.append('file', file);
    return request<UploadResult>('/documents/upload', { method: 'POST', body: form });
  },
};
