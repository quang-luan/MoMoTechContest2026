import type { SessionResponse, UserContextPayload } from '../types/finance';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

async function parseError(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: string };
    if (data?.detail) return data.detail;
  } catch {
    // ignore JSON parse failure
  }
  return `Lỗi kết nối máy chủ (${res.status})`;
}

export async function startSession(
  userContext: UserContextPayload,
  initialMessage: string,
): Promise<SessionResponse> {
  const res = await fetch(`${API_BASE_URL}/api/v1/sessions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      user_context: userContext,
      initial_message: initialMessage,
      auto_generate_guide: false,
    }),
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as SessionResponse;
}

export async function sendSessionMessage(
  sessionId: string,
  message: string,
): Promise<SessionResponse> {
  const res = await fetch(`${API_BASE_URL}/api/v1/sessions/${encodeURIComponent(sessionId)}/message`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      message,
      auto_generate_guide: false,
    }),
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as SessionResponse;
}

export async function generateGuideSync(sessionId: string): Promise<SessionResponse> {
  const res = await fetch(`${API_BASE_URL}/api/v1/sessions/${encodeURIComponent(sessionId)}/guide`, {
    method: 'POST',
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as SessionResponse;
}

export interface StreamGuideCallbacks {
  onToken: (token: string) => void;
  onDone: () => void;
  onError: (message: string) => void;
}

export async function streamGuide(
  sessionId: string,
  callbacks: StreamGuideCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(
    `${API_BASE_URL}/api/v1/sessions/${encodeURIComponent(sessionId)}/guide/stream`,
    {
      method: 'GET',
      headers: { Accept: 'text/event-stream' },
      signal,
    },
  );

  if (!res.ok || !res.body) {
    throw new Error(await parseError(res));
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split('\n\n');
    buffer = events.pop() ?? '';

    for (const evt of events) {
      const lines = evt.split('\n');
      for (const line of lines) {
        if (!line.startsWith('data:')) continue;
        const jsonStr = line.slice(5).trim();
        if (!jsonStr) continue;
        try {
          const payload = JSON.parse(jsonStr) as {
            token?: string;
            done?: boolean;
            error?: string;
          };
          if (payload.error) {
            callbacks.onError(payload.error);
            return;
          }
          if (payload.token) {
            callbacks.onToken(payload.token);
          }
          if (payload.done) {
            callbacks.onDone();
            return;
          }
        } catch {
          // ignore malformed chunk
        }
      }
    }
  }

  callbacks.onDone();
}
