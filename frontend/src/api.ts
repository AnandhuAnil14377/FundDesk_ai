export interface SourceCitation {
  doc_title: string;
  source_path: string;
  section_heading: string;
  score: number;
}

export interface ChatResponse {
  conversation_id?: number | null;
  session_id: string;
  answer: string;
  sources: SourceCitation[];
  category: string;
  handed_off: boolean;
  ticket_ref?: string | null;
  best_score?: number | null;
}

export interface UnansweredGroup {
  question: string;
  count: number;
  latest_reason: string | null;
  last_asked_at: string;
  variants?: string[];
  clustering_method?: string;
}

export type TicketStatus = "open" | "in_progress" | "resolved";

export interface HandoffTicketItem {
  ticket_ref: string;
  session_id: string;
  question: string;
  category: string;
  reason: string;
  best_score: number | null;
  webhook_status: string;
  webhook_response_code: number | null;
  status: TicketStatus;
  created_at: string;
}

export interface TicketsResponse {
  total: number;
  items: HandoffTicketItem[];
}

export type StreamStage =
  | "guardrails"
  | "retrieving"
  | "generating"
  | "verifying";

export interface StreamChatCallbacks {
  onStatus?: (stage: StreamStage) => void;
  onToken?: (delta: string) => void;
  onReplace?: (answer: string) => void;
}

export interface EvalRunSummary {
  run_id: string;
  model_name: string;
  embedding_model: string;
  chunk_size: number;
  top_k: number;
  min_score: number;
  total_cases: number;
  retrieval_hit_rate: number;
  answer_correctness: number;
  faithfulness: number;
  guardrail_accuracy: number;
  hallucination_rate: number;
  avg_latency_ms: number;
  cost_per_100_usd: number;
  passed: boolean;
  created_at: string;
}

export interface AdminStatsResponse {
  total_questions: number;
  answered_pct: number;
  handoff_pct: number;
  avg_latency_ms: number;
  thumbs_up_pct: number | null;
  feedback_count: number;
  top_unanswered: UnansweredGroup[];
  latest_eval_run: EvalRunSummary | null;
}

export interface ConversationLogItem {
  id: number;
  session_id: string;
  question: string;
  category: string;
  best_score: number | null;
  answer: string;
  sources: SourceCitation[];
  latency_ms: number;
  tokens_used: number;
  handed_off: boolean;
  handoff_reason: string | null;
  output_guard_passed: boolean | null;
  feedback: number | null;
  created_at: string;
}

export interface ConversationsResponse {
  total: number;
  limit: number;
  offset: number;
  items: ConversationLogItem[];
}

export interface IngestResponse {
  files_discovered: number;
  files_updated: number;
  files_skipped: number;
  chunks_written: number;
}

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.trim() || "/api";

function adminHeaders(adminKey?: string): Record<string, string> {
  const key = adminKey?.trim();
  return key ? { "X-Admin-Key": key } : {};
}

export async function sendChatMessage(
  sessionId: string,
  message: string
): Promise<ChatResponse> {
  const response = await fetch(`${API_BASE_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, message }),
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(
      `Chat request failed (${response.status}): ${detail || response.statusText}`
    );
  }

  return (await response.json()) as ChatResponse;
}

export async function streamChatMessage(
  sessionId: string,
  message: string,
  callbacks: StreamChatCallbacks = {}
): Promise<ChatResponse> {
  const response = await fetch(`${API_BASE_URL}/chat/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify({ session_id: sessionId, message }),
  });

  if (!response.ok) {
    if (response.status === 404 || response.status === 405) {
      return sendChatMessage(sessionId, message);
    }
    const detail = await response.text();
    throw new Error(
      `Chat stream failed (${response.status}): ${detail || response.statusText}`
    );
  }

  if (!response.body) {
    return sendChatMessage(sessionId, message);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalPayload: ChatResponse | null = null;

  const processBlock = (block: string) => {
    const lines = block.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;

    const payload = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
    if (eventName === "status" && typeof payload.stage === "string") {
      callbacks.onStatus?.(payload.stage as StreamStage);
    } else if (eventName === "token" && typeof payload.delta === "string") {
      callbacks.onToken?.(payload.delta);
    } else if (eventName === "replace" && typeof payload.answer === "string") {
      callbacks.onReplace?.(payload.answer);
    } else if (eventName === "error") {
      throw new Error(
        typeof payload.detail === "string"
          ? payload.detail
          : "Streaming response failed."
      );
    } else if (eventName === "done") {
      finalPayload = payload as unknown as ChatResponse;
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      if (part.trim()) processBlock(part);
    }
  }

  if (buffer.trim()) {
    processBlock(buffer);
  }

  if (!finalPayload) {
    throw new Error("Stream ended without a completion payload.");
  }
  return finalPayload;
}

export async function submitFeedback(
  conversationId: number,
  rating: 1 | -1,
  sessionId?: string
): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      conversation_id: conversationId,
      rating,
      session_id: sessionId,
    }),
  });
  if (!response.ok) {
    throw new Error(`Feedback request failed (${response.status})`);
  }
}

export async function fetchAdminStats(
  adminKey?: string
): Promise<AdminStatsResponse> {
  const response = await fetch(`${API_BASE_URL}/admin/stats`, {
    headers: adminHeaders(adminKey),
  });
  if (!response.ok) {
    throw new Error(
      response.status === 401
        ? "Admin API key required or invalid (401)."
        : `Failed to load admin stats (${response.status})`
    );
  }
  return (await response.json()) as AdminStatsResponse;
}

export async function fetchAdminConversations(params: {
  limit?: number;
  offset?: number;
  category?: string;
  handedOff?: boolean | null;
  adminKey?: string;
}): Promise<ConversationsResponse> {
  const query = new URLSearchParams();
  query.set("limit", String(params.limit ?? 15));
  query.set("offset", String(params.offset ?? 0));
  if (params.category) query.set("category", params.category);
  if (params.handedOff !== undefined && params.handedOff !== null) {
    query.set("handed_off", String(params.handedOff));
  }

  const response = await fetch(
    `${API_BASE_URL}/admin/conversations?${query.toString()}`,
    { headers: adminHeaders(params.adminKey) }
  );
  if (!response.ok) {
    throw new Error(
      response.status === 401
        ? "Admin API key required or invalid (401)."
        : `Failed to load conversations (${response.status})`
    );
  }
  return (await response.json()) as ConversationsResponse;
}

export async function triggerReingest(
  adminKey: string
): Promise<IngestResponse> {
  const response = await fetch(`${API_BASE_URL}/ingest`, {
    method: "POST",
    headers: adminHeaders(adminKey),
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(
      `Re-index failed (${response.status}): ${detail || response.statusText}`
    );
  }
  return (await response.json()) as IngestResponse;
}

export async function fetchAdminTickets(params: {
  limit?: number;
  status?: TicketStatus;
  adminKey?: string;
}): Promise<TicketsResponse> {
  const query = new URLSearchParams();
  query.set("limit", String(params.limit ?? 15));
  if (params.status) query.set("status", params.status);

  const response = await fetch(
    `${API_BASE_URL}/admin/tickets?${query.toString()}`,
    { headers: adminHeaders(params.adminKey) }
  );
  if (response.status === 404) {
    return { total: 0, items: [] };
  }
  if (!response.ok) {
    throw new Error(
      response.status === 401
        ? "Admin API key required or invalid (401)."
        : `Failed to load handoff tickets (${response.status})`
    );
  }
  return (await response.json()) as TicketsResponse;
}

export async function updateAdminTicketStatus(
  ticketRef: string,
  status: TicketStatus,
  adminKey: string
): Promise<HandoffTicketItem> {
  const response = await fetch(
    `${API_BASE_URL}/admin/tickets/${encodeURIComponent(ticketRef)}`,
    {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
        ...adminHeaders(adminKey),
      },
      body: JSON.stringify({ status }),
    }
  );
  if (!response.ok) {
    throw new Error(`Failed to update ticket (${response.status})`);
  }
  return (await response.json()) as HandoffTicketItem;
}
