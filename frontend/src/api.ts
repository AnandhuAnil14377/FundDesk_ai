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
