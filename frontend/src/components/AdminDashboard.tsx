import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  CheckCircle2,
  Clock,
  DatabaseZap,
  FileText,
  Headphones,
  KeyRound,
  MessageSquare,
  RefreshCw,
  ThumbsDown,
  ThumbsUp,
  XCircle,
} from "lucide-react";
import {
  AdminStatsResponse,
  ConversationLogItem,
  EvalRunSummary,
  HandoffTicketItem,
  TicketStatus,
  fetchAdminConversations,
  fetchAdminStats,
  fetchAdminTickets,
  triggerReingest,
  updateAdminTicketStatus,
} from "../api";

const PAGE_SIZE = 10;

interface EvalMetricRow {
  label: string;
  value: string;
  passed: boolean;
  target: string;
}

function buildEvalRows(evalRun: EvalRunSummary): EvalMetricRow[] {
  return [
    {
      label: "Retrieval Hit Rate",
      value: `${(evalRun.retrieval_hit_rate * 100).toFixed(1)}%`,
      passed: evalRun.retrieval_hit_rate >= 0.85,
      target: "≥ 85%",
    },
    {
      label: "Answer Correctness",
      value: `${(evalRun.answer_correctness * 100).toFixed(1)}%`,
      passed: evalRun.answer_correctness >= 0.8,
      target: "≥ 80%",
    },
    {
      label: "Faithfulness",
      value: `${(evalRun.faithfulness * 100).toFixed(1)}%`,
      passed: evalRun.faithfulness >= 0.9,
      target: "≥ 90%",
    },
    {
      label: "Guardrail Accuracy",
      value: `${(evalRun.guardrail_accuracy * 100).toFixed(1)}%`,
      passed: evalRun.guardrail_accuracy >= 0.95,
      target: "≥ 95%",
    },
    {
      label: "Hallucination Rate",
      value: `${(evalRun.hallucination_rate * 100).toFixed(1)}%`,
      passed: evalRun.hallucination_rate <= 0.05,
      target: "≤ 5%",
    },
    {
      label: "Avg Latency",
      value: `${evalRun.avg_latency_ms.toFixed(0)} ms`,
      passed: evalRun.avg_latency_ms <= 5000,
      target: "≤ 5000 ms",
    },
    {
      label: "Cost / 100 Questions",
      value: `$${evalRun.cost_per_100_usd.toFixed(4)}`,
      passed: evalRun.cost_per_100_usd <= 1.0,
      target: "≤ $1.00",
    },
  ];
}

export function AdminDashboard() {
  const [adminKey, setAdminKey] = useState(
    () => sessionStorage.getItem("funddesk_admin_key") || ""
  );
  const [stats, setStats] = useState<AdminStatsResponse | null>(null);
  const [logs, setLogs] = useState<ConversationLogItem[]>([]);
  const [tickets, setTickets] = useState<HandoffTicketItem[]>([]);
  const [totalTickets, setTotalTickets] = useState(0);
  const [ticketStatusFilter, setTicketStatusFilter] = useState<TicketStatus | "">("");
  const [totalLogs, setTotalLogs] = useState(0);
  const [offset, setOffset] = useState(0);
  const [categoryFilter, setCategoryFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [reindexing, setReindexing] = useState(false);
  const [ingestNotice, setIngestNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [statsData, convData, ticketData] = await Promise.all([
        fetchAdminStats(adminKey),
        fetchAdminConversations({
          limit: PAGE_SIZE,
          offset,
          category: categoryFilter || undefined,
          adminKey,
        }),
        fetchAdminTickets({
          limit: 15,
          status: ticketStatusFilter || undefined,
          adminKey,
        }),
      ]);
      setStats(statsData);
      setLogs(convData.items);
      setTotalLogs(convData.total);
      setTickets(ticketData.items);
      setTotalTickets(ticketData.total);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load admin telemetry."
      );
    } finally {
      setLoading(false);
    }
  }, [offset, categoryFilter, ticketStatusFilter, adminKey]);

  async function handleTicketStatusChange(
    ticketRef: string,
    newStatus: TicketStatus
  ) {
    try {
      const updated = await updateAdminTicketStatus(
        ticketRef,
        newStatus,
        adminKey
      );
      setTickets((prev) =>
        prev.map((t) => (t.ticket_ref === ticketRef ? updated : t))
      );
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to update ticket status."
      );
    }
  }

  useEffect(() => {
    void loadData();
  }, [loadData]);

  function handleAdminKeyChange(value: string) {
    setAdminKey(value);
    sessionStorage.setItem("funddesk_admin_key", value);
  }

  async function handleReindex() {
    setReindexing(true);
    setIngestNotice(null);
    setError(null);
    try {
      const summary = await triggerReingest(adminKey);
      setIngestNotice(
        `Re-index complete: ${summary.files_discovered} docs discovered, ` +
          `${summary.files_updated} updated, ${summary.files_skipped} skipped, ` +
          `${summary.chunks_written} chunks written.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Re-index failed.");
    } finally {
      setReindexing(false);
    }
  }

  const evalRows = stats?.latest_eval_run
    ? buildEvalRows(stats.latest_eval_run)
    : [];

  return (
    <div className="w-full max-w-6xl space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white px-6 py-4 shadow-sm">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            FundDesk Operations &amp; Eval Dashboard
          </h2>
          <p className="text-xs text-slate-500">
            Live conversation telemetry, unanswered FAQ clusters, and golden-set eval gates
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative flex items-center">
            <KeyRound className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-slate-400" />
            <input
              type="password"
              value={adminKey}
              onChange={(e) => handleAdminKeyChange(e.target.value)}
              placeholder="Admin Key (X-Admin-Key)"
              className="w-44 rounded-xl border border-slate-200 bg-slate-50 py-1.5 pl-8 pr-3 text-xs text-slate-800 placeholder:text-slate-400 focus:border-slate-400 focus:bg-white focus:outline-none"
            />
          </div>
          <button
            type="button"
            onClick={() => void handleReindex()}
            disabled={reindexing || !adminKey.trim()}
            title="Re-index backend/data/docs (requires Admin Key)"
            className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-200 bg-emerald-50 px-3.5 py-2 text-xs font-medium text-emerald-800 transition hover:bg-emerald-100 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <DatabaseZap className={`h-3.5 w-3.5 ${reindexing ? "animate-pulse" : ""}`} />
            {reindexing ? "Re-indexing..." : "Re-index Docs"}
          </button>
          <button
            type="button"
            onClick={() => void loadData()}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-900 px-4 py-2 text-xs font-medium text-white transition hover:bg-slate-800 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {ingestNotice && (
        <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800">
          {ingestNotice}
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          {error}
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-5">
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Total Questions</span>
            <MessageSquare className="h-4 w-4 text-slate-400" />
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {stats?.total_questions ?? 0}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Answered %</span>
            <Activity className="h-4 w-4 text-emerald-500" />
          </div>
          <p className="mt-2 text-2xl font-bold text-emerald-700">
            {stats ? `${stats.answered_pct.toFixed(1)}%` : "0.0%"}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Handoff %</span>
            <Headphones className="h-4 w-4 text-indigo-500" />
          </div>
          <p className="mt-2 text-2xl font-bold text-indigo-700">
            {stats ? `${stats.handoff_pct.toFixed(1)}%` : "0.0%"}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Avg Latency</span>
            <Clock className="h-4 w-4 text-amber-500" />
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {stats ? `${stats.avg_latency_ms.toFixed(0)} ms` : "0 ms"}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Thumbs-Up %</span>
            <ThumbsUp className="h-4 w-4 text-emerald-500" />
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {stats?.thumbs_up_pct !== null && stats?.thumbs_up_pct !== undefined
              ? `${stats.thumbs_up_pct.toFixed(1)}%`
              : "—"}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-400">
            {stats?.feedback_count ?? 0} rated
          </p>
        </div>
      </div>

      {/* Latest Eval Run + Top Unanswered */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Latest Eval Run */}
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Latest Eval Run
              </h3>
              {stats?.latest_eval_run && (
                <p className="text-xs text-slate-500">
                  {stats.latest_eval_run.run_id} • {stats.latest_eval_run.model_name} •{" "}
                  {stats.latest_eval_run.total_cases} cases (MIN_SCORE{" "}
                  {stats.latest_eval_run.min_score})
                </p>
              )}
            </div>
            {stats?.latest_eval_run && (
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium ${
                  stats.latest_eval_run.passed
                    ? "bg-emerald-50 text-emerald-700"
                    : "bg-rose-50 text-rose-700"
                }`}
              >
                {stats.latest_eval_run.passed ? "PASS" : "FAIL"}
              </span>
            )}
          </div>

          {evalRows.length === 0 ? (
            <p className="rounded-xl bg-slate-50 p-4 text-xs text-slate-500">
              No eval runs saved yet. Run{" "}
              <code className="rounded bg-slate-200 px-1 py-0.5">
                python -m evals.run_evals
              </code>{" "}
              from backend/ to populate metrics.
            </p>
          ) : (
            <div className="divide-y divide-slate-100">
              {evalRows.map((row) => (
                <div
                  key={row.label}
                  className="flex items-center justify-between py-2.5 text-sm"
                >
                  <div>
                    <span className="font-medium text-slate-800">
                      {row.label}
                    </span>
                    <span className="ml-2 text-xs text-slate-400">
                      Target {row.target}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="font-semibold text-slate-900">
                      {row.value}
                    </span>
                    {row.passed ? (
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                    ) : (
                      <XCircle className="h-4 w-4 text-rose-600" />
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Top Unanswered Questions */}
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="mb-1 text-sm font-semibold text-slate-900">
            Top Unanswered Questions (Grouped)
          </h3>
          <p className="mb-4 text-xs text-slate-500">
            Handed-off queries highlighting missing FAQ documentation
          </p>

          {!stats || stats.top_unanswered.length === 0 ? (
            <p className="rounded-xl bg-slate-50 p-4 text-xs text-slate-500">
              No unanswered / handed-off questions logged yet.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="pb-2 pr-3 font-medium">Question</th>
                    <th className="pb-2 pr-3 font-medium">Count</th>
                    <th className="pb-2 font-medium">Reason</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {stats.top_unanswered.map((item) => (
                    <tr key={`${item.question}-${item.last_asked_at}`}>
                      <td className="py-2.5 pr-3 text-slate-800">
                        <div className="flex items-center gap-1.5">
                          <span>{item.question}</span>
                          {item.clustering_method === "embedding" && (
                            <span className="rounded bg-indigo-50 px-1.5 py-0.5 text-[10px] font-medium text-indigo-700">
                              semantic
                            </span>
                          )}
                        </div>
                        {item.variants && item.variants.length > 1 && (
                          <p className="mt-0.5 text-[11px] text-slate-400">
                            +{item.variants.length - 1} similar phrasing(s):{" "}
                            {item.variants.slice(1, 3).join(" • ")}
                          </p>
                        )}
                      </td>
                      <td className="py-2.5 pr-3 font-semibold text-indigo-700">
                        {item.count}
                      </td>
                      <td className="py-2.5 text-slate-500">
                        {item.latest_reason || "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {/* Advisor Handoff Tickets */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Advisor Handoff Tickets ({totalTickets})
            </h3>
            <p className="text-xs text-slate-500">
              Escalations routed via n8n webhook with PII masked
            </p>
          </div>
          <select
            value={ticketStatusFilter}
            onChange={(e) =>
              setTicketStatusFilter(e.target.value as TicketStatus | "")
            }
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-700"
          >
            <option value="">All Statuses</option>
            <option value="open">open</option>
            <option value="in_progress">in_progress</option>
            <option value="resolved">resolved</option>
          </select>
        </div>

        {tickets.length === 0 ? (
          <p className="rounded-xl bg-slate-50 p-4 text-xs text-slate-500">
            No handoff tickets found.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="pb-2 pr-3 font-medium">Ticket</th>
                  <th className="pb-2 pr-3 font-medium">Masked Question</th>
                  <th className="pb-2 pr-3 font-medium">Reason</th>
                  <th className="pb-2 pr-3 font-medium">Webhook</th>
                  <th className="pb-2 font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {tickets.map((ticket) => (
                  <tr key={ticket.ticket_ref} className="align-top">
                    <td className="py-2.5 pr-3 font-mono font-semibold text-indigo-700">
                      {ticket.ticket_ref}
                    </td>
                    <td className="max-w-md py-2.5 pr-3 text-slate-800">
                      {ticket.question}
                    </td>
                    <td className="py-2.5 pr-3 text-slate-500">
                      {ticket.reason}
                    </td>
                    <td className="py-2.5 pr-3">
                      <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] text-slate-700">
                        {ticket.webhook_status}
                      </span>
                    </td>
                    <td className="py-2.5">
                      <select
                        value={ticket.status}
                        onChange={(e) =>
                          void handleTicketStatusChange(
                            ticket.ticket_ref,
                            e.target.value as TicketStatus
                          )
                        }
                        className="rounded-lg border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700"
                      >
                        <option value="open">open</option>
                        <option value="in_progress">in_progress</option>
                        <option value="resolved">resolved</option>
                      </select>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Conversation Log Viewer */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Conversation Logs ({totalLogs})
            </h3>
            <p className="text-xs text-slate-500">
              Masked questions, categories, retrieved sources, and user feedback
            </p>
          </div>
          <select
            value={categoryFilter}
            onChange={(e) => {
              setOffset(0);
              setCategoryFilter(e.target.value);
            }}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-700"
          >
            <option value="">All Categories</option>
            <option value="faq">faq</option>
            <option value="personal_advice">personal_advice</option>
            <option value="out_of_scope">out_of_scope</option>
            <option value="sensitive_data">sensitive_data</option>
            <option value="prompt_injection">prompt_injection</option>
          </select>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="pb-2 font-medium">Question</th>
                <th className="pb-2 font-medium">Category</th>
                <th className="pb-2 font-medium">Sources</th>
                <th className="pb-2 font-medium">Score</th>
                <th className="pb-2 font-medium">Latency</th>
                <th className="pb-2 font-medium">Status</th>
                <th className="pb-2 font-medium">Vote</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {logs.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-6 text-center text-slate-400">
                    No conversation logs found.
                  </td>
                </tr>
              ) : (
                logs.map((row) => (
                  <tr key={row.id} className="align-top">
                    <td className="max-w-xs py-3 pr-3">
                      <p className="font-medium text-slate-800">{row.question}</p>
                      <p className="mt-1 line-clamp-2 text-[11px] text-slate-500">
                        {row.answer}
                      </p>
                    </td>
                    <td className="py-3 pr-3">
                      <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-700">
                        {row.category}
                      </span>
                    </td>
                    <td className="max-w-xs py-3 pr-3">
                      {row.sources.length === 0 ? (
                        <span className="text-slate-400">—</span>
                      ) : (
                        <div className="flex flex-wrap gap-1">
                          {row.sources.map((src, i) => (
                            <span
                              key={`${row.id}-src-${i}`}
                              className="inline-flex items-center gap-1 rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[10px] text-slate-700"
                            >
                              <FileText className="h-2.5 w-2.5 text-slate-400" />
                              {src.doc_title}
                            </span>
                          ))}
                        </div>
                      )}
                    </td>
                    <td className="py-3 pr-3 text-slate-700">
                      {row.best_score !== null ? row.best_score.toFixed(3) : "—"}
                    </td>
                    <td className="py-3 pr-3 text-slate-700">
                      {row.latency_ms} ms
                    </td>
                    <td className="py-3 pr-3">
                      {row.handed_off ? (
                        <span className="rounded-full bg-indigo-50 px-2 py-0.5 text-[11px] font-medium text-indigo-700">
                          Handoff
                        </span>
                      ) : (
                        <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700">
                          Handled
                        </span>
                      )}
                    </td>
                    <td className="py-3">
                      {row.feedback === 1 ? (
                        <ThumbsUp className="h-3.5 w-3.5 text-emerald-600" />
                      ) : row.feedback === -1 ? (
                        <ThumbsDown className="h-3.5 w-3.5 text-rose-600" />
                      ) : (
                        <span className="text-slate-400">—</span>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3 text-xs text-slate-500">
          <span>
            Showing {totalLogs === 0 ? 0 : offset + 1}–
            {Math.min(offset + PAGE_SIZE, totalLogs)} of {totalLogs}
          </span>
          <div className="flex gap-2">
            <button
              type="button"
              disabled={offset === 0}
              onClick={() => setOffset((prev) => Math.max(0, prev - PAGE_SIZE))}
              className="rounded-lg border border-slate-200 px-3 py-1 hover:bg-slate-50 disabled:opacity-40"
            >
              Previous
            </button>
            <button
              type="button"
              disabled={offset + PAGE_SIZE >= totalLogs}
              onClick={() => setOffset((prev) => prev + PAGE_SIZE)}
              className="rounded-lg border border-slate-200 px-3 py-1 hover:bg-slate-50 disabled:opacity-40"
            >
              Next
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
