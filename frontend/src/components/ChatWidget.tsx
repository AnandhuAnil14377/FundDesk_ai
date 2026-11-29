import { FormEvent, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Bot,
  FileText,
  Headphones,
  RotateCcw,
  Send,
  ShieldCheck,
  ThumbsDown,
  ThumbsUp,
  User,
} from "lucide-react";
import {
  ChatResponse,
  SourceCitation,
  StreamStage,
  streamChatMessage,
  submitFeedback,
} from "../api";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  conversationId?: number | null;
  category?: string;
  sources?: SourceCitation[];
  handedOff?: boolean;
  ticketRef?: string | null;
  bestScore?: number | null;
  feedback?: 1 | -1 | null;
  isError?: boolean;
}

const QUICK_PROMPTS = [
  "How do I pause my SIP?",
  "What is the lock-in period for ELSS SIPs?",
  "What is the exit load on equity funds?",
  "Which small-cap fund should I buy?",
];

function createSessionId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return `sess-${crypto.randomUUID().slice(0, 8)}`;
  }
  return `sess-${Date.now()}`;
}

const CATEGORY_LABELS: Record<string, { label: string; classes: string }> = {
  faq: {
    label: "Verified FAQ",
    classes: "bg-emerald-50 text-emerald-700 border-emerald-200",
  },
  personal_advice: {
    label: "Advice Refused",
    classes: "bg-amber-50 text-amber-800 border-amber-200",
  },
  out_of_scope: {
    label: "Out of Scope",
    classes: "bg-slate-100 text-slate-700 border-slate-200",
  },
  sensitive_data: {
    label: "PII Masked",
    classes: "bg-rose-50 text-rose-700 border-rose-200",
  },
  prompt_injection: {
    label: "Injection Blocked",
    classes: "bg-rose-50 text-rose-700 border-rose-200",
  },
};

export function ChatWidget() {
  const [sessionId, setSessionId] = useState<string>(createSessionId);
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: "welcome",
      role: "assistant",
      content:
        "Hello! I'm FundDesk AI. Ask me about mutual funds, KYC, SIPs, insurance (term, health, ULIPs), SEBI/ARN/RIA regulations, or Indian stock markets (NSE, BSE, Demat, T+1, IPOs, taxes).",
      category: "faq",
    },
  ]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [streamStage, setStreamStage] = useState<StreamStage | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading, streamStage]);

  const stageLabel: Record<StreamStage, string> = {
    guardrails: "Checking input guardrails & masking PII...",
    retrieving: "Searching verified docs (BM25 + pgvector)...",
    generating: "Streaming grounded answer...",
    verifying: "Auditing compliance & citations...",
  };

  async function submitQuestion(rawQuestion: string) {
    const trimmed = rawQuestion.trim();
    if (!trimmed || isLoading) return;

    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: "user",
      content: trimmed,
    };
    const botId = `bot-${Date.now()}`;
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setIsLoading(true);
    setStreamStage("guardrails");

    let streamBubbleAdded = false;
    const ensureBubble = (initialText: string) => {
      if (!streamBubbleAdded) {
        streamBubbleAdded = true;
        setMessages((prev) => [
          ...prev,
          {
            id: botId,
            role: "assistant",
            content: initialText,
            feedback: null,
          },
        ]);
      }
    };

    try {
      const data: ChatResponse = await streamChatMessage(sessionId, trimmed, {
        onStatus: (stage) => setStreamStage(stage),
        onToken: (delta) => {
          if (!streamBubbleAdded) {
            ensureBubble(delta);
          } else {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === botId ? { ...m, content: m.content + delta } : m
              )
            );
          }
        },
        onReplace: (answer) => {
          if (!streamBubbleAdded) {
            ensureBubble(answer);
          } else {
            setMessages((prev) =>
              prev.map((m) => (m.id === botId ? { ...m, content: answer } : m))
            );
          }
        },
      });

      const finalMsg: ChatMessage = {
        id: botId,
        role: "assistant",
        content: data.answer,
        conversationId: data.conversation_id,
        category: data.category,
        sources: data.sources,
        handedOff: data.handed_off,
        ticketRef: data.ticket_ref,
        bestScore: data.best_score,
        feedback: null,
      };

      if (streamBubbleAdded) {
        setMessages((prev) =>
          prev.map((m) => (m.id === botId ? finalMsg : m))
        );
      } else {
        setMessages((prev) => [...prev, finalMsg]);
      }
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Unable to reach FundDesk AI.";
      setMessages((prev) => {
        const filtered = streamBubbleAdded
          ? prev.filter((m) => m.id !== botId)
          : prev;
        return [
          ...filtered,
          {
            id: `err-${Date.now()}`,
            role: "assistant",
            content: message,
            isError: true,
          },
        ];
      });
    } finally {
      setIsLoading(false);
      setStreamStage(null);
    }
  }

  async function handleFeedback(msg: ChatMessage, rating: 1 | -1) {
    if (!msg.conversationId) return;
    setMessages((prev) =>
      prev.map((item) =>
        item.id === msg.id ? { ...item, feedback: rating } : item
      )
    );
    try {
      await submitFeedback(msg.conversationId, rating, sessionId);
    } catch {
      // Keep UI responsive even if feedback call fails transiently
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submitQuestion(input);
  }

  function handleReset() {
    setSessionId(createSessionId());
    setMessages([
      {
        id: "welcome-reset",
        role: "assistant",
        content:
          "Started a fresh conversation. How can I help with your mutual fund questions today?",
        category: "faq",
      },
    ]);
  }

  return (
    <div className="flex h-[680px] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xl">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-slate-200 bg-slate-900 px-5 py-4 text-white">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-500/20 text-emerald-300">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-sm font-semibold tracking-wide">
              FundDesk AI Support
            </h2>
            <p className="text-xs text-slate-300">
              Grounded in verified mutual fund docs • Session {sessionId}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={handleReset}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
          title="Start new conversation"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          New Chat
        </button>
      </div>

      {/* Quick test prompts */}
      <div className="flex flex-wrap gap-2 border-b border-slate-100 bg-slate-50 px-4 py-2.5">
        {QUICK_PROMPTS.map((prompt) => (
          <button
            key={prompt}
            type="button"
            disabled={isLoading}
            onClick={() => void submitQuestion(prompt)}
            className="rounded-full border border-slate-200 bg-white px-3 py-1 text-xs text-slate-700 transition hover:border-emerald-300 hover:bg-emerald-50 hover:text-emerald-800 disabled:opacity-50"
          >
            {prompt}
          </button>
        ))}
      </div>

      {/* Messages */}
      <div className="flex-1 space-y-4 overflow-y-auto px-5 py-4">
        {messages.map((msg) => {
          const isUser = msg.role === "user";
          const badge = msg.category
            ? CATEGORY_LABELS[msg.category]
            : undefined;

          return (
            <div
              key={msg.id}
              className={`flex gap-3 ${isUser ? "justify-end" : "justify-start"}`}
            >
              {!isUser && (
                <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-100 text-slate-700">
                  <Bot className="h-4 w-4" />
                </div>
              )}

              <div
                className={`max-w-[82%] space-y-2 rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                  isUser
                    ? "bg-slate-900 text-white"
                    : msg.isError
                      ? "border border-rose-200 bg-rose-50 text-rose-800"
                      : "border border-slate-200 bg-slate-50 text-slate-800"
                }`}
              >
                {!isUser && badge && !msg.isError && (
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${badge.classes}`}
                      >
                        {badge.label}
                      </span>
                      {typeof msg.bestScore === "number" && (
                        <span className="text-[11px] text-slate-500">
                          Top match: {(msg.bestScore * 100).toFixed(1)}%
                        </span>
                      )}
                    </div>

                    {msg.conversationId && (
                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => void handleFeedback(msg, 1)}
                          aria-label="Helpful"
                          className={`rounded p-1 transition ${
                            msg.feedback === 1
                              ? "bg-emerald-100 text-emerald-700"
                              : "text-slate-400 hover:bg-slate-200 hover:text-slate-700"
                          }`}
                        >
                          <ThumbsUp className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleFeedback(msg, -1)}
                          aria-label="Not helpful"
                          className={`rounded p-1 transition ${
                            msg.feedback === -1
                              ? "bg-rose-100 text-rose-700"
                              : "text-slate-400 hover:bg-slate-200 hover:text-slate-700"
                          }`}
                        >
                          <ThumbsDown className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    )}
                  </div>
                )}

                <p className="whitespace-pre-wrap">{msg.content}</p>

                {msg.handedOff && (
                  <div className="flex items-start gap-2 rounded-xl border border-indigo-200 bg-indigo-50 px-3 py-2 text-xs text-indigo-900">
                    <Headphones className="mt-0.5 h-4 w-4 shrink-0 text-indigo-600" />
                    <div>
                      <span className="font-semibold">
                        Escalated to human advisor
                      </span>
                      {msg.ticketRef && (
                        <span> • Ticket {msg.ticketRef}</span>
                      )}
                    </div>
                  </div>
                )}

                {msg.sources && msg.sources.length > 0 && (
                  <div className="border-t border-slate-200/80 pt-2">
                    <p className="mb-1.5 flex items-center gap-1 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                      <FileText className="h-3 w-3" />
                      Sources
                    </p>
                    <div className="flex flex-wrap gap-1.5">
                      {msg.sources.map((src) => (
                        <span
                          key={`${src.source_path}-${src.section_heading}`}
                          className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] text-slate-700"
                          title={src.source_path}
                        >
                          <span>{src.doc_title}</span>
                          <span className="text-slate-400">
                            ({(src.score * 100).toFixed(0)}%)
                          </span>
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {isUser && (
                <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-emerald-600 text-white">
                  <User className="h-4 w-4" />
                </div>
              )}
            </div>
          );
        })}

        {isLoading && (
          <div className="flex items-center gap-3 text-sm text-slate-500">
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-slate-100 text-slate-600">
              <Bot className="h-4 w-4 animate-pulse" />
            </div>
            <div className="rounded-2xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-xs">
              {streamStage
                ? stageLabel[streamStage]
                : "Checking guardrails & searching verified docs..."}
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <form
        onSubmit={handleSubmit}
        className="border-t border-slate-200 bg-white p-3"
      >
        <div className="flex items-center gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a mutual fund question (never share PAN, Aadhaar, or bank numbers)..."
            className="flex-1 rounded-xl border border-slate-300 px-4 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-emerald-500 focus:outline-none focus:ring-2 focus:ring-emerald-500/20"
            disabled={isLoading}
          />
          <button
            type="submit"
            disabled={isLoading || !input.trim()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Send className="h-4 w-4" />
            Send
          </button>
        </div>
        <p className="mt-1.5 flex items-center gap-1 px-1 text-[11px] text-slate-500">
          <AlertTriangle className="h-3 w-3 text-amber-500" />
          General information only. Never share OTPs, PAN, Aadhaar, or bank details.
        </p>
      </form>
    </div>
  );
}
