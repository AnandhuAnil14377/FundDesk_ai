import { useState } from "react";
import { LayoutDashboard, MessageSquare } from "lucide-react";
import { AdminDashboard } from "./components/AdminDashboard";
import { ChatWidget } from "./components/ChatWidget";

type ActiveTab = "chat" | "admin";

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("chat");

  return (
    <main className="flex min-h-screen flex-col items-center bg-gradient-to-br from-slate-100 via-white to-emerald-50/50 p-4 sm:p-8">
      <div className="mb-6 flex w-full max-w-6xl flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            FundDesk Advisory Support
          </h1>
          <p className="mt-0.5 text-sm text-slate-600">
            RAG Support Agent with Guardrails, Confidence Gate &amp; Human Handoff
          </p>
        </div>

        <nav className="inline-flex rounded-xl border border-slate-200 bg-white p-1 shadow-sm">
          <button
            type="button"
            onClick={() => setActiveTab("chat")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-medium transition ${
              activeTab === "chat"
                ? "bg-slate-900 text-white"
                : "text-slate-600 hover:bg-slate-100"
            }`}
          >
            <MessageSquare className="h-3.5 w-3.5" />
            Support Chat
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("admin")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-medium transition ${
              activeTab === "admin"
                ? "bg-slate-900 text-white"
                : "text-slate-600 hover:bg-slate-100"
            }`}
          >
            <LayoutDashboard className="h-3.5 w-3.5" />
            Admin Dashboard
          </button>
        </nav>
      </div>

      {activeTab === "chat" ? <ChatWidget /> : <AdminDashboard />}
    </main>
  );
}

export default App;
