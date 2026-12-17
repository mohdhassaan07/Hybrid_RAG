"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowUp, ArrowUpRight, BookOpen, Boxes, ChartNoAxesColumn, CircleHelp,
  FileText, History, Lightbulb, LoaderCircle, MessageSquare,
  PanelLeft, Paperclip, Plus, RefreshCw, Sparkles, X,
} from "lucide-react";
import { errorMessage, request, type Answer, type DocumentRow } from "./api";
import { Artwork, Logo } from "./Artwork";
import Result from "./Result";
import { WorkspaceDialog, type DialogMode } from "./WorkspaceDialog";

const suggestions = [
  ["What are the six portfolio projects in the guide?", "Which two projects should I build if I have limited time?", "How does Project 1 combine graph and vector search?"],
  ["What are the three specialist agents in Project 2?", "How does Redis help a research run recover after a restart?", "How should I benchmark the student model in Project 5?"],
  ["What metadata should accompany chunks in pgvector?", "Why does the guide recommend logging routing decisions?", "Which circuit-breaker states does Project 3 need?"],
];
const icons = [FileText, Lightbulb, ChartNoAxesColumn];
type Entry = { question: string; answer: Answer };

export default function Home() {
  const input = useRef<HTMLTextAreaElement>(null);
  const main = useRef<HTMLElement>(null);
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [mode, setMode] = useState<DialogMode>();
  const [connection, setConnection] = useState("Checking");
  const [rows, setRows] = useState<DocumentRow[]>([]);
  const [history, setHistory] = useState<Entry[]>([]);
  const [selected, setSelected] = useState<Entry>();
  const [pending, setPending] = useState("");
  const [query, setQuery] = useState("");
  const [error, setError] = useState("");
  const [group, setGroup] = useState(0);

  const refresh = useCallback(async () => {
    try {
      const index = await request<{ documents: DocumentRow[] }>("documents");
      setRows(index.documents);
      setConnection("Connected");
    } catch {
      setConnection("Offline");
    }
  }, []);

  useEffect(() => {
    refresh();
    window.addEventListener("focus", refresh);
    return () => window.removeEventListener("focus", refresh);
  }, [refresh]);

  const start = useCallback((entry?: Entry) => {
    if (pending) return;
    setMobileOpen(false);
    setSelected(entry);
    setQuery("");
    setError("");
    main.current?.scrollTo(0, 0);
    if (!entry) input.current?.focus();
  }, [pending]);

  useEffect(() => {
    function handle(event: KeyboardEvent) {
      if (event.key === "Escape") setMobileOpen(false);
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k" && !mode) {
        event.preventDefault();
        start();
      }
    }
    window.addEventListener("keydown", handle);
    return () => window.removeEventListener("keydown", handle);
  }, [start, mode]);

  function open(mode: DialogMode) {
    setMobileOpen(false);
    setMode(mode);
    if (mode === "Knowledge base") refresh();
  }

  async function ask(question: string) {
    if (!question || pending) return;
    setPending(question);
    setSelected(undefined);
    setError("");
    setQuery("");
    main.current?.scrollTo(0, 0);
    try {
      const answer = await request<Answer>(`ask?query=${encodeURIComponent(question)}`, { method: "POST" });
      const entry = { question, answer };
      setSelected(entry);
      setHistory(old => [entry, ...old].slice(0, 30));
      setConnection("Connected");
    } catch (e) {
      setQuery(question);
      setError(errorMessage(e));
      refresh();
    } finally {
      setPending("");
    }
  }

  const sourceCount = new Set(rows.map(row => row.source)).size;
  const welcome = !selected && !pending;

  return (
    <div className={`shell ${collapsed ? "collapsed" : ""} ${mobileOpen ? "mobile-open" : ""}`}>
      {mobileOpen && <button className="scrim" aria-label="Close sidebar" onClick={() => setMobileOpen(false)} />}
      <aside>
        <div className="brand"><Logo />Hybrid RAG
          <button className="icon-button mobile" aria-label="Close menu" onClick={() => setMobileOpen(false)}><X size={19} /></button>
        </div>
        <button className="primary new" onClick={() => start()} disabled={!!pending}>
          <Plus size={19} /> New question <kbd>Ctrl K</kbd>
        </button>
        <button className="nav" onClick={() => open("Knowledge base")}>
          <BookOpen size={18} /> Knowledge base
          {connection === "Connected" && <span className="count">{sourceCount}</span>}
        </button>
        <div className="recent">
          <h2>Recent questions</h2>
          {history.length ? history.map((item, i) => (
            <button className={selected === item ? "nav active" : "nav"} key={i}
              title={item.question} onClick={() => start(item)} disabled={!!pending}>
              <MessageSquare size={16} /><span>{item.question}</span>
            </button>
          )) : <div className="empty"><History size={18} />No questions yet</div>}
        </div>
        <button className="engine" onClick={() => open("Help & shortcuts")}>
          <span><Boxes size={20} /></span>
          <div>Hybrid search<small>BM25 + Vector</small></div>
          <CircleHelp size={16} />
        </button>
      </aside>

      <div className="workspace">
        <header>
          <button className="icon-button" aria-label="Toggle sidebar" onClick={() => {
            if (window.matchMedia("(max-width: 760px)").matches) setMobileOpen(!mobileOpen);
            else setCollapsed(!collapsed);
          }}><PanelLeft size={19} /></button>
          <span className="divider" /> Workspace
          <button className={`status ${connection}`} title="Refresh API connection" onClick={refresh}>
            <i />{connection === "Connected" ? "API connected" : connection === "Offline" ? "API offline" : "Checking API"}
          </button>
          <span className="divider" />
          <button className="icon-button" aria-label="Help and shortcuts" onClick={() => open("Help & shortcuts")}>
            <CircleHelp size={19} />
          </button>
        </header>
        <main ref={main}>
          <div className={welcome ? "content welcome" : "content conversation"}>
            {welcome ? <div className="intro">
              <Artwork />
              <h1>Ask your documents</h1>
              <p>Get answers grounded in your knowledge base, with citations.</p>
            </div> : <>
              <h1>{pending || selected?.question}</h1>
              {pending && <p className="pending" role="status"><LoaderCircle className="spin" size={19} /> Searching your documents…</p>}
              {selected && <Result key={history.indexOf(selected)} answer={selected.answer} />}
            </>}

            <form className="composer" onSubmit={e => { e.preventDefault(); ask(query.trim()); }}>
              <textarea ref={input} rows={2} value={query} onChange={e => setQuery(e.target.value)}
                aria-label="Your question" placeholder={welcome ? "Ask a question about your documents…" : "Ask another question…"}
                onKeyDown={e => {
                  if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    e.currentTarget.form?.requestSubmit();
                  }
                }} disabled={!!pending} />
              <div className="tools">
                <button type="button" className="subtle" onClick={() => open("Add source")} disabled={!!pending}>
                  <Paperclip size={17} /> Add source
                </button>
                <button className="primary ask" disabled={!query.trim() || !!pending}>Ask <ArrowUp size={17} /></button>
              </div>
            </form>
            {error && <p role="alert">{error}</p>}
            {welcome && <section className="suggestions">
              <div className="suggestion-heading">
                <h2><Sparkles size={16} /> Suggested questions</h2>
                <button className="icon-button" title="Show more suggestions" aria-label="Show more suggestions"
                  onClick={() => setGroup((group + 1) % suggestions.length)}><RefreshCw size={15} /></button>
              </div>
              {suggestions[group].map((question, i) => {
                const Icon = icons[i];
                return <button className="suggestion" key={question} onClick={() => ask(question)}>
                  <span><Icon size={17} /></span>{question}<ArrowUpRight size={17} />
                </button>;
              })}
            </section>}
          </div>
        </main>
      </div>
      {mode && <WorkspaceDialog mode={mode} rows={rows} connection={connection}
        refresh={refresh} close={() => setMode(undefined)} add={() => setMode("Add source")} />}
    </div>
  );
}
