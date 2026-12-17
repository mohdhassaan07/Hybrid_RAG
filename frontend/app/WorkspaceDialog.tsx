import { useEffect, useRef, useState } from "react";
import { CheckCircle2, ChevronDown, FileText, LoaderCircle, Plus, UploadCloud, X } from "lucide-react";
import { errorMessage, request, type DocumentRow, type Ingestion } from "./api";

export type DialogMode = "Knowledge base" | "Add source" | "Help & shortcuts";

type Props = {
  mode: DialogMode;
  rows: DocumentRow[];
  connection: string;
  refresh: () => void;
  close: () => void;
  add: () => void;
};

export function WorkspaceDialog({ mode, rows, connection, refresh, close, add }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);

  return (
    <dialog ref={dialog} aria-labelledby="dialog-title"
      onCancel={e => { e.preventDefault(); if (!busy) close(); }}
      onClick={e => { if (e.target === dialog.current && !busy) close(); }}>
      <div className="modal">
        <div className="modal-title">
          <h2 id="dialog-title">{mode}</h2>
          <button className="icon-button" aria-label="Close" disabled={busy} onClick={close}><X size={20} /></button>
        </div>
        {mode === "Knowledge base" && <>
          <p>Sources in the BM25 keyword index</p>
          {connection === "Offline" ? <p role="alert">Unable to load the index. <button onClick={refresh}>Retry</button></p>
            : connection === "Checking" ? <p>Loading sources…</p>
            : rows.length === 0 ? <p>No documents indexed yet.</p>
            : Object.entries(Object.groupBy(rows, row => row.source)).map(([name, entries]) => (
              <details key={name}>
                <summary><FileText size={17} /> <span className="source-title">{name}</span><ChevronDown size={16} /></summary>
                {entries?.map((row, i) => <p key={i}>Page {row.page} · {row.section} · {row.chunk_count} chunks</p>)}
              </details>
            ))}
          <button className="primary wide" onClick={add}><Plus size={17} /> Add source</button>
        </>}
        {mode === "Add source" && <AddSource busy={busy} setBusy={setBusy} refresh={refresh} close={close} />}
        {mode === "Help & shortcuts" && <>
          <h3>Ask a question</h3>
          <p>Each question searches all indexed documents independently. Choose a numbered citation to see the passage behind a claim.</p>
          <h3>Hybrid search</h3>
          <p>BM25 looks for matching words. Qdrant finds passages with similar meaning. The model reranks the combined results and reports its confidence in the answer.</p>
          <p>Your question history is kept only in this tab until you reload it. Uploaded sources are shared across the workspace.</p>
          <div className="shortcut">Ask <kbd>Enter</kbd></div>
          <div className="shortcut">New line <kbd>Shift + Enter</kbd></div>
          <div className="shortcut">New question <kbd>Ctrl / ⌘ + K</kbd></div>
        </>}
      </div>
    </dialog>
  );
}

function AddSource({ busy, setBusy, refresh, close }: Pick<Props, "refresh" | "close"> & {
  busy: boolean; setBusy: (value: boolean) => void;
}) {
  const [paste, setPaste] = useState(false);
  const [file, setFile] = useState<File>();
  const [label, setLabel] = useState("");
  const [text, setText] = useState("");
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  function selectFile(selected?: File) {
    if (!selected) return;
    const valid = /\.(txt|pdf)$/i.test(selected.name) && selected.size > 0;
    setError(valid ? "" : "Choose a non-empty PDF or TXT file.");
    setFile(valid ? selected : undefined);
  }

  async function upload() {
    setError("");
    setBusy(true);
    const body = new FormData();
    if (file) body.append("file", file);
    try {
      const result = await request<Ingestion>(paste ? "ingest/text" : "ingest", {
        method: "POST",
        headers: paste ? { "Content-Type": "application/json" } : undefined,
        body: paste ? JSON.stringify({ source_label: label.trim(), text: text.trim() }) : body,
      });
      setSuccess(result.indexed ? `Indexed ${result.indexed} new chunks from ${paste ? label : file?.name}.` : result.message);
      refresh();
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  }

  if (success) return <>
    <p className="success" role="status"><CheckCircle2 size={20} />{success}</p>
    <button className="primary wide" onClick={close}>Done</button>
  </>;

  return (
    <form onSubmit={e => { e.preventDefault(); upload(); }}>
      <fieldset disabled={busy}>
        <div className="tabs">
          {["Upload file", "Paste text"].map((tab, i) =>
            <button key={tab} type="button" aria-pressed={paste === Boolean(i)}
              onClick={() => { setPaste(Boolean(i)); setError(""); }}>{tab}</button>)}
        </div>
        {paste ? <>
          <label>Source name<input placeholder="e.g. Research notes" value={label} onChange={e => setLabel(e.target.value)} /></label>
          <label>Text<textarea rows={6} placeholder="Paste your text here" value={text} onChange={e => setText(e.target.value)} /></label>
        </> : (
          <label className="drop" onDragOver={e => e.preventDefault()}
            onDrop={e => { e.preventDefault(); if (!busy) selectFile(e.dataTransfer.files[0]); }}>
            <UploadCloud size={28} />
            {file?.name || "Choose a file or drop it here"}
            <small>PDF or TXT</small>
            <input type="file" aria-label="Choose file" accept=".pdf,.txt" onChange={e => selectFile(e.target.files?.[0])} />
          </label>
        )}
        <p>Sources are shared. Indexing sends text to Google for embeddings. Questions and relevant passages go to Groq.</p>
        {error && <p role="alert">{error}</p>}
        <button className="primary wide" disabled={busy || (paste ? !text.trim() || !label.trim() : !file)}>
          {busy ? <><LoaderCircle className="spin" size={18} /> Indexing…</> : "Add to knowledge base"}
        </button>
      </fieldset>
    </form>
  );
}
