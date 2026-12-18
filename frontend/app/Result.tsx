import { useState } from "react";
import { Check, ChevronDown, Copy, FileText, Sparkles } from "lucide-react";
import type { Answer, Passage } from "./api";

function Source({ source }: { source: Passage }) {
  const title = (source.file || source.source || "Unknown source").split(/[\\/]/).pop();
  return (
    <span className="source-title">
      {title}
      {source.page ? ` · p. ${source.page}` : ""}
      {source.section ? ` · ${source.section}` : ""}
    </span>
  );
}

export default function Result({ answer }: { answer: Answer }) {
  const [copyState, setCopyState] = useState("Copy answer");
  const { content, confidence_score, citations = [], relevant_chunks = [] } = answer;
  const claims = typeof content === "string" ? [{ text: content, citations: [] }] : content;

  function showSource(number: number) {
    const element = document.getElementById(`source-${number}`) as HTMLDetailsElement | null;
    if (element) {
      element.open = true;
      element.querySelector("summary")?.focus({ preventScroll: true });
      element.scrollIntoView({ block: "center", behavior: "smooth" });
    }
  }

  async function copy() {
    const paragraphs = claims.map(claim => claim.text + (claim.citations || []).map(n => ` [${n}]`).join(""));
    try {
      await navigator.clipboard.writeText(paragraphs.join("\n\n"));
      setCopyState("Copied");
    } catch {
      setCopyState("Copy unavailable");
    }
    setTimeout(() => setCopyState("Copy answer"), 2000);
  }

  return (
    <article className="result">
      <div className="result-heading">
        <h2><Sparkles size={20} /> Answer</h2>
        <span className={confidence_score < .5 ? "score low" : "score"} title="Model-reported confidence">
          {Math.round(confidence_score * 100)}% confidence
        </span>
      </div>
      {claims.map((claim, i) => (
        <p key={i}>{claim.text}
          {claim.citations?.map(n => citations.some(c => c.number === n) &&
            <button className="cite" key={n} aria-label={`Show citation ${n}`} onClick={() => showSource(n)}>{n}</button>)}
        </p>
      ))}
      {answer.relevant_fragments?.length ? <>
        <h3>Relevant passages</h3>
        <ul>{answer.relevant_fragments.map((item, i) => <li key={i}>{item}</li>)}</ul>
      </> : null}
      {answer.missing_information?.length ? <>
        <h3>Missing information</h3>
        <ul>{answer.missing_information.map((item, i) => <li key={i}>{item}</li>)}</ul>
      </> : null}
      <button className="subtle" onClick={copy}>
        {copyState === "Copied" ? <Check size={16} /> : <Copy size={16} />} {copyState}
      </button>

      {citations.length > 0 && <h3>Sources ({citations.length})</h3>}
      {citations.map(c => (
        <details key={c.number} id={`source-${c.number}`}>
          <summary>
            <span className="cite">{c.number}</span>
            <Source source={c.source} /><ChevronDown size={17} />
          </summary>
          <p>{c.excerpt}</p>
        </details>
      ))}
      {/* {relevant_chunks.length > 0 && (
        <details className="chunks">
          <summary><FileText size={17} /> Retrieved passages ({relevant_chunks.length})<ChevronDown size={17} /></summary>
          {relevant_chunks.map(({ metadata, page_content }, i) => (
            <section key={i}>
              <Source source={metadata} />
              {metadata.relevence_score != null && <small> Relevance {metadata.relevence_score}/5</small>}
              <p>{page_content}</p>
            </section>
          ))}
        </details>
      )} */}
    </article>
  );
}
