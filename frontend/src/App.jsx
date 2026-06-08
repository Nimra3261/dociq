import { useState, useRef, useEffect } from "react";
import "./App.css";

const CHUNK_SIZE = 400;
const CHUNK_OVERLAP = 80;
const TOP_K = 3;

function chunkText(text, size = CHUNK_SIZE, overlap = CHUNK_OVERLAP) {
  const words = text.split(/\s+/);
  const chunks = [];
  let i = 0;
  while (i < words.length) {
    const chunk = words.slice(i, i + size).join(" ");
    if (chunk.trim()) chunks.push(chunk);
    i += size - overlap;
  }
  return chunks;
}

function sparseScore(query, chunk) {
  const tokenize = (t) =>
    t.toLowerCase().replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter(Boolean);
  const qWords = tokenize(query);
  const cWords = new Set(tokenize(chunk));
  const matches = qWords.filter((w) => cWords.has(w)).length;
  return matches / (qWords.length + 1);
}

function retrieveChunks(query, docs, topK = TOP_K) {
  const all = [];
  docs.forEach((doc) => {
    doc.chunks.forEach((chunk) => {
      all.push({ chunk, docName: doc.name, score: sparseScore(query, chunk) });
    });
  });
  return all.sort((a, b) => b.score - a.score).slice(0, topK);
}

const SYSTEM_PROMPT = `You are a precise document Q&A assistant powered by RAG (Retrieval-Augmented Generation).
Answer ONLY using the provided context chunks. If the answer is not in the context, say "I don't have enough context to answer that."
Be concise, accurate, and cite naturally. Do not mention "chunks" — speak as if you read the document.`;

export default function App() {
  const [docs, setDocs] = useState([]);
  const [activeDoc, setActiveDoc] = useState(null);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState("ready");
  const messagesEndRef = useRef(null);
  const fileInputRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const totalChunks = docs.reduce((s, d) => s + d.chunks.length, 0);

  const ingestFile = async (file) => {
    const text = await file.text();
    const chunks = chunkText(text);
    const doc = { name: file.name, text, chunks };
    setDocs((prev) => [...prev, doc]);
    setActiveDoc(doc.name);
    setStatus("ready");
  };

  const handleUpload = (e) => {
    [...e.target.files].forEach(ingestFile);
    e.target.value = "";
  };

  const handleDrop = (e) => {
    e.preventDefault();
    [...e.target.files || e.dataTransfer.files].forEach(ingestFile);
  };

  const removeDoc = (name) => {
    setDocs((prev) => prev.filter((d) => d.name !== name));
    if (activeDoc === name) setActiveDoc(null);
  };

  const sendMessage = async () => {
    if (!input.trim() || loading || docs.length === 0) return;
    const query = input.trim();
    setInput("");
    setMessages((prev) => [...prev, { role: "user", content: query }]);
    setLoading(true);
    setStatus("retrieving chunks...");

    const topChunks = retrieveChunks(query, docs);
    const context = topChunks
      .map((c, i) => `[Source ${i + 1} — "${c.docName}"]:\n${c.chunk}`)
      .join("\n\n---\n\n");
    const sources = [...new Set(topChunks.map((c) => c.docName))];

    setStatus("generating response...");
    try {
      const res = await fetch("https://api.anthropic.com/v1/messages", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "claude-sonnet-4-20250514",
          max_tokens: 1000,
          system: SYSTEM_PROMPT,
          messages: [
            {
              role: "user",
              content: `Context:\n${context}\n\nQuestion: ${query}`,
            },
          ],
        }),
      });
      const data = await res.json();
      const answer =
        data.content?.find((b) => b.type === "text")?.text ||
        "No response generated.";
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: answer,
          sources,
          topChunk: topChunks[0]?.chunk.slice(0, 120) + "...",
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: `API Error: ${err.message}`, sources: [] },
      ]);
    }
    setLoading(false);
    setStatus("ready");
  };

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="sidebar-header">
          <span className="logo">DOCIQ</span>
          <span className="badge">RAG · v1.0</span>
        </div>

        <div
          className="upload-zone"
          onClick={() => fileInputRef.current.click()}
          onDrop={handleDrop}
          onDragOver={(e) => e.preventDefault()}
        >
          <span className="upload-icon">⬆</span>
          <p>Drop .txt or .md files</p>
          <small>or click to upload</small>
          <input
            ref={fileInputRef}
            type="file"
            accept=".txt,.md"
            multiple
            onChange={handleUpload}
            style={{ display: "none" }}
          />
        </div>

        <div className="doc-list">
          {docs.map((doc) => (
            <div
              key={doc.name}
              className={`doc-item ${activeDoc === doc.name ? "active" : ""}`}
              onClick={() => setActiveDoc(doc.name)}
            >
              <span className="doc-icon">📄</span>
              <span className="doc-name">{doc.name}</span>
              <span className="doc-chunks">{doc.chunks.length}</span>
              <button
                className="doc-remove"
                onClick={(e) => { e.stopPropagation(); removeDoc(doc.name); }}
              >
                ×
              </button>
            </div>
          ))}
        </div>

        {docs.length > 0 && (
          <div className="chunk-info">
            <span>{docs.length} doc{docs.length > 1 ? "s" : ""}</span>
            <span>{totalChunks} chunks indexed</span>
          </div>
        )}
      </aside>

      <main className="chat">
        <div className="chat-header">
          <span className="model-tag">claude-sonnet-4</span>
          <span className="context-tag">
            {docs.length === 0 ? "no docs loaded" : `${totalChunks} chunks in context`}
          </span>
          <span className="status">{status}</span>
        </div>

        <div className="messages">
          {messages.length === 0 && (
            <div className="empty">
              <p>Upload a document to begin.</p>
              <p>Your questions are answered using only indexed content — no hallucination.</p>
            </div>
          )}
          {messages.map((msg, i) => (
            <div key={i} className={`msg ${msg.role}`}>
              <div className="avatar">{msg.role === "user" ? "U" : "AI"}</div>
              <div className="bubble">
                <p>{msg.content}</p>
                {msg.sources?.length > 0 && (
                  <div className="sources">
                    {msg.sources.map((s) => (
                      <span key={s} className="source-chip">📄 {s}</span>
                    ))}
                  </div>
                )}
                {msg.topChunk && (
                  <div className="chunk-preview">↳ {msg.topChunk}</div>
                )}
              </div>
            </div>
          ))}
          {loading && (
            <div className="msg assistant">
              <div className="avatar">AI</div>
              <div className="bubble">
                <div className="thinking">
                  <span /><span /><span />
                </div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="input-area">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
              }
            }}
            placeholder={
              docs.length === 0
                ? "Upload a document first..."
                : "Ask anything about your documents..."
            }
            disabled={docs.length === 0 || loading}
            rows={2}
          />
          <button
            onClick={sendMessage}
            disabled={docs.length === 0 || loading || !input.trim()}
          >
            ask ↗
          </button>
        </div>
      </main>
    </div>
  );
}
