import { useState, useRef, useEffect, useCallback } from "react";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://localhost:8000";

async function api(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body.detail) detail = body.detail;
    } catch {
      // non-JSON error body; keep the status-code message
    }
    throw new Error(detail);
  }
  return res.json();
}

export default function App() {
  const [docs, setDocs] = useState([]);
  const [activeDocs, setActiveDocs] = useState([]);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState("connecting...");
  const [model, setModel] = useState("");
  const messagesEndRef = useRef(null);
  const fileInputRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const refreshDocs = useCallback(async () => {
    const data = await api("/documents");
    setDocs(data.documents);
    return data.documents;
  }, []);

  // Load whatever the backend already has indexed. Documents survive restarts,
  // so a fresh page load should show them rather than starting empty.
  useEffect(() => {
    (async () => {
      try {
        const health = await api("/health");
        setModel(health.model);
        await refreshDocs();
        setStatus("ready");
      } catch (err) {
        setStatus(`backend unreachable — is it running on ${API_BASE}?`);
      }
    })();
  }, [refreshDocs]);

  const totalChunks = docs.reduce((s, d) => s + d.chunk_count, 0);

  const ingestFile = async (file) => {
    setStatus(`indexing ${file.name}...`);
    const form = new FormData();
    form.append("file", file);
    try {
      await api("/upload", { method: "POST", body: form });
      await refreshDocs();
      setStatus("ready");
    } catch (err) {
      setStatus(`upload failed: ${err.message}`);
    }
  };

  const handleFiles = async (fileList) => {
    for (const file of [...fileList]) {
      await ingestFile(file);
    }
  };

  const handleUpload = async (e) => {
    // Copy first: the input's FileList is live, so clearing the input below
    // would empty it before the files are read.
    const files = [...e.target.files];
    e.target.value = "";
    await handleFiles(files);
  };

  const handleDrop = async (e) => {
    e.preventDefault();
    await handleFiles(e.dataTransfer.files);
  };

  const removeDoc = async (docId) => {
    try {
      await api(`/documents/${docId}`, { method: "DELETE" });
      setActiveDocs((prev) => prev.filter((id) => id !== docId));
      await refreshDocs();
    } catch (err) {
      setStatus(`delete failed: ${err.message}`);
    }
  };

  // Empty selection means "search everything" — the backend treats a null
  // doc_ids as unfiltered.
  const toggleDoc = (docId) => {
    setActiveDocs((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  const sendMessage = async () => {
    if (!input.trim() || loading || docs.length === 0) return;
    const query = input.trim();
    setInput("");
    setMessages((prev) => [...prev, { role: "user", content: query }]);
    setLoading(true);
    setStatus("retrieving and generating...");

    try {
      const data = await api("/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          doc_ids: activeDocs.length > 0 ? activeDocs : null,
        }),
      });
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: data.answer,
          sources: data.sources,
          chunks: data.retrieved_chunks,
        },
      ]);
      setStatus("ready");
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: `Error: ${err.message}`, sources: [] },
      ]);
      setStatus("ready");
    }
    setLoading(false);
  };

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="sidebar-header">
          <span className="logo">DOCIQ</span>
          <span className="badge">RAG · v1.1</span>
        </div>

        <div
          className="upload-zone"
          onClick={() => fileInputRef.current.click()}
          onDrop={handleDrop}
          onDragOver={(e) => e.preventDefault()}
        >
          <span className="upload-icon">⬆</span>
          <p>Drop .txt, .md or .pdf files</p>
          <small>or click to upload</small>
          <input
            ref={fileInputRef}
            type="file"
            accept=".txt,.md,.pdf"
            multiple
            onChange={handleUpload}
            style={{ display: "none" }}
          />
        </div>

        <div className="doc-list">
          {docs.map((doc) => (
            <div
              key={doc.doc_id}
              className={`doc-item ${activeDocs.includes(doc.doc_id) ? "active" : ""}`}
              onClick={() => toggleDoc(doc.doc_id)}
            >
              <span className="doc-icon">📄</span>
              <span className="doc-name">{doc.name}</span>
              <span className="doc-chunks">{doc.chunk_count}</span>
              <button
                className="doc-remove"
                onClick={(e) => {
                  e.stopPropagation();
                  removeDoc(doc.doc_id);
                }}
              >
                ×
              </button>
            </div>
          ))}
        </div>

        {docs.length > 0 && (
          <div className="chunk-info">
            <span>
              {docs.length} doc{docs.length > 1 ? "s" : ""}
            </span>
            <span>{totalChunks} chunks indexed</span>
          </div>
        )}
      </aside>

      <main className="chat">
        <div className="chat-header">
          <span className="model-tag">{model}</span>
          <span className="context-tag">
            {docs.length === 0
              ? "no docs loaded"
              : activeDocs.length > 0
                ? `filtered to ${activeDocs.length} doc${activeDocs.length > 1 ? "s" : ""}`
                : `searching all ${totalChunks} chunks`}
          </span>
          <span className="status">{status}</span>
        </div>

        <div className="messages">
          {messages.length === 0 && (
            <div className="empty">
              <p>Upload a document to begin.</p>
              <p>
                Answers are grounded in your indexed content, retrieved by
                semantic similarity.
              </p>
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
                      <span key={s} className="source-chip">
                        📄 {s}
                      </span>
                    ))}
                  </div>
                )}
                {msg.chunks?.map((c, j) => (
                  <div key={j} className="chunk-preview">
                    ↳ [{c.similarity}] {c.chunk}
                  </div>
                ))}
              </div>
            </div>
          ))}
          {loading && (
            <div className="msg assistant">
              <div className="avatar">AI</div>
              <div className="bubble">
                <div className="thinking">
                  <span />
                  <span />
                  <span />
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
