import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useRef, useState, type DragEvent, type FormEvent } from "react";
import {
  api,
  atLeast,
  openDocument,
  sha256,
  uploadToStorage,
  type DocumentUpload,
  type KbDocument,
  type SearchHit,
} from "../api";
import { keys } from "../queries";
import { useCurrentWorkspace } from "./workspaces";

const POLL_MS = 2000;
const ACCEPT = ".pdf,.docx,.md,.markdown,.txt,.csv,.html,.htm";
// Statuses that change on their own (ingestion runs in the background).
const MOVING = new Set<KbDocument["status"]>(["queued", "processing"]);

type Upload = { key: string; name: string; progress: number; error: string | null };

export function DocumentsTab() {
  const workspace = useCurrentWorkspace();
  const queryClient = useQueryClient();
  const canEdit = atLeast(workspace.role, "editor");
  // Polls while any document is queued or processing, then stops.
  const documents = useQuery({
    queryKey: keys.documents(workspace.id),
    queryFn: () => api<KbDocument[]>(`/workspaces/${workspace.id}/documents`),
    refetchInterval: (query) =>
      query.state.data?.some((d) => MOVING.has(d.status)) ? POLL_MS : false,
  });
  const [uploads, setUploads] = useState<Upload[]>([]);
  const [error, setError] = useState<string | null>(null);
  const refresh = () => queryClient.invalidateQueries({ queryKey: keys.documents(workspace.id) });

  const patch = (key: string, change: Partial<Upload>) =>
    setUploads((list) => list.map((u) => (u.key === key ? { ...u, ...change } : u)));

  async function uploadOne(file: File) {
    const key = `${file.name}-${file.size}-${Date.now()}-${Math.random()}`;
    setUploads((list) => [...list, { key, name: file.name, progress: 0, error: null }]);
    try {
      await upload(workspace.id, file, (progress) => patch(key, { progress }));
      setUploads((list) => list.filter((u) => u.key !== key));
    } catch (e) {
      patch(key, { error: (e as Error).message });
    } finally {
      refresh();
    }
  }

  const addFiles = (files: FileList | null) => files && Array.from(files).forEach(uploadOne);

  async function act(action: () => Promise<unknown>) {
    setError(null);
    try {
      await action();
    } catch (e) {
      setError((e as Error).message);
    }
    refresh();
  }

  const reindex = (d: KbDocument) =>
    act(() => api(`/documents/${d.id}/reindex`, { method: "POST" }));
  const remove = (d: KbDocument) =>
    window.confirm(`Delete ${d.filename}?`) &&
    act(() => api(`/documents/${d.id}`, { method: "DELETE" }));
  const download = (d: KbDocument) => act(() => openDocument(d.id));

  return (
    <div className="tab">
      {canEdit && <DropZone onFiles={addFiles} />}
      {uploads.map((u) => (
        <div key={u.key} className="upload">
          <span>{u.name}</span>
          {u.error ? (
            <>
              <span className="error">{u.error}</span>
              <button
                className="link"
                onClick={() => setUploads((l) => l.filter((x) => x.key !== u.key))}
              >
                Dismiss
              </button>
            </>
          ) : (
            <progress value={u.progress} max={1} />
          )}
        </div>
      ))}
      {error && <p className="error">{error}</p>}
      {documents.error && <p className="error">{documents.error.message}</p>}
      {documents.data?.length === 0 && uploads.length === 0 && (
        <p className="muted">No documents yet.</p>
      )}
      {documents.data?.some((d) => d.status === "ready") && <SearchBox workspaceId={workspace.id} />}
      {documents.data && documents.data.length > 0 && (
        <table>
          <thead>
            <tr>
              <th>File</th>
              <th>Size</th>
              <th>Status</th>
              <th>Chunks</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {documents.data.map((d) => (
              <tr key={d.id}>
                <td>
                  <button className="link" onClick={() => download(d)} title="Open">
                    {d.filename}
                  </button>
                </td>
                <td className="muted">{formatSize(d.size_bytes)}</td>
                <td>
                  <StatusBadge document={d} />
                </td>
                <td className="muted">{d.status === "ready" ? d.chunk_count : ""}</td>
                <td className="actions">
                  {canEdit && (d.status === "ready" || d.status === "failed") && (
                    <button className="link" onClick={() => reindex(d)}>
                      Reindex
                    </button>
                  )}
                  {canEdit && (
                    <button className="link danger" onClick={() => remove(d)}>
                      Delete
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

// Retrieval on its own: what a chat question in this workspace would be given.
function SearchBox({ workspaceId }: { workspaceId: string }) {
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<SearchHit[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function search(event: FormEvent) {
    event.preventDefault();
    if (!query.trim()) return;
    setBusy(true);
    setError(null);
    try {
      setHits(
        await api<SearchHit[]>(`/workspaces/${workspaceId}/search`, {
          method: "POST",
          json: { query: query.trim() },
        }),
      );
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const open = (hit: SearchHit) =>
    openDocument(hit.document_id, hit.page).catch((e: Error) => setError(e.message));

  return (
    <div className="search">
      <form className="row inline-form" onSubmit={search}>
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Test a question against the documents"
        />
        <button type="submit" disabled={busy || !query.trim()}>
          {busy ? "Searching…" : "Search"}
        </button>
        {hits !== null && (
          <button type="button" className="link" onClick={() => setHits(null)}>
            Clear
          </button>
        )}
      </form>
      {error && <p className="error">{error}</p>}
      {hits?.length === 0 && <p className="muted">Nothing matched.</p>}
      {hits && hits.length > 0 && (
        <ol className="hits">
          {hits.map((hit) => (
            <li key={hit.chunk_id} className="hit">
              <div className="row">
                <button className="link" onClick={() => open(hit)}>
                  {hit.filename}
                  {hit.page ? ` p.${hit.page}${pageEnd(hit)}` : ""}
                </button>
                <span className="muted" title="Cosine similarity, or the fused rank score in hybrid search">
                  {hit.score.toFixed(3)}
                </span>
              </div>
              {hit.headings.length > 0 && <div className="muted">{hit.headings.join(" › ")}</div>}
              <p>{hit.content}</p>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

const pageEnd = (hit: SearchHit) =>
  hit.page_end && hit.page_end !== hit.page ? `-${hit.page_end}` : "";

// Direct upload: register the file, POST it to storage with the signed policy, then confirm.
// Without crypto.subtle (plain http:// off localhost), it goes through the API instead.
async function upload(workspaceId: string, file: File, onProgress: (p: number) => void) {
  const hash = await sha256(file);
  if (hash === null) {
    const formData = new FormData();
    formData.append("file", file);
    await api(`/workspaces/${workspaceId}/documents/upload`, { method: "POST", formData });
    return;
  }
  const { document, upload: target } = await api<DocumentUpload>(
    `/workspaces/${workspaceId}/documents`,
    {
      method: "POST",
      json: { filename: file.name, size_bytes: file.size, content_type: file.type, sha256: hash },
    },
  );
  await uploadToStorage(target, file, onProgress);
  await api(`/documents/${document.id}/complete`, { method: "POST" });
}

function DropZone({ onFiles }: { onFiles: (files: FileList | null) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const drop = (event: DragEvent) => {
    event.preventDefault();
    setOver(false);
    onFiles(event.dataTransfer.files);
  };
  return (
    <div
      className={over ? "dropzone over" : "dropzone"}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={drop}
      onClick={() => input.current?.click()}
    >
      Drop files here, or click to choose
      <span className="muted">PDF, Word, Markdown, text, CSV or HTML</span>
      <input
        ref={input}
        type="file"
        accept={ACCEPT}
        multiple
        hidden
        onChange={(e) => {
          onFiles(e.target.files);
          e.target.value = "";
        }}
      />
    </div>
  );
}

function StatusBadge({ document: d }: { document: KbDocument }) {
  if (d.status === "failed") {
    return (
      <span className="badge failed" title={d.error ?? undefined}>
        failed{d.error ? `: ${d.error}` : ""}
      </span>
    );
  }
  if (d.status === "processing" && d.progress) {
    const { stage, done, total } = d.progress;
    const count = total > 0 ? ` ${done}/${total}` : "";
    return <span className="badge processing">{`${stage}${count}`}</span>;
  }
  const label = d.status === "pending_upload" ? "upload incomplete" : d.status;
  return <span className={`badge ${d.status}`}>{label}</span>;
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}
