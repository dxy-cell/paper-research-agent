const BASE_URL = "/api";

async function parseError(res, fallback) {
  let msg = fallback;
  try {
    const err = await res.json();
    msg = err.detail || err.message || msg;
  } catch {
    // ignore non-json responses
  }
  return new Error(msg);
}

export async function fetchPapers(category = null) {
  const params = new URLSearchParams();
  if (category && category !== "__all__") {
    params.set("category", category);
  }
  const qs = params.toString();
  const res = await fetch(`${BASE_URL}/papers${qs ? `?${qs}` : ""}`);
  if (!res.ok) throw await parseError(res, "获取论文列表失败");
  return res.json();
}

export async function uploadPaper({
  file,
  title = "",
  authors = "",
  year = "",
  venue = "",
  categories = "",
  overwrite = false,
}) {
  const formData = new FormData();
  formData.append("file", file);
  if (title) formData.append("title", title);
  if (authors) formData.append("authors", authors);
  if (year) formData.append("year", year);
  if (venue) formData.append("venue", venue);
  if (categories) formData.append("categories", categories);
  formData.append("overwrite", overwrite ? "true" : "false");

  const res = await fetch(`${BASE_URL}/papers/upload`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw await parseError(res, "上传论文失败");
  return res.json();
}

export async function deletePaper(paperId, deleteFile = false) {
  const res = await fetch(
    `${BASE_URL}/papers/${encodeURIComponent(paperId)}?delete_file=${deleteFile}`,
    { method: "DELETE" }
  );
  if (!res.ok) throw await parseError(res, "删除论文失败");
  return res.json();
}

export function getPdfUrl(sourceFile, page = null) {
  if (!sourceFile) return "";
  const base = `${BASE_URL}/pdfs/${encodeURIComponent(sourceFile)}`;
  return page ? `${base}#page=${page}` : base;
}

export async function fetchCategories() {
  const res = await fetch(`${BASE_URL}/categories`);
  if (!res.ok) throw await parseError(res, "获取研究方向失败");
  return res.json();
}

export async function createCategory(name) {
  const res = await fetch(`${BASE_URL}/categories`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  if (!res.ok) throw await parseError(res, "创建研究方向失败");
  return res.json();
}

export async function renameCategory(oldName, newName) {
  const res = await fetch(`${BASE_URL}/categories/${encodeURIComponent(oldName)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ new_name: newName }),
  });
  if (!res.ok) throw await parseError(res, "重命名研究方向失败");
  return res.json();
}

export async function deleteCategory(name) {
  const res = await fetch(`${BASE_URL}/categories/${encodeURIComponent(name)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw await parseError(res, "删除研究方向失败");
  return res.json();
}

export async function updatePaperCategories(paperId, categories, append = false) {
  const res = await fetch(`${BASE_URL}/papers/${encodeURIComponent(paperId)}/categories`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ categories, append }),
  });
  if (!res.ok) throw await parseError(res, "更新论文方向标签失败");
  return res.json();
}

export async function autoClassifyAll(overwrite = false) {
  const res = await fetch(`${BASE_URL}/categories/auto-classify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ overwrite }),
  });
  if (!res.ok) throw await parseError(res, "AI 自动归类失败");
  return res.json();
}

export async function chatWithPapers({
  question,
  top_k = 12,
  paper_ids = null,
  categories = null,
  scope_label = null,
}) {
  const res = await fetch(`${BASE_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, top_k, paper_ids, categories, scope_label }),
  });
  if (!res.ok) throw await parseError(res, "问答请求失败");
  return res.json();
}

export async function fetchResearchHistory(limit = 50) {
  const res = await fetch(`${BASE_URL}/history/research?limit=${limit}`);
  if (!res.ok) throw await parseError(res, "获取调研历史失败");
  return res.json();
}

export async function fetchResearchRecord(recordId) {
  const res = await fetch(`${BASE_URL}/history/research/${encodeURIComponent(recordId)}`);
  if (!res.ok) throw await parseError(res, "加载历史调研详情失败");
  return res.json();
}

export async function deleteResearchRecord(recordId) {
  const res = await fetch(`${BASE_URL}/history/research/${encodeURIComponent(recordId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw await parseError(res, "删除调研历史失败");
  return res.json();
}

export async function fetchChatHistory(limit = 100) {
  const res = await fetch(`${BASE_URL}/history/chat?limit=${limit}`);
  if (!res.ok) throw await parseError(res, "获取问答历史失败");
  return res.json();
}

export async function deleteChatRecord(recordId) {
  const res = await fetch(`${BASE_URL}/history/chat/${encodeURIComponent(recordId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw await parseError(res, "删除问答记录失败");
  return res.json();
}

export async function clearChatHistory() {
  const res = await fetch(`${BASE_URL}/history/chat`, {
    method: "DELETE",
  });
  if (!res.ok) throw await parseError(res, "清空问答历史失败");
  return res.json();
}

export async function fetchZoteroStatus() {
  const res = await fetch(`${BASE_URL}/zotero/status`);
  if (!res.ok) throw await parseError(res, "检测 Zotero 连接失败");
  return res.json();
}

export async function saveToZotero({
  paper_ids = null,
  papers = null,
  target_collection_id = null,
  extra_tags = null,
}) {
  const res = await fetch(`${BASE_URL}/zotero/save`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      paper_ids,
      papers,
      target_collection_id,
      extra_tags,
    }),
  });
  if (!res.ok) throw await parseError(res, "保存到 Zotero 失败");
  return res.json();
}

export async function exportBibtex({ paper_ids = null, category = null } = {}) {
  const res = await fetch(`${BASE_URL}/zotero/export-bibtex`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paper_ids, category }),
  });
  if (!res.ok) throw await parseError(res, "导出 BibTeX 失败");
  return res.json();
}

export async function runResearchStream(payload, handlers = {}) {
  const res = await fetch(`${BASE_URL}/research/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw await parseError(res, "启动文献调研失败");

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split("\n");
    buffer = lines.pop() || "";

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed.startsWith("data:")) continue;
      const jsonStr = trimmed.slice(5).trim();
      if (!jsonStr) continue;
      try {
        const evt = JSON.parse(jsonStr);
        if (evt.type === "start") {
          handlers.onStart?.(evt);
        } else if (evt.type === "step") {
          handlers.onStep?.(evt);
        } else if (evt.type === "done") {
          handlers.onDone?.(evt.result);
        } else if (evt.type === "error") {
          handlers.onError?.(new Error(evt.message || "Agent 执行失败"));
        }
      } catch {
        // ignore malformed SSE chunk
      }
    }
  }
}
