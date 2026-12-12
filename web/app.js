const I18N = {
  vi: {
    title: "Hỏi đáp tài liệu PDF",
    subtitle: "Truy xuất ngữ cảnh chính xác và trả lời có trích dẫn nguồn từ bộ sưu tập PDF.",
    configTitle: "Cấu hình truy xuất",
    rerankerLabel: "Bộ xếp hạng lại (Reranker)",
    rerankerDesc: "Chấm điểm lại top-20 bằng Cross-Encoder trước khi chọn ngữ cảnh.",
    topKLabel: "Số đoạn trích xuất (Top-k)",
    kbTitle: "Kho tài liệu PDF",
    kbSummary: (docs, chunks) => `${docs} tài liệu · ${chunks} đoạn văn đã lập chỉ mục`,
    docListSummary: (docs) => `Danh sách tài liệu (${docs})`,
    uploadTrigger: "Chọn hoặc kéo thả file PDF",
    indexBtn: "Lập chỉ mục tài liệu",
    indexingBtn: "Đang lập chỉ mục...",
    clearChat: "Xóa lịch sử trò chuyện",
    statusLoading: "Đang nạp mô hình...",
    statusReady: "Sẵn sàng",
    statusError: "Lỗi nạp mô hình",
    modeMain: "Có Reranker",
    modeBase: "Cơ sở (Không Reranker)",
    samplesHeading: "Câu hỏi gợi ý",
    placeholder: "Nhập câu hỏi về nội dung tài liệu PDF...",
    hint: "Nhấn Enter để gửi · Shift + Enter để xuống dòng",
    thinking: (mode, sec) => `Đang truy xuất và tạo câu trả lời (${mode}) · ${sec.toFixed(1)}s`,
    timeCaption: (elapsed, mode) => `${elapsed.toFixed(2)} giây · ${mode}`,
    sourcesSummary: (count) => `Nguồn trích dẫn (${count} đoạn văn)`,
    pageLabel: "Trang",
    rerankLabel: "Rerank",
    cosineLabel: "Cosine",
    uploadSuccess: (chunks, files) => `Đã thêm ${chunks} đoạn văn từ ${files} tài liệu PDF.`,
    uploadEmpty: "Không trích xuất được văn bản từ file PDF vừa chọn.",
    onlyPdfError: "Chỉ hỗ trợ định dạng file .pdf.",
    genericError: "Có lỗi xảy ra khi xử lý yêu cầu.",
    toggleSidebarAria: "Ẩn hoặc hiện thanh bên",
    closeSidebarAria: "Đóng thanh bên",
    themeAria: "Đổi giao diện sáng / tối",
    sendAria: "Gửi câu hỏi",
  },
  en: {
    title: "PDF document chat",
    subtitle: "Retrieve relevant context and answer with verifiable citations from your PDF collection.",
    configTitle: "Retrieval settings",
    rerankerLabel: "Cross-Encoder reranker",
    rerankerDesc: "Re-score the top 20 candidates before selecting passages for the LLM.",
    topKLabel: "Retrieved passages (Top-k)",
    kbTitle: "PDF knowledge base",
    kbSummary: (docs, chunks) => `${docs} documents · ${chunks} indexed passages`,
    docListSummary: (docs) => `Indexed documents (${docs})`,
    uploadTrigger: "Select or drop PDF files",
    indexBtn: "Index uploaded PDFs",
    indexingBtn: "Indexing PDFs...",
    clearChat: "Clear chat history",
    statusLoading: "Loading models...",
    statusReady: "Ready",
    statusError: "Model load failed",
    modeMain: "With Reranker",
    modeBase: "Baseline (No Reranker)",
    samplesHeading: "Sample questions",
    placeholder: "Ask a question about your PDF documents...",
    hint: "Press Enter to send · Shift + Enter for new line",
    thinking: (mode, sec) => `Retrieving context and generating answer (${mode}) · ${sec.toFixed(1)}s`,
    timeCaption: (elapsed, mode) => `${elapsed.toFixed(2)}s · ${mode}`,
    sourcesSummary: (count) => `Cited sources (${count} passages)`,
    pageLabel: "Page",
    rerankLabel: "Rerank",
    cosineLabel: "Cosine",
    uploadSuccess: (chunks, files) => `Added ${chunks} passages from ${files} PDF file(s).`,
    uploadEmpty: "No extractable text was found in the uploaded PDF file(s).",
    onlyPdfError: "Only .pdf files are supported.",
    genericError: "An error occurred while processing your request.",
    toggleSidebarAria: "Toggle sidebar",
    closeSidebarAria: "Close sidebar",
    themeAria: "Toggle light or dark theme",
    sendAria: "Send question",
  },
};

const state = {
  lang: localStorage.getItem("rag_lang") === "en" ? "en" : "vi",
  theme: localStorage.getItem("rag_theme") === "dark" ? "dark" : "light",
  useReranker: true,
  topK: 3,
  ready: false,
  loadingModels: true,
  modelError: null,
  isBusy: false,
  isIndexing: false,
  docCount: 0,
  chunkCount: 0,
  documents: [],
  samples: [],
  messages: [],
  selectedFiles: [],
};

const el = {
  appShell: document.getElementById("appShell"),
  sidebarBackdrop: document.getElementById("sidebarBackdrop"),
  toggleSidebarBtn: document.getElementById("toggleSidebarBtn"),
  closeSidebarBtn: document.getElementById("closeSidebarBtn"),
  langViBtn: document.getElementById("langViBtn"),
  langEnBtn: document.getElementById("langEnBtn"),
  themeToggleBtn: document.getElementById("themeToggleBtn"),
  configTitle: document.getElementById("configTitle"),
  rerankerLabel: document.getElementById("rerankerLabel"),
  rerankerDesc: document.getElementById("rerankerDesc"),
  rerankerToggle: document.getElementById("rerankerToggle"),
  topKLabel: document.getElementById("topKLabel"),
  topKValue: document.getElementById("topKValue"),
  topKSlider: document.getElementById("topKSlider"),
  kbTitle: document.getElementById("kbTitle"),
  kbCountPill: document.getElementById("kbCountPill"),
  kbSummaryText: document.getElementById("kbSummaryText"),
  docListSummary: document.getElementById("docListSummary"),
  docList: document.getElementById("docList"),
  uploadZone: document.getElementById("uploadZone"),
  pdfFileInput: document.getElementById("pdfFileInput"),
  uploadTriggerBtn: document.getElementById("uploadTriggerBtn"),
  uploadTriggerText: document.getElementById("uploadTriggerText"),
  selectedFilesBox: document.getElementById("selectedFilesBox"),
  indexBtn: document.getElementById("indexBtn"),
  indexBtnText: document.getElementById("indexBtnText"),
  clearChatBtn: document.getElementById("clearChatBtn"),
  clearChatText: document.getElementById("clearChatText"),
  topbarTitle: document.getElementById("topbarTitle"),
  modelStatusPill: document.getElementById("modelStatusPill"),
  modelStatusText: document.getElementById("modelStatusText"),
  modeBadge: document.getElementById("modeBadge"),
  chatScroll: document.getElementById("chatScroll"),
  welcomeState: document.getElementById("welcomeState"),
  welcomeTitle: document.getElementById("welcomeTitle"),
  welcomeSubtitle: document.getElementById("welcomeSubtitle"),
  samplesSection: document.getElementById("samplesSection"),
  samplesHeading: document.getElementById("samplesHeading"),
  samplesGrid: document.getElementById("samplesGrid"),
  messagesList: document.getElementById("messagesList"),
  chatForm: document.getElementById("chatForm"),
  chatInput: document.getElementById("chatInput"),
  sendBtn: document.getElementById("sendBtn"),
  composerHint: document.getElementById("composerHint"),
  toastContainer: document.getElementById("toastContainer"),
};

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatInlineMarkdown(escapedLine) {
  return escapedLine
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*]+)\*/g, "<em>$1</em>");
}

function renderSafeMarkdown(rawText) {
  const escaped = escapeHtml(rawText.trim());
  if (!escaped) return "<p></p>";

  const lines = escaped.split(/\r?\n/);
  const blocks = [];
  let listType = null;
  let listItems = [];
  let paraLines = [];
  let inCodeBlock = false;
  let codeLines = [];

  const flushParagraph = () => {
    if (paraLines.length > 0) {
      blocks.push(`<p>${paraLines.map(formatInlineMarkdown).join("<br>")}</p>`);
      paraLines = [];
    }
  };

  const flushList = () => {
    if (listItems.length > 0 && listType) {
      blocks.push(`<${listType}>${listItems.join("")}</${listType}>`);
      listItems = [];
      listType = null;
    }
  };

  const flushCode = () => {
    if (codeLines.length > 0) {
      blocks.push(`<pre><code>${codeLines.join("\n")}</code></pre>`);
      codeLines = [];
    }
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed.startsWith("```")) {
      flushParagraph();
      flushList();
      if (inCodeBlock) {
        flushCode();
        inCodeBlock = false;
      } else {
        inCodeBlock = true;
      }
      continue;
    }

    if (inCodeBlock) {
      codeLines.push(line);
      continue;
    }

    const ulMatch = trimmed.match(/^[-*]\s+(.+)$/);
    const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);

    if (!trimmed) {
      flushParagraph();
      flushList();
    } else if (ulMatch) {
      flushParagraph();
      if (listType !== "ul") {
        flushList();
        listType = "ul";
      }
      listItems.push(`<li>${formatInlineMarkdown(ulMatch[1])}</li>`);
    } else if (olMatch) {
      flushParagraph();
      if (listType !== "ol") {
        flushList();
        listType = "ol";
      }
      listItems.push(`<li>${formatInlineMarkdown(olMatch[1])}</li>`);
    } else {
      flushList();
      paraLines.push(trimmed);
    }
  }

  flushParagraph();
  flushList();
  flushCode();
  return blocks.join("");
}

function showToast(message, variant = "success") {
  const toast = document.createElement("div");
  toast.className = `toast is-${variant}`;
  toast.textContent = message;
  el.toastContainer.appendChild(toast);
  setTimeout(() => {
    toast.remove();
  }, 4200);
}

function applyTheme() {
  document.documentElement.setAttribute("data-theme", state.theme);
  localStorage.setItem("rag_theme", state.theme);
}

function applyTexts() {
  const t = I18N[state.lang];
  document.documentElement.lang = state.lang;

  el.langViBtn.classList.toggle("active", state.lang === "vi");
  el.langEnBtn.classList.toggle("active", state.lang === "en");

  el.configTitle.textContent = t.configTitle;
  el.rerankerLabel.textContent = t.rerankerLabel;
  el.rerankerDesc.textContent = t.rerankerDesc;
  el.topKLabel.textContent = t.topKLabel;
  el.kbTitle.textContent = t.kbTitle;
  el.uploadTriggerText.textContent = t.uploadTrigger;
  el.indexBtnText.textContent = state.isIndexing ? t.indexingBtn : t.indexBtn;
  el.clearChatText.textContent = t.clearChat;
  el.topbarTitle.textContent = t.title;
  el.welcomeTitle.textContent = t.title;
  el.welcomeSubtitle.textContent = t.subtitle;
  el.samplesHeading.textContent = t.samplesHeading;
  el.chatInput.placeholder = t.placeholder;
  el.chatInput.setAttribute("aria-label", t.placeholder);
  el.composerHint.textContent = t.hint;
  el.toggleSidebarBtn.setAttribute("aria-label", t.toggleSidebarAria);
  el.toggleSidebarBtn.setAttribute("title", t.toggleSidebarAria);
  el.closeSidebarBtn.setAttribute("aria-label", t.closeSidebarAria);
  el.themeToggleBtn.setAttribute("aria-label", t.themeAria);
  el.themeToggleBtn.setAttribute("title", t.themeAria);
  el.sendBtn.setAttribute("aria-label", t.sendAria);

  el.modeBadge.textContent = state.useReranker ? t.modeMain : t.modeBase;
  renderModelStatus();
  renderKnowledgeBase();
  renderMessages();
}

function renderModelStatus() {
  const t = I18N[state.lang];
  el.modelStatusPill.classList.remove("is-loading", "is-ready", "is-error");
  if (state.modelError) {
    el.modelStatusPill.classList.add("is-error");
    el.modelStatusText.textContent = t.statusError;
  } else if (state.ready) {
    el.modelStatusPill.classList.add("is-ready");
    el.modelStatusText.textContent = t.statusReady;
  } else {
    el.modelStatusPill.classList.add("is-loading");
    el.modelStatusText.textContent = t.statusLoading;
  }
}

function renderKnowledgeBase() {
  const t = I18N[state.lang];
  el.kbCountPill.textContent = `${state.docCount} · ${state.chunkCount}`;
  el.kbSummaryText.textContent = t.kbSummary(state.docCount, state.chunkCount);
  el.docListSummary.textContent = t.docListSummary(state.docCount);

  el.docList.innerHTML = "";
  for (const doc of state.documents) {
    const li = document.createElement("li");
    if (doc.has_pdf) {
      const a = document.createElement("a");
      a.href = `/pdfs/${encodeURIComponent(doc.name)}`;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = doc.name;
      li.appendChild(a);
    } else {
      li.textContent = doc.name;
    }
    el.docList.appendChild(li);
  }
}

function renderSamples() {
  el.samplesGrid.innerHTML = "";
  if (!state.samples || state.samples.length === 0) {
    el.samplesSection.hidden = true;
    return;
  }
  el.samplesSection.hidden = false;

  for (const item of state.samples) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-card";

    const qSpan = document.createElement("span");
    qSpan.className = "sample-q";
    qSpan.textContent = item.label;

    const fileSpan = document.createElement("span");
    fileSpan.className = "sample-file";
    fileSpan.textContent = item.pdf_file;

    btn.appendChild(qSpan);
    btn.appendChild(fileSpan);
    btn.addEventListener("click", () => {
      submitQuestion(item.question);
    });
    el.samplesGrid.appendChild(btn);
  }
}

function buildSourceCard(chunk, idx) {
  const t = I18N[state.lang];
  const card = document.createElement("div");
  card.className = "source-card";

  const header = document.createElement("div");
  header.className = "source-header";

  const meta = document.createElement("div");
  meta.className = "source-meta";

  const idxEl = document.createElement("span");
  idxEl.className = "source-idx";
  idxEl.textContent = `[${idx}]`;
  meta.appendChild(idxEl);

  if (chunk.has_pdf) {
    const link = document.createElement("a");
    link.className = "source-file";
    link.href = `/pdfs/${encodeURIComponent(chunk.source)}`;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = chunk.source;
    meta.appendChild(link);
  } else {
    const fileEl = document.createElement("span");
    fileEl.className = "source-file";
    fileEl.textContent = chunk.source;
    meta.appendChild(fileEl);
  }

  const pageEl = document.createElement("span");
  pageEl.textContent = `· ${t.pageLabel} ${chunk.page}`;
  meta.appendChild(pageEl);

  const scoreBadge = document.createElement("span");
  if (typeof chunk.rerank_score === "number") {
    scoreBadge.className = "score-badge is-rerank";
    scoreBadge.textContent = `${t.rerankLabel}: ${chunk.rerank_score.toFixed(3)}`;
  } else if (typeof chunk.retrieval_score === "number") {
    scoreBadge.className = "score-badge";
    scoreBadge.textContent = `${t.cosineLabel}: ${chunk.retrieval_score.toFixed(3)}`;
  }

  header.appendChild(meta);
  if (scoreBadge.textContent) header.appendChild(scoreBadge);

  const textEl = document.createElement("p");
  textEl.className = "source-text";
  textEl.textContent = chunk.text;

  card.appendChild(header);
  card.appendChild(textEl);
  return card;
}

function createAssistantAvatar() {
  const avatar = document.createElement("div");
  avatar.className = "msg-avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.innerHTML = `
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
      <path d="M12 8V4H8" />
      <rect width="16" height="12" x="4" y="8" rx="2" />
      <path d="M2 14h2" />
      <path d="M20 14h2" />
      <path d="M15 13v2" />
      <path d="M9 13v2" />
    </svg>
  `;
  return avatar;
}

function renderMessages() {
  const t = I18N[state.lang];
  el.welcomeState.hidden = state.messages.length > 0;
  el.clearChatBtn.disabled = state.messages.length === 0 || state.isBusy;
  el.messagesList.innerHTML = "";

  for (const msg of state.messages) {
    const row = document.createElement("div");
    row.className = `msg-row ${msg.role === "user" ? "msg-user" : "msg-assistant"}`;

    if (msg.role === "user") {
      const bubble = document.createElement("div");
      bubble.className = "user-bubble";
      bubble.textContent = msg.content;
      row.appendChild(bubble);
    } else {
      row.appendChild(createAssistantAvatar());
      const body = document.createElement("div");
      body.className = "assistant-body";

      if (msg.pending) {
        const thinking = document.createElement("div");
        thinking.className = "thinking-row";
        thinking.innerHTML = `<div class="typing-dots"><span></span><span></span><span></span></div>`;
        const label = document.createElement("span");
        label.id = "thinkingTimerText";
        const modeText = msg.useReranker ? t.modeMain : t.modeBase;
        label.textContent = t.thinking(modeText, msg.liveElapsed || 0);
        thinking.appendChild(label);
        body.appendChild(thinking);
      } else if (msg.error) {
        const err = document.createElement("div");
        err.className = "assistant-content";
        err.textContent = msg.content;
        body.appendChild(err);
      } else {
        const content = document.createElement("div");
        content.className = "assistant-content";
        content.innerHTML = renderSafeMarkdown(msg.content);
        body.appendChild(content);

        if (typeof msg.elapsed === "number") {
          const meta = document.createElement("div");
          meta.className = "assistant-meta";
          const modeText = msg.useReranker ? t.modeMain : t.modeBase;
          meta.textContent = t.timeCaption(msg.elapsed, modeText);
          body.appendChild(meta);
        }

        if (Array.isArray(msg.chunks) && msg.chunks.length > 0) {
          const details = document.createElement("details");
          details.className = "sources-details";
          details.open = Boolean(msg.sourcesOpen);
          details.addEventListener("toggle", () => {
            msg.sourcesOpen = details.open;
          });

          const summary = document.createElement("summary");
          summary.className = "sources-summary";
          summary.textContent = t.sourcesSummary(msg.chunks.length);
          details.appendChild(summary);

          const list = document.createElement("div");
          list.className = "sources-list";
          msg.chunks.forEach((chunk, i) => {
            list.appendChild(buildSourceCard(chunk, i + 1));
          });
          details.appendChild(list);
          body.appendChild(details);
        }
      }

      row.appendChild(body);
    }

    el.messagesList.appendChild(row);
  }
}

function scrollChatToBottom() {
  el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
}

function updateComposerState() {
  const hasText = el.chatInput.value.trim().length > 0;
  el.sendBtn.disabled = !hasText || state.isBusy;
  el.chatInput.disabled = state.isBusy;
}

function resizeTextarea() {
  el.chatInput.style.height = "auto";
  el.chatInput.style.height = `${Math.min(el.chatInput.scrollHeight, 160)}px`;
}

async function fetchStatus() {
  try {
    const resp = await fetch("/api/status");
    if (!resp.ok) return;
    const data = await resp.json();

    state.ready = Boolean(data.ready);
    state.loadingModels = Boolean(data.loading);
    state.modelError = data.error || null;
    state.docCount = data.doc_count || 0;
    state.chunkCount = data.chunk_count || 0;
    state.documents = data.documents || [];
    if (Array.isArray(data.samples) && state.samples.length === 0) {
      state.samples = data.samples;
      renderSamples();
    }

    renderModelStatus();
    renderKnowledgeBase();

    if (!state.ready && !state.modelError) {
      setTimeout(fetchStatus, 1800);
    }
  } catch {
    setTimeout(fetchStatus, 2500);
  }
}

async function parseResponsePayload(resp, fallbackMessage) {
  const raw = await resp.text();
  try {
    return JSON.parse(raw);
  } catch {
    return { error: raw || fallbackMessage };
  }
}

async function submitQuestion(rawQuestion) {
  const question = rawQuestion.trim();
  if (!question || state.isBusy) return;

  const t = I18N[state.lang];
  const useReranker = state.useReranker;
  const topK = state.topK;

  state.isBusy = true;
  el.chatInput.value = "";
  resizeTextarea();
  updateComposerState();

  state.messages.push({ role: "user", content: question });
  const pendingMsg = {
    role: "assistant",
    pending: true,
    useReranker,
    liveElapsed: 0,
  };
  state.messages.push(pendingMsg);
  renderMessages();
  scrollChatToBottom();

  const startMs = performance.now();
  const timerId = setInterval(() => {
    const sec = (performance.now() - startMs) / 1000;
    pendingMsg.liveElapsed = sec;
    const timerNode = document.getElementById("thinkingTimerText");
    if (timerNode) {
      const currentT = I18N[state.lang];
      const modeText = useReranker ? currentT.modeMain : currentT.modeBase;
      timerNode.textContent = currentT.thinking(modeText, sec);
    }
  }, 100);

  try {
    const resp = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        top_k: topK,
        use_reranker: useReranker,
        lang: state.lang,
      }),
    });
    const data = await parseResponsePayload(resp, t.genericError);
    if (!resp.ok) {
      throw new Error(data.error || t.genericError);
    }

    Object.assign(pendingMsg, {
      pending: false,
      content: data.answer,
      chunks: data.chunks || [],
      elapsed: data.elapsed,
      useReranker: Boolean(data.use_reranker),
    });
    state.ready = true;
    renderModelStatus();
  } catch (err) {
    Object.assign(pendingMsg, {
      pending: false,
      error: true,
      content: err.message || I18N[state.lang].genericError,
    });
  } finally {
    clearInterval(timerId);
    state.isBusy = false;
    updateComposerState();
    renderMessages();
    scrollChatToBottom();
    el.chatInput.focus();
  }
}

function updateSelectedFiles(fileList) {
  const t = I18N[state.lang];
  const valid = [];
  for (const f of fileList) {
    if (f.name.toLowerCase().endsWith(".pdf")) {
      valid.push(f);
    } else {
      showToast(t.onlyPdfError, "warning");
    }
  }
  state.selectedFiles = valid;

  if (valid.length === 0) {
    el.selectedFilesBox.hidden = true;
    el.selectedFilesBox.innerHTML = "";
    el.indexBtn.hidden = true;
    return;
  }

  el.selectedFilesBox.hidden = false;
  el.selectedFilesBox.innerHTML = "";
  for (const f of valid) {
    const line = document.createElement("div");
    line.textContent = `• ${f.name}`;
    el.selectedFilesBox.appendChild(line);
  }
  el.indexBtn.hidden = false;
}

async function uploadSelectedFiles() {
  if (state.selectedFiles.length === 0) return;
  const t = I18N[state.lang];
  const formData = new FormData();
  for (const file of state.selectedFiles) {
    formData.append("files", file);
  }

  state.isIndexing = true;
  el.indexBtn.disabled = true;
  el.indexBtnText.textContent = t.indexingBtn;

  try {
    const resp = await fetch("/api/upload", {
      method: "POST",
      body: formData,
    });
    const data = await parseResponsePayload(resp, t.genericError);
    if (!resp.ok) {
      throw new Error(data.error || t.genericError);
    }

    state.docCount = data.doc_count ?? state.docCount;
    state.chunkCount = data.chunk_count ?? state.chunkCount;
    state.documents = data.documents || state.documents;
    state.ready = true;
    renderModelStatus();
    renderKnowledgeBase();

    if (data.added_chunks > 0) {
      showToast(t.uploadSuccess(data.added_chunks, data.file_count), "success");
    } else {
      showToast(t.uploadEmpty, "warning");
    }
    state.selectedFiles = [];
    el.pdfFileInput.value = "";
    updateSelectedFiles([]);
  } catch (err) {
    showToast(err.message || t.genericError, "error");
  } finally {
    state.isIndexing = false;
    el.indexBtn.disabled = false;
    el.indexBtnText.textContent = I18N[state.lang].indexBtn;
  }
}

function toggleSidebar() {
  if (window.innerWidth <= 900) {
    el.appShell.classList.toggle("sidebar-open-mobile");
  } else {
    el.appShell.classList.toggle("sidebar-collapsed");
  }
}

function closeMobileSidebar() {
  el.appShell.classList.remove("sidebar-open-mobile");
}

function bindEvents() {
  el.toggleSidebarBtn.addEventListener("click", toggleSidebar);
  el.closeSidebarBtn.addEventListener("click", closeMobileSidebar);
  el.sidebarBackdrop.addEventListener("click", closeMobileSidebar);

  el.langViBtn.addEventListener("click", () => {
    state.lang = "vi";
    localStorage.setItem("rag_lang", "vi");
    applyTexts();
  });

  el.langEnBtn.addEventListener("click", () => {
    state.lang = "en";
    localStorage.setItem("rag_lang", "en");
    applyTexts();
  });

  el.themeToggleBtn.addEventListener("click", () => {
    state.theme = state.theme === "light" ? "dark" : "light";
    applyTheme();
  });

  el.rerankerToggle.addEventListener("change", () => {
    state.useReranker = el.rerankerToggle.checked;
    el.modeBadge.textContent = state.useReranker
      ? I18N[state.lang].modeMain
      : I18N[state.lang].modeBase;
  });

  el.topKSlider.addEventListener("input", () => {
    state.topK = Number(el.topKSlider.value);
    el.topKValue.textContent = String(state.topK);
  });

  el.uploadTriggerBtn.addEventListener("click", () => el.pdfFileInput.click());
  el.pdfFileInput.addEventListener("change", (e) => {
    updateSelectedFiles(Array.from(e.target.files || []));
  });

  el.uploadZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    el.uploadZone.classList.add("is-dragover");
  });
  el.uploadZone.addEventListener("dragleave", () => {
    el.uploadZone.classList.remove("is-dragover");
  });
  el.uploadZone.addEventListener("drop", (e) => {
    e.preventDefault();
    el.uploadZone.classList.remove("is-dragover");
    if (e.dataTransfer?.files?.length) {
      updateSelectedFiles(Array.from(e.dataTransfer.files));
    }
  });

  el.indexBtn.addEventListener("click", uploadSelectedFiles);

  el.clearChatBtn.addEventListener("click", () => {
    if (state.isBusy) return;
    state.messages = [];
    renderMessages();
  });

  el.chatInput.addEventListener("input", () => {
    resizeTextarea();
    updateComposerState();
  });

  el.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!el.sendBtn.disabled) {
        submitQuestion(el.chatInput.value);
      }
    }
  });

  el.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitQuestion(el.chatInput.value);
  });
}

applyTheme();
applyTexts();
bindEvents();
updateComposerState();
fetchStatus();
