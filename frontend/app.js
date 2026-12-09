/* ==========================================================================
   Multi-Agent Research Assistant — Frontend Application
   Preserves existing FastAPI endpoints, SSE streaming, and HITL flows.
   ========================================================================== */

(() => {
  'use strict';

  const API_BASE =
    window.location.protocol === 'file:' ? 'http://localhost:8000' : window.location.origin;

  const STORAGE_KEYS = {
    theme: 'mra_theme',
    titles: 'mra_session_titles',
    deleted: 'mra_deleted_sessions',
    depths: 'mra_session_depths',
  };

  const DEPTH_OPTIONS = [
    { value: 1, label: 'Quick', tooltip: 'Quick: 1 pass (0 extra iterations)' },
    { value: 3, label: 'Standard', tooltip: 'Standard: up to 3 passes (2 extra iterations)' },
    { value: 5, label: 'Deep', tooltip: 'Deep: up to 5 passes (4 extra iterations)' },
    { value: 7, label: 'Exhaustive', tooltip: 'Exhaustive: up to 7 passes (6 extra iterations)' },
  ];

  const DEPTH_LABELS = {
    1: 'Quick',
    3: 'Standard',
    5: 'Deep',
    7: 'Exhaustive',
  };

  const PIPELINE_STEPS = [
    { id: 'planner', domId: 'agentPlanner', label: 'Planner', icon: 'list-checks' },
    { id: 'searcher', domId: 'agentSearcher', label: 'Searcher', icon: 'search' },
    { id: 'analyzer', domId: 'agentAnalyzer', label: 'Analyzer', icon: 'flask' },
    { id: 'writer', domId: 'agentWriter', label: 'Writer', icon: 'pen-line' },
    { id: 'critic', domId: 'agentCritic', label: 'Critic', icon: 'scale' },
  ];

  const STAGE_MAP = {
    planner: 'Planning',
    supervisor: 'Planning',
    source_selector: 'Planning',
    'source router': 'Planning',
    searcher: 'Retrieval',
    web_searcher: 'Retrieval',
    extractor: 'Retrieval',
    content_reader: 'Retrieval',
    arxiv_retriever: 'Retrieval',
    'arxiv retriever': 'Retrieval',
    edgar_retriever: 'Retrieval',
    'sec edgar retriever': 'Retrieval',
    evidence_guard: 'Retrieval',
    'evidence guard': 'Retrieval',
    analyzer: 'Analysis',
    analyst: 'Analysis',
    gap_checker: 'Analysis',
    'gap checker': 'Analysis',
    writer: 'Synthesis',
    critic: 'Review',
    reviewer: 'Review',
    human_review: 'Review',
    you: 'Review',
    system: 'System',
    error: 'System',
  };

  const AGENT_ICON_MAP = {
    planner: 'list-checks',
    'source router': 'git-branch',
    searcher: 'search',
    extractor: 'file-text',
    'arxiv retriever': 'file-text',
    'sec edgar retriever': 'file-text',
    'evidence guard': 'alert-circle',
    analyzer: 'flask',
    'gap checker': 'search',
    writer: 'pen-line',
    critic: 'scale',
    reviewer: 'users',
    you: 'user',
    system: 'settings',
    error: 'alert-circle',
  };

  // ── State ────────────────────────────────────────────────────────────────
  const state = {
    theme: 'light',
    currentThreadId: null,
    currentQuery: '',
    currentDepth: 5,
    currentStatus: 'idle',
    eventSource: null,
    isResearching: false,
    eventCount: 0,
    reportMarkdown: '',
    sources: {},
    citationMap: {},
    sessions: [],
    pipelineStates: {}, // { stepId: { state: 'pending'|'active'|'completed'|'error', startedAt, elapsedMs } }
    elapsedTimer: null,
    timelineGroups: [], // [{ stage, collapsed, items: [] }]
    analysisStats: { findings: 0, conflicts: 0, gaps: 0, hasData: false },
    criticVersions: [], // [{ version, content, score, verdict, issueCount, supportRate, coverage, diffSummary }]
    autoScroll: true,
    activityCollapsed: false,
    mobileTab: 'report',
    customTitles: loadJsonStorage(STORAGE_KEYS.titles, {}),
    deletedSessions: loadJsonStorage(STORAGE_KEYS.deleted, []),
    sessionDepths: loadJsonStorage(STORAGE_KEYS.depths, {}),
  };

  // ── DOM References ───────────────────────────────────────────────────────
  const $ = (sel) => document.querySelector(sel);

  const dom = {
    sidebar: $('#sidebar'),
    sidebarToggle: $('#sidebarToggle'),
    sidebarOverlay: $('#sidebarOverlay'),
    mobileMenuBtn: $('#mobileMenuBtn'),
    mobileThemeBtn: $('#mobileThemeBtn'),
    btnThemeToggle: $('#btnThemeToggle'),
    sessionList: $('#sessionList'),
    btnNewResearch: $('#btnNewResearch'),
    apiStatus: $('#apiStatus'),
    usageValue: $('#usageValue'),
    usageFill: $('#usageFill'),

    querySection: $('#querySection'),
    queryInput: $('#queryInput'),
    maxIterations: $('#maxIterations'),
    depthSegmentedContainer: $('#depthSegmentedContainer'),
    btnStartResearch: $('#btnStartResearch'),

    researchSection: $('#researchSection'),
    bannerQuery: $('#bannerQuery'),
    sessionStatusBadge: $('#sessionStatusBadge'),
    sessionMetaRow: $('#sessionMetaRow'),
    btnStopResearch: $('#btnStopResearch'),
    btnCopyReport: $('#btnCopyReport'),
    btnDownloadReport: $('#btnDownloadReport'),
    btnToggleActivityPanel: $('#btnToggleActivityPanel'),
    btnCollapseActivity: $('#btnCollapseActivity'),

    pipelineVisualizer: $('#pipelineVisualizer'),
    sessionErrorBanner: $('#sessionErrorBanner'),
    workspaceColumns: $('#workspaceColumns'),
    tabReport: $('#tabReport'),
    tabActivity: $('#tabActivity'),
    mobileActivityCount: $('#mobileActivityCount'),

    reportToc: $('#reportToc'),
    reportTocNav: $('#reportTocNav'),
    reportSkeleton: $('#reportSkeleton'),
    reportBody: $('#reportBody'),
    criticOutputSection: $('#criticOutputSection'),
    sourcesPanel: $('#sourcesPanel'),
    sourcesCount: $('#sourcesCount'),
    sourcesList: $('#sourcesList'),

    analysisStatsContainer: $('#analysisStatsContainer'),
    activityFeed: $('#activityFeed'),
    activityEmpty: $('#activityEmpty'),
    feedCount: $('#feedCount'),
    btnJumpToLatest: $('#btnJumpToLatest'),

    hitlModal: $('#hitlModal'),
    hitlReason: $('#hitlReason'),
    conflictsSection: $('#conflictsSection'),
    conflictsList: $('#conflictsList'),
    feedbackInput: $('#feedbackInput'),
    btnSubmitFeedback: $('#btnSubmitFeedback'),
    btnSkipFeedback: $('#btnSkipFeedback'),

    toastContainer: $('#toastContainer'),
  };

  // ── Initialization ───────────────────────────────────────────────────────
  function init() {
    initTheme();
    renderDepthSegmented();
    resetPipelineState();
    renderAnalysisStats();
    bindEvents();
    checkApiHealth();
    loadSessions();
    setInterval(checkApiHealth, 30000);
  }

  // ── Theme Management ─────────────────────────────────────────────────────
  function initTheme() {
    const saved = localStorage.getItem(STORAGE_KEYS.theme);
    const theme = saved === 'dark' ? 'dark' : 'light';
    applyTheme(theme);
  }

  function applyTheme(theme) {
    state.theme = theme;
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(STORAGE_KEYS.theme, theme);

    const moonIcon = dom.btnThemeToggle?.querySelector('.icon-moon');
    const sunIcon = dom.btnThemeToggle?.querySelector('.icon-sun');
    if (moonIcon && sunIcon) {
      moonIcon.classList.toggle('hidden', theme === 'dark');
      sunIcon.classList.toggle('hidden', theme === 'light');
    }
    if (dom.btnThemeToggle) {
      const label = theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
      dom.btnThemeToggle.setAttribute('title', label);
      dom.btnThemeToggle.setAttribute('aria-label', label);
    }
  }

  function toggleTheme() {
    applyTheme(state.theme === 'dark' ? 'light' : 'dark');
  }

  // ── Segmented Control ────────────────────────────────────────────────────
  function renderDepthSegmented() {
    dom.depthSegmentedContainer.innerHTML = UI.SegmentedControl({
      id: 'depthSegmented',
      ariaLabel: 'Research depth',
      options: DEPTH_OPTIONS,
      value: state.currentDepth,
    });
    dom.maxIterations.value = String(state.currentDepth);

    dom.depthSegmentedContainer.querySelectorAll('.ui-segmented__option').forEach((btn) => {
      btn.addEventListener('click', () => {
        const val = parseInt(btn.dataset.value, 10);
        state.currentDepth = val;
        dom.maxIterations.value = String(val);
        renderDepthSegmented();
      });
    });
  }

  // ── Event Bindings ───────────────────────────────────────────────────────
  function bindEvents() {
    dom.btnThemeToggle?.addEventListener('click', toggleTheme);
    dom.mobileThemeBtn?.addEventListener('click', toggleTheme);

    dom.sidebarToggle.addEventListener('click', () => {
      const collapsed = dom.sidebar.classList.toggle('collapsed');
      dom.sidebarToggle.setAttribute('aria-expanded', String(!collapsed));
      dom.sidebarToggle.setAttribute('title', collapsed ? 'Expand sidebar' : 'Collapse sidebar');
      dom.sidebarToggle.setAttribute('aria-label', collapsed ? 'Expand sidebar' : 'Collapse sidebar');
    });

    dom.mobileMenuBtn.addEventListener('click', () => {
      dom.sidebar.classList.add('mobile-open');
      dom.sidebarOverlay.classList.add('visible');
    });

    dom.sidebarOverlay.addEventListener('click', closeMobileSidebar);

    dom.btnNewResearch.addEventListener('click', resetToQueryView);

    dom.queryInput.addEventListener('input', () => {
      handleQueryInput();
      autoResizeTextarea();
    });

    dom.queryInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (!dom.btnStartResearch.disabled) startResearch();
      }
    });

    dom.btnStartResearch.addEventListener('click', startResearch);
    dom.btnStopResearch.addEventListener('click', stopResearch);

    document.querySelectorAll('.prompt-chip').forEach((chip) => {
      chip.addEventListener('click', () => {
        dom.queryInput.value = chip.dataset.prompt || '';
        autoResizeTextarea();
        handleQueryInput();
        dom.queryInput.focus();
      });
    });

    dom.btnCopyReport.addEventListener('click', copyReport);
    dom.btnDownloadReport.addEventListener('click', downloadReport);

    dom.btnToggleActivityPanel.addEventListener('click', () => toggleActivityPanel());
    dom.btnCollapseActivity.addEventListener('click', () => toggleActivityPanel(true));

    // Mobile tabs (< 768px)
    dom.tabReport.addEventListener('click', () => setMobileTab('report'));
    dom.tabActivity.addEventListener('click', () => setMobileTab('activity'));
    dom.workspaceColumns.setAttribute('data-mobile-tab', 'report');

    // Timeline scroll / jump to latest
    dom.activityFeed.addEventListener('scroll', handleActivityScroll);
    dom.btnJumpToLatest.addEventListener('click', () => {
      state.autoScroll = true;
      dom.activityFeed.scrollTop = dom.activityFeed.scrollHeight;
      dom.btnJumpToLatest.classList.add('hidden');
    });

    // HITL modal
    dom.btnSubmitFeedback.addEventListener('click', submitFeedback);
    dom.btnSkipFeedback.addEventListener('click', () => {
      submitFeedbackToApi('continue without changes');
    });

    // Close open session dropdown menus on outside click
    document.addEventListener('click', (e) => {
      if (!e.target.closest('.ui-session-item__actions')) {
        closeAllSessionMenus();
      }
    });

    // Escape closes modal or menus
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        closeAllSessionMenus();
      }
    });
  }

  function setMobileTab(tab) {
    state.mobileTab = tab;
    dom.workspaceColumns.setAttribute('data-mobile-tab', tab);
    dom.tabReport.classList.toggle('is-active', tab === 'report');
    dom.tabActivity.classList.toggle('is-active', tab === 'activity');
    dom.tabReport.setAttribute('aria-selected', String(tab === 'report'));
    dom.tabActivity.setAttribute('aria-selected', String(tab === 'activity'));
  }

  function toggleActivityPanel(forceCollapse) {
    state.activityCollapsed =
      typeof forceCollapse === 'boolean' ? forceCollapse : !state.activityCollapsed;
    dom.workspaceColumns.classList.toggle('is-activity-collapsed', state.activityCollapsed);
    dom.btnToggleActivityPanel.setAttribute('aria-expanded', String(!state.activityCollapsed));
  }

  function handleActivityScroll() {
    const el = dom.activityFeed;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const atBottom = distanceFromBottom <= 36;
    state.autoScroll = atBottom;
    dom.btnJumpToLatest.classList.toggle('hidden', atBottom || state.eventCount === 0);
  }

  // ── Textarea Helpers ─────────────────────────────────────────────────────
  function autoResizeTextarea() {
    const el = dom.queryInput;
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 180) + 'px';
  }

  function handleQueryInput() {
    dom.btnStartResearch.disabled = dom.queryInput.value.trim().length === 0;
  }

  // ── API Health Check ─────────────────────────────────────────────────────
  async function checkApiHealth() {
    const statusDot = dom.apiStatus.querySelector('.ui-status-dot');
    const statusText = dom.apiStatus.querySelector('.status-text');

    statusDot.className = 'ui-status-dot is-warning';
    statusText.textContent = 'Checking API';

    try {
      const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(5000) });
      if (!res.ok) throw new Error('Health check failed');
      const data = await res.json().catch(() => null);

      statusDot.className = 'ui-status-dot is-success';
      statusText.textContent = 'API online';

      const bar = dom.usageFill.parentElement;
      if (data && typeof data.budget_remaining === 'number') {
        const total = data.budget_total || 100;
        const usedPct = Math.max(0, Math.min(100, Math.round(((total - data.budget_remaining) / total) * 100)));
        dom.usageValue.textContent = `${usedPct}% used`;
        dom.usageFill.style.width = `${usedPct}%`;
        bar?.setAttribute('aria-valuenow', String(usedPct));
      } else {
        dom.usageValue.textContent = 'No limit';
        dom.usageFill.style.width = '0%';
        bar?.setAttribute('aria-valuenow', '0');
      }
    } catch {
      statusDot.className = 'ui-status-dot is-error';
      statusText.textContent = 'API offline';
      dom.usageValue.textContent = '—';
      dom.usageFill.style.width = '0%';
    }
  }

  // ── Sessions Sidebar ─────────────────────────────────────────────────────
  async function loadSessions() {
    try {
      const res = await fetch(`${API_BASE}/sessions`);
      if (!res.ok) throw new Error('Failed to load sessions');
      const data = await res.json();
      state.sessions = Array.isArray(data) ? data : [];
      renderSessions();
    } catch {
      // Preserve current session list on transient error
    }
  }

  function getSessionTimestampMs(s) {
    const raw = s.updated_at || s.created_at || s.timestamp;
    if (!raw) return 0;
    if (typeof raw === 'number') {
      return raw < 1e12 ? raw * 1000 : raw;
    }
    const parsed = new Date(raw).getTime();
    return Number.isNaN(parsed) ? 0 : parsed;
  }

  function getDateGroupLabel(tsMs) {
    if (!tsMs) return 'Older';
    const now = new Date();
    const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const startOfYesterday = startOfToday - 86400000;
    const startOfWeek = startOfToday - 6 * 86400000;

    if (tsMs >= startOfToday) return 'Today';
    if (tsMs >= startOfYesterday) return 'Yesterday';
    if (tsMs >= startOfWeek) return 'Last 7 days';
    return 'Older';
  }

  function renderSessions() {
    const visibleSessions = state.sessions.filter(
      (s) => !state.deletedSessions.includes(s.thread_id)
    );

    if (!visibleSessions.length) {
      dom.sessionList.innerHTML = `
        <div class="session-empty">
          ${UI.Icon('folder', 24)}
          <p class="session-empty-title">No sessions yet</p>
          <p class="session-empty-hint">Start a research query to save its report and sources here.</p>
        </div>`;
      return;
    }

    const groups = { Today: [], Yesterday: [], 'Last 7 days': [], Older: [] };
    visibleSessions.forEach((s) => {
      const tsMs = getSessionTimestampMs(s);
      const group = getDateGroupLabel(tsMs);
      groups[group].push({ session: s, tsMs });
    });

    const htmlParts = [];
    Object.entries(groups).forEach(([groupName, entries]) => {
      if (!entries.length) return;
      htmlParts.push(`<div class="session-group-label">${UI.escapeHtml(groupName)}</div>`);
      entries.forEach(({ session, tsMs }) => {
        const title = state.customTitles[session.thread_id] || session.query || 'Untitled research';
        const depthVal = state.sessionDepths[session.thread_id];
        const iterMeta = session.metadata?.iteration;
        const depthLabel = depthVal
          ? DEPTH_LABELS[depthVal] || `${depthVal} passes`
          : typeof iterMeta === 'number' && iterMeta > 0
            ? `Pass ${iterMeta}`
            : 'Research';
        const timeLabel = formatRelativeTime(tsMs);

        htmlParts.push(
          UI.SessionListItem({
            threadId: session.thread_id,
            title,
            depthLabel,
            timeLabel,
            status: session.status || 'completed',
            isActive: session.thread_id === state.currentThreadId,
          })
        );
      });
    });

    dom.sessionList.innerHTML = htmlParts.join('');
    bindSessionItemEvents();
  }

  function closeAllSessionMenus() {
    dom.sessionList.querySelectorAll('.ui-dropdown').forEach((menu) => menu.classList.add('hidden'));
    dom.sessionList.querySelectorAll('.ui-session-item').forEach((item) => item.classList.remove('has-menu-open'));
    dom.sessionList.querySelectorAll('.ui-session-menu-btn').forEach((btn) => btn.setAttribute('aria-expanded', 'false'));
  }

  function bindSessionItemEvents() {
    dom.sessionList.querySelectorAll('.ui-session-item').forEach((item) => {
      const threadId = item.dataset.threadId;

      item.addEventListener('click', (e) => {
        if (e.target.closest('.ui-session-item__actions') || e.target.closest('.ui-session-rename-input')) {
          return;
        }
        openSavedSession(threadId);
      });

      item.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.target.closest('.ui-session-item__actions') && !e.target.closest('.ui-session-rename-input')) {
          openSavedSession(threadId);
        }
      });
    });

    dom.sessionList.querySelectorAll('[data-action="menu"]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const threadId = btn.dataset.threadId;
        const item = btn.closest('.ui-session-item');
        const menu = item.querySelector(`.ui-dropdown[data-menu-for="${threadId}"]`);
        const isOpen = !menu.classList.contains('hidden');
        closeAllSessionMenus();
        if (!isOpen) {
          menu.classList.remove('hidden');
          item.classList.add('has-menu-open');
          btn.setAttribute('aria-expanded', 'true');
        }
      });
    });

    dom.sessionList.querySelectorAll('[data-action="rename"]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const threadId = btn.dataset.threadId;
        closeAllSessionMenus();
        startInlineRename(threadId);
      });
    });

    dom.sessionList.querySelectorAll('[data-action="delete"]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const threadId = btn.dataset.threadId;
        closeAllSessionMenus();
        deleteSessionLocally(threadId);
      });
    });
  }

  function startInlineRename(threadId) {
    const item = dom.sessionList.querySelector(`.ui-session-item[data-thread-id="${threadId}"]`);
    if (!item) return;
    const titleEl = item.querySelector('.ui-session-item__title');
    if (!titleEl) return;

    const currentTitle = titleEl.textContent || '';
    const input = document.createElement('input');
    input.type = 'text';
    input.className = 'ui-session-rename-input';
    input.value = currentTitle;
    input.setAttribute('aria-label', 'Rename session');
    titleEl.replaceWith(input);
    input.focus();
    input.select();

    const commit = () => {
      const next = input.value.trim();
      if (next) {
        state.customTitles[threadId] = next;
        saveJsonStorage(STORAGE_KEYS.titles, state.customTitles);
        if (state.currentThreadId === threadId) {
          dom.bannerQuery.textContent = next;
        }
      }
      renderSessions();
    };

    input.addEventListener('blur', commit);
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        input.blur();
      } else if (e.key === 'Escape') {
        renderSessions();
      }
    });
  }

  function deleteSessionLocally(threadId) {
    if (!state.deletedSessions.includes(threadId)) {
      state.deletedSessions.push(threadId);
      saveJsonStorage(STORAGE_KEYS.deleted, state.deletedSessions);
    }
    if (state.currentThreadId === threadId) {
      resetToQueryView();
    }
    renderSessions();
    showToast('Session removed from list', 'info');
  }

  async function openSavedSession(threadId) {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
    stopElapsedTimer();
    state.isResearching = false;
    state.currentThreadId = threadId;

    const cached = state.sessions.find((s) => s.thread_id === threadId);
    const displayTitle = state.customTitles[threadId] || cached?.query || 'Research session';

    showResearchView(displayTitle, cached?.query || displayTitle);
    renderSessions();

    try {
      const res = await fetch(`${API_BASE}/research/${threadId}/status`);
      if (!res.ok) throw new Error('Unable to load session details');
      const data = await res.json();

      state.currentQuery = data.query || displayTitle;
      state.currentStatus = data.status || 'complete';
      state.sources = data.sources || {};
      state.reportMarkdown = data.report || '';

      dom.bannerQuery.textContent = state.customTitles[threadId] || state.currentQuery;
      updateSessionBadge(state.currentStatus);
      updateSessionMetaRow(data);
      dom.btnStopResearch.classList.add('hidden');

      if (data.status === 'failed' || data.degraded) {
        const msg =
          (data.degraded_reasons && data.degraded_reasons.join('; ')) ||
          'Session completed with errors or degraded output.';
        showErrorBanner(data.status === 'failed' ? 'Research failed' : 'Degraded run', msg);
      }

      if (state.reportMarkdown) {
        renderReportContent(state.reportMarkdown, state.sources, data.metadata?.citation_map || {});
      } else {
        dom.reportSkeleton.innerHTML = '';
        dom.reportBody.classList.remove('hidden');
        dom.reportBody.innerHTML = '<p>No report was generated for this session.</p>';
      }

      // Mark stepper state based on session status
      PIPELINE_STEPS.forEach((step) => {
        state.pipelineStates[step.id] = {
          state: data.status === 'failed' ? 'error' : 'completed',
          startedAt: null,
          elapsedMs: 0,
        };
      });
      renderStepper();

      // Show summary telemetry in activity timeline
      if (data.llm_stats) {
        addActivityEvent('status', 'settings', 'System', 'Loaded saved session', formatLlmStatsHtml(data.llm_stats));
      }

      if (data.status === 'started' || data.status === 'in_progress') {
        state.isResearching = true;
        dom.btnStopResearch.classList.remove('hidden');
        connectStream(threadId);
      }
    } catch (err) {
      dom.reportSkeleton.innerHTML = '';
      showErrorBanner('Could not load session', err.message || 'Request failed', false);
    }
  }

  // ── Start / Stop Research ────────────────────────────────────────────────
  async function startResearch() {
    const query = dom.queryInput.value.trim();
    if (!query) return;

    const maxIterations = parseInt(dom.maxIterations.value, 10) || 5;
    state.currentDepth = maxIterations;
    state.currentQuery = query;
    dom.btnStartResearch.disabled = true;

    try {
      const res = await fetch(`${API_BASE}/research`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, max_iterations: maxIterations }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({ detail: 'Failed to start research' }));
        throw new Error(errData.detail || 'Request failed');
      }

      const data = await res.json();
      state.currentThreadId = data.thread_id;
      state.sessionDepths[data.thread_id] = maxIterations;
      saveJsonStorage(STORAGE_KEYS.depths, state.sessionDepths);

      state.isResearching = true;
      state.currentStatus = 'started';

      showResearchView(query, query);
      connectStream(data.thread_id);
      loadSessions();

      showToast('Research started', 'info');
    } catch (err) {
      showToast(err.message || 'Failed to start research', 'error');
      dom.btnStartResearch.disabled = false;
    }
  }

  function stopResearch() {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
    state.isResearching = false;
    stopElapsedTimer();
    markResearchComplete('stopped');
    addActivityEvent('status', 'square', 'System', 'Stream stopped by user');
    showToast('Research stopped', 'info');
  }

  // ── View Management ──────────────────────────────────────────────────────
  function showResearchView(displayTitle, rawQuery) {
    dom.querySection.classList.add('hidden');
    dom.researchSection.classList.remove('hidden');
    dom.bannerQuery.textContent = displayTitle;
    state.currentQuery = rawQuery || displayTitle;

    state.eventCount = 0;
    state.reportMarkdown = '';
    state.sources = {};
    state.citationMap = {};
    state.timelineGroups = [];
    state.criticVersions = [];
    state.analysisStats = { findings: 0, conflicts: 0, gaps: 0, hasData: false };
    state.autoScroll = true;

    updateSessionBadge('in_progress');
    updateSessionMetaRow({ thread_id: state.currentThreadId });
    dom.btnStopResearch.classList.remove('hidden');
    dom.btnCopyReport.disabled = true;
    dom.btnDownloadReport.disabled = true;

    hideErrorBanner();
    resetPipelineState();
    renderStepper();
    startElapsedTimer();

    dom.reportToc.classList.add('hidden');
    dom.reportTocNav.innerHTML = '';
    dom.reportBody.classList.add('hidden');
    dom.reportBody.innerHTML = '';
    dom.criticOutputSection.classList.add('hidden');
    dom.criticOutputSection.innerHTML = '';
    dom.sourcesPanel.classList.add('hidden');
    dom.sourcesList.innerHTML = '';
    dom.reportSkeleton.innerHTML = UI.ReportSkeleton({ statusText: 'Generating report' });

    renderAnalysisStats();
    renderTimeline();
    updateEventCountUI();
    closeMobileSidebar();
  }

  function resetToQueryView() {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
    stopElapsedTimer();
    state.isResearching = false;
    state.currentThreadId = null;

    dom.querySection.classList.remove('hidden');
    dom.researchSection.classList.add('hidden');
    dom.queryInput.value = '';
    dom.btnStartResearch.disabled = true;
    autoResizeTextarea();
    dom.queryInput.focus();
    renderSessions();
    closeMobileSidebar();
  }

  function closeMobileSidebar() {
    dom.sidebar.classList.remove('mobile-open');
    dom.sidebarOverlay.classList.remove('visible');
  }

  function updateSessionBadge(status) {
    state.currentStatus = status;
    const map = {
      started: { label: 'In progress', tone: 'info' },
      in_progress: { label: 'In progress', tone: 'info' },
      running: { label: 'In progress', tone: 'info' },
      awaiting_human_review: { label: 'Awaiting review', tone: 'warning' },
      complete: { label: 'Completed', tone: 'success' },
      completed: { label: 'Completed', tone: 'success' },
      degraded: { label: 'Degraded', tone: 'warning' },
      failed: { label: 'Failed', tone: 'error' },
      error: { label: 'Failed', tone: 'error' },
      cancelled: { label: 'Stopped', tone: 'neutral' },
      stopped: { label: 'Stopped', tone: 'neutral' },
    };
    const cfg = map[status] || { label: status || 'Active', tone: 'neutral' };
    dom.sessionStatusBadge.innerHTML = UI.Badge({ label: cfg.label, tone: cfg.tone, dot: true });
  }

  function updateSessionMetaRow(info = {}) {
    const parts = [];
    if (state.currentThreadId) {
      parts.push(`ID ${state.currentThreadId.slice(0, 8)}`);
    }
    const depthVal = state.sessionDepths[state.currentThreadId] || state.currentDepth;
    if (depthVal && DEPTH_LABELS[depthVal]) {
      parts.push(`Depth: ${DEPTH_LABELS[depthVal]}`);
    }
    if (typeof info.citation_support_rate === 'number' && info.citation_support_rate > 0) {
      parts.push(`Citation support: ${Math.round(info.citation_support_rate * 100)}%`);
    }
    if (typeof info.citation_coverage === 'number' && info.citation_coverage > 0) {
      parts.push(`Coverage: ${Math.round(info.citation_coverage * 100)}%`);
    }
    dom.sessionMetaRow.textContent = parts.join(' · ');
  }

  function showErrorBanner(title, message, canRetry = true) {
    dom.sessionErrorBanner.classList.remove('hidden');
    dom.sessionErrorBanner.innerHTML = UI.ErrorBanner({ title, message, canRetry });
    const retryBtn = $('#btnRetryResearch');
    if (retryBtn) {
      retryBtn.addEventListener('click', () => {
        if (!state.currentQuery) return;
        dom.queryInput.value = state.currentQuery;
        startResearch();
      });
    }
  }

  function hideErrorBanner() {
    dom.sessionErrorBanner.classList.add('hidden');
    dom.sessionErrorBanner.innerHTML = '';
  }

  // ── Pipeline Stepper ─────────────────────────────────────────────────────
  function resetPipelineState() {
    PIPELINE_STEPS.forEach((step) => {
      state.pipelineStates[step.id] = { state: 'pending', startedAt: null, elapsedMs: 0 };
    });
  }

  function startElapsedTimer() {
    stopElapsedTimer();
    state.elapsedTimer = setInterval(() => {
      if (!state.isResearching) return;
      renderStepper();
    }, 1000);
  }

  function stopElapsedTimer() {
    if (state.elapsedTimer) {
      clearInterval(state.elapsedTimer);
      state.elapsedTimer = null;
    }
  }

  const PIPELINE_AGENT_MAP = {
    planner: 'planner',
    supervisor: 'planner',
    sourcerouter: 'planner',
    sourceselector: 'planner',
    searcher: 'searcher',
    websearcher: 'searcher',
    search: 'searcher',
    extractor: 'searcher',
    contentreader: 'searcher',
    arxivretriever: 'searcher',
    secedgarretriever: 'searcher',
    edgarretriever: 'searcher',
    evidenceguard: 'searcher',
    analyzer: 'analyzer',
    analyst: 'analyzer',
    analysis: 'analyzer',
    gapchecker: 'analyzer',
    writer: 'writer',
    report: 'writer',
    critic: 'critic',
  };

  function updatePipeline(agentName, forcedState = 'active') {
    const key = String(agentName || '').toLowerCase().replace(/[^a-z]/g, '');
    const stepId = PIPELINE_AGENT_MAP[key];
    if (!stepId) return;

    const now = Date.now();
    PIPELINE_STEPS.forEach((step) => {
      const st = state.pipelineStates[step.id];
      if (step.id !== stepId && st.state === 'active') {
        st.state = 'completed';
        if (st.startedAt) {
          st.elapsedMs += now - st.startedAt;
          st.startedAt = null;
        }
      }
    });

    const target = state.pipelineStates[stepId];
    if (target) {
      if (forcedState === 'active' && target.state !== 'active') {
        target.startedAt = now;
      }
      target.state = forcedState;
    }
    renderStepper();
  }

  function completeAllPipelineSteps() {
    const now = Date.now();
    PIPELINE_STEPS.forEach((step) => {
      const st = state.pipelineStates[step.id];
      if (st.state === 'active') {
        if (st.startedAt) {
          st.elapsedMs += now - st.startedAt;
          st.startedAt = null;
        }
        st.state = 'completed';
      }
    });
    renderStepper();
  }

  function formatElapsed(ms) {
    if (!ms || ms < 100) return '';
    const sec = ms / 1000;
    return sec < 10 ? `${sec.toFixed(1)}s` : `${Math.round(sec)}s`;
  }

  function renderStepper() {
    const now = Date.now();
    const steps = PIPELINE_STEPS.map((step) => {
      const st = state.pipelineStates[step.id] || { state: 'pending', startedAt: null, elapsedMs: 0 };
      const totalMs = st.elapsedMs + (st.state === 'active' && st.startedAt ? now - st.startedAt : 0);
      return {
        ...step,
        state: st.state,
        elapsedText: formatElapsed(totalMs),
      };
    });
    dom.pipelineVisualizer.innerHTML = UI.Stepper({ steps });
  }

  // ── SSE Stream Connection ────────────────────────────────────────────────
  function connectStream(threadId) {
    if (state.eventSource) {
      state.eventSource.close();
    }
    const es = new EventSource(`${API_BASE}/research/${threadId}/stream`);
    state.eventSource = es;

    es.onmessage = (event) => {
      try {
        const parsed = JSON.parse(event.data);
        handleStreamEvent(parsed);
      } catch {
        // Ignore malformed payloads
      }
    };

    es.onerror = () => {
      // EventSource handles transient reconnects automatically
    };
  }

  // ── Stream Event Handler ─────────────────────────────────────────────────
  function handleStreamEvent(event) {
    const { type, data = {} } = event;
    state.eventCount++;
    updateEventCountUI();

    switch (type) {
      case 'status':
        handleStatusEvent(data);
        break;
      case 'search_result':
        handleSearchResultEvent(data);
        break;
      case 'content':
        handleContentEvent(data);
        break;
      case 'analysis':
        handleAnalysisEvent(data);
        break;
      case 'report':
        handleReportEvent(data);
        break;
      case 'human_review':
        handleHumanReviewEvent(data);
        break;
      case 'critic_started':
        updatePipeline('critic');
        updateSkeletonStatus(`Reviewing draft v${data.draft_version || 1}`);
        addActivityEvent('info', 'scale', 'Critic', data.message || 'Reviewing draft');
        break;
      case 'critic_verdict':
        handleCriticVerdictEvent(data);
        break;
      case 'degraded':
        addActivityEvent('warning', 'alert-triangle', data.agent || 'System', data.message || 'Run marked degraded');
        showErrorBanner('Run degraded', data.message || 'One or more pipeline steps failed.');
        showToast(data.message || 'Run marked degraded', 'error');
        break;
      case 'revision_started':
        updatePipeline('writer');
        updateSkeletonStatus(`Revising report (pass ${data.revision || 1})`);
        addActivityEvent('info', 'pen-line', 'Writer', data.message || 'Revising draft');
        break;
      case 'loop_exit':
        addActivityEvent('info', 'info', data.agent || 'Gap Checker', data.message || 'Research loop completed');
        break;
      case 'error':
        handleErrorEvent(data);
        break;
      case 'complete':
        handleCompleteEvent(data);
        break;
      default:
        addActivityEvent('neutral', 'settings', 'System', JSON.stringify(data));
    }
  }

  function updateEventCountUI() {
    const label = `${state.eventCount} event${state.eventCount !== 1 ? 's' : ''}`;
    dom.feedCount.textContent = label;
    dom.mobileActivityCount.textContent = String(state.eventCount);
  }

  function updateSkeletonStatus(text) {
    if (!state.reportMarkdown && dom.reportSkeleton) {
      dom.reportSkeleton.innerHTML = UI.ReportSkeleton({ statusText: text });
    }
  }

  // ── Individual Event Handlers ────────────────────────────────────────────
  function handleStatusEvent(data) {
    const agentName = data.agent || data.node || 'System';
    const message = data.message || data.status || 'Processing';
    updatePipeline(agentName);
    updateSkeletonStatus(`${agentName}: ${message}`);
    addActivityEvent('info', getAgentIcon(agentName), agentName, message);
  }

  function handleSearchResultEvent(data) {
    const results = data.results || data.search_results || [];
    const count = results.length;

    let detailsHtml = '';
    if (results.length) {
      detailsHtml = `<div class="timeline-detail-list">${results
        .map(
          (r) =>
            `<a class="timeline-detail-link" href="${UI.escapeHtml(r.url)}" target="_blank" rel="noopener noreferrer" title="${UI.escapeHtml(r.snippet || '')}">
              ${UI.Icon('external-link', 16)}
              <span>${UI.escapeHtml(truncate(r.title || r.url, 64))}</span>
            </a>`
        )
        .join('')}</div>`;
    }

    updatePipeline('searcher');
    updateSkeletonStatus(`Retrieved ${count} search result${count !== 1 ? 's' : ''}`);
    addActivityEvent('info', 'search', 'Searcher', `Found ${count} result${count !== 1 ? 's' : ''}`, detailsHtml);
  }

  function handleContentEvent(data) {
    const pages = data.pages || data.scraped_content || [];
    const agentName = data.agent || 'Extractor';
    let detailsHtml = '';
    if (pages.length) {
      detailsHtml = `<div class="timeline-detail-list">${pages
        .map(
          (p) =>
            `<a class="timeline-detail-link" href="${UI.escapeHtml(p.url)}" target="_blank" rel="noopener noreferrer">
              ${UI.Icon('external-link', 16)}
              <span>${UI.escapeHtml(truncate(p.title || p.url, 64))}</span>
            </a>`
        )
        .join('')}</div>`;
    }
    updatePipeline(agentName);
    addActivityEvent(
      'info',
      'file-text',
      agentName,
      `Extracted content from ${pages.length} source${pages.length !== 1 ? 's' : ''}`,
      detailsHtml
    );
  }

  function handleAnalysisEvent(data) {
    const analysis = data.analysis || {};
    const findings = data.findings || analysis.key_findings || [];
    const conflicts = data.conflicts || analysis.conflicts || [];
    const gaps = data.gaps || analysis.knowledge_gaps || [];

    state.analysisStats = {
      findings: findings.length,
      conflicts: conflicts.length,
      gaps: gaps.length,
      hasData: true,
    };
    renderAnalysisStats();

    updatePipeline('analyzer');
    updateSkeletonStatus('Synthesizing findings into report');
    addActivityEvent(
      'info',
      'flask',
      'Analyzer',
      `${findings.length} findings, ${conflicts.length} conflicts, ${gaps.length} gaps`
    );
  }

  function renderAnalysisStats() {
    dom.analysisStatsContainer.innerHTML = UI.StatRow(state.analysisStats);
  }

  function handleReportEvent(data) {
    const content = data.content || data.report || '';
    state.reportMarkdown = content;
    if (data.citation_map) {
      state.citationMap = data.citation_map;
    }

    // Track draft version for Critic diff list
    const nextVersionNum = state.criticVersions.length + 1;
    const prevVersion = state.criticVersions[state.criticVersions.length - 1];
    const diffSummary = prevVersion ? computeDraftDiff(prevVersion.content, content) : {
      added: content.split('\n').filter(Boolean).length,
      removed: 0,
      note: 'Initial draft generated by Writer',
    };

    state.criticVersions.push({
      version: nextVersionNum,
      content,
      score: null,
      verdict: 'draft',
      issueCount: null,
      supportRate: null,
      coverage: null,
      diffSummary,
    });

    renderReportContent(content, state.sources, state.citationMap);
    renderCriticVersions();

    updatePipeline('writer');
    addActivityEvent('success', 'pen-line', 'Writer', `Generated draft v${nextVersionNum}`);
  }

  function handleCriticVerdictEvent(data) {
    updatePipeline('critic');
    const isErr = data.verdict === 'error' || data.degraded;
    const tone = isErr ? 'error' : data.verdict === 'approve' ? 'success' : 'warning';

    const latest = state.criticVersions[state.criticVersions.length - 1];
    if (latest) {
      latest.score = typeof data.score === 'number' ? data.score : null;
      latest.verdict = data.verdict || (isErr ? 'error' : 'revise');
      latest.issueCount = typeof data.issue_count === 'number' ? data.issue_count : null;
      latest.supportRate =
        typeof data.citation_support_rate === 'number' ? data.citation_support_rate : null;
      latest.coverage =
        typeof data.citation_coverage === 'number' ? data.citation_coverage : null;
      renderCriticVersions();
    }

    addActivityEvent(
      tone,
      isErr ? 'alert-triangle' : 'scale',
      'Critic',
      data.message || `Score ${data.score ?? '—'}/10 — ${data.verdict || ''}`
    );
  }

  function renderCriticVersions() {
    if (!state.criticVersions.length) {
      dom.criticOutputSection.classList.add('hidden');
      dom.criticOutputSection.innerHTML = '';
      return;
    }
    dom.criticOutputSection.classList.remove('hidden');
    dom.criticOutputSection.innerHTML = UI.CriticVersionList({ versions: state.criticVersions });
  }

  function computeDraftDiff(prevText, nextText) {
    const prevLines = new Set(prevText.split('\n').map((l) => l.trim()).filter(Boolean));
    const nextLines = new Set(nextText.split('\n').map((l) => l.trim()).filter(Boolean));

    let added = 0;
    let removed = 0;
    const changedSections = [];

    nextLines.forEach((line) => {
      if (!prevLines.has(line)) {
        added++;
        if (line.startsWith('#')) {
          changedSections.push(line.replace(/^#+\s*/, ''));
        }
      }
    });
    prevLines.forEach((line) => {
      if (!nextLines.has(line)) {
        removed++;
      }
    });

    const note = changedSections.length
      ? `Updated sections: ${changedSections.slice(0, 3).join(', ')}`
      : added === 0 && removed === 0
        ? 'No textual changes'
        : 'Refined citations and prose';

    return { added, removed, note };
  }

  function handleHumanReviewEvent(data) {
    const reason = data.reason || 'The research agents need your input to proceed.';
    const conflicts = data.conflicts || [];

    dom.hitlReason.textContent = reason;
    updateSessionBadge('awaiting_human_review');

    if (conflicts.length) {
      dom.conflictsSection.classList.remove('hidden');
      dom.conflictsList.innerHTML = conflicts
        .map(
          (c) =>
            `<li>${UI.Icon('alert-triangle', 16)}<span>${UI.escapeHtml(
              typeof c === 'string' ? c : JSON.stringify(c)
            )}</span></li>`
        )
        .join('');
    } else {
      dom.conflictsSection.classList.add('hidden');
    }

    dom.feedbackInput.value = '';
    dom.hitlModal.classList.remove('hidden');
    dom.feedbackInput.focus();

    addActivityEvent('warning', 'users', 'Reviewer', 'Human review requested');
  }

  function handleErrorEvent(data) {
    const message = data.message || 'An unknown error occurred';
    state.isResearching = false;
    stopElapsedTimer();
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }

    markResearchComplete('failed');
    dom.reportSkeleton.innerHTML = '';
    showErrorBanner('Research failed', message, true);
    addActivityEvent('error', 'alert-circle', 'Error', message, formatLlmStatsHtml(data.llm_stats));
    showToast(message, 'error');
  }

  function handleCompleteEvent(data = {}) {
    state.isResearching = false;
    stopElapsedTimer();
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }

    const isDegraded = Boolean(data.degraded) || data.status === 'degraded';
    markResearchComplete(isDegraded ? 'degraded' : 'complete');

    if (data.sources) state.sources = data.sources;
    if (data.citation_map) state.citationMap = data.citation_map;
    if (state.reportMarkdown) {
      renderReportContent(state.reportMarkdown, state.sources, state.citationMap);
    } else {
      dom.reportSkeleton.innerHTML = '';
    }

    updateSessionMetaRow(data);

    const rate =
      typeof data.citation_support_rate === 'number'
        ? ` (${Math.round(data.citation_support_rate * 100)}% citation support)`
        : '';
    const reasons =
      Array.isArray(data.degraded_reasons) && data.degraded_reasons.length
        ? ` — ${data.degraded_reasons.join('; ')}`
        : '';

    if (isDegraded) {
      showErrorBanner('Completed in degraded mode', `${data.degraded_reasons?.join('; ') || 'Partial results returned.'}`, true);
      addActivityEvent(
        'warning',
        'alert-triangle',
        'System',
        `Completed in degraded mode${rate}${reasons}`,
        formatLlmStatsHtml(data.llm_stats)
      );
      showToast('Research finished in degraded mode', 'error');
    } else {
      addActivityEvent(
        'success',
        'check',
        'System',
        `Research complete${rate}`,
        formatLlmStatsHtml(data.llm_stats)
      );
      showToast('Research complete', 'success');
    }

    loadSessions();
  }

  function markResearchComplete(finalStatus = 'complete') {
    dom.btnStopResearch.classList.add('hidden');
    updateSessionBadge(finalStatus);
    completeAllPipelineSteps();
  }

  // ── Activity Timeline (Stage-Grouped) ────────────────────────────────────
  function addActivityEvent(tone, iconName, agent, message, detailsHtml = '') {
    const timestamp = new Date().toLocaleTimeString('en-US', {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hour12: false,
    });

    const stage = STAGE_MAP[String(agent || '').toLowerCase()] || 'System';
    let lastGroup = state.timelineGroups[state.timelineGroups.length - 1];
    if (!lastGroup || lastGroup.stage !== stage) {
      lastGroup = { stage, collapsed: false, items: [] };
      state.timelineGroups.push(lastGroup);
    }

    lastGroup.items.push({
      tone,
      iconName,
      agent,
      timestamp,
      message,
      detailsHtml,
    });

    renderTimeline();
  }

  function renderTimeline() {
    if (!state.timelineGroups.length) {
      dom.activityFeed.innerHTML = `<div class="activity-empty"><p>Waiting for pipeline events.</p></div>`;
      return;
    }

    dom.activityFeed.innerHTML = state.timelineGroups
      .map((group, gIdx) => {
        const chevron = group.collapsed ? 'chevron-right' : 'chevron-down';
        return `<div class="timeline-stage-group" data-group-index="${gIdx}">
          <button type="button" class="timeline-stage-header" aria-expanded="${String(!group.collapsed)}">
            <span class="timeline-stage-title">
              ${UI.Icon(chevron, 16)}
              <span>${UI.escapeHtml(group.stage)}</span>
            </span>
            <span class="ui-mono-meta">${group.items.length}</span>
          </button>
          <div class="timeline-stage-items ${group.collapsed ? 'hidden' : ''}">
            ${group.items.map((item) => UI.TimelineItem(item)).join('')}
          </div>
        </div>`;
      })
      .join('');

    dom.activityFeed.querySelectorAll('.timeline-stage-header').forEach((header) => {
      header.addEventListener('click', () => {
        const groupEl = header.closest('.timeline-stage-group');
        const idx = parseInt(groupEl.dataset.groupIndex, 10);
        state.timelineGroups[idx].collapsed = !state.timelineGroups[idx].collapsed;
        renderTimeline();
      });
    });

    dom.activityFeed.querySelectorAll('.ui-timeline-item__toggle').forEach((btn) => {
      btn.addEventListener('click', () => {
        const item = btn.closest('.ui-timeline-item');
        const details = item.querySelector('.ui-timeline-item__details');
        const expanded = btn.getAttribute('aria-expanded') === 'true';
        btn.setAttribute('aria-expanded', String(!expanded));
        details.classList.toggle('hidden', expanded);
      });
    });

    if (state.autoScroll) {
      dom.activityFeed.scrollTop = dom.activityFeed.scrollHeight;
      dom.btnJumpToLatest.classList.add('hidden');
    }
  }

  function formatLlmStatsHtml(stats) {
    if (!stats || typeof stats !== 'object') return '';
    const calls = stats.calls ?? 0;
    const retries = stats.retries ?? 0;
    const fallbacks = stats.fallbacks_used ?? 0;
    const failCodes = Object.entries(stats.failures_by_status_code || {})
      .map(([k, v]) => `${k}:${v}`)
      .join(', ');
    const summary = `LLM calls: ${calls} | Retries: ${retries} | Fallbacks: ${fallbacks}${
      failCodes ? ` | Failures: ${failCodes}` : ''
    }`;
    return `<div>${UI.escapeHtml(summary)}</div>`;
  }

  // ── HITL Feedback ────────────────────────────────────────────────────────
  function submitFeedback() {
    const feedback = dom.feedbackInput.value.trim();
    if (!feedback) {
      showToast('Please enter your feedback', 'error');
      return;
    }
    submitFeedbackToApi(feedback);
  }

  async function submitFeedbackToApi(feedback) {
    if (!state.currentThreadId) return;

    dom.btnSubmitFeedback.disabled = true;
    dom.btnSkipFeedback.disabled = true;

    try {
      const res = await fetch(`${API_BASE}/research/${state.currentThreadId}/feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ feedback }),
      });

      if (!res.ok) throw new Error('Failed to submit feedback');

      dom.hitlModal.classList.add('hidden');
      updateSessionBadge('in_progress');
      addActivityEvent('info', 'user', 'You', `Feedback: "${truncate(feedback, 80)}"`);
      showToast('Feedback submitted — resuming research', 'success');

      connectStream(state.currentThreadId);
    } catch (err) {
      showToast(err.message || 'Failed to submit feedback', 'error');
    } finally {
      dom.btnSubmitFeedback.disabled = false;
      dom.btnSkipFeedback.disabled = false;
    }
  }

  // ── Report Rendering (TOC + Superscript Citations + Sources) ─────────────
  function renderReportContent(markdown, sources = {}, citationMap = {}) {
    dom.reportSkeleton.innerHTML = '';
    dom.reportBody.classList.remove('hidden');
    dom.btnCopyReport.disabled = false;
    dom.btnDownloadReport.disabled = false;

    const { html, headings } = renderMarkdown(markdown);
    dom.reportBody.innerHTML = html;

    // Build sticky Table of Contents
    if (headings.length >= 2) {
      dom.reportToc.classList.remove('hidden');
      dom.reportTocNav.innerHTML = headings
        .map(
          (h) =>
            `<a href="#${UI.escapeHtml(h.id)}" class="toc-link is-h${h.level}">${UI.escapeHtml(h.text)}</a>`
        )
        .join('');
    } else {
      dom.reportToc.classList.add('hidden');
      dom.reportTocNav.innerHTML = '';
    }

    // Smooth highlight when clicking citation superscripts
    dom.reportBody.querySelectorAll('.citation-ref').forEach((link) => {
      link.addEventListener('click', (e) => {
        const targetId = link.getAttribute('href')?.slice(1);
        const targetEl = targetId ? document.getElementById(targetId) : null;
        if (targetEl) {
          e.preventDefault();
          targetEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
          dom.sourcesList.querySelectorAll('.source-item').forEach((el) => el.classList.remove('is-highlighted'));
          targetEl.classList.add('is-highlighted');
          setTimeout(() => targetEl.classList.remove('is-highlighted'), 1800);
        }
      });
    });

    renderSourcesPanel(markdown, sources, citationMap);
  }

  function renderSourcesPanel(markdown, sources = {}, citationMap = {}) {
    const entries = [];

    // Prefer ordered citationMap entries if available
    const reverseMap = {};
    Object.entries(citationMap || {}).forEach(([sid, num]) => {
      reverseMap[num] = sid;
    });

    const sourceKeys = Object.keys(sources || {});
    if (Object.keys(reverseMap).length > 0 && sourceKeys.length > 0) {
      Object.keys(reverseMap)
        .map(Number)
        .sort((a, b) => a - b)
        .forEach((num) => {
          const sid = reverseMap[num];
          const src = sources[sid];
          if (src) {
            entries.push({ num, title: src.title || src.url || sid, url: src.url || '' });
          }
        });
    } else if (sourceKeys.length > 0) {
      sourceKeys.forEach((sid, idx) => {
        const src = sources[sid];
        entries.push({ num: idx + 1, title: src.title || src.url || sid, url: src.url || '' });
      });
    } else {
      // Fallback: parse numbered references from markdown if present
      const refMatch = markdown.match(/##\s+References\s*\n([\s\S]*)$/i);
      if (refMatch) {
        const lines = refMatch[1].split('\n').map((l) => l.trim()).filter(Boolean);
        lines.forEach((line, idx) => {
          const linkMatch = line.match(/\[([^\]]+)\]\(([^)]+)\)/);
          const numMatch = line.match(/^\[?(\d+)\]?[.)\s]+/);
          const num = numMatch ? parseInt(numMatch[1], 10) : idx + 1;
          if (linkMatch) {
            entries.push({ num, title: linkMatch[1], url: linkMatch[2] });
          } else {
            entries.push({ num, title: line.replace(/^\[?\d+\]?[.)\s]+/, ''), url: '' });
          }
        });
      }
    }

    if (!entries.length) {
      dom.sourcesPanel.classList.add('hidden');
      dom.sourcesList.innerHTML = '';
      return;
    }

    dom.sourcesPanel.classList.remove('hidden');
    dom.sourcesCount.textContent = `${entries.length} source${entries.length !== 1 ? 's' : ''}`;
    dom.sourcesList.innerHTML = entries
      .map((item) => {
        let domain = '';
        if (item.url) {
          try {
            domain = new URL(item.url).hostname.replace(/^www\./, '');
          } catch {
            domain = item.url;
          }
        }
        return `<li class="source-item" id="source-${item.num}">
          <span class="source-index">[${item.num}]</span>
          <div class="source-content">
            ${
              item.url
                ? `<a class="source-title" href="${UI.escapeHtml(item.url)}" target="_blank" rel="noopener noreferrer">
                    <span>${UI.escapeHtml(item.title)}</span>
                    ${UI.Icon('external-link', 16)}
                  </a>`
                : `<span class="source-title">${UI.escapeHtml(item.title)}</span>`
            }
            ${domain ? `<div class="source-domain">${UI.escapeHtml(domain)}</div>` : ''}
          </div>
        </li>`;
      })
      .join('');
  }

  function copyReport() {
    if (!state.reportMarkdown) return;
    navigator.clipboard
      .writeText(state.reportMarkdown)
      .then(() => showToast('Report copied to clipboard', 'success'))
      .catch(() => showToast('Failed to copy report', 'error'));
  }

  function downloadReport() {
    if (!state.reportMarkdown) return;
    const blob = new Blob([state.reportMarkdown], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `research-report-${state.currentThreadId || 'output'}.md`;
    a.click();
    URL.revokeObjectURL(url);
    showToast('Report exported', 'success');
  }

  // ── Markdown Renderer ────────────────────────────────────────────────────
  function renderMarkdown(md) {
    if (!md) return { html: '', headings: [] };

    const headings = [];
    const usedIds = new Set();
    const makeId = (text) => {
      let base = text
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-|-$/g, '') || 'section';
      let id = base;
      let i = 2;
      while (usedIds.has(id)) {
        id = `${base}-${i++}`;
      }
      usedIds.add(id);
      return id;
    };

    let html = md.replace(/\r\n/g, '\n');

    // Protect fenced code blocks before inline transforms
    const codeBlocks = [];
    html = html.replace(/```(\w*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(
        `<pre><code class="language-${UI.escapeHtml(lang)}">${UI.escapeHtml(code.trim())}</code></pre>`
      );
      return `@@CODEBLOCK_${idx}@@`;
    });

    // Inline code
    const inlineCodes = [];
    html = html.replace(/`([^`\n]+)`/g, (_, code) => {
      const idx = inlineCodes.length;
      inlineCodes.push(`<code>${UI.escapeHtml(code)}</code>`);
      return `@@INLINECODE_${idx}@@`;
    });

    // Markdown tables
    html = html.replace(
      /(?:^\|.+\|\s*\n)(?:^\|[\s:|-]+\|\s*\n)(?:^\|.+\|\s*(?:\n|$))+/gm,
      (tableBlock) => {
        const rows = tableBlock.trim().split('\n');
        if (rows.length < 2) return tableBlock;
        const parseCells = (row) =>
          row
            .trim()
            .replace(/^\|/, '')
            .replace(/\|$/, '')
            .split('|')
            .map((c) => c.trim());
        const headers = parseCells(rows[0]);
        const bodyRows = rows.slice(2).map(parseCells);
        const thead = `<thead><tr>${headers.map((h) => `<th>${h}</th>`).join('')}</tr></thead>`;
        const tbody = `<tbody>${bodyRows
          .map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join('')}</tr>`)
          .join('')}</tbody>`;
        return `<table>${thead}${tbody}</table>`;
      }
    );

    // Headings with IDs for sticky TOC
    html = html.replace(/^#### (.+)$/gm, '<h4>$1</h4>');
    html = html.replace(/^(#{1,3}) (.+)$/gm, (_, hashes, rawTitle) => {
      const level = hashes.length;
      const cleanTitle = rawTitle.replace(/[*_`]/g, '').trim();
      const id = makeId(cleanTitle);
      headings.push({ level, id, text: cleanTitle });
      return `<h${level} id="${id}">${rawTitle}</h${level}>`;
    });

    // Horizontal rules
    html = html.replace(/^---+$/gm, '<hr>');

    // Blockquotes
    html = html.replace(/^> (.+)$/gm, '<blockquote>$1</blockquote>');
    html = html.replace(/<\/blockquote>\n<blockquote>/g, '\n');

    // Bold and italic
    html = html.replace(/\*\*\*(.+?)\*\*\*/g, '<strong><em>$1</em></strong>');
    html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/\*(.+?)\*/g, '<em>$1</em>');
    html = html.replace(/__(.+?)__/g, '<strong>$1</strong>');
    html = html.replace(/_(.+?)_/g, '<em>$1</em>');

    // Links [text](url)
    html = html.replace(
      /\[([^\]]+)\]\(([^)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
    );

    // Superscript numeric citations like [1] or [1, 2]
    html = html.replace(/\[(\d+(?:\s*,\s*\d+)*)\](?!\()/g, (_, nums) => {
      const links = nums
        .split(',')
        .map((n) => n.trim())
        .filter(Boolean)
        .map(
          (n) =>
            `<a href="#source-${n}" class="citation-ref" title="View source ${n}">${n}</a>`
        )
        .join('');
      return `<sup class="citation-sup">${links}</sup>`;
    });

    // Unordered & ordered lists
    html = html.replace(/^(?:[-*+] .+\n?)+/gm, (match) => {
      const items = match
        .trim()
        .split('\n')
        .map((line) => `<li>${line.replace(/^[-*+] /, '')}</li>`)
        .join('');
      return `<ul>${items}</ul>`;
    });

    html = html.replace(/^(?:\d+\. .+\n?)+/gm, (match) => {
      const items = match
        .trim()
        .split('\n')
        .map((line) => `<li>${line.replace(/^\d+\. /, '')}</li>`)
        .join('');
      return `<ol>${items}</ol>`;
    });

    // Paragraphs
    const blockTags = ['<h', '<ul', '<ol', '<pre', '<blockquote', '<hr', '<table', '@@CODEBLOCK_'];
    html = html
      .split('\n\n')
      .map((block) => {
        const trimmed = block.trim();
        if (!trimmed) return '';
        const isBlock = blockTags.some((tag) => trimmed.startsWith(tag));
        return isBlock ? trimmed : `<p>${trimmed.replace(/\n/g, '<br>')}</p>`;
      })
      .join('\n');

    // Restore inline & fenced code blocks
    html = html.replace(/@@INLINECODE_(\d+)@@/g, (_, idx) => inlineCodes[Number(idx)] || '');
    html = html.replace(/@@CODEBLOCK_(\d+)@@/g, (_, idx) => codeBlocks[Number(idx)] || '');

    return { html, headings };
  }

  // ── Toast Notifications ──────────────────────────────────────────────────
  function showToast(message, type = 'info') {
    const iconName =
      type === 'success' ? 'check' : type === 'error' ? 'alert-circle' : 'info';
    const toast = document.createElement('div');
    toast.className = `toast toast--${type}`;
    toast.innerHTML = `
      <span class="toast-icon" aria-hidden="true">${UI.Icon(iconName, 16)}</span>
      <span>${UI.escapeHtml(message)}</span>
    `;
    dom.toastContainer.appendChild(toast);

    setTimeout(() => {
      toast.remove();
    }, 3500);
  }

  // ── Utilities ────────────────────────────────────────────────────────────
  function truncate(str, len) {
    if (!str) return '';
    return str.length > len ? str.slice(0, len) + '…' : str;
  }

  function getAgentIcon(name) {
    return AGENT_ICON_MAP[String(name || '').toLowerCase()] || 'settings';
  }

  function formatRelativeTime(tsMs) {
    if (!tsMs) return '';
    const diff = Date.now() - tsMs;
    const seconds = Math.floor(diff / 1000);
    if (seconds < 60) return 'Just now';
    const minutes = Math.floor(seconds / 60);
    if (minutes < 60) return `${minutes}m ago`;
    const hours = Math.floor(minutes / 60);
    if (hours < 24) return `${hours}h ago`;
    const days = Math.floor(hours / 24);
    if (days < 7) return `${days}d ago`;
    return new Date(tsMs).toLocaleDateString();
  }

  function loadJsonStorage(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function saveJsonStorage(key, val) {
    try {
      localStorage.setItem(key, JSON.stringify(val));
    } catch {
      // Ignore storage quota errors
    }
  }

  // ── Boot ─────────────────────────────────────────────────────────────────
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
