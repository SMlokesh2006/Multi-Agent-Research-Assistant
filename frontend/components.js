/* ==========================================================================
   Shared UI Components — Multi-Agent Research Assistant
   Consistent Lucide-style SVG icons (16 / 20 / 24 px, 1.75px stroke)
   Components: Button, Badge, Card, Stepper, TimelineItem, SessionListItem,
               SegmentedControl, StatRow, CriticVersionList, ReportSkeleton,
               ErrorBanner
   ========================================================================== */

(() => {
  'use strict';

  const ICON_PATHS = {
    plus: '<path d="M12 5v14M5 12h14"/>',
    search: '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    'arrow-right': '<path d="M5 12h14M13 6l6 6-6 6"/>',
    'arrow-down': '<path d="M12 5v14M6 13l6 6 6-6"/>',
    'chevron-left': '<path d="m15 18-6-6 6-6"/>',
    'chevron-right': '<path d="m9 18 6-6-6-6"/>',
    'chevron-down': '<path d="m6 9 6 6 6-6"/>',
    'panel-left': '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M9 3v18"/>',
    'panel-right': '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M15 3v18"/>',
    menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
    x: '<path d="M18 6 6 18M6 6l12 12"/>',
    check: '<path d="M20 6 9 17l-5-5"/>',
    square: '<rect width="12" height="12" x="6" y="6" rx="1.5"/>',
    copy: '<rect width="13" height="13" x="9" y="9" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/><path d="M12 15V3"/>',
    'file-text': '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><path d="M14 2v6h6"/><path d="M16 13H8"/><path d="M16 17H8"/><path d="M10 9H8"/>',
    'list-checks': '<path d="m3 17 2 2 4-4"/><path d="m3 7 2 2 4-4"/><path d="M13 6h8"/><path d="M13 12h8"/><path d="M13 18h8"/>',
    flask: '<path d="M10 2v7.31L4.89 18.6A2 2 0 0 0 6.64 21.5h10.72a2 2 0 0 0 1.75-2.9L14 9.31V2"/><path d="M8.5 2h7"/><path d="M7 16h10"/>',
    'pen-line': '<path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/>',
    scale: '<path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>',
    user: '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    users: '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    cpu: '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
    zap: '<path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/>',
    dna: '<path d="M2 15c6.667-6 13.333 0 20-6"/><path d="M9 22c1.798-1.998 2.518-3.995 2.807-5.993"/><path d="M15 2c-1.798 1.998-2.518 3.995-2.807 5.993"/><path d="m17 6-2.5-2.5"/><path d="m14 8-1-1"/><path d="m7 18 2.5 2.5"/><path d="m3.5 14.5.5.5"/><path d="m20 9 .5.5"/><path d="m6.5 12.5 1 1"/><path d="m16.5 10.5 1 1"/><path d="m10 16 1.5 1.5"/>',
    microscope: '<path d="M6 18h8"/><path d="M3 22h18"/><path d="M14 22a7 7 0 1 0 0-14h-1"/><path d="M9 14h2"/><path d="M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2Z"/><path d="M12 6V3a1 1 0 0 0-1-1H9a1 1 0 0 0-1 1v3"/>',
    'alert-triangle': '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    'alert-circle': '<circle cx="12" cy="12" r="10"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
    info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    'more-horizontal': '<circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/><circle cx="5" cy="12" r="1"/>',
    pencil: '<path d="M17 3a2.85 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/><path d="m15 5 4 4"/>',
    trash: '<path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/>',
    'external-link': '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><path d="M15 3h6v6"/><path d="M10 14 21 3"/>',
    'rotate-cw': '<path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/>',
    'book-open': '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
    sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>',
    moon: '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
    settings: '<path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/>',
    'git-branch': '<line x1="6" x2="6" y1="3" y2="15"/><circle cx="18" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M18 9a9 9 0 0 1-9 9"/>',
    clock: '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    folder: '<path d="M4 20h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.93a2 2 0 0 1-1.66-.9l-.82-1.2A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13c0 1.1.9 2 2 2Z"/>',
  };

  function escapeHtml(str) {
    if (typeof str !== 'string') return '';
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  /**
   * Icon: enforces consistent 16 / 20 / 24 px size scale and 1.75px stroke.
   */
  function Icon(name, size = 16, extraClass = '') {
    const allowedSize = size === 24 ? 24 : size === 20 ? 20 : 16;
    const paths = ICON_PATHS[name] || ICON_PATHS.info;
    const cls = extraClass ? `ui-icon ${extraClass}` : 'ui-icon';
    return `<svg class="${escapeHtml(cls)}" width="${allowedSize}" height="${allowedSize}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths}</svg>`;
  }

  /**
   * Button component
   */
  function Button({
    id = '',
    label = '',
    variant = 'secondary', // primary | secondary | ghost | danger
    size = 'md',           // sm | md
    icon = '',
    iconRight = '',
    disabled = false,
    ariaLabel = '',
    title = '',
    className = '',
    type = 'button',
    dataAttrs = '',
  }) {
    const idAttr = id ? `id="${escapeHtml(id)}"` : '';
    const titleAttr = title ? `title="${escapeHtml(title)}"` : '';
    const ariaAttr = ariaLabel ? `aria-label="${escapeHtml(ariaLabel)}"` : '';
    const disabledAttr = disabled ? 'disabled' : '';
    const iconOnly = !label && (icon || iconRight);
    const cls = [
      'ui-btn',
      `ui-btn--${variant}`,
      `ui-btn--${size}`,
      iconOnly ? 'ui-btn--icon' : '',
      className,
    ]
      .filter(Boolean)
      .join(' ');

    return `<button type="${escapeHtml(type)}" ${idAttr} class="${cls}" ${titleAttr} ${ariaAttr} ${disabledAttr} ${dataAttrs}>
      ${icon ? Icon(icon, 16) : ''}
      ${label ? `<span class="ui-btn__label">${escapeHtml(label)}</span>` : ''}
      ${iconRight ? Icon(iconRight, 16) : ''}
    </button>`;
  }

  /**
   * Badge component
   */
  function Badge({ label, tone = 'neutral', dot = false, className = '' }) {
    const cls = ['ui-badge', `ui-badge--${tone}`, className].filter(Boolean).join(' ');
    return `<span class="${cls}">
      ${dot ? '<span class="ui-badge__dot" aria-hidden="true"></span>' : ''}
      <span>${escapeHtml(label)}</span>
    </span>`;
  }

  /**
   * Card component
   */
  function Card({
    id = '',
    title = '',
    subtitle = '',
    actionsHtml = '',
    bodyHtml = '',
    footerHtml = '',
    className = '',
  }) {
    const idAttr = id ? `id="${escapeHtml(id)}"` : '';
    const headerHtml =
      title || actionsHtml
        ? `<div class="ui-card__header">
            <div class="ui-card__heading">
              ${title ? `<h2 class="ui-card__title">${escapeHtml(title)}</h2>` : ''}
              ${subtitle ? `<p class="ui-card__subtitle">${escapeHtml(subtitle)}</p>` : ''}
            </div>
            ${actionsHtml ? `<div class="ui-card__actions">${actionsHtml}</div>` : ''}
          </div>`
        : '';

    return `<section ${idAttr} class="ui-card ${escapeHtml(className)}">
      ${headerHtml}
      <div class="ui-card__body">${bodyHtml}</div>
      ${footerHtml ? `<div class="ui-card__footer">${footerHtml}</div>` : ''}
    </section>`;
  }

  /**
   * Stepper component (Planner, Searcher, Analyzer, Writer, Critic)
   * steps: [{ id, label, icon, state: 'pending'|'active'|'completed'|'error', elapsedText }]
   */
  function Stepper({ steps }) {
    return `<div class="ui-stepper" role="list" aria-label="Research pipeline stages">
      ${steps
        .map((step, idx) => {
          const isCompleted = step.state === 'completed';
          const isActive = step.state === 'active';
          const isError = step.state === 'error';

          let innerNode = Icon(step.icon, 16);
          if (isCompleted) innerNode = Icon('check', 16);
          else if (isActive) innerNode = '<span class="ui-spinner" aria-hidden="true"></span>';
          else if (isError) innerNode = Icon('alert-circle', 16);

          const tooltipText = step.elapsedText
            ? `${step.label}: ${step.elapsedText}`
            : `${step.label}: ${step.state}`;

          const connector =
            idx < steps.length - 1
              ? `<div class="ui-stepper__connector ${isCompleted ? 'is-completed' : ''}" aria-hidden="true"></div>`
              : '';

          return `<div class="ui-stepper__step is-${escapeHtml(step.state)}"
                       id="${escapeHtml(step.domId || '')}"
                       data-agent="${escapeHtml(step.id)}"
                       role="listitem"
                       title="${escapeHtml(tooltipText)}">
              <div class="ui-stepper__circle">${innerNode}</div>
              <span class="ui-stepper__label">${escapeHtml(step.label)}</span>
              ${step.elapsedText ? `<span class="ui-stepper__elapsed">${escapeHtml(step.elapsedText)}</span>` : ''}
            </div>${connector}`;
        })
        .join('')}
    </div>`;
  }

  /**
   * TimelineItem component (compact row for Live Activity)
   */
  function TimelineItem({
    agent,
    iconName = 'settings',
    timestamp,
    message,
    tone = 'neutral', // neutral | info | success | warning | error
    detailsHtml = '',
  }) {
    const hasDetails = Boolean(detailsHtml && detailsHtml.trim());
    return `<div class="ui-timeline-item ui-timeline-item--${escapeHtml(tone)}">
      <div class="ui-timeline-item__icon" aria-hidden="true">${Icon(iconName, 16)}</div>
      <div class="ui-timeline-item__content">
        <div class="ui-timeline-item__row">
          <span class="ui-timeline-item__agent">${escapeHtml(agent)}</span>
          <span class="ui-timeline-item__message" title="${escapeHtml(message)}">${escapeHtml(message)}</span>
          <span class="ui-timeline-item__time">${escapeHtml(timestamp)}</span>
          ${
            hasDetails
              ? `<button type="button" class="ui-timeline-item__toggle" aria-expanded="false" aria-label="Toggle event details">
                  ${Icon('chevron-down', 16)}
                </button>`
              : ''
          }
        </div>
        ${
          hasDetails
            ? `<div class="ui-timeline-item__details hidden">${detailsHtml}</div>`
            : ''
        }
      </div>
    </div>`;
  }

  /**
   * SessionListItem component (sidebar session entry with hover menu)
   */
  function SessionListItem({
    threadId,
    title,
    depthLabel,
    timeLabel,
    status = 'completed',
    isActive = false,
  }) {
    const statusDotClass =
      status === 'complete' || status === 'completed'
        ? 'is-success'
        : status === 'started' || status === 'in_progress' || status === 'running'
          ? 'is-info'
          : status === 'awaiting_human_review' || status === 'degraded'
            ? 'is-warning'
            : status === 'failed' || status === 'error'
              ? 'is-error'
              : 'is-neutral';

    const metaParts = [depthLabel, timeLabel].filter(Boolean).join(' · ');

    return `<div class="ui-session-item ${isActive ? 'is-active' : ''}"
                 data-thread-id="${escapeHtml(threadId)}"
                 role="button"
                 tabindex="0"
                 aria-current="${isActive ? 'page' : 'false'}">
      <span class="ui-status-dot ${statusDotClass}" title="${escapeHtml(status)}" aria-hidden="true"></span>
      <div class="ui-session-item__main">
        <div class="ui-session-item__title" title="${escapeHtml(title)}">${escapeHtml(title)}</div>
        <div class="ui-session-item__meta">${escapeHtml(metaParts)}</div>
      </div>
      <div class="ui-session-item__actions">
        <button type="button"
                class="ui-session-menu-btn"
                data-action="menu"
                data-thread-id="${escapeHtml(threadId)}"
                aria-label="Session options"
                aria-haspopup="menu"
                aria-expanded="false"
                title="Session options">
          ${Icon('more-horizontal', 16)}
        </button>
        <div class="ui-dropdown hidden" role="menu" data-menu-for="${escapeHtml(threadId)}">
          <button type="button" class="ui-dropdown__item" role="menuitem" data-action="rename" data-thread-id="${escapeHtml(threadId)}">
            ${Icon('pencil', 16)}
            <span>Rename</span>
          </button>
          <button type="button" class="ui-dropdown__item is-danger" role="menuitem" data-action="delete" data-thread-id="${escapeHtml(threadId)}">
            ${Icon('trash', 16)}
            <span>Delete</span>
          </button>
        </div>
      </div>
    </div>`;
  }

  /**
   * SegmentedControl component (e.g. Quick / Standard / Deep / Exhaustive)
   */
  function SegmentedControl({ id, ariaLabel, options, value }) {
    return `<div class="ui-segmented" id="${escapeHtml(id)}" role="radiogroup" aria-label="${escapeHtml(ariaLabel)}">
      ${options
        .map((opt) => {
          const selected = String(opt.value) === String(value);
          return `<button type="button"
                          class="ui-segmented__option ${selected ? 'is-selected' : ''}"
                          role="radio"
                          aria-checked="${selected ? 'true' : 'false'}"
                          data-value="${escapeHtml(String(opt.value))}"
                          title="${escapeHtml(opt.tooltip || '')}">
            <span>${escapeHtml(opt.label)}</span>
          </button>`;
        })
        .join('')}
    </div>`;
  }

  /**
   * StatRow component (Findings / Conflicts / Gaps compact row)
   */
  function StatRow({ findings = 0, conflicts = 0, gaps = 0, hasData = false }) {
    if (!hasData && findings === 0 && conflicts === 0 && gaps === 0) {
      return `<div class="ui-stat-empty">
        ${Icon('flask', 16)}
        <span>Analysis metrics will appear once evidence is evaluated.</span>
      </div>`;
    }

    const items = [
      { label: 'Findings', count: findings, tone: 'success' },
      { label: 'Conflicts', count: conflicts, tone: 'warning' },
      { label: 'Gaps', count: gaps, tone: 'error' },
    ];

    return `<div class="ui-stat-row" aria-label="Analysis summary metrics">
      ${items
        .map(
          (item) => `<div class="ui-stat-item">
          <span class="ui-stat-item__label">${escapeHtml(item.label)}</span>
          <span class="ui-stat-item__value">
            <span class="ui-status-dot is-${item.tone}" aria-hidden="true"></span>
            <span>${item.count}</span>
          </span>
        </div>`
        )
        .join('')}
    </div>`;
  }

  /**
   * CriticVersionList component (v1, v2, v3 with score & diff summary)
   */
  function CriticVersionList({ versions }) {
    if (!versions || !versions.length) {
      return '';
    }

    return `<div class="ui-critic-versions">
      <div class="ui-critic-versions__header">
        <span class="ui-section-eyebrow">Critic revisions</span>
        <span class="ui-mono-meta">${versions.length} version${versions.length !== 1 ? 's' : ''}</span>
      </div>
      <div class="ui-critic-versions__list">
        ${versions
          .map((v) => {
            const tone =
              v.verdict === 'approve'
                ? 'success'
                : v.verdict === 'error'
                  ? 'error'
                  : v.verdict === 'revise'
                    ? 'warning'
                    : 'neutral';
            const verdictLabel =
              v.verdict === 'approve'
                ? 'Approved'
                : v.verdict === 'error'
                  ? 'Error'
                  : v.verdict === 'revise'
                    ? 'Revised'
                    : 'Draft';

            const scoreText =
              typeof v.score === 'number' ? `${v.score}/10` : 'Pending';

            const metaChips = [];
            if (typeof v.issueCount === 'number') {
              metaChips.push(`${v.issueCount} issue${v.issueCount !== 1 ? 's' : ''}`);
            }
            if (typeof v.supportRate === 'number') {
              metaChips.push(`${Math.round(v.supportRate * 100)}% support`);
            }
            if (typeof v.coverage === 'number') {
              metaChips.push(`${Math.round(v.coverage * 100)}% coverage`);
            }

            return `<div class="ui-critic-version">
              <div class="ui-critic-version__top">
                <div class="ui-critic-version__id">
                  <span class="ui-version-tag">v${v.version}</span>
                  ${Badge({ label: verdictLabel, tone, dot: true })}
                </div>
                <div class="ui-critic-version__metrics">
                  <span class="ui-mono-meta">${escapeHtml(scoreText)}</span>
                  ${
                    metaChips.length
                      ? `<span class="ui-critic-version__sub">${escapeHtml(metaChips.join(' · '))}</span>`
                      : ''
                  }
                </div>
              </div>
              ${
                v.diffSummary
                  ? `<div class="ui-critic-diff">
                      ${
                        v.diffSummary.added > 0 || v.diffSummary.removed > 0
                          ? `<span class="ui-diff-plus">+${v.diffSummary.added}</span>
                             <span class="ui-diff-minus">-${v.diffSummary.removed}</span>`
                          : ''
                      }
                      <span class="ui-critic-diff__text">${escapeHtml(v.diffSummary.note)}</span>
                    </div>`
                  : ''
              }
            </div>`;
          })
          .join('')}
      </div>
    </div>`;
  }

  /**
   * ReportSkeleton component
   */
  function ReportSkeleton({ statusText = 'Generating report' }) {
    return `<div class="ui-report-skeleton" aria-busy="true" aria-label="${escapeHtml(statusText)}">
      <div class="ui-skeleton-status">
        <span class="ui-spinner" aria-hidden="true"></span>
        <span>${escapeHtml(statusText)}</span>
      </div>
      <div class="ui-skeleton ui-skeleton--title"></div>
      <div class="ui-skeleton ui-skeleton--line"></div>
      <div class="ui-skeleton ui-skeleton--line"></div>
      <div class="ui-skeleton ui-skeleton--line-short"></div>
      <div class="ui-skeleton ui-skeleton--heading"></div>
      <div class="ui-skeleton ui-skeleton--line"></div>
      <div class="ui-skeleton ui-skeleton--line"></div>
      <div class="ui-skeleton ui-skeleton--line-mid"></div>
    </div>`;
  }

  /**
   * ErrorBanner component (inline error with retry)
   */
  function ErrorBanner({ title = 'Research error', message, canRetry = true }) {
    return `<div class="ui-error-banner" role="alert">
      <div class="ui-error-banner__icon" aria-hidden="true">${Icon('alert-circle', 20)}</div>
      <div class="ui-error-banner__body">
        <div class="ui-error-banner__title">${escapeHtml(title)}</div>
        <div class="ui-error-banner__message">${escapeHtml(message)}</div>
      </div>
      ${
        canRetry
          ? Button({
              id: 'btnRetryResearch',
              label: 'Retry',
              variant: 'secondary',
              size: 'sm',
              icon: 'rotate-cw',
            })
          : ''
      }
    </div>`;
  }

  window.UI = {
    Icon,
    Button,
    Badge,
    Card,
    Stepper,
    TimelineItem,
    SessionListItem,
    SegmentedControl,
    StatRow,
    CriticVersionList,
    ReportSkeleton,
    ErrorBanner,
    escapeHtml,
  };
})();
