(function () {
  "use strict";

  const SESSION_KEY_STORAGE = "swage.console.apiKey";
  const THEME_STORAGE_KEY = "swage-theme";
  const SIDEBAR_STORAGE_KEY = "swage-sidebar-open";
  const SVG_NAMESPACE = "http://www.w3.org/2000/svg";
  const NARROW_QUERY = window.matchMedia("(max-width: 820px)");
  const DARK_QUERY = window.matchMedia("(prefers-color-scheme: dark)");

  const state = {
    modelId: "",
    contextLength: 0,
    conversation: [],
    activeAbort: null,
    pollTimer: null,
    toastTimer: null,
    autoScrollPinned: true,
    desktopSidebarOpen: true,
    runs: [],
    selectedRunId: null,
    selectedRunData: null,
    selectedMetric: "loss",
    runsLoaded: false,
    defaultsApplied: false,
  };

  const dom = {
    themeMeta: document.querySelector('meta[name="color-scheme"]'),
    topbar: document.querySelector(".topbar"),
    viewportCard: document.querySelector(".viewport-card"),
    topbarModel: document.getElementById("topbar-model"),
    composerModel: document.getElementById("composer-model"),
    statusText: document.getElementById("status-text"),
    telemetryKv: document.getElementById("telemetry-kv"),
    telemetryQueue: document.getElementById("telemetry-queue"),
    buttonSidebar: document.getElementById("button-sidebar"),
    buttonCloseSidebar: document.getElementById("button-close-sidebar"),
    sidebarRail: document.getElementById("sidebar-rail"),
    drawerBackdrop: document.getElementById("drawer-backdrop"),
    buttonTheme: document.getElementById("button-theme"),
    specBackend: document.getElementById("spec-backend"),
    specMode: document.getElementById("spec-mode"),
    specTemplate: document.getElementById("spec-template"),
    specTools: document.getElementById("spec-tools"),
    inputSystem: document.getElementById("input-system"),
    inputTemperature: document.getElementById("input-temperature"),
    inputMaxTokens: document.getElementById("input-max-tokens"),
    inputTopK: document.getElementById("input-top-k"),
    inputTopP: document.getElementById("input-top-p"),
    inputThinking: document.getElementById("input-thinking"),
    buttonQuickThink: document.getElementById("button-quick-think"),
    inputResponseFormat: document.getElementById("input-response-format"),
    composerFormatNote: document.getElementById("composer-format-note"),
    schemaWrap: document.getElementById("schema-wrap"),
    inputJsonSchema: document.getElementById("input-json-schema"),
    schemaError: document.getElementById("schema-error"),
    inputApiKey: document.getElementById("input-api-key"),
    buttonClear: document.getElementById("button-clear"),
    chatStage: document.getElementById("chat-stage"),
    messagesScroll: document.getElementById("messages-scroll"),
    messagesList: document.getElementById("messages-list"),
    chatEmpty: document.getElementById("chat-empty"),
    starterList: document.getElementById("starter-list"),
    buttonJumpBottom: document.getElementById("button-jump-bottom"),
    chatForm: document.getElementById("chat-form"),
    chatInput: document.getElementById("chat-input"),
    composerHint: document.getElementById("composer-hint"),
    buttonSend: document.getElementById("button-send"),
    buttonStop: document.getElementById("button-stop"),
    toastPill: document.getElementById("toast-pill"),
    tabButtons: Array.from(document.querySelectorAll('[role="tab"]')),
    tabPanels: Array.from(document.querySelectorAll('[role="tabpanel"]')),
    buttonRefreshRuns: document.getElementById("button-refresh-runs"),
    runsSubtitle: document.getElementById("runs-subtitle"),
    runsEmpty: document.getElementById("runs-empty"),
    runsEmptyMessage: document.getElementById("runs-empty-message"),
    runsEmptyCommand: document.getElementById("runs-empty-command"),
    runsGrid: document.getElementById("runs-grid"),
    runsList: document.getElementById("runs-list"),
    runDetailName: document.getElementById("run-detail-name"),
    runDetailMeta: document.getElementById("run-detail-meta"),
    metricButtons: Array.from(document.querySelectorAll(".metric-button")),
    chartReadout: document.getElementById("chart-readout"),
    telemetryChart: document.getElementById("telemetry-chart"),
    chartEmpty: document.getElementById("chart-empty"),
    runSummaryGrid: document.getElementById("run-summary-grid"),
    snippetCurl: document.getElementById("snippet-curl"),
    snippetPython: document.getElementById("snippet-python"),
    buttonCopyCurl: document.getElementById("button-copy-curl"),
    buttonCopyPython: document.getElementById("button-copy-python"),
    buttonCheckModels: document.getElementById("button-check-models"),
    modelsOutput: document.getElementById("models-output"),
  };

  function safeStorageGet(storage, key) {
    try {
      return storage.getItem(key);
    } catch (_error) {
      return null;
    }
  }

  function safeStorageSet(storage, key, value) {
    try {
      storage.setItem(key, value);
    } catch (_error) {
      // ignore blocked storage
    }
  }

  function safeStorageRemove(storage, key) {
    try {
      storage.removeItem(key);
    } catch (_error) {
      // ignore blocked storage
    }
  }

  function suppressTransitionsBriefly() {
    document.documentElement.classList.add("theme-switching");
    void document.documentElement.offsetHeight;
    window.requestAnimationFrame(function () {
      document.documentElement.classList.remove("theme-switching");
    });
  }

  function applyStoredTheme(storedTheme) {
    suppressTransitionsBriefly();
    if (storedTheme === "light" || storedTheme === "dark") {
      document.documentElement.dataset.theme = storedTheme;
      if (dom.themeMeta) {
        dom.themeMeta.content = storedTheme;
      }
      dom.buttonTheme.setAttribute(
        "aria-label",
        storedTheme === "dark" ? "Switch to light theme" : "Switch to dark theme"
      );
      dom.buttonTheme.title = storedTheme === "dark" ? "Light theme" : "Dark theme";
    } else {
      delete document.documentElement.dataset.theme;
      if (dom.themeMeta) {
        dom.themeMeta.content = "light dark";
      }
      const nextLabel = DARK_QUERY.matches ? "Switch to light theme" : "Switch to dark theme";
      dom.buttonTheme.setAttribute("aria-label", nextLabel);
      dom.buttonTheme.title = DARK_QUERY.matches ? "Light theme" : "Dark theme";
    }
  }

  function currentRenderedTheme() {
    const stored = safeStorageGet(window.localStorage, THEME_STORAGE_KEY);
    if (stored === "light" || stored === "dark") {
      return stored;
    }
    return DARK_QUERY.matches ? "dark" : "light";
  }

  function toggleTheme() {
    const target = currentRenderedTheme() === "dark" ? "light" : "dark";
    const systemTheme = DARK_QUERY.matches ? "dark" : "light";
    if (target === systemTheme) {
      safeStorageRemove(window.localStorage, THEME_STORAGE_KEY);
      applyStoredTheme(null);
      showToast("Theme: system");
    } else {
      safeStorageSet(window.localStorage, THEME_STORAGE_KEY, target);
      applyStoredTheme(target);
      showToast("Theme: " + target);
    }
  }

  function showToast(message) {
    if (!dom.toastPill) {
      return;
    }
    if (state.toastTimer !== null) {
      window.clearTimeout(state.toastTimer);
    }
    dom.toastPill.textContent = message;
    dom.toastPill.hidden = false;
    state.toastTimer = window.setTimeout(function () {
      dom.toastPill.hidden = true;
      state.toastTimer = null;
    }, 1800);
  }

  function setSidebarOpen(open, persistDesktop) {
    dom.sidebarRail.hidden = !open;
    dom.buttonSidebar.setAttribute("aria-expanded", open ? "true" : "false");
    if (NARROW_QUERY.matches) {
      dom.drawerBackdrop.hidden = !open;
      if (dom.topbar) {
        dom.topbar.inert = open;
      }
      if (dom.viewportCard) {
        dom.viewportCard.inert = open;
      }
      if (open) {
        dom.sidebarRail.setAttribute("role", "dialog");
        dom.sidebarRail.setAttribute("aria-modal", "true");
        dom.buttonCloseSidebar.focus();
      } else {
        dom.sidebarRail.removeAttribute("role");
        dom.sidebarRail.removeAttribute("aria-modal");
      }
    } else {
      dom.drawerBackdrop.hidden = true;
      dom.sidebarRail.removeAttribute("role");
      dom.sidebarRail.removeAttribute("aria-modal");
      if (dom.topbar) {
        dom.topbar.inert = false;
      }
      if (dom.viewportCard) {
        dom.viewportCard.inert = false;
      }
      if (persistDesktop) {
        state.desktopSidebarOpen = open;
        safeStorageSet(window.localStorage, SIDEBAR_STORAGE_KEY, open ? "1" : "0");
      }
    }
  }

  function syncSidebarForViewport() {
    if (NARROW_QUERY.matches) {
      setSidebarOpen(false, false);
    } else {
      setSidebarOpen(state.desktopSidebarOpen, false);
    }
  }

  function getApiKey() {
    return dom.inputApiKey.value.trim();
  }

  function buildAuthHeaders(extra) {
    const headers = Object.assign({}, extra || {});
    const key = getApiKey();
    if (key) {
      headers.Authorization = "Bearer " + key;
    }
    return headers;
  }

  function setStatus(label, tone) {
    dom.statusText.textContent = label;
    dom.statusText.dataset.tone = tone;
  }

  function syncThinkControls() {
    const enabled = Boolean(dom.inputThinking.checked);
    dom.buttonQuickThink.setAttribute("aria-pressed", enabled ? "true" : "false");
  }

  function syncFormatNote() {
    const format = dom.inputResponseFormat.value;
    if (format === "text") {
      dom.composerFormatNote.hidden = true;
      dom.composerFormatNote.textContent = "";
    } else {
      dom.composerFormatNote.hidden = false;
      dom.composerFormatNote.textContent = format === "json_schema" ? "JSON Schema" : "JSON";
    }
  }

  function resizeComposerInput() {
    dom.chatInput.style.height = "auto";
    const nextHeight = Math.min(Math.max(dom.chatInput.scrollHeight, 24), 180);
    dom.chatInput.style.height = nextHeight + "px";
  }

  function updateEmptyStage() {
    const hasMessages = dom.messagesList.querySelectorAll(".message").length > 0;
    dom.chatStage.dataset.empty = hasMessages ? "false" : "true";
    dom.chatEmpty.hidden = hasMessages;
    if (!hasMessages) {
      dom.buttonJumpBottom.hidden = true;
    }
  }

  function selectTab(targetTab, moveFocus) {
    for (const button of dom.tabButtons) {
      const isSelected = button === targetTab;
      button.setAttribute("aria-selected", isSelected ? "true" : "false");
      if (isSelected && moveFocus) {
        button.focus();
      }
    }
    for (const panel of dom.tabPanels) {
      const isActive = panel.getAttribute("aria-labelledby") === targetTab.id;
      if (isActive) {
        panel.hidden = false;
        panel.setAttribute("tabindex", "0");
      } else {
        panel.hidden = "until-found";
        panel.removeAttribute("tabindex");
      }
    }
    targetTab.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (targetTab.id === "tab-runs" && !state.runsLoaded) {
      loadRunsList();
    }
    if (targetTab.id === "tab-api") {
      updateApiSnippets();
    }
  }

  function bindTabs() {
    for (const button of dom.tabButtons) {
      button.addEventListener("click", function () {
        selectTab(button, false);
      });
      button.addEventListener("keydown", function (event) {
        const currentIndex = dom.tabButtons.indexOf(button);
        let nextIndex = -1;
        if (event.key === "ArrowRight") {
          nextIndex = (currentIndex + 1) % dom.tabButtons.length;
        } else if (event.key === "ArrowLeft") {
          nextIndex = (currentIndex - 1 + dom.tabButtons.length) % dom.tabButtons.length;
        } else if (event.key === "Home") {
          nextIndex = 0;
        } else if (event.key === "End") {
          nextIndex = dom.tabButtons.length - 1;
        }
        if (nextIndex >= 0) {
          event.preventDefault();
          selectTab(dom.tabButtons[nextIndex], true);
        }
      });
    }
    for (const panel of dom.tabPanels) {
      panel.addEventListener("beforematch", function () {
        const tabId = panel.getAttribute("aria-labelledby");
        const matchingTab = dom.tabButtons.find(function (button) {
          return button.id === tabId;
        });
        if (matchingTab) {
          selectTab(matchingTab, false);
        }
      });
    }
  }

  function createSvgElement(tag, attributes) {
    const node = document.createElementNS(SVG_NAMESPACE, tag);
    for (const key of Object.keys(attributes || {})) {
      node.setAttribute(key, String(attributes[key]));
    }
    return node;
  }

  function createActionIcon(pathData) {
    const svg = createSvgElement("svg", {
      viewBox: "0 0 24 24",
      fill: "none",
      stroke: "currentColor",
      "stroke-width": 1.8,
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
      "aria-hidden": "true",
    });
    svg.appendChild(createSvgElement("path", { d: pathData }));
    return svg;
  }

  function appendInlineText(parent, text) {
    let cursor = 0;
    while (cursor < text.length) {
      const openTick = text.indexOf("`", cursor);
      const openBold = text.indexOf("**", cursor);
      const openItalic = text.indexOf("*", cursor);

      const candidates = [];
      if (openTick !== -1) {
        candidates.push({ kind: "code", index: openTick });
      }
      if (openBold !== -1) {
        candidates.push({ kind: "bold", index: openBold });
      }
      if (openItalic !== -1 && openItalic !== openBold) {
        candidates.push({ kind: "italic", index: openItalic });
      }
      if (!candidates.length) {
        parent.appendChild(document.createTextNode(text.slice(cursor)));
        break;
      }
      candidates.sort(function (left, right) {
        return left.index - right.index;
      });
      const next = candidates[0];
      if (next.kind === "code") {
        const closeTick = text.indexOf("`", next.index + 1);
        if (closeTick === -1) {
          parent.appendChild(document.createTextNode(text.slice(cursor)));
          break;
        }
        if (next.index > cursor) {
          parent.appendChild(document.createTextNode(text.slice(cursor, next.index)));
        }
        const codeElement = document.createElement("code");
        codeElement.className = "inline-code";
        codeElement.textContent = text.slice(next.index + 1, closeTick);
        parent.appendChild(codeElement);
        cursor = closeTick + 1;
      } else if (next.kind === "bold") {
        const closeBold = text.indexOf("**", next.index + 2);
        if (closeBold === -1) {
          parent.appendChild(document.createTextNode(text.slice(cursor)));
          break;
        }
        if (next.index > cursor) {
          parent.appendChild(document.createTextNode(text.slice(cursor, next.index)));
        }
        const strongElement = document.createElement("strong");
        strongElement.textContent = text.slice(next.index + 2, closeBold);
        parent.appendChild(strongElement);
        cursor = closeBold + 2;
      } else {
        const closeItalic = text.indexOf("*", next.index + 1);
        if (closeItalic === -1 || closeItalic === next.index + 1) {
          parent.appendChild(document.createTextNode(text.slice(cursor, next.index + 1)));
          cursor = next.index + 1;
          continue;
        }
        if (next.index > cursor) {
          parent.appendChild(document.createTextNode(text.slice(cursor, next.index)));
        }
        const emElement = document.createElement("em");
        emElement.textContent = text.slice(next.index + 1, closeItalic);
        parent.appendChild(emElement);
        cursor = closeItalic + 1;
      }
    }
  }

  function copyText(text, button, defaultLabel) {
    if (!navigator.clipboard) {
      showToast("Clipboard unavailable");
      return;
    }
    navigator.clipboard.writeText(text).then(function () {
      if (button && defaultLabel) {
        button.textContent = "Copied";
        window.setTimeout(function () {
          button.textContent = defaultLabel;
        }, 1400);
      }
      showToast("Copied");
    }).catch(function () {
      showToast("Copy failed");
    });
  }

  function appendParagraphs(container, segment) {
    const cleaned = segment.replace(/^\n+|\n+$/g, "");
    if (!cleaned) {
      return;
    }
    const blocks = cleaned.split(/\n{2,}/);
    for (const block of blocks) {
      const lines = block.split("\n");
      const trimmedFirst = lines[0].trim();

      if (lines.length === 1) {
        const headingMatch = trimmedFirst.match(/^(#{1,3})\s+(.*)$/);
        if (headingMatch) {
          const level = headingMatch[1].length;
          const heading = document.createElement(level === 1 ? "h2" : "h3");
          heading.className = "prose-heading prose-h" + level;
          appendInlineText(heading, headingMatch[2]);
          container.appendChild(heading);
          continue;
        }
      }

      const allBullets = lines.every(function (line) {
        return /^[-*]\s+/.test(line.trim());
      });
      if (allBullets) {
        const list = document.createElement("ul");
        list.className = "prose-list";
        for (const line of lines) {
          const item = document.createElement("li");
          appendInlineText(item, line.trim().replace(/^[-*]\s+/, ""));
          list.appendChild(item);
        }
        container.appendChild(list);
        continue;
      }

      const allNumbered = lines.every(function (line) {
        return /^\d+\.\s+/.test(line.trim());
      });
      if (allNumbered) {
        const list = document.createElement("ol");
        list.className = "prose-list";
        for (const line of lines) {
          const item = document.createElement("li");
          appendInlineText(item, line.trim().replace(/^\d+\.\s+/, ""));
          list.appendChild(item);
        }
        container.appendChild(list);
        continue;
      }

      const allQuotes = lines.every(function (line) {
        return /^>\s?/.test(line.trim());
      });
      if (allQuotes) {
        const quote = document.createElement("blockquote");
        quote.className = "prose-quote";
        const quoteText = lines
          .map(function (line) {
            return line.trim().replace(/^>\s?/, "");
          })
          .join("\n");
        appendInlineText(quote, quoteText);
        container.appendChild(quote);
        continue;
      }

      const paragraph = document.createElement("p");
      paragraph.className = "message-paragraph";
      appendInlineText(paragraph, block);
      container.appendChild(paragraph);
    }
  }

  function renderMarkdownSafe(container, rawText) {
    container.textContent = "";
    if (!rawText) {
      return;
    }
    const fenceRegex = /```([a-zA-Z0-9_-]*)\n?([\s\S]*?)```/g;
    let lastIndex = 0;
    let match;
    while ((match = fenceRegex.exec(rawText)) !== null) {
      const before = rawText.slice(lastIndex, match.index);
      appendParagraphs(container, before);
      const language = match[1] || "code";
      const snippet = match[2].replace(/\n$/, "");
      const block = document.createElement("div");
      block.className = "code-block";

      const header = document.createElement("div");
      header.className = "code-block-header";
      const langLabel = document.createElement("span");
      langLabel.textContent = language;
      const copyButton = document.createElement("button");
      copyButton.type = "button";
      copyButton.className = "code-copy-button";
      copyButton.textContent = "Copy";
      copyButton.addEventListener("click", function () {
        copyText(snippet, copyButton, "Copy");
      });
      header.appendChild(langLabel);
      header.appendChild(copyButton);

      const preElement = document.createElement("pre");
      const codeElement = document.createElement("code");
      codeElement.textContent = snippet;
      preElement.appendChild(codeElement);

      block.appendChild(header);
      block.appendChild(preElement);
      container.appendChild(block);
      lastIndex = fenceRegex.lastIndex;
    }
    appendParagraphs(container, rawText.slice(lastIndex));
  }

  function updateScrollJumpButton() {
    const distanceFromBottom =
      dom.messagesScroll.scrollHeight - dom.messagesScroll.scrollTop - dom.messagesScroll.clientHeight;
    const isNearBottom = distanceFromBottom <= 80;
    state.autoScrollPinned = isNearBottom;
    const hasMessages = dom.chatStage.dataset.empty === "false";
    dom.buttonJumpBottom.hidden = !hasMessages || isNearBottom;
  }

  function scrollMessagesToBottom(force) {
    if (!force && !state.autoScrollPinned) {
      return;
    }
    dom.messagesScroll.scrollTop = dom.messagesScroll.scrollHeight;
    updateScrollJumpButton();
  }

  function appendUserBubble(text, turnIndex) {
    const wrapper = document.createElement("article");
    wrapper.className = "message message-user";
    wrapper.dataset.turnIndex = String(turnIndex);
    const body = document.createElement("div");
    body.className = "message-body";
    body.textContent = text;
    wrapper.appendChild(body);
    dom.messagesList.appendChild(wrapper);
    updateEmptyStage();
    scrollMessagesToBottom(true);
  }

  function createAssistantBubble(userPrompt, turnIndex) {
    const wrapper = document.createElement("article");
    wrapper.className = "message message-assistant";
    wrapper.dataset.turnIndex = String(turnIndex);

    const reasoningDetails = document.createElement("details");
    reasoningDetails.className = "reasoning-details";
    reasoningDetails.hidden = true;
    reasoningDetails.open = true;
    let userToggledReasoning = false;
    reasoningDetails.addEventListener("toggle", function () {
      if (reasoningDetails.dataset.autoClosing === "1") {
        reasoningDetails.dataset.autoClosing = "0";
        return;
      }
      userToggledReasoning = true;
    });

    const reasoningSummary = document.createElement("summary");
    reasoningSummary.className = "reasoning-summary";
    const chevron = createSvgElement("svg", {
      class: "reasoning-chevron",
      viewBox: "0 0 24 24",
      fill: "none",
      stroke: "currentColor",
      "stroke-width": 2,
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
      "aria-hidden": "true",
    });
    chevron.appendChild(createSvgElement("path", { d: "M9 18l6-6-6-6" }));
    const reasoningLabel = document.createElement("span");
    reasoningLabel.textContent = "Thinking";
    reasoningSummary.appendChild(chevron);
    reasoningSummary.appendChild(reasoningLabel);

    const reasoningBody = document.createElement("div");
    reasoningBody.className = "reasoning-body";
    reasoningDetails.appendChild(reasoningSummary);
    reasoningDetails.appendChild(reasoningBody);

    const body = document.createElement("div");
    body.className = "message-body";

    const footer = document.createElement("div");
    footer.className = "message-footer";
    const telemetry = document.createElement("div");
    telemetry.className = "message-telemetry";
    const actions = document.createElement("div");
    actions.className = "message-actions";
    actions.hidden = true;

    let latestAnswer = "";
    const copyButton = document.createElement("button");
    copyButton.type = "button";
    copyButton.className = "action-icon-button";
    copyButton.setAttribute("aria-label", "Copy response");
    copyButton.title = "Copy response";
    copyButton.appendChild(createActionIcon("M8 8h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2V10a2 2 0 0 1 2-2zM16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"));
    copyButton.addEventListener("click", function () {
      if (latestAnswer) {
        copyText(latestAnswer);
      }
    });

    const retryButton = document.createElement("button");
    retryButton.type = "button";
    retryButton.className = "action-icon-button";
    retryButton.setAttribute("aria-label", "Retry turn");
    retryButton.title = "Retry turn";
    retryButton.appendChild(createActionIcon("M3 12a9 9 0 1 0 3-6.7L3 8M3 3v5h5"));
    retryButton.addEventListener("click", function () {
      if (state.activeAbort || !userPrompt) {
        return;
      }
      const targetTurn = Number(wrapper.dataset.turnIndex);
      if (Number.isFinite(targetTurn) && targetTurn >= 0) {
        state.conversation = state.conversation.slice(0, targetTurn * 2);
        const nodes = Array.from(dom.messagesList.querySelectorAll("[data-turn-index]"));
        for (const node of nodes) {
          if (Number(node.dataset.turnIndex) >= targetTurn) {
            node.remove();
          }
        }
      }
      submitPrompt(userPrompt);
    });

    actions.appendChild(copyButton);
    actions.appendChild(retryButton);
    footer.appendChild(telemetry);
    footer.appendChild(actions);

    wrapper.appendChild(reasoningDetails);
    wrapper.appendChild(body);
    wrapper.appendChild(footer);
    dom.messagesList.appendChild(wrapper);
    updateEmptyStage();
    scrollMessagesToBottom(false);

    let pendingRenderFrame = null;
    let pendingRenderText = "";
    function scheduleMarkdownRender(text) {
      pendingRenderText = text;
      if (pendingRenderFrame !== null) {
        return;
      }
      pendingRenderFrame = window.requestAnimationFrame(function () {
        pendingRenderFrame = null;
        renderMarkdownSafe(body, pendingRenderText);
        scrollMessagesToBottom(false);
      });
    }

    return {
      updateReasoning: function (text) {
        if (!text) {
          return;
        }
        reasoningDetails.hidden = false;
        reasoningLabel.className = "shimmer-text";
        reasoningLabel.textContent = "Thinking...";
        reasoningBody.textContent = text;
        scrollMessagesToBottom(false);
      },
      autoCollapseReasoning: function () {
        reasoningLabel.className = "";
        reasoningLabel.textContent = "Reasoning";
        if (!reasoningDetails.hidden && reasoningDetails.open && !userToggledReasoning) {
          reasoningDetails.dataset.autoClosing = "1";
          reasoningDetails.open = false;
        }
      },
      updateContent: function (text) {
        latestAnswer = text;
        scheduleMarkdownRender(text);
      },
      flushContent: function (text) {
        latestAnswer = text;
        if (pendingRenderFrame !== null) {
          window.cancelAnimationFrame(pendingRenderFrame);
          pendingRenderFrame = null;
        }
        renderMarkdownSafe(body, text);
        scrollMessagesToBottom(false);
      },
      setError: function (message) {
        const errorElement = document.createElement("p");
        errorElement.className = "message-error";
        errorElement.textContent = message;
        body.appendChild(errorElement);
        actions.hidden = false;
        scrollMessagesToBottom(false);
      },
      setTelemetry: function (text) {
        telemetry.textContent = text;
        actions.hidden = false;
      },
    };
  }

  function updateApiSnippets() {
    const origin = window.location.origin;
    const rawModel = state.modelId || "model";
    const escapedModel = rawModel.replace(/\\/g, "\\\\").replace(/"/g, '\\"');
    const enteredKey = dom.inputApiKey.value.trim();
    const authFlag = enteredKey ? ' -H "Authorization: Bearer ' + enteredKey + '"' : "";
    const jsonPayload = '{"model":"' + escapedModel + '","stream":true,"messages":[{"role":"user","content":"Hello"}]}';
    const curlBody = jsonPayload.replace(/"/g, '\\"');
    dom.snippetCurl.textContent =
      'curl "' + origin + '/v1/chat/completions" -H "Content-Type: application/json"' + authFlag + ' -d "' + curlBody + '"';
    dom.snippetPython.textContent = [
      "from openai import OpenAI",
      "",
      'client = OpenAI(base_url="' + origin + '/v1", api_key="' + (enteredKey ? enteredKey.replace(/"/g, '\\"') : "SWAGE_API_KEY") + '")',
      "response = client.chat.completions.create(",
      '    model="' + escapedModel + '",',
      '    messages=[{"role": "user", "content": "Hello"}],',
      ")",
      "print(response.choices[0].message.content)",
    ].join("\n");
  }

  async function pollHealth() {
    if (document.visibilityState !== "visible") {
      return;
    }
    try {
      const response = await fetch("/health", { cache: "no-store" });
      if (!response.ok) {
        setStatus("ERROR", "error");
        return;
      }
      const payload = await response.json();
      state.modelId = payload.model || state.modelId || "local";
      state.contextLength = Number(payload.context_length || 0);
      if (state.contextLength > 0) {
        dom.inputMaxTokens.max = String(state.contextLength);
        if (Number(dom.inputMaxTokens.value) > state.contextLength) {
          dom.inputMaxTokens.value = String(state.contextLength);
        }
      }
      if (!state.defaultsApplied) {
        if (typeof payload.thinking_default === "boolean") {
          dom.inputThinking.checked = payload.thinking_default;
          syncThinkControls();
        }
        if (typeof payload.default_temperature === "number") {
          dom.inputTemperature.value = String(payload.default_temperature);
        }
        if (typeof payload.default_max_tokens === "number") {
          const capped = state.contextLength > 0
            ? Math.min(payload.default_max_tokens, state.contextLength)
            : payload.default_max_tokens;
          dom.inputMaxTokens.value = String(capped);
        }
        if (typeof payload.default_top_k === "number") {
          dom.inputTopK.value = String(payload.default_top_k);
        }
        if (typeof payload.default_top_p === "number") {
          dom.inputTopP.value = String(payload.default_top_p);
        }
        state.defaultsApplied = true;
      }
      dom.topbarModel.textContent = state.modelId;
      dom.composerModel.textContent = state.modelId;
      dom.specBackend.textContent = payload.backend || "unknown";
      dom.specMode.textContent = payload.speculative || "none";
      dom.specTemplate.textContent = payload.template || "auto";
      dom.specTools.textContent = payload.tool_format || "none";
      const kvLen = Number(payload.kv_len || 0);
      const queued = Number(payload.queued_requests || 0);
      const active = Number(payload.active_requests || 0);
      dom.telemetryKv.textContent = "kv " + kvLen + "/" + state.contextLength;
      dom.telemetryQueue.textContent = "q " + queued;
      if (state.activeAbort || active > 0) {
        setStatus("STREAMING", "active");
      } else {
        setStatus("READY", "ok");
      }
      updateApiSnippets();
    } catch (_error) {
      setStatus("OFFLINE", "error");
    }
  }

  function startHealthPolling() {
    if (state.pollTimer !== null) {
      window.clearInterval(state.pollTimer);
    }
    state.pollTimer = window.setInterval(pollHealth, 3000);
  }

  function setGenerating(running) {
    dom.buttonSend.disabled = running;
    dom.buttonSend.hidden = running;
    dom.buttonStop.hidden = !running;
    dom.composerHint.hidden = !running;
    dom.composerHint.textContent = running ? "Streaming (Esc stops)" : "";
    if (running) {
      setStatus("STREAMING", "active");
    }
  }

  function buildRequestMessages(userText) {
    const messages = [];
    const systemPrompt = dom.inputSystem.value.trim();
    if (systemPrompt) {
      messages.push({ role: "system", content: systemPrompt });
    }
    for (const item of state.conversation) {
      messages.push(item);
    }
    messages.push({ role: "user", content: userText });
    return messages;
  }

  async function submitPrompt(rawText) {
    const text = rawText.trim();
    if (!text || state.activeAbort) {
      return;
    }
    let responseFormatPayload = null;
    const selectedFormat = dom.inputResponseFormat.value;
    dom.schemaError.hidden = true;
    dom.schemaError.textContent = "";
    if (selectedFormat === "json_object") {
      responseFormatPayload = { type: "json_object" };
    } else if (selectedFormat === "json_schema") {
      const schemaRaw = dom.inputJsonSchema.value.trim();
      if (!schemaRaw) {
        dom.schemaError.textContent = "Enter a valid JSON schema object.";
        dom.schemaError.hidden = false;
        return;
      }
      try {
        const parsedSchema = JSON.parse(schemaRaw);
        responseFormatPayload = {
          type: "json_schema",
          json_schema: {
            name: "console_response",
            strict: true,
            schema: parsedSchema,
          },
        };
      } catch (parseError) {
        dom.schemaError.textContent = "Invalid schema JSON: " + parseError.message;
        dom.schemaError.hidden = false;
        return;
      }
    }
    dom.chatInput.value = "";
    resizeComposerInput();
    state.autoScrollPinned = true;
    const turnIndex = Math.floor(state.conversation.length / 2);
    appendUserBubble(text, turnIndex);
    const bubble = createAssistantBubble(text, turnIndex);
    const requestMessages = buildRequestMessages(text);
    const controller = new AbortController();
    state.activeAbort = controller;
    setGenerating(true);

    const requestBody = {
      model: state.modelId || "default",
      messages: requestMessages,
      stream: true,
      stream_options: { include_usage: true },
      temperature: Number(dom.inputTemperature.value),
      max_tokens: Number(dom.inputMaxTokens.value),
      top_k: Number(dom.inputTopK.value),
      top_p: Number(dom.inputTopP.value),
      chat_template_kwargs: { enable_thinking: dom.inputThinking.checked },
    };
    if (responseFormatPayload) {
      requestBody.response_format = responseFormatPayload;
    }

    const startedAt = performance.now();
    let firstTokenAt = null;
    let answerText = "";
    let reasoningText = "";
    let finishReason = "";
    let usage = null;
    let firstAnswerSeen = false;
    let streamErrored = false;

    try {
      const response = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: buildAuthHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify(requestBody),
        signal: controller.signal,
      });
      if (!response.ok) {
        const errorText = await response.text();
        bubble.setError("HTTP " + response.status + ": " + errorText);
        return;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let lineBuffer = "";

      while (true) {
        const readResult = await reader.read();
        if (readResult.done) {
          break;
        }
        lineBuffer += decoder.decode(readResult.value, { stream: true });
        const lines = lineBuffer.split("\n");
        lineBuffer = lines.pop() || "";
        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith("data:")) {
            continue;
          }
          const payloadText = line.slice(5).trim();
          if (payloadText === "[DONE]") {
            continue;
          }
          let chunk;
          try {
            chunk = JSON.parse(payloadText);
          } catch (_parseError) {
            continue;
          }
          if (chunk.error) {
            streamErrored = true;
            bubble.setError(chunk.error.message || "Streaming error");
            return;
          }
          if (chunk.usage) {
            usage = chunk.usage;
          }
          const choice = chunk.choices && chunk.choices[0];
          if (!choice) {
            continue;
          }
          if (choice.finish_reason) {
            finishReason = choice.finish_reason;
          }
          const delta = choice.delta || {};
          if (delta.reasoning_content) {
            if (firstTokenAt === null) {
              firstTokenAt = performance.now();
            }
            reasoningText += delta.reasoning_content;
            bubble.updateReasoning(reasoningText);
          }
          if (delta.content) {
            if (firstTokenAt === null) {
              firstTokenAt = performance.now();
            }
            if (!firstAnswerSeen) {
              firstAnswerSeen = true;
              bubble.autoCollapseReasoning();
            }
            answerText += delta.content;
            bubble.updateContent(answerText);
          }
        }
      }
      if (streamErrored) {
        return;
      }
      if (answerText) {
        bubble.flushContent(answerText);
      }

      const elapsedSeconds = Math.max((performance.now() - startedAt) / 1000, 0.001);
      const decodeSeconds = firstTokenAt !== null
        ? Math.max((performance.now() - firstTokenAt) / 1000, 0.001)
        : elapsedSeconds;
      const completionTokens = usage ? Number(usage.completion_tokens || 0) : 0;
      const promptTokens = usage ? Number(usage.prompt_tokens || 0) : 0;
      const cachedTokens =
        usage && usage.prompt_tokens_details
          ? Number(usage.prompt_tokens_details.cached_tokens || 0)
          : 0;
      const tokensPerSecond = completionTokens > 0 ? completionTokens / decodeSeconds : 0;
      const statsParts = [];
      if (completionTokens > 0) {
        statsParts.push(completionTokens + " tok");
        statsParts.push(tokensPerSecond.toFixed(1) + " tok/s");
      } else {
        statsParts.push(elapsedSeconds.toFixed(2) + "s");
      }
      if (promptTokens > 0) {
        statsParts.push("cached " + cachedTokens + "/" + promptTokens);
      }
      if (finishReason) {
        statsParts.push(finishReason);
      }
      bubble.setTelemetry(statsParts.join("   "));

      state.conversation.push({ role: "user", content: text });
      state.conversation.push({ role: "assistant", content: answerText });
    } catch (error) {
      if (error && error.name === "AbortError") {
        bubble.setTelemetry("stopped");
        if (answerText) {
          state.conversation.push({ role: "user", content: text });
          state.conversation.push({ role: "assistant", content: answerText });
        }
      } else {
        bubble.setError(String(error));
      }
    } finally {
      state.activeAbort = null;
      setGenerating(false);
      pollHealth();
    }
  }

  function formatNumber(value, decimals) {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      return "n/a";
    }
    return value.toFixed(decimals);
  }

  function metricSeriesForRun(runData, metric) {
    const points = Array.isArray(runData && runData.points) ? runData.points : [];
    const series = [];
    if (metric === "loss") {
      const trainData = points
        .filter(function (point) { return typeof point.train_loss === "number"; })
        .map(function (point) { return { step: point.step, value: point.train_loss }; });
      const validData = points
        .filter(function (point) { return typeof point.valid_loss === "number"; })
        .map(function (point) { return { step: point.step, value: point.valid_loss }; });
      if (trainData.length) {
        series.push({ label: "train_loss", color: "var(--molten)", data: trainData });
      }
      if (validData.length) {
        series.push({ label: "valid_loss", color: "var(--info)", data: validData });
      }
    } else if (metric === "reward") {
      const rewardData = points
        .filter(function (point) { return typeof point.reward === "number"; })
        .map(function (point) { return { step: point.step, value: point.reward }; });
      const passData = points
        .filter(function (point) { return typeof point.pass_rate === "number"; })
        .map(function (point) { return { step: point.step, value: point.pass_rate }; });
      if (rewardData.length) {
        series.push({ label: "reward", color: "var(--ok)", data: rewardData });
      }
      if (passData.length) {
        series.push({ label: "pass_rate", color: "var(--info)", data: passData });
      }
    } else if (metric === "throughput") {
      const speedData = points
        .filter(function (point) { return typeof point.tok_s === "number"; })
        .map(function (point) { return { step: point.step, value: point.tok_s }; });
      if (speedData.length) {
        series.push({ label: "tok/s", color: "var(--fg)", data: speedData });
      }
    }
    return series;
  }

  function renderChart(runData) {
    const svg = dom.telemetryChart;
    svg.textContent = "";
    const seriesList = metricSeriesForRun(runData, state.selectedMetric);
    if (!seriesList.length) {
      dom.chartEmpty.hidden = false;
      svg.style.display = "none";
      dom.chartReadout.textContent = "No points recorded for this metric";
      return;
    }
    dom.chartEmpty.hidden = true;
    svg.style.display = "block";
    dom.chartReadout.textContent = seriesList
      .map(function (series) { return series.label; })
      .join(" / ") + " (hover points for values)";

    const width = 760;
    const height = 260;
    const marginLeft = 56;
    const marginRight = 20;
    const marginTop = 18;
    const marginBottom = 34;
    const plotWidth = width - marginLeft - marginRight;
    const plotHeight = height - marginTop - marginBottom;

    let minStep = Infinity;
    let maxStep = -Infinity;
    let minVal = Infinity;
    let maxVal = -Infinity;
    for (const series of seriesList) {
      for (const point of series.data) {
        minStep = Math.min(minStep, point.step);
        maxStep = Math.max(maxStep, point.step);
        minVal = Math.min(minVal, point.value);
        maxVal = Math.max(maxVal, point.value);
      }
    }
    if (minStep === maxStep) {
      maxStep = minStep + 1;
    }
    if (minVal === maxVal) {
      minVal -= 0.5;
      maxVal += 0.5;
    } else {
      const pad = (maxVal - minVal) * 0.08;
      minVal -= pad;
      maxVal += pad;
    }

    function mapX(step) {
      return marginLeft + ((step - minStep) / (maxStep - minStep)) * plotWidth;
    }

    function mapY(value) {
      return marginTop + (1 - (value - minVal) / (maxVal - minVal)) * plotHeight;
    }

    for (let gridIndex = 0; gridIndex <= 4; gridIndex += 1) {
      const ratio = gridIndex / 4;
      const yPos = marginTop + ratio * plotHeight;
      const tickValue = maxVal - ratio * (maxVal - minVal);
      svg.appendChild(
        createSvgElement("line", {
          x1: marginLeft,
          y1: yPos,
          x2: width - marginRight,
          y2: yPos,
          stroke: "var(--line)",
          "stroke-width": 1,
        })
      );
      const label = createSvgElement("text", {
        x: marginLeft - 8,
        y: yPos + 4,
        "text-anchor": "end",
        fill: "var(--subtle)",
        "font-family": "var(--font-mono)",
        "font-size": 10.5,
      });
      label.textContent = formatNumber(tickValue, Math.abs(tickValue) >= 10 ? 1 : 3);
      svg.appendChild(label);
    }

    const stepStartLabel = createSvgElement("text", {
      x: marginLeft,
      y: height - 10,
      "text-anchor": "start",
      fill: "var(--subtle)",
      "font-family": "var(--font-mono)",
      "font-size": 10.5,
    });
    stepStartLabel.textContent = "step " + minStep;
    svg.appendChild(stepStartLabel);

    const stepEndLabel = createSvgElement("text", {
      x: width - marginRight,
      y: height - 10,
      "text-anchor": "end",
      fill: "var(--subtle)",
      "font-family": "var(--font-mono)",
      "font-size": 10.5,
    });
    stepEndLabel.textContent = "step " + maxStep;
    svg.appendChild(stepEndLabel);

    for (const series of seriesList) {
      const pathSegments = series.data.map(function (point, index) {
        return (index === 0 ? "M" : "L") + mapX(point.step).toFixed(1) + "," + mapY(point.value).toFixed(1);
      });
      svg.appendChild(
        createSvgElement("path", {
          d: pathSegments.join(" "),
          fill: "none",
          stroke: series.color,
          "stroke-width": 1.8,
        })
      );
      for (const point of series.data) {
        const dot = createSvgElement("circle", {
          cx: mapX(point.step).toFixed(1),
          cy: mapY(point.value).toFixed(1),
          r: 3.5,
          fill: series.color,
          stroke: "var(--surface)",
          "stroke-width": 1.2,
          tabindex: 0,
        });
        const announce = function () {
          dom.chartReadout.textContent =
            series.label + "  step " + point.step + "  value " + formatNumber(point.value, 4);
        };
        dot.addEventListener("mouseenter", announce);
        dot.addEventListener("focus", announce);
        svg.appendChild(dot);
      }
    }
  }

  function renderSummaryGrid(summary) {
    dom.runSummaryGrid.textContent = "";
    const keys = Object.keys(summary || {});
    if (!keys.length) {
      return;
    }
    for (const key of keys) {
      const cell = document.createElement("div");
      cell.className = "summary-cell";
      const term = document.createElement("dt");
      term.textContent = key;
      const definition = document.createElement("dd");
      const value = summary[key];
      definition.textContent =
        typeof value === "number" && !Number.isInteger(value) ? value.toFixed(4) : String(value);
      cell.appendChild(term);
      cell.appendChild(definition);
      dom.runSummaryGrid.appendChild(cell);
    }
  }

  function selectDefaultMetric(kind) {
    if (kind === "grpo") {
      setMetric("reward");
    } else {
      setMetric("loss");
    }
  }

  function setMetric(metric) {
    state.selectedMetric = metric;
    for (const button of dom.metricButtons) {
      button.setAttribute("aria-pressed", button.dataset.metric === metric ? "true" : "false");
    }
    if (state.selectedRunData) {
      renderChart(state.selectedRunData);
    }
  }

  async function selectRun(runId) {
    state.selectedRunId = runId;
    for (const button of dom.runsList.querySelectorAll(".run-row")) {
      button.setAttribute("aria-selected", button.dataset.runId === runId ? "true" : "false");
    }
    try {
      const response = await fetch("/ui/runs/" + encodeURIComponent(runId), {
        headers: buildAuthHeaders(),
        cache: "no-store",
      });
      if (!response.ok) {
        dom.runDetailName.textContent = runId;
        dom.runDetailMeta.textContent = "Failed to load run (HTTP " + response.status + ")";
        return;
      }
      const payload = await response.json();
      state.selectedRunData = payload;
      dom.runDetailName.textContent = payload.name || runId;
      dom.runDetailMeta.textContent =
        (payload.kind || "unknown") + "   " + (payload.points ? payload.points.length : 0) + " points";
      selectDefaultMetric(payload.kind);
      renderSummaryGrid(payload.summary);
    } catch (error) {
      dom.runDetailName.textContent = runId;
      dom.runDetailMeta.textContent = "Network error loading run: " + String(error);
    }
  }

  async function loadRunsList() {
    state.runsLoaded = true;
    try {
      const response = await fetch("/ui/runs", {
        headers: buildAuthHeaders(),
        cache: "no-store",
      });
      if (!response.ok) {
        dom.runsEmpty.hidden = false;
        dom.runsGrid.hidden = true;
        dom.runsEmptyMessage.textContent =
          response.status === 401
            ? "Unauthorized. Enter your Bearer API key in the sidebar first."
            : "Failed to load runs (HTTP " + response.status + ").";
        return;
      }
      const payload = await response.json();
      if (!payload.enabled) {
        dom.runsEmpty.hidden = false;
        dom.runsGrid.hidden = true;
        dom.runsEmptyMessage.textContent = "No runs directory configured on this server.";
        dom.runsEmptyCommand.textContent = 'swage serve "' + (state.modelId || "<model>") + '" --runs-dir ./out';
        return;
      }
      dom.runsSubtitle.textContent = "Scanning " + (payload.runs_dir || "");
      state.runs = Array.isArray(payload.runs) ? payload.runs : [];
      if (!state.runs.length) {
        dom.runsEmpty.hidden = false;
        dom.runsGrid.hidden = true;
        dom.runsEmptyMessage.textContent = "No metrics.jsonl, metrics.json, or summary.json files found in this folder.";
        dom.runsEmptyCommand.textContent = payload.runs_dir || "./out";
        return;
      }
      dom.runsEmpty.hidden = true;
      dom.runsGrid.hidden = false;
      dom.runsList.textContent = "";
      for (const run of state.runs) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "run-row";
        button.dataset.runId = run.id;
        button.setAttribute("aria-selected", "false");
        const title = document.createElement("span");
        title.className = "run-row-name";
        title.textContent = run.name || run.id;
        const meta = document.createElement("span");
        meta.className = "run-row-meta";
        meta.textContent = (run.kind || "unknown") + "   " + Number(run.points_count || 0) + " pts";
        button.appendChild(title);
        button.appendChild(meta);
        button.addEventListener("click", function () {
          selectRun(run.id);
        });
        dom.runsList.appendChild(button);
      }
      const initialRunId = state.selectedRunId && state.runs.some(function (run) {
        return run.id === state.selectedRunId;
      })
        ? state.selectedRunId
        : state.runs[0].id;
      selectRun(initialRunId);
    } catch (error) {
      dom.runsEmpty.hidden = false;
      dom.runsGrid.hidden = true;
      dom.runsEmptyMessage.textContent = "Failed to reach /ui/runs: " + String(error);
    }
  }

  function bindEvents() {
    const savedTheme = safeStorageGet(window.localStorage, THEME_STORAGE_KEY);
    applyStoredTheme(savedTheme);
    window.addEventListener("storage", function (event) {
      if (event.key === THEME_STORAGE_KEY) {
        applyStoredTheme(event.newValue);
      }
    });
    if (typeof DARK_QUERY.addEventListener === "function") {
      DARK_QUERY.addEventListener("change", function () {
        if (!safeStorageGet(window.localStorage, THEME_STORAGE_KEY)) {
          applyStoredTheme(null);
        }
      });
    }
    dom.buttonTheme.addEventListener("click", toggleTheme);

    const savedSidebar = safeStorageGet(window.localStorage, SIDEBAR_STORAGE_KEY);
    state.desktopSidebarOpen = savedSidebar !== "0";
    syncSidebarForViewport();
    if (typeof NARROW_QUERY.addEventListener === "function") {
      NARROW_QUERY.addEventListener("change", syncSidebarForViewport);
    }

    dom.buttonSidebar.addEventListener("click", function () {
      setSidebarOpen(dom.sidebarRail.hidden, true);
    });
    dom.buttonCloseSidebar.addEventListener("click", function () {
      setSidebarOpen(false, true);
      dom.buttonSidebar.focus();
    });
    dom.drawerBackdrop.addEventListener("click", function () {
      setSidebarOpen(false, false);
      dom.buttonSidebar.focus();
    });

    const savedKey = safeStorageGet(window.sessionStorage, SESSION_KEY_STORAGE);
    if (savedKey) {
      dom.inputApiKey.value = savedKey;
    }
    dom.inputApiKey.addEventListener("input", function () {
      safeStorageSet(window.sessionStorage, SESSION_KEY_STORAGE, dom.inputApiKey.value);
      state.runsLoaded = false;
      updateApiSnippets();
    });

    dom.inputThinking.addEventListener("change", syncThinkControls);
    dom.buttonQuickThink.addEventListener("click", function () {
      dom.inputThinking.checked = !dom.inputThinking.checked;
      syncThinkControls();
      showToast(dom.inputThinking.checked ? "Thinking enabled" : "Thinking disabled");
    });

    dom.inputResponseFormat.addEventListener("change", function () {
      const showSchema = dom.inputResponseFormat.value === "json_schema";
      dom.schemaWrap.hidden = !showSchema;
      if (!showSchema) {
        dom.schemaError.hidden = true;
        dom.schemaError.textContent = "";
      }
      syncFormatNote();
    });

    dom.buttonClear.addEventListener("click", function () {
      if (state.activeAbort) {
        state.activeAbort.abort();
      }
      state.conversation = [];
      for (const child of Array.from(dom.messagesList.children)) {
        if (child !== dom.chatEmpty) {
          child.remove();
        }
      }
      updateEmptyStage();
      showToast("Chat cleared");
    });

    dom.starterList.addEventListener("click", function (event) {
      const button = event.target.closest(".starter-row");
      if (!button) {
        return;
      }
      submitPrompt(button.dataset.prompt || "");
    });

    dom.messagesScroll.addEventListener("scroll", updateScrollJumpButton);
    dom.buttonJumpBottom.addEventListener("click", function () {
      state.autoScrollPinned = true;
      scrollMessagesToBottom(true);
    });

    dom.chatForm.addEventListener("submit", function (event) {
      event.preventDefault();
      submitPrompt(dom.chatInput.value);
    });

    dom.chatInput.addEventListener("input", resizeComposerInput);
    dom.chatInput.addEventListener("keydown", function (event) {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        submitPrompt(dom.chatInput.value);
      }
    });

    document.addEventListener("keydown", function (event) {
      if ((event.ctrlKey || event.metaKey) && !event.shiftKey && event.key.toLowerCase() === "b") {
        event.preventDefault();
        setSidebarOpen(dom.sidebarRail.hidden, true);
        return;
      }
      if (event.key === "Escape") {
        if (state.activeAbort) {
          state.activeAbort.abort();
        } else if (NARROW_QUERY.matches && !dom.sidebarRail.hidden) {
          setSidebarOpen(false, false);
        }
      }
    });

    dom.buttonStop.addEventListener("click", function () {
      if (state.activeAbort) {
        state.activeAbort.abort();
      }
    });

    dom.buttonRefreshRuns.addEventListener("click", function () {
      loadRunsList();
    });

    for (const button of dom.metricButtons) {
      button.addEventListener("click", function () {
        setMetric(button.dataset.metric);
      });
    }

    dom.buttonCopyCurl.addEventListener("click", function () {
      copyText(dom.snippetCurl.textContent, dom.buttonCopyCurl, "Copy");
    });

    dom.buttonCopyPython.addEventListener("click", function () {
      copyText(dom.snippetPython.textContent, dom.buttonCopyPython, "Copy");
    });

    dom.buttonCheckModels.addEventListener("click", async function () {
      dom.modelsOutput.textContent = "Requesting /v1/models...";
      try {
        const response = await fetch("/v1/models", {
          headers: buildAuthHeaders(),
          cache: "no-store",
        });
        const text = await response.text();
        dom.modelsOutput.textContent = "HTTP " + response.status + "\n" + text;
      } catch (error) {
        dom.modelsOutput.textContent = String(error);
      }
    });

    document.addEventListener("visibilitychange", function () {
      if (document.visibilityState === "visible") {
        pollHealth();
      }
    });
  }

  bindTabs();
  bindEvents();
  setGenerating(false);
  syncThinkControls();
  syncFormatNote();
  updateEmptyStage();
  updateApiSnippets();
  pollHealth();
  startHealthPolling();
})();
