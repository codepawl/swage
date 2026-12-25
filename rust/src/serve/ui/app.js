(function () {
  "use strict";

  const SESSION_KEY_STORAGE = "swage.console.apiKey";
  const SVG_NAMESPACE = "http://www.w3.org/2000/svg";

  const state = {
    modelId: "",
    contextLength: 0,
    conversation: [],
    activeAbort: null,
    pollTimer: null,
    runs: [],
    selectedRunId: null,
    selectedRunData: null,
    selectedMetric: "loss",
    runsLoaded: false,
  };

  const dom = {
    topbarModel: document.getElementById("topbar-model"),
    statusText: document.getElementById("status-text"),
    telemetryKv: document.getElementById("telemetry-kv"),
    telemetryQueue: document.getElementById("telemetry-queue"),
    specBackend: document.getElementById("spec-backend"),
    specMode: document.getElementById("spec-mode"),
    specTemplate: document.getElementById("spec-template"),
    specTools: document.getElementById("spec-tools"),
    railDetails: document.getElementById("rail-details"),
    inputSystem: document.getElementById("input-system"),
    inputTemperature: document.getElementById("input-temperature"),
    inputMaxTokens: document.getElementById("input-max-tokens"),
    inputTopK: document.getElementById("input-top-k"),
    inputTopP: document.getElementById("input-top-p"),
    inputThinking: document.getElementById("input-thinking"),
    inputResponseFormat: document.getElementById("input-response-format"),
    schemaWrap: document.getElementById("schema-wrap"),
    inputJsonSchema: document.getElementById("input-json-schema"),
    schemaError: document.getElementById("schema-error"),
    inputApiKey: document.getElementById("input-api-key"),
    buttonClear: document.getElementById("button-clear"),
    messagesScroll: document.getElementById("messages-scroll"),
    messagesList: document.getElementById("messages-list"),
    chatEmpty: document.getElementById("chat-empty"),
    starterList: document.getElementById("starter-list"),
    chatForm: document.getElementById("chat-form"),
    chatInput: document.getElementById("chat-input"),
    composerHint: document.getElementById("composer-hint"),
    buttonSend: document.getElementById("button-send"),
    buttonStop: document.getElementById("button-stop"),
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

  function selectTab(targetTab, moveFocus) {
    for (const button of dom.tabButtons) {
      const isSelected = button === targetTab;
      button.setAttribute("aria-selected", isSelected ? "true" : "false");
      button.toggleAttribute("focusgroupstart", isSelected);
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

  function appendInlineText(parent, text) {
    let cursor = 0;
    while (cursor < text.length) {
      const openTick = text.indexOf("`", cursor);
      const openBold = text.indexOf("**", cursor);
      const hasTick = openTick !== -1;
      const hasBold = openBold !== -1;
      if (!hasTick && !hasBold) {
        parent.appendChild(document.createTextNode(text.slice(cursor)));
        break;
      }
      if (hasTick && (!hasBold || openTick < openBold)) {
        const closeTick = text.indexOf("`", openTick + 1);
        if (closeTick === -1) {
          parent.appendChild(document.createTextNode(text.slice(cursor)));
          break;
        }
        if (openTick > cursor) {
          parent.appendChild(document.createTextNode(text.slice(cursor, openTick)));
        }
        const codeElement = document.createElement("code");
        codeElement.className = "inline-code";
        codeElement.textContent = text.slice(openTick + 1, closeTick);
        parent.appendChild(codeElement);
        cursor = closeTick + 1;
      } else {
        const closeBold = text.indexOf("**", openBold + 2);
        if (closeBold === -1) {
          parent.appendChild(document.createTextNode(text.slice(cursor)));
          break;
        }
        if (openBold > cursor) {
          parent.appendChild(document.createTextNode(text.slice(cursor, openBold)));
        }
        const strongElement = document.createElement("strong");
        strongElement.textContent = text.slice(openBold + 2, closeBold);
        parent.appendChild(strongElement);
        cursor = closeBold + 2;
      }
    }
  }

  function copyText(text, button, defaultLabel) {
    if (!navigator.clipboard) {
      return;
    }
    navigator.clipboard.writeText(text).then(function () {
      button.textContent = "Copied";
      window.setTimeout(function () {
        button.textContent = defaultLabel;
      }, 1400);
    });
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

  function appendParagraphs(container, segment) {
    const cleaned = segment.replace(/^\n+|\n+$/g, "");
    if (!cleaned) {
      return;
    }
    const blocks = cleaned.split(/\n{2,}/);
    for (const block of blocks) {
      const paragraph = document.createElement("p");
      paragraph.className = "message-paragraph";
      appendInlineText(paragraph, block);
      container.appendChild(paragraph);
    }
  }

  function scrollMessagesToBottom() {
    dom.messagesScroll.scrollTop = dom.messagesScroll.scrollHeight;
  }

  function appendUserBubble(text) {
    dom.chatEmpty.hidden = true;
    const wrapper = document.createElement("article");
    wrapper.className = "message message-user";
    const roleLabel = document.createElement("div");
    roleLabel.className = "message-role";
    roleLabel.textContent = "You";
    const body = document.createElement("div");
    body.className = "message-body";
    body.textContent = text;
    wrapper.appendChild(roleLabel);
    wrapper.appendChild(body);
    dom.messagesList.appendChild(wrapper);
    scrollMessagesToBottom();
  }

  function createAssistantBubble() {
    dom.chatEmpty.hidden = true;
    const wrapper = document.createElement("article");
    wrapper.className = "message message-assistant";
    const roleLabel = document.createElement("div");
    roleLabel.className = "message-role";
    roleLabel.textContent = "Assistant";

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
    reasoningSummary.textContent = "Reasoning";
    const reasoningBody = document.createElement("pre");
    reasoningBody.className = "reasoning-body";
    reasoningDetails.appendChild(reasoningSummary);
    reasoningDetails.appendChild(reasoningBody);

    const body = document.createElement("div");
    body.className = "message-body";

    const telemetry = document.createElement("div");
    telemetry.className = "message-telemetry";

    wrapper.appendChild(roleLabel);
    wrapper.appendChild(reasoningDetails);
    wrapper.appendChild(body);
    wrapper.appendChild(telemetry);
    dom.messagesList.appendChild(wrapper);
    scrollMessagesToBottom();

    return {
      updateReasoning: function (text) {
        if (!text) {
          return;
        }
        reasoningDetails.hidden = false;
        reasoningBody.textContent = text;
      },
      autoCollapseReasoning: function () {
        if (!reasoningDetails.hidden && reasoningDetails.open && !userToggledReasoning) {
          reasoningDetails.dataset.autoClosing = "1";
          reasoningDetails.open = false;
        }
      },
      updateContent: function (text) {
        renderMarkdownSafe(body, text);
        scrollMessagesToBottom();
      },
      setError: function (message) {
        const errorElement = document.createElement("p");
        errorElement.className = "message-error";
        errorElement.textContent = message;
        body.appendChild(errorElement);
        scrollMessagesToBottom();
      },
      setTelemetry: function (text) {
        telemetry.textContent = text;
      },
    };
  }

  function updateApiSnippets() {
    const origin = window.location.origin;
    const model = state.modelId || "model";
    dom.snippetCurl.textContent = [
      "curl " + origin + "/v1/chat/completions \\",
      '  -H "Content-Type: application/json" \\',
      "  -d '{",
      '    "model": "' + model + '",',
      '    "stream": true,',
      '    "messages": [{"role": "user", "content": "Hello"}]',
      "  }'",
    ].join("\n");
    dom.snippetPython.textContent = [
      "from openai import OpenAI",
      "",
      'client = OpenAI(base_url="' + origin + '/v1", api_key="local")',
      "response = client.chat.completions.create(",
      '    model="' + model + '",',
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
      dom.topbarModel.textContent = state.modelId;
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
    dom.buttonStop.hidden = !running;
    dom.composerHint.textContent = running ? "Streaming response (Esc to stop)" : "Esc stops generation";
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
    appendUserBubble(text);
    const bubble = createAssistantBubble();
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
    let answerText = "";
    let reasoningText = "";
    let finishReason = "";
    let usage = null;
    let firstAnswerSeen = false;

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
            reasoningText += delta.reasoning_content;
            bubble.updateReasoning(reasoningText);
          }
          if (delta.content) {
            if (!firstAnswerSeen) {
              firstAnswerSeen = true;
              bubble.autoCollapseReasoning();
            }
            answerText += delta.content;
            bubble.updateContent(answerText);
          }
        }
      }

      const elapsedSeconds = Math.max((performance.now() - startedAt) / 1000, 0.001);
      const completionTokens = usage ? Number(usage.completion_tokens || 0) : 0;
      const promptTokens = usage ? Number(usage.prompt_tokens || 0) : 0;
      const cachedTokens =
        usage && usage.prompt_tokens_details
          ? Number(usage.prompt_tokens_details.cached_tokens || 0)
          : 0;
      const tokensPerSecond = completionTokens > 0 ? completionTokens / elapsedSeconds : 0;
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

  function createSvgElement(tag, attributes) {
    const node = document.createElementNS(SVG_NAMESPACE, tag);
    for (const key of Object.keys(attributes || {})) {
      node.setAttribute(key, String(attributes[key]));
    }
    return node;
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
        series.push({ label: "train_loss", color: "var(--tone-active)", data: trainData });
      }
      if (validData.length) {
        series.push({ label: "valid_loss", color: "var(--tone-improved)", data: validData });
      }
    } else if (metric === "reward") {
      const rewardData = points
        .filter(function (point) { return typeof point.reward === "number"; })
        .map(function (point) { return { step: point.step, value: point.reward }; });
      const passData = points
        .filter(function (point) { return typeof point.pass_rate === "number"; })
        .map(function (point) { return { step: point.step, value: point.pass_rate }; });
      if (rewardData.length) {
        series.push({ label: "reward", color: "var(--tone-improved)", data: rewardData });
      }
      if (passData.length) {
        series.push({ label: "pass_rate", color: "var(--tone-active)", data: passData });
      }
    } else if (metric === "throughput") {
      const speedData = points
        .filter(function (point) { return typeof point.tok_s === "number"; })
        .map(function (point) { return { step: point.step, value: point.tok_s }; });
      if (speedData.length) {
        series.push({ label: "tok/s", color: "var(--ink)", data: speedData });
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
        fill: "var(--ink-soft)",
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
      fill: "var(--ink-soft)",
      "font-family": "var(--font-mono)",
      "font-size": 10.5,
    });
    stepStartLabel.textContent = "step " + minStep;
    svg.appendChild(stepStartLabel);

    const stepEndLabel = createSvgElement("text", {
      x: width - marginRight,
      y: height - 10,
      "text-anchor": "end",
      fill: "var(--ink-soft)",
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
          stroke: "var(--bg)",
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
            ? "Unauthorized. Enter your Bearer API key in the Chat panel first."
            : "Failed to load runs (HTTP " + response.status + ").";
        return;
      }
      const payload = await response.json();
      if (!payload.enabled) {
        dom.runsEmpty.hidden = false;
        dom.runsGrid.hidden = true;
        dom.runsEmptyMessage.textContent = "No runs directory configured on this server.";
        dom.runsEmptyCommand.textContent = "swage serve " + (state.modelId || "<model>") + " --runs-dir ./out";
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
    const narrowQuery = window.matchMedia("(max-width: 820px)");
    function syncRailForViewport() {
      dom.railDetails.open = !narrowQuery.matches;
    }
    syncRailForViewport();
    if (typeof narrowQuery.addEventListener === "function") {
      narrowQuery.addEventListener("change", syncRailForViewport);
    }

    const savedKey = window.sessionStorage.getItem(SESSION_KEY_STORAGE);
    if (savedKey) {
      dom.inputApiKey.value = savedKey;
    }
    dom.inputApiKey.addEventListener("input", function () {
      window.sessionStorage.setItem(SESSION_KEY_STORAGE, dom.inputApiKey.value);
    });

    dom.inputResponseFormat.addEventListener("change", function () {
      const showSchema = dom.inputResponseFormat.value === "json_schema";
      dom.schemaWrap.hidden = !showSchema;
      if (!showSchema) {
        dom.schemaError.hidden = true;
        dom.schemaError.textContent = "";
      }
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
      dom.chatEmpty.hidden = false;
    });

    dom.starterList.addEventListener("click", function (event) {
      const button = event.target.closest(".starter-row");
      if (!button) {
        return;
      }
      submitPrompt(button.dataset.prompt || "");
    });

    dom.chatForm.addEventListener("submit", function (event) {
      event.preventDefault();
      submitPrompt(dom.chatInput.value);
    });

    dom.chatInput.addEventListener("keydown", function (event) {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        submitPrompt(dom.chatInput.value);
      }
    });

    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && state.activeAbort) {
        state.activeAbort.abort();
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
  updateApiSnippets();
  pollHealth();
  startHealthPolling();
})();
