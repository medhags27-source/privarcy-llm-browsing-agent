/**
 * Self-contained DOM extractor injected into each accessible frame via
 * chrome.scripting.executeScript({ target: { tabId, allFrames: true }, ... }).
 *
 * Security invariants:
 * - Never reads cookies, localStorage, sessionStorage, or hidden inputs.
 * - Never reads element.value for locally protected secret fields
 *   (password, otp, cvv, credit_debit_card, pin, auth_secret).
 * - Never logs raw page content or form values.
 */
function extractSafePageContent(rootDocument = document, options = {}) {
  const includeIframes = Boolean(options && options.includeIframes);
  const visitedDocs = (options && options._visitedDocs) || new Set();
  if (visitedDocs.has(rootDocument)) {
    return {
      content: "",
      pageText: "",
      fieldLines: [],
      localDetections: [],
      capturedFields: [],
      visibleSameOriginIframes: 0,
      visibleCrossOriginIframes: 0,
      crossOriginFrameOrigins: [],
      inaccessibleIframes: 0,
      isTopFrame: true,
      urlOrigin: ""
    };
  }
  visitedDocs.add(rootDocument);

  const fieldLines = [];
  const localProtections = [];
  const capturedFields = [];

  const isVisible = (element) => {
    if (!element || element.hasAttribute?.("hidden")) {
      return false;
    }

    let current = element;
    while (current && current.nodeType === 1) {
      if (
        current.getAttribute?.("aria-hidden") === "true" ||
        current.hasAttribute?.("hidden")
      ) {
        return false;
      }
      current = current.parentElement;
    }

    if (typeof window !== "undefined" && typeof window.getComputedStyle === "function") {
      const style = window.getComputedStyle(element);
      if (
        style.display === "none" ||
        style.visibility === "hidden" ||
        parseFloat(style.opacity || "1") === 0
      ) {
        return false;
      }
      if (typeof element.getBoundingClientRect === "function") {
        const rect = element.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) {
          return false;
        }
        if (
          rect.width <= 1 &&
          rect.height <= 1 &&
          style.overflow === "hidden"
        ) {
          return false;
        }
      }
    }

    return true;
  };

  // Extract visible page text while excluding <select>, <option>, <optgroup>,
  // <datalist>, and <textarea> subtrees so unselected dropdown options are never
  // treated as user-selected values or active PII.
  const extractVisiblePageText = (doc) => {
    if (!doc || !doc.body) {
      return "";
    }
    if (typeof doc.createTreeWalker !== "function" || typeof NodeFilter === "undefined") {
      return (doc.body.innerText || "").trim();
    }

    const skipTags = new Set([
      "SCRIPT",
      "STYLE",
      "NOSCRIPT",
      "TEMPLATE",
      "SELECT",
      "OPTION",
      "OPTGROUP",
      "DATALIST",
      "TEXTAREA",
      "SVG"
    ]);

    const blockTags = new Set([
      "ADDRESS", "ARTICLE", "ASIDE", "BLOCKQUOTE", "DD", "DIV", "DL", "DT",
      "FIELDSET", "FIGCAPTION", "FIGURE", "FOOTER", "FORM", "H1", "H2", "H3",
      "H4", "H5", "H6", "HEADER", "HR", "LI", "MAIN", "NAV", "OL", "P", "PRE",
      "SECTION", "TABLE", "TD", "TH", "TR", "UL"
    ]);

    const chunks = [];
    let lastBlock = null;

    const walker = doc.createTreeWalker(
      doc.body,
      NodeFilter.SHOW_TEXT,
      {
        acceptNode(node) {
          if (!node.nodeValue || !node.nodeValue.trim()) {
            return NodeFilter.FILTER_REJECT;
          }
          let cur = node.parentElement;
          while (cur && cur !== doc.body) {
            if (skipTags.has(cur.tagName)) {
              return NodeFilter.FILTER_REJECT;
            }
            cur = cur.parentElement;
          }
          if (!isVisible(node.parentElement)) {
            return NodeFilter.FILTER_REJECT;
          }
          return NodeFilter.FILTER_ACCEPT;
        }
      }
    );

    const isBlockElement = (el) => {
      if (!el || el === doc.body) {
        return false;
      }
      if (typeof window !== "undefined" && typeof window.getComputedStyle === "function") {
        const disp = window.getComputedStyle(el).display;
        return (
          disp === "block" ||
          disp === "flex" ||
          disp === "grid" ||
          disp === "table" ||
          disp === "table-row" ||
          disp === "table-cell" ||
          disp === "list-item"
        );
      }
      return blockTags.has(el.tagName);
    };

    let currentNode;
    while ((currentNode = walker.nextNode())) {
      const parentTag = currentNode.parentElement?.tagName;
      const text =
        parentTag === "PRE"
          ? currentNode.nodeValue.replace(/[ \t]+/g, " ").trim()
          : currentNode.nodeValue.replace(/\s+/g, " ").trim();
      if (!text) {
        continue;
      }

      let blockAncestor = currentNode.parentElement;
      while (
        blockAncestor &&
        blockAncestor !== doc.body &&
        !isBlockElement(blockAncestor)
      ) {
        blockAncestor = blockAncestor.parentElement;
      }

      if (chunks.length > 0) {
        chunks.push(blockAncestor !== lastBlock ? "\n" : " ");
      }
      chunks.push(text);
      lastBlock = blockAncestor;
    }

    return chunks.join("").replace(/\n{3,}/g, "\n\n").trim();
  };

  const pageText = extractVisiblePageText(rootDocument);

  const readCleanLabelText = (labelEl) => {
    const clean = (value) => (value || "").replace(/\s+/g, " ").trim();
    if (!labelEl) {
      return "";
    }

    // Strip embedded form controls (<select>, <input>, <textarea>, etc.) so
    // dropdown <option> text inside a wrapping <label> never pollutes the label.
    if (typeof labelEl.cloneNode === "function" && typeof labelEl.querySelectorAll === "function") {
      const clone = labelEl.cloneNode(true);
      clone
        .querySelectorAll("input, textarea, select, button, datalist, option")
        .forEach((node) => node.remove());
      const text = clean(clone.textContent || clone.innerText);
      if (text) {
        return text;
      }
    }

    return clean(labelEl.innerText || labelEl.textContent);
  };

  const getLabel = (element) => {
    const clean = (value) => (value || "").replace(/\s+/g, " ").trim();

    const labels = Array.from(element.labels || [])
      .map(readCleanLabelText)
      .filter(Boolean);

    if (labels.length > 0) {
      return labels[0];
    }

    const labelledBy = element.getAttribute?.("aria-labelledby");
    if (labelledBy) {
      const resolved = labelledBy
        .split(/\s+/)
        .map((id) => rootDocument.getElementById?.(id))
        .filter(Boolean)
        .map(readCleanLabelText)
        .filter(Boolean)
        .join(" ");
      if (resolved) {
        return resolved;
      }
    }

    if (element.id) {
      const explicitLabel = rootDocument.querySelector?.(
        `label[for="${element.id.replace(/"/g, '\\"')}"]`
      );
      const explicitText = readCleanLabelText(explicitLabel);
      if (explicitText) {
        return explicitText;
      }
    }

    return (
      clean(element.getAttribute?.("aria-label")) ||
      clean(element.getAttribute?.("placeholder")) ||
      clean(element.getAttribute?.("name")) ||
      clean(element.id) ||
      "Unlabelled field"
    );
  };

  const classifyProtectedField = (type, metadata, rawAttrMetadata = null) => {
    const hints = metadata.join(" ").toLowerCase();
    const attrHints = (rawAttrMetadata || metadata).join(" ").toLowerCase();

    // Dropdowns (<select>) hold option lists/navigation, not typed secrets;
    // only treat a <select> as protected if explicit field attributes specify it.
    const activeHints = type === "select" ? attrHints : hints;

    if (
      type === "password" ||
      /\b(?:password|passwd|pwd|passphrase|passcode|current-password|new-password)\b/.test(
        activeHints
      )
    ) {
      return "password";
    }

    if (
      /\b(?:cc-csc|cvv2?|cvc2?|csc|cvn|card.?security.?code|card.?verification.?value)\b/.test(
        activeHints
      )
    ) {
      return "cvv";
    }

    if (
      /\b(?:cc-exp|cc-exp-month|cc-exp-year|card.?exp(?:iry|iration)?|expir(?:y|ation).?(?:date|month|year)?|valid.?thru|exp\.?\s*date)\b/.test(
        activeHints
      )
    ) {
      return "card_expiry";
    }

    if (
      /\b(?:one-time-code|otp|totp|mfa|2fa|verification.?code|auth.?code|security.?code)\b/.test(
        activeHints
      )
    ) {
      return "otp";
    }

    const isCardMetadataOnly =
      /\b(?:cardholder|name.?on.?card|card.?holder|card.?type|card.?brand|card.?network)\b/.test(
        activeHints
      ) && !/\b(?:cc-number|card.?number|card.?no|cardno|ccno|ccnum)\b/.test(activeHints);

    if (
      !isCardMetadataOnly &&
      /\b(?:cc-number|ccnum|ccno|cardno|card.?number|card.?no|credit.?card|debit.?card|payment.?card)\b/.test(
        activeHints
      )
    ) {
      return "credit_debit_card";
    }

    const isPostalPin = /\b(?:postal|zip|pincode|area|delivery|shipping|billing)\b/.test(
      activeHints
    );
    if (
      !isPostalPin &&
      /\b(?:atm.?pin|mpin|upi.?pin|transaction.?pin|login.?pin|security.?pin|pin.?code)\b/.test(
        activeHints
      )
    ) {
      return "pin";
    }

    if (
      /\b(?:api.?key|secret.?key|access.?token|auth.?token|refresh.?token|session.?token|session.?id|client.?secret|private.?key|bearer.?token|csrf.?token|secret)\b/.test(
        activeHints
      )
    ) {
      return "auth_secret";
    }

    return null;
  };

  const collectFormControls = (root, seen) => {
    const controls = [];
    if (!root || typeof root.querySelectorAll !== "function") {
      return controls;
    }

    const candidates = root.querySelectorAll(
      'input, textarea, select, [contenteditable]:not([contenteditable="false"])'
    );
    candidates.forEach((el) => {
      if (!seen.has(el)) {
        seen.add(el);
        controls.push(el);
      }
    });

    const allNodes = root.querySelectorAll("*");
    allNodes.forEach((node) => {
      if (node.shadowRoot) {
        controls.push(...collectFormControls(node.shadowRoot, seen));
      }
    });

    return controls;
  };

  const elements = collectFormControls(rootDocument, new Set());
  const ignoredTypes = new Set([
    "hidden",
    "submit",
    "button",
    "reset",
    "image",
    "file",
    "checkbox",
    "radio",
    "range",
    "color"
  ]);

  elements.forEach((element) => {
    if (!isVisible(element) || element.disabled) {
      return;
    }

    const tagName = (element.tagName || "").toLowerCase();
    const isContentEditable =
      tagName !== "input" &&
      tagName !== "textarea" &&
      tagName !== "select";

    const type = isContentEditable
      ? "contenteditable"
      : tagName === "select"
        ? "select"
        : tagName === "textarea"
          ? "textarea"
          : (
              element.getAttribute?.("type") ||
              element.type ||
              "text"
            )
              .toLowerCase()
              .trim();

    if (ignoredTypes.has(type)) {
      return;
    }

    const label = getLabel(element);
    const autocomplete = element.getAttribute?.("autocomplete") || element.autocomplete || "";
    const attrMetadata = [
      element.getAttribute?.("name") || element.name || "",
      element.id || "",
      element.getAttribute?.("placeholder") || element.placeholder || "",
      autocomplete,
      element.getAttribute?.("aria-label") || "",
      element.getAttribute?.("data-testid") || "",
      element.getAttribute?.("data-field") || ""
    ];
    const metadata = [label, ...attrMetadata];

    const protectedType = classifyProtectedField(type, metadata, attrMetadata);

    if (protectedType) {
      // Security guarantee: NEVER read element.value for protected fields.
      fieldLines.push(`${label}: [REDACTED:${protectedType}]`);
      localProtections.push({
        type: protectedType,
        field: label,
        fieldType: type,
        source: "extension_local"
      });
      capturedFields.push({
        label,
        fieldType: type,
        protectedLocally: true,
        hasValue: true
      });
      return;
    }

    let value = "";
    if (tagName === "select") {
      const selectedValues = Array.from(element.selectedOptions || [])
        .filter((opt) => {
          if (!opt || opt.disabled) {
            return false;
          }
          const optText = (opt.textContent || opt.value || "").trim();
          const optVal = (opt.value || "").trim();
          if (optVal === "" && /^(?:select|choose|pick|--)/i.test(optText)) {
            return false;
          }
          return Boolean(optText);
        })
        .map((opt) => (opt.textContent || opt.value || "").trim());
      value = selectedValues.join(", ");
    } else if (isContentEditable) {
      value = (element.innerText || element.textContent || "").trim();
    } else {
      value = (element.value || "").trim();
    }

    capturedFields.push({
      label,
      fieldType: type,
      protectedLocally: false,
      hasValue: Boolean(value)
    });

    if (value) {
      fieldLines.push(`${label}: ${value}`);
    }
  });

  let visibleSameOriginIframes = 0;
  let visibleCrossOriginIframes = 0;
  const crossOriginFrameOrigins = [];
  let inaccessibleIframes = 0;

  const currentOrigin =
    typeof window !== "undefined" && window.location ? window.location.origin : "";

  const iframes = Array.from(rootDocument.querySelectorAll?.("iframe, frame") || []);
  const nestedParts = [];

  iframes.forEach((frameEl) => {
    if (!isVisible(frameEl)) {
      return;
    }

    let isSameOrigin = false;
    let frameOrigin = "cross-origin";
    const rawSrc = frameEl.getAttribute?.("src") || "";

    if (rawSrc && currentOrigin && typeof URL === "function") {
      try {
        const parsed = new URL(rawSrc, currentOrigin);
        if (parsed.origin && parsed.origin !== "null") {
          frameOrigin = parsed.origin;
        }
      } catch (_) {
        frameOrigin = "cross-origin";
      }
    }

    try {
      if (frameEl.contentDocument) {
        isSameOrigin = true;
      } else if (!("contentDocument" in frameEl)) {
        if (!rawSrc || rawSrc.startsWith("#") || rawSrc.startsWith("/")) {
          isSameOrigin = true;
        } else if (currentOrigin && frameOrigin !== "cross-origin") {
          isSameOrigin = frameOrigin === currentOrigin;
        }
      }
    } catch (_) {
      isSameOrigin = false;
    }

    if (isSameOrigin) {
      visibleSameOriginIframes += 1;
    } else {
      visibleCrossOriginIframes += 1;
      crossOriginFrameOrigins.push(frameOrigin);
    }

    if (includeIframes) {
      try {
        const childDoc = frameEl.contentDocument;
        if (childDoc && childDoc.body) {
          const child = extractSafePageContent(childDoc, {
            includeIframes: true,
            _visitedDocs: visitedDocs
          });
          if (child.pageText) {
            nestedParts.push(child.pageText);
          }
          fieldLines.push(...child.fieldLines);
          localProtections.push(...child.localDetections);
          capturedFields.push(...child.capturedFields);
          visibleSameOriginIframes += child.visibleSameOriginIframes;
          visibleCrossOriginIframes += child.visibleCrossOriginIframes;
          crossOriginFrameOrigins.push(...(child.crossOriginFrameOrigins || []));
          inaccessibleIframes += child.inaccessibleIframes;
        } else {
          inaccessibleIframes += 1;
        }
      } catch (_) {
        inaccessibleIframes += 1;
      }
    }
  });

  const allTextParts = [];
  if (pageText) {
    allTextParts.push(pageText);
  }
  allTextParts.push(...nestedParts);

  const combinedParts = [];
  if (allTextParts.length > 0) {
    combinedParts.push(allTextParts.join("\n\n"));
  }
  if (fieldLines.length > 0) {
    combinedParts.push("--- Visible Form Fields ---\n" + fieldLines.join("\n"));
  }

  let isTopFrame = true;
  try {
    if (typeof window !== "undefined") {
      isTopFrame = window.top === window;
    }
  } catch (_) {
    isTopFrame = false;
  }

  return {
    content: combinedParts.join("\n\n"),
    pageText,
    fieldLines,
    localDetections: localProtections,
    capturedFields,
    visibleSameOriginIframes,
    visibleCrossOriginIframes,
    crossOriginFrameOrigins,
    inaccessibleIframes,
    isTopFrame,
    urlOrigin: currentOrigin
  };
}

function mergeFrameCaptures(frameResults = []) {
  const validResults = [];
  const frameErrors = [];

  frameResults.forEach((entry, index) => {
    if (!entry) {
      frameErrors.push(`Frame ${index} returned empty injection result.`);
      return;
    }
    if (entry.error) {
      frameErrors.push(`Frame ${entry.frameId ?? index}: ${entry.error.message || "extraction error"}`);
      return;
    }
    if (!entry.result || typeof entry.result !== "object") {
      frameErrors.push(`Frame ${entry.frameId ?? index} returned no result.`);
      return;
    }
    validResults.push(entry.result);
  });

  const textParts = [];
  const allFieldLines = [];
  const localDetections = [];
  const capturedFields = [];
  const crossOriginOriginsSet = new Set();

  let expectedSameOriginIframes = 0;
  let visibleCrossOriginIframes = 0;
  let explicitInaccessibleIframes = 0;

  validResults.forEach((res) => {
    if (res.pageText) {
      textParts.push(res.pageText);
    }
    if (Array.isArray(res.fieldLines)) {
      allFieldLines.push(...res.fieldLines);
    }
    if (Array.isArray(res.localDetections)) {
      localDetections.push(...res.localDetections);
    }
    if (Array.isArray(res.capturedFields)) {
      capturedFields.push(...res.capturedFields);
    }
    if (Array.isArray(res.crossOriginFrameOrigins)) {
      res.crossOriginFrameOrigins.forEach((origin) => {
        if (origin) {
          crossOriginOriginsSet.add(origin);
        }
      });
    }
    expectedSameOriginIframes += res.visibleSameOriginIframes || 0;
    visibleCrossOriginIframes += res.visibleCrossOriginIframes || 0;
    explicitInaccessibleIframes += res.inaccessibleIframes || 0;
  });

  const combinedParts = [];
  if (textParts.length > 0) {
    combinedParts.push(textParts.join("\n\n"));
  }
  if (allFieldLines.length > 0) {
    combinedParts.push("--- Visible Form Fields ---\n" + allFieldLines.join("\n"));
  }

  // If chrome.scripting ran across multiple frames, top frame + child frames
  // yield validResults.length >= 1 + expectedSameOriginIframes.
  const capturedChildFrames = Math.max(0, validResults.length - 1);
  const missedSameOriginIframes = Math.max(
    explicitInaccessibleIframes,
    expectedSameOriginIframes - capturedChildFrames
  );

  let coverageStatus = "complete";
  let coverageSummary = `Complete (${validResults.length} frame${validResults.length === 1 ? "" : "s"}, ${capturedFields.length} field${capturedFields.length === 1 ? "" : "s"})`;

  if (validResults.length === 0 || frameErrors.length > 0 || missedSameOriginIframes > 0) {
    coverageStatus = "incomplete";
    const issues = [];
    if (frameErrors.length > 0) {
      issues.push(`${frameErrors.length} frame error(s)`);
    }
    if (missedSameOriginIframes > 0) {
      issues.push(`${missedSameOriginIframes} same-origin iframe(s) missed`);
    }
    if (validResults.length === 0) {
      issues.push("no accessible frames");
    }
    coverageSummary = `Incomplete (${issues.join(", ")})`;
  } else if (visibleCrossOriginIframes > 0) {
    coverageStatus = "partial";
    coverageSummary = `Partial (${validResults.length} frames, ${visibleCrossOriginIframes} cross-origin skipped)`;
  }

  const crossOriginFrameOrigins = Array.from(crossOriginOriginsSet);

  return {
    content: combinedParts.join("\n\n"),
    localDetections,
    capturedFields,
    coverage: {
      status: coverageStatus,
      summary: coverageSummary,
      framesCaptured: validResults.length,
      missedSameOriginIframes,
      visibleCrossOriginIframes,
      crossOriginFrameOrigins,
      frameErrors
    }
  };
}

function verifySanitizedResponse(data, localDetections = [], coverage = null) {
  if (coverage && coverage.status === "incomplete") {
    return {
      ok: false,
      reason: `Form extraction incomplete: ${coverage.summary}`
    };
  }

  if (!data || data.verified !== true || typeof data.sanitized_content !== "string") {
    return {
      ok: false,
      reason: "Backend verification did not pass."
    };
  }

  for (const item of localDetections) {
    const expectedPlaceholder = `[REDACTED:${item.type}]`;
    if (!data.sanitized_content.includes(expectedPlaceholder)) {
      return {
        ok: false,
        reason: `Missing local protection placeholder: ${expectedPlaceholder}`
      };
    }
  }

  return { ok: true };
}

function buildAskPayload(verifiedSanitizedContent, question, sourceType = null) {
  if (typeof verifiedSanitizedContent !== "string" || !verifiedSanitizedContent.trim()) {
    throw new Error("Content must be scanned and verified before asking the LLM.");
  }
  if (typeof question !== "string" || !question.trim()) {
    throw new Error("Please enter a question.");
  }
  const payload = {
    content: verifiedSanitizedContent,
    question: question.trim()
  };
  if (sourceType === "ocr") {
    payload.source_type = "ocr";
  }
  return payload;
}

function verifyOcrRedactResponse(data) {
  if (
    !data ||
    data.verified !== true ||
    data.llm_allowed !== true ||
    data.verification_status !== "Verified" ||
    typeof data.sanitized_text !== "string" ||
    typeof data.redacted_image_base64 !== "string" ||
    !data.redacted_image_base64
  ) {
    return {
      ok: false,
      reason: "OCR verification did not pass."
    };
  }
  return { ok: true };
}

function showListMessage(listEl, message) {
  const item = document.createElement("li");
  item.textContent = message;
  listEl.appendChild(item);
}

function renderCapturedFields(capturedFieldList, capturedFields = [], coverage = null) {
  capturedFieldList.replaceChildren();
  const skippedCrossOrigin = coverage?.visibleCrossOriginIframes || 0;
  const skippedOrigins = coverage?.crossOriginFrameOrigins || [];

  if (capturedFields.length === 0 && skippedCrossOrigin === 0) {
    showListMessage(capturedFieldList, "No visible form fields detected.");
    return;
  }

  if (capturedFields.length === 0 && skippedCrossOrigin > 0) {
    showListMessage(
      capturedFieldList,
      "No accessible form fields in scanned frames (isolated cross-origin frame(s) skipped)."
    );
  }

  capturedFields.forEach((field) => {
    let suffix = "";
    if (field.protectedLocally) {
      suffix = " [protected locally]";
    } else if (field.hasValue === false) {
      suffix = " [empty]";
    } else {
      suffix = " [value captured]";
    }
    showListMessage(
      capturedFieldList,
      `${field.label} (${field.fieldType})${suffix}`
    );
  });

  if (skippedCrossOrigin > 0) {
    const originText = skippedOrigins.length > 0 ? skippedOrigins.join(", ") : "cross-origin";
    showListMessage(
      capturedFieldList,
      `Skipped ${skippedCrossOrigin} isolated cross-origin iframe(s) (${originText}) — fields inside cannot be inspected or verified.`
    );
  }
}

function renderLocalProtections(localProtectionList, localDetections = [], coverage = null) {
  localProtectionList.replaceChildren();
  const skippedCrossOrigin = coverage?.visibleCrossOriginIframes || 0;

  if (localDetections.length === 0 && skippedCrossOrigin === 0) {
    showListMessage(localProtectionList, "No local secret fields detected.");
    return;
  }

  localDetections.forEach((item) => {
    showListMessage(
      localProtectionList,
      `${item.field || "Field"} -> [REDACTED:${item.type}] (${item.source})`
    );
  });

  if (skippedCrossOrigin > 0) {
    const origins = (coverage?.crossOriginFrameOrigins || []).join(", ") || "cross-origin";
    showListMessage(
      localProtectionList,
      `Cross-origin frame(s) (${origins}) skipped by browser isolation — any payment/secret fields inside were NOT inspected.`
    );
  }
}

function addBackendDetection(detectionList, detection) {
  const item = document.createElement("li");
  item.textContent = `${detection.type} | Source: ${detection.source}`;
  detectionList.appendChild(item);
}

function showWarningDetails(detectionList, detail) {
  detectionList.replaceChildren();

  const redactedCategories = detail.redacted_categories || [];
  redactedCategories.forEach((category) => {
    showListMessage(
      detectionList,
      `${category} (blocked with page; would be redacted)`
    );
  });

  const warnings = detail.warning_detections || [];

  if (warnings.length === 0) {
    (detail.warning_categories || []).forEach((category) => {
      showListMessage(detectionList, `Review required: ${category}`);
    });
    return;
  }

  warnings.forEach((warning) => {
    const item = document.createElement("li");

    const heading = document.createElement("strong");
    heading.textContent = `${warning.type} (${warning.action})`;

    const detectedText = document.createElement("div");
    detectedText.textContent = `Detected text: ${warning.text}`;

    const source = document.createElement("div");
    source.textContent = `Source: ${warning.source}`;

    item.append(heading, detectedText, source);
    detectionList.appendChild(item);
  });
}

if (typeof document !== "undefined") {
  const scanButton = document.getElementById("scanButton");
  const statusText = document.getElementById("status");
  const captureCoverage = document.getElementById("captureCoverage");
  const localProtectionCount = document.getElementById("localProtectionCount");
  const backendDetectionCount = document.getElementById("backendDetectionCount");
  const verificationStatus = document.getElementById("verificationStatus");
  const capturedFieldList = document.getElementById("capturedFieldList");
  const localProtectionList = document.getElementById("localProtectionList");
  const detectionList = document.getElementById("detectionList");
  const sanitizedContent = document.getElementById("sanitizedContent");

  const questionInput = document.getElementById("questionInput");
  const askButton = document.getElementById("askButton");
  const askStatus = document.getElementById("askStatus");
  const llmAnswer = document.getElementById("llmAnswer");

  const ocrFileInput = document.getElementById("ocrFileInput");
  const ocrUploadButton = document.getElementById("ocrUploadButton");
  const ocrScreenshotButton = document.getElementById("ocrScreenshotButton");
  const ocrStatus = document.getElementById("ocrStatus");
  const ocrPreviewContainer = document.getElementById("ocrPreviewContainer");
  const ocrRedactedPreview = document.getElementById("ocrRedactedPreview");

  let verifiedSanitizedContent = null;
  let verifiedSourceType = "webpage";

  const clearOcrPreview = () => {
    if (ocrPreviewContainer) {
      ocrPreviewContainer.hidden = true;
    }
    if (ocrRedactedPreview) {
      ocrRedactedPreview.removeAttribute("src");
    }
  };

  const setBadge = (el, text, stateClass) => {
    if (!el) return;
    el.textContent = text;
    el.classList.remove("verified", "blocked", "partial");
    if (stateClass) {
      el.classList.add(stateClass);
    }
  };

  if (scanButton) {
    scanButton.addEventListener("click", async () => {
      verifiedSanitizedContent = null;
      verifiedSourceType = "webpage";
      clearOcrPreview();
      if (askButton) {
        askButton.disabled = true;
      }
      if (askStatus) {
        askStatus.textContent = "Scan and verify the page first.";
      }
      if (llmAnswer) {
        llmAnswer.textContent = "LLM response will appear here.";
      }

      try {
        scanButton.disabled = true;
        statusText.textContent = "Scanning webpage and accessible frames...";
        setBadge(captureCoverage, "Checking...", null);
        localProtectionCount.textContent = "—";
        backendDetectionCount.textContent = "—";
        setBadge(verificationStatus, "Checking...", null);
        capturedFieldList.replaceChildren();
        localProtectionList.replaceChildren();
        detectionList.replaceChildren();
        sanitizedContent.textContent = "Processing...";

        const [tab] = await chrome.tabs.query({
          active: true,
          currentWindow: true
        });

        if (!tab || !tab.id) {
          throw new Error("Could not find the active tab.");
        }

        const results = await chrome.scripting.executeScript({
          target: { tabId: tab.id, allFrames: true },
          func: extractSafePageContent
        });

        const capture = mergeFrameCaptures(results);
        const coverage = capture.coverage;

        const coverageClass =
          coverage.status === "complete"
            ? "verified"
            : coverage.status === "partial"
              ? "partial"
              : "blocked";
        setBadge(captureCoverage, coverage.summary, coverageClass);

        const localDetections = capture.localDetections || [];
        const capturedFields = capture.capturedFields || [];

        renderCapturedFields(capturedFieldList, capturedFields, coverage);
        renderLocalProtections(localProtectionList, localDetections, coverage);
        localProtectionCount.textContent = String(localDetections.length);

        if (coverage.status === "incomplete") {
          throw new Error(`Form extraction failed: ${coverage.summary}`);
        }

        if (!capture.content.trim()) {
          throw new Error("No webpage content available.");
        }

        statusText.textContent =
          "Sending protected webpage content to local backend...";

        const response = await fetch("http://127.0.0.1:8001/api/capture", {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            content: capture.content
          })
        });

        const data = await response.json();

        if (!response.ok) {
          const detail = data.detail;

          if (detail && typeof detail === "object") {
            showWarningDetails(detectionList, detail);
            backendDetectionCount.textContent = String(
              (detail.warning_detections?.length || 0) +
                (detail.redacted_categories?.length || 0)
            );
            setBadge(verificationStatus, "Not verified", "blocked");
            statusText.textContent =
              detail.message || "Content blocked by privacy policy.";
            sanitizedContent.textContent =
              "Content blocked. Review is required before proceeding.";
            if (askStatus) {
              askStatus.textContent = "Blocked: cannot ask LLM while page is unverified.";
            }
            return;
          }

          throw new Error(
            typeof detail === "string"
              ? detail
              : `Backend returned HTTP ${response.status}`
          );
        }

        const verificationCheck = verifySanitizedResponse(
          data,
          localDetections,
          coverage
        );
        if (!verificationCheck.ok) {
          throw new Error(verificationCheck.reason);
        }

        const backendDetections = data.detections || [];
        backendDetectionCount.textContent = String(backendDetections.length);

        const verificationLabel =
          coverage.status === "partial"
            ? "Partial (captured frames verified; cross-origin skipped)"
            : "Verified";
        setBadge(
          verificationStatus,
          verificationLabel,
          coverage.status === "partial" ? "partial" : "verified"
        );

        detectionList.replaceChildren();
        if (backendDetections.length === 0) {
          showListMessage(detectionList, "No backend PII detected.");
        } else {
          backendDetections.forEach((item) =>
            addBackendDetection(detectionList, item)
          );
        }

        verifiedSanitizedContent = data.sanitized_content;
        sanitizedContent.textContent = verifiedSanitizedContent;
        statusText.textContent =
          coverage.status === "partial"
            ? `Captured frames sanitized; ${coverage.visibleCrossOriginIframes} cross-origin iframe(s) skipped and uninspected.`
            : "Scan completed and verified.";

        if (askButton) {
          askButton.disabled = false;
        }
        if (askStatus) {
          askStatus.textContent = "Ready to ask local LLM using verified sanitized content.";
        }
      } catch (error) {
        verifiedSanitizedContent = null;
        statusText.textContent = `Error: ${error.message}`;
        localProtectionCount.textContent = "—";
        backendDetectionCount.textContent = "—";
        setBadge(verificationStatus, "Not verified", "blocked");
        detectionList.replaceChildren();
        sanitizedContent.textContent =
          "Content could not be verified. Content remains blocked.";
        if (askStatus) {
          askStatus.textContent = "Blocked: scan verification failed.";
        }
      } finally {
        scanButton.disabled = false;
      }
    });
  }

  const runOcrUpload = async (fileOrBlob, filename) => {
    verifiedSanitizedContent = null;
    verifiedSourceType = "ocr";
    clearOcrPreview();
    if (askButton) {
      askButton.disabled = true;
    }
    if (askStatus) {
      askStatus.textContent = "Redact and verify the image first.";
    }
    if (llmAnswer) {
      llmAnswer.textContent = "LLM response will appear here.";
    }

    try {
      if (ocrUploadButton) ocrUploadButton.disabled = true;
      if (ocrScreenshotButton) ocrScreenshotButton.disabled = true;
      if (scanButton) scanButton.disabled = true;
      if (ocrStatus) ocrStatus.textContent = "Running backend OCR, masking, and verification...";
      setBadge(captureCoverage, "OCR Image", null);
      localProtectionCount.textContent = "0";
      backendDetectionCount.textContent = "—";
      setBadge(verificationStatus, "Checking...", null);
      capturedFieldList.replaceChildren();
      showListMessage(capturedFieldList, "OCR image scan mode (no DOM form fields captured).");
      localProtectionList.replaceChildren();
      showListMessage(localProtectionList, "Server-side visual masking active.");
      detectionList.replaceChildren();
      sanitizedContent.textContent = "Processing image...";

      const formData = new FormData();
      formData.append("file", fileOrBlob, filename || "screenshot.png");

      const response = await fetch("http://127.0.0.1:8001/api/ocr/redact", {
        method: "POST",
        body: formData
      });
      const data = await response.json();

      if (!response.ok) {
        const detail = data.detail;
        if (detail && typeof detail === "object") {
          showWarningDetails(detectionList, detail);
          (detail.reasons || []).forEach((reason) => showListMessage(detectionList, reason));
          backendDetectionCount.textContent = String(
            (detail.warning_categories?.length || 0) + (detail.redacted_categories?.length || 0)
          );
          setBadge(verificationStatus, detail.verification_status || "Not verified", "blocked");
          if (ocrStatus) ocrStatus.textContent = detail.message || "OCR content blocked by privacy policy.";
          sanitizedContent.textContent = "OCR content blocked. Review or verification failure prevents LLM access.";
          if (askStatus) askStatus.textContent = "Blocked: cannot ask LLM while image is unverified.";
          return;
        }
        throw new Error(typeof detail === "string" ? detail : `Backend returned HTTP ${response.status}`);
      }

      const ocrCheck = verifyOcrRedactResponse(data);
      if (!ocrCheck.ok) {
        throw new Error(ocrCheck.reason);
      }

      if (ocrRedactedPreview && ocrPreviewContainer) {
        ocrRedactedPreview.src = `data:${data.redacted_image_mime || "image/png"};base64,${data.redacted_image_base64}`;
        ocrPreviewContainer.hidden = false;
      }

      const detections = data.detections || [];
      backendDetectionCount.textContent = String(detections.length);
      setBadge(captureCoverage, "Complete (OCR image)", "verified");
      setBadge(verificationStatus, data.verification_status || "Verified", "verified");

      detectionList.replaceChildren();
      if (detections.length === 0) {
        showListMessage(detectionList, "No PII detected in image.");
      } else {
        detections.forEach((item) => addBackendDetection(detectionList, item));
      }

      verifiedSanitizedContent = data.sanitized_text;
      verifiedSourceType = "ocr";
      sanitizedContent.textContent = verifiedSanitizedContent || "(No readable text remained)";
      if (ocrStatus) {
        ocrStatus.textContent = `Verified (${data.masked_box_count ?? 0} masked region(s); second-pass OCR passed).`;
      }
      if (askButton) {
        askButton.disabled = !verifiedSanitizedContent.trim();
      }
      if (askStatus) {
        askStatus.textContent = "Ready to ask local LLM using verified sanitized OCR text.";
      }
    } catch (error) {
      verifiedSanitizedContent = null;
      clearOcrPreview();
      if (ocrStatus) ocrStatus.textContent = `Error: ${error.message}`;
      setBadge(verificationStatus, "Not verified", "blocked");
      sanitizedContent.textContent = "OCR image could not be verified. Content remains blocked.";
      if (askStatus) askStatus.textContent = "Blocked: OCR verification failed.";
    } finally {
      if (ocrUploadButton) ocrUploadButton.disabled = false;
      if (ocrScreenshotButton) ocrScreenshotButton.disabled = false;
      if (scanButton) scanButton.disabled = false;
    }
  };

  if (ocrUploadButton) {
    ocrUploadButton.addEventListener("click", async () => {
      const file = ocrFileInput?.files?.[0];
      if (!file) {
        if (ocrStatus) ocrStatus.textContent = "Please select an image file first.";
        return;
      }
      await runOcrUpload(file, file.name);
    });
  }

  if (ocrScreenshotButton) {
    ocrScreenshotButton.addEventListener("click", async () => {
      try {
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (!tab || tab.windowId === undefined) {
          throw new Error("Could not access the active browser tab.");
        }
        const dataUrl = await chrome.tabs.captureVisibleTab(tab.windowId, { format: "png" });
        const blob = await (await fetch(dataUrl)).blob();
        await runOcrUpload(blob, "tab_screenshot.png");
      } catch (error) {
        if (ocrStatus) ocrStatus.textContent = `Screenshot error: ${error.message}`;
      }
    });
  }

  if (askButton) {
    askButton.addEventListener("click", async () => {
      try {
        const payload = buildAskPayload(
          verifiedSanitizedContent,
          questionInput?.value || "",
          verifiedSourceType
        );

        askButton.disabled = true;
        scanButton.disabled = true;
        askStatus.textContent = "Sanitizing question and querying Ollama (qwen3:4b)...";
        llmAnswer.textContent = "Waiting for local LLM response...";

        const response = await fetch("http://127.0.0.1:8001/api/ask", {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify(payload)
        });

        const data = await response.json();

        if (!response.ok) {
          const detail = data.detail;
          if (detail && typeof detail === "object") {
            const reasons = (detail.warning_detections || [])
              .map((w) => `${w.type}: ${w.text}`)
              .join(", ");
            throw new Error(
              reasons
                ? `${detail.message} (${reasons})`
                : detail.message || "Request blocked by privacy policy."
            );
          }
          throw new Error(
            typeof detail === "string"
              ? detail
              : `Backend returned HTTP ${response.status}`
          );
        }

        if (data.verified !== true || typeof data.answer !== "string") {
          throw new Error("LLM response failed verification.");
        }

        llmAnswer.textContent = data.answer;
        askStatus.textContent =
          `Answered by ${data.llm_model || "qwen3:4b"} ` +
          `(question PII redacted: ${data.question_detections ?? 0}).`;
      } catch (error) {
        askStatus.textContent = `Blocked/Error: ${error.message}`;
        llmAnswer.textContent =
          "No LLM response returned. Unverified or blocked content is never sent to Ollama.";
      } finally {
        scanButton.disabled = false;
        askButton.disabled = verifiedSanitizedContent === null;
      }
    });
  }
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    extractSafePageContent,
    mergeFrameCaptures,
    verifySanitizedResponse,
    verifyOcrRedactResponse,
    buildAskPayload
  };
}
