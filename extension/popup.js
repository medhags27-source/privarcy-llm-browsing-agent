
const scanButton = document.getElementById("scanButton");
const statusText = document.getElementById("status");
const detectionCount = document.getElementById("detectionCount");
const verificationStatus = document.getElementById("verificationStatus");
const detectionList = document.getElementById("detectionList");
const sanitizedContent = document.getElementById("sanitizedContent");

scanButton.addEventListener("click", async () => {
  try {
    scanButton.disabled = true;
    statusText.textContent = "Scanning webpage...";
    detectionCount.textContent = "0";
    verificationStatus.textContent = "Checking...";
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
      target: { tabId: tab.id },
      func: () => document.body?.innerText || ""
    });

    const pageContent = results[0]?.result || "";

    if (!pageContent.trim()) {
      throw new Error("No webpage text available.");
    }

    statusText.textContent = "Sending content to local backend...";

    const response = await fetch(
      "http://127.0.0.1:8001/api/capture",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          content: pageContent
        })
      }
    );

    const data = await response.json();

    if (!response.ok) {
      const detail = data.detail;

      if (detail && typeof detail === "object") {
        const categories = detail.remaining_categories || [];

        categories.forEach(category => {
          const item = document.createElement("li");
          item.textContent = `Remaining: ${category}`;
          detectionList.appendChild(item);
        });

        throw new Error(
          detail.message || "Verification failed. Content blocked."
        );
      }

      throw new Error(
        typeof detail === "string" ? detail : `HTTP ${response.status}`
      );
    }

    if (data.verified !== true) {
      throw new Error("Sanitisation verification failed.");
    }

    detectionCount.textContent = data.total_detected;
    verificationStatus.textContent = "Verified";

    detectionList.replaceChildren();

    if (!data.detections || data.detections.length === 0) {
      const item = document.createElement("li");
      item.textContent = "No PII detected";
      detectionList.appendChild(item);
    } else {
      data.detections.forEach(detection => {
        const item = document.createElement("li");

        item.textContent =
          `${detection.type} | Source: ${detection.source} | ` +
          `Position: ${detection.start}-${detection.end}`;

        detectionList.appendChild(item);
      });
    }

    sanitizedContent.textContent = data.sanitized_content;
    statusText.textContent = "Scan completed successfully.";

  } catch (error) {
    statusText.textContent = `Error: ${error.message}`;
    verificationStatus.textContent = "Not verified";
    sanitizedContent.textContent = "Content could not be verified.";

  } finally {
    scanButton.disabled = false;
  }
});
