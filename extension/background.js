
console.log("Privacy Agent background service worker started");

// Capture a webpage only when the user clicks the extension icon.
chrome.action.onClicked.addListener(async (tab) => {
  try {
    if (!tab.id) {
      throw new Error("Could not identify the active tab.");
    }

    console.log("Privacy Agent: Capturing webpage...");

    // Extract webpage text after the user's click.
    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => ({
        title: document.title,
        content: document.body?.innerText || ""
      })
    });

    const pageData = results[0]?.result;

    if (!pageData || !pageData.content.trim()) {
      throw new Error("No webpage text was available.");
    }

    console.log("Page captured. Sending to local backend...");

    // Send captured content to the local FastAPI backend.
    const response = await fetch(
      "http://127.0.0.1:8001/api/capture",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          content: pageData.content
        })
      }
    );

    const data = await response.json();

    if (!response.ok) {
      throw new Error(`Backend returned HTTP ${response.status}`);
    }

    if (data.verified !== true) {
      throw new Error("Sanitisation verification failed.");
    }

    console.log("Privacy Agent: Capture successful.");
    console.log("Verification:", data.verified);
    console.log("Total detections:", data.total_detected);

  } catch (error) {
    console.error("Privacy Agent error:", error.message);
  }
});
