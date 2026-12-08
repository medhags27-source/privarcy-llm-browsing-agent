// All active capture, local secret protection, and backend requests are
// coordinated from popup.js on explicit user action. This unused service
// worker intentionally does not capture or log webpage content.
chrome.runtime.onInstalled.addListener(() => {
  // No automatic background capture.
});
