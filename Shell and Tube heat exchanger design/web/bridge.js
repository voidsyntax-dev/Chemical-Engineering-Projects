// Static-hosting build only: answers the page's /api/ requests with Python running in a web worker.
"use strict";
(() => {
  const worker = new Worker("worker.js");
  const waiting = new Map();
  let nextId = 0;

  const status = document.createElement("div");
  status.id = "pyStatus";
  status.setAttribute("role", "status");
  status.style.cssText = "padding:8px 16px;background:var(--warn-bg);color:var(--warn);font-size:13px";
  status.textContent = "Loading Python in your browser. The first visit can take up to a minute; you can fill in the form meanwhile.";
  document.querySelector("header").after(status);

  worker.onmessage = ({data}) => {
    if ("ready" in data) {
      if (data.ready) status.remove();
      else status.textContent = "Python failed to load. Check your connection and reload the page. " + data.error;
      return;
    }
    waiting.get(data.id)(new Response(data.bytes, {status: data.status, headers: {"Content-Type": data.type}}));
    waiting.delete(data.id);
  };

  const realFetch = window.fetch.bind(window);
  window.fetch = (url, options) => {
    if (url === "/api/sample") return realFetch("sample_input.json");
    if (typeof url !== "string" || !url.startsWith("/api/")) return realFetch(url, options);
    return new Promise(resolve => {
      waiting.set(++nextId, resolve);
      worker.postMessage({id: nextId, path: url, body: options.body});
    });
  };
})();
