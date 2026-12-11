// Runs the `she` package in the browser with Pyodide, off the main thread so the page stays responsive.
"use strict";
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";

// The same two POST routes that she/webapp.py serves.
const HANDLER = `
import json
from she.cli import parse_json
from she.webapp import _clean, build_report, run_combined

def handle(path, body):
    try:
        data = parse_json(body)
        if path == "/api/report":
            return 200, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", build_report(data)
        return 200, "application/json", json.dumps(_clean(run_combined(data))).encode()
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        return 400, "application/json", json.dumps({"error": str(exc)}).encode()
    except Exception as exc:
        return 500, "application/json", json.dumps({"error": f"internal error: {type(exc).__name__}: {exc}"}).encode()
`;

async function start() {
  importScripts(PYODIDE + "pyodide.js");
  const py = await loadPyodide({indexURL: PYODIDE});
  await py.loadPackage(["numpy", "scipy", "micropip"]);
  await py.pyimport("micropip").install("openpyxl==3.1.5");
  const archive = await fetch("she.zip");
  if (!archive.ok) throw new Error("she.zip could not be loaded");
  py.unpackArchive(await archive.arrayBuffer(), "zip");
  py.runPython(HANDLER);
  return py.globals.get("handle");
}

const ready = start();
ready.then(() => postMessage({ready: true}), error => postMessage({ready: false, error: String(error)}));

onmessage = async ({data: {id, path, body}}) => {
  try {
    const handle = await ready;
    const result = handle(path, body);
    const [status, type, bytes] = result.toJs();
    result.destroy();
    postMessage({id, status, type, bytes});
  } catch (error) {
    const bytes = new TextEncoder().encode(JSON.stringify({error: "Python could not run: " + error}));
    postMessage({id, status: 500, type: "application/json", bytes});
  }
};
