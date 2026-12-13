// Sandboxed @example runner for JavaScript / TypeScript BlockIDE tasks (used by verify_multilang.py).
// Usage: node js_runner.js <tasks.json> <results.json> [typescript_module_dir]
// Each example runs twice in a fresh vm context (no require/process) with a 1 s timeout; results compare by JSON.stringify,
// mirroring block_ide_poc spec_runner's JS semantics.
const fs = require("fs");
const vm = require("vm");

const [, , tasksPath, outPath, tsDir] = process.argv;
const tasks = JSON.parse(fs.readFileSync(tasksPath, "utf8"));
let ts = null;
if (tasks.some((t) => t.lang === "typescript")) ts = require(tsDir);

// @desc Strips TypeScript types (no type checking) so the code can run in a plain vm context.
function toJs(source, lang) {
  if (lang !== "typescript") return source;
  return ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.None } }).outputText;
}

// @desc Evaluates `expr` after `code` in a fresh context and returns JSON.stringify of the value.
function runOnce(code, expr, lang) {
  const script = toJs(`${code}\n;globalThis.__out = JSON.stringify((${expr}));`, lang);
  const ctx = vm.createContext({});
  vm.runInContext(script, ctx, { timeout: 1000 });
  return ctx.__out;
}

const results = {};
for (const t of tasks) {
  const rows = [];
  for (const ex of t.examples) {
    try {
      const a1 = runOnce(t.src, ex.call, t.lang);
      const a2 = runOnce(t.src, ex.call, t.lang);
      const exp = runOnce("", ex.expected, t.lang);
      if (a1 !== a2) rows.push({ ok: false, msg: "non-deterministic" });
      else if (a1 === undefined) rows.push({ ok: false, msg: "returned undefined" });
      else rows.push({ ok: a1 === exp, msg: a1 === exp ? a1 : `got ${a1}, expected ${exp}` });
    } catch (e) {
      rows.push({ ok: false, msg: String((e && e.message) || e).slice(0, 200) });
    }
  }
  results[t.id] = rows;
}
fs.writeFileSync(outPath, JSON.stringify(results));
