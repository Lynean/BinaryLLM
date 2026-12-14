// Sandboxed Node 22 WebAssembly runner for Stage 0+ BitLLM verification.
// Zero host imports ({}), runs inside a memory-limited subprocess with per-batch timeout.
// Usage: node --max-old-space-size=128 wasm_runner.mjs <input.json> <output.json>

import fs from "node:fs";

function parseCChar(lit) {
  const s = lit.slice(1, -1);
  if (s.startsWith("\\")) {
    const map = { n: 10, r: 13, t: 9, "0": 0, "\\": 92, "'": 39, '"': 34 };
    if (s[1] in map) return map[s[1]];
    if (s[1] === "x") return parseInt(s.slice(2), 16);
    return s.charCodeAt(1);
  }
  return s.charCodeAt(0);
}

function unescapeCString(lit) {
  const inner = lit.slice(1, -1);
  let out = "";
  for (let i = 0; i < inner.length; i++) {
    if (inner[i] === "\\" && i + 1 < inner.length) {
      const nxt = inner[++i];
      const map = { n: "\n", r: "\r", t: "\t", "0": "\0", "\\": "\\", '"': '"', "'": "'" };
      if (nxt in map) out += map[nxt];
      else if (nxt === "x") {
        out += String.fromCharCode(parseInt(inner.slice(i + 1, i + 3), 16));
        i += 2;
      } else out += nxt;
    } else {
      out += inner[i];
    }
  }
  return out;
}

function splitTopLevelArgs(argStr) {
  const args = [];
  let cur = "";
  let depthParen = 0, depthBrace = 0, depthBracket = 0;
  let inStr = null;
  for (let i = 0; i < argStr.length; i++) {
    const ch = argStr[i];
    if (inStr) {
      cur += ch;
      if (ch === "\\" && i + 1 < argStr.length) {
        cur += argStr[++i];
      } else if (ch === inStr) {
        inStr = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      inStr = ch;
      cur += ch;
    } else if (ch === "(") { depthParen++; cur += ch; }
    else if (ch === ")") { depthParen--; cur += ch; }
    else if (ch === "{") { depthBrace++; cur += ch; }
    else if (ch === "}") { depthBrace--; cur += ch; }
    else if (ch === "[") { depthBracket++; cur += ch; }
    else if (ch === "]") { depthBracket--; cur += ch; }
    else if (ch === "," && depthParen === 0 && depthBrace === 0 && depthBracket === 0) {
      args.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  if (cur.trim().length > 0) args.push(cur.trim());
  return args;
}

function parseScalarExpr(expr, isBigInt) {
  let s = expr.trim();
  // Strip outer parens
  while (s.startsWith("(") && s.endsWith(")")) {
    let d = 0, ok = true;
    for (let i = 0; i < s.length - 1; i++) {
      if (s[i] === "(") d++;
      else if (s[i] === ")") d--;
      if (d === 0) { ok = false; break; }
    }
    if (!ok) break;
    s = s.slice(1, -1).trim();
  }
  if (s === "true") return isBigInt ? 1n : 1;
  if (s === "false" || s === "NULL") return isBigInt ? 0n : 0;
  if (s === "INT_MAX") return isBigInt ? 2147483647n : 2147483647;
  if (s === "INT_MIN") return isBigInt ? -2147483648n : -2147483648;
  if (s === "UINT_MAX") return isBigInt ? 4294967295n : 4294967295;
  if (s.startsWith("'") && s.endsWith("'")) {
    const v = parseCChar(s);
    return isBigInt ? BigInt(v) : v;
  }
  // Remove C integer/float suffixes (u, l, ll, ull, f)
  const clean = s.replace(/([0-9a-fA-F])([uUlL]+|[fF])$/, "$1").replace(/([0-9])([uUlL]+)$/, "$1");
  if (isBigInt) {
    if (/^-?0[xX][0-9a-fA-F]+$/.test(clean) || /^-?\d+$/.test(clean)) {
      return BigInt(clean);
    }
    throw new Error(`Unsupported BigInt literal: ${expr}`);
  }
  if (/^-?0[xX][0-9a-fA-F]+$/.test(clean)) return parseInt(clean, 16);
  if (/^-?\d+(\.\d+)?([eE][+-]?\d+)?$/.test(clean)) return Number(clean);
  throw new Error(`Unsupported scalar literal: ${expr}`);
}

function parseParamTypes(sig) {
  const m = sig.match(/^([^(]+)\(([^)]*)\)/);
  if (!m) return { retType: "int", paramTypes: [] };
  const retAndName = m[1].trim();
  const retType = retAndName.replace(/[A-Za-z_]\w*$/, "").trim();
  const pStr = m[2].trim();
  if (!pStr || pStr === "void") return { retType, paramTypes: [] };
  const paramTypes = pStr.split(",").map((p) => {
    const t = p.trim();
    const isArray = t.includes("[");
    const noArr = t.replace(/\[[^\]]*\]/g, "").trim();
    const cleaned = noArr.replace(/[A-Za-z_]\w*$/, "").trim();
    return isArray ? cleaned + " *" : cleaned;
  });
  return { retType, paramTypes };
}

function isI64Type(t) {
  return /\b(long\s+long|int64_t|uint64_t)\b/.test(t);
}
function isUnsignedType(t) {
  return /\b(unsigned|uint\d+_t|size_t)\b/.test(t);
}
function isFloatType(t) {
  return /\b(double|float)\b/.test(t);
}
function isCharType(t) {
  return /\bchar\b/.test(t) && !t.includes("*");
}
function isBoolType(t) {
  return /\bbool\b/.test(t);
}

function marshalArg(expr, pType, memView, bump) {
  const s = expr.trim();
  const isPtr = pType.includes("*");
  if (!isPtr) {
    return { val: parseScalarExpr(s, isI64Type(pType)), bump };
  }
  if (s === "NULL" || s === "0") {
    return { val: 0, bump };
  }
  if (!memView) throw new Error("Pointer arg requires exported Wasm memory");
  // Align bump to 8 bytes
  bump = (bump + 7) & ~7;
  const ptr = bump;
  if (s.startsWith('"') && s.endsWith('"')) {
    const str = unescapeCString(s);
    const enc = new TextEncoder().encode(str);
    if (ptr + enc.length + 1 > memView.byteLength) throw new Error("Wasm memory OOB");
    const u8 = new Uint8Array(memView.buffer, ptr, enc.length + 1);
    u8.set(enc);
    u8[enc.length] = 0;
    return { val: ptr, bump: ptr + enc.length + 1 };
  }
  // Compound array literal: (const int[]){1, 2, 3} or {1, 2, 3}
  const arrMatch = s.match(/\{([^}]*)\}\s*$/);
  if (arrMatch) {
    const elems = splitTopLevelArgs(arrMatch[1]);
    if (/\bdouble\b/.test(pType)) {
      const f64 = new Float64Array(memView.buffer, ptr, elems.length);
      elems.forEach((e, i) => { f64[i] = parseScalarExpr(e, false); });
      return { val: ptr, bump: ptr + elems.length * 8 };
    }
    if (/\bfloat\b/.test(pType)) {
      const f32 = new Float32Array(memView.buffer, ptr, elems.length);
      elems.forEach((e, i) => { f32[i] = parseScalarExpr(e, false); });
      return { val: ptr, bump: ptr + elems.length * 4 };
    }
    if (isI64Type(pType)) {
      const i64 = new BigInt64Array(memView.buffer, ptr, elems.length);
      elems.forEach((e, i) => { i64[i] = parseScalarExpr(e, true); });
      return { val: ptr, bump: ptr + elems.length * 8 };
    }
    if (/\bchar\b/.test(pType)) {
      const u8 = new Uint8Array(memView.buffer, ptr, elems.length + 1);
      elems.forEach((e, i) => { u8[i] = parseScalarExpr(e, false) & 0xff; });
      u8[elems.length] = 0;
      return { val: ptr, bump: ptr + elems.length + 1 };
    }
    const i32 = new Int32Array(memView.buffer, ptr, elems.length);
    elems.forEach((e, i) => { i32[i] = parseScalarExpr(e, false) | 0; });
    return { val: ptr, bump: ptr + elems.length * 4 };
  }
  throw new Error(`Unsupported pointer arg: ${expr}`);
}

function compareReturn(actual, expectedExpr, retType) {
  if (isFloatType(retType)) {
    const exp = parseScalarExpr(expectedExpr, false);
    if (Number.isNaN(actual) && Number.isNaN(exp)) return true;
    return Math.abs(Number(actual) - Number(exp)) < 1e-6;
  }
  if (isI64Type(retType)) {
    const exp = parseScalarExpr(expectedExpr, true);
    if (isUnsignedType(retType)) {
      return BigInt.asUintN(64, BigInt(actual)) === BigInt.asUintN(64, exp);
    }
    return BigInt.asIntN(64, BigInt(actual)) === BigInt.asIntN(64, exp);
  }
  const exp = parseScalarExpr(expectedExpr, false);
  if (isBoolType(retType)) return Boolean(actual) === Boolean(exp);
  if (isCharType(retType)) return (Number(actual) & 0xff) === (Number(exp) & 0xff);
  if (isUnsignedType(retType)) return (Number(actual) >>> 0) === (Number(exp) >>> 0);
  return (Number(actual) | 0) === (Number(exp) | 0);
}

async function runTask(task) {
  const bytes = Buffer.from(task.wasm_hex, "hex");
  if (!WebAssembly.validate(bytes)) {
    return { ok: false, passed: 0, total: task.examples.length, error: "invalid_wasm" };
  }
  let instance;
  try {
    const mod = await WebAssembly.compile(bytes);
    if (WebAssembly.Module.imports(mod).length > 0) {
      return { ok: false, passed: 0, total: task.examples.length, error: "has_imports" };
    }
    instance = await WebAssembly.instantiate(mod, {});
  } catch (e) {
    return { ok: false, passed: 0, total: task.examples.length, error: `instantiate:${e.message}` };
  }
  const fn = instance.exports[task.func_name];
  if (typeof fn !== "function") {
    return { ok: false, passed: 0, total: task.examples.length, error: "missing_export" };
  }
  const mem = instance.exports.memory || null;
  const memView = mem ? new DataView(mem.buffer) : null;
  const { retType, paramTypes } = parseParamTypes(task.sig);

  let passed = 0;
  for (const ex of task.examples) {
    try {
      const m = ex.call.trim().match(/^[A-Za-z_]\w*\s*\(([\s\S]*)\)$/);
      if (!m) return { ok: false, passed, total: task.examples.length, error: `bad_call:${ex.call}` };
      const rawArgs = splitTopLevelArgs(m[1]);
      if (rawArgs.length !== paramTypes.length) {
        return { ok: false, passed, total: task.examples.length, error: "arity_mismatch" };
      }
      // Allocate pointer args in upper half of linear memory (safe from stack/data)
      let bump = mem ? Math.min(32768, Math.floor(mem.buffer.byteLength / 2)) : 0;
      const jsArgs = [];
      for (let i = 0; i < rawArgs.length; i++) {
        const res = marshalArg(rawArgs[i], paramTypes[i], memView, bump);
        jsArgs.push(res.val);
        bump = res.bump;
      }
      const actual = fn(...jsArgs);
      if (compareReturn(actual, ex.expected, retType)) {
        passed++;
      } else {
        return { ok: false, passed, total: task.examples.length, error: `mismatch:got=${actual},exp=${ex.expected}` };
      }
    } catch (e) {
      return { ok: false, passed, total: task.examples.length, error: `exec:${e.message}` };
    }
  }
  return { ok: passed === task.examples.length, passed, total: task.examples.length, error: "" };
}

async function main() {
  const [inPath, outPath] = process.argv.slice(2);
  const tasks = JSON.parse(fs.readFileSync(inPath, "utf-8"));
  const results = {};
  for (const t of tasks) {
    results[String(t.id)] = await runTask(t);
  }
  fs.writeFileSync(outPath, JSON.stringify(results), "utf-8");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
