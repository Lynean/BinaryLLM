"""Smoke test: compile one C function from sft_c to WebAssembly via ziglang and run it in Node 22."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

C_SRC = """
char caesar_lower(char ch, int key) {
    char result = ch;
    if (ch >= 'a' && ch <= 'z') result = 'a' + (ch - 'a' + key % 26 + 26) % 26;
    return result;
}
"""

with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    c_file = td_path / "test.c"
    wasm_file = td_path / "test.wasm"
    c_file.write_text(C_SRC, encoding="utf-8")

    env = os.environ.copy()
    env["ZIG_LOCAL_CACHE_DIR"] = str(td_path / "zig_local")
    env["ZIG_GLOBAL_CACHE_DIR"] = str(td_path / "zig_global")

    cmd = [
        sys.executable, "-m", "ziglang", "cc",
        "-target", "wasm32-freestanding",
        "-nostdlib",
        "-Os",
        "-Wl,--no-entry",
        "-Wl,--export=caesar_lower",
        "-Wl,--strip-all",
        "-o", str(wasm_file),
        str(c_file),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    print("zig cc returncode:", proc.returncode)
    if proc.stderr:
        print("stderr:", proc.stderr)
    if wasm_file.exists():
        data = wasm_file.read_bytes()
        print(f"SUCCESS! test.wasm size = {len(data)} bytes | magic = {data[:4]!r}")
        js = (
            "const fs = require('fs');"
            "const bytes = fs.readFileSync(process.argv[1]);"
            "WebAssembly.instantiate(bytes, {}).then(({instance}) => {"
            "  const fn = instance.exports.caesar_lower;"
            "  console.log('caesar_lower(y, 3) =', String.fromCharCode(fn('y'.charCodeAt(0), 3)));"
            "  console.log('caesar_lower(!, 0) =', String.fromCharCode(fn('!'.charCodeAt(0), 0)));"
            "});"
        )
        nproc = subprocess.run(["node", "-e", js, str(wasm_file)], capture_output=True, text=True)
        print("node returncode:", nproc.returncode)
        print(nproc.stdout.strip())
        if nproc.stderr:
            print("node stderr:", nproc.stderr)
    else:
        print("FAILED: no wasm output produced")
