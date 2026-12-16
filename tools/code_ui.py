#!/usr/bin/env python3
"""在线简易代码编辑器 UI（单文件，仅用 Python 标准库）。

浏览器把代码与光标位置发给本机 UI 服务，由其转发到 forge-server 的
OpenAI 兼容接口 (/v1/chat/completions)。补全走 SSE 流式返回，首个 token
到达即显示灰色 ghost，并展示 TTFT / prefill / decode 等性能参数。

用法:
    python3 tools/code_ui.py
    python3 tools/code_ui.py --server http://127.0.0.1:8097 --port 7861

需要先在另一个终端启动 forge-server，例如:
    ./build/forge-server -m <model.gguf> -ngl 99 -c 8192 --port 8090
"""

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY_BYTES = 2 * 1024 * 1024
UPSTREAM_TIMEOUT = 300.0

DEFAULT_CODE = '''def fibonacci(n: int) -> int:
    """Return the n-th Fibonacci number."""
    if n < 0:
        raise ValueError("n must be non-negative")
    # 在这里补全：迭代实现，O(1) 空间
'''

SYSTEM_PROMPT = (
    "You are a code-completion engine inside an editor. "
    "Input source contains either <CURSOR> or <SELECTION_START>...<SELECTION_END>. "
    "In 'complete' mode output ONLY the missing fragment: for a cursor, the text "
    "to insert; for a selection, the text that replaces it. "
    "NEVER output the whole file, whole function, markdown fences, or explanations. "
    "Example: source `def add(a,b): return <CURSOR>` -> output `a + b` only. "
    "In 'review'/'explain' modes answer briefly in Chinese."
)

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Forge Code Assistant</title>
<style>
  :root{
    --bg:#0f1319; --panel:#171d26; --panel2:#1e2631; --line:#2a3441;
    --text:#e6edf5; --muted:#8d9bad; --accent:#4f9cf9; --ok:#2ec27e; --err:#e5534b;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--text);
       font:14px/1.6 -apple-system,"Segoe UI","Noto Sans SC",sans-serif}
  .wrap{max-width:1280px;margin:0 auto;padding:24px 20px 48px}
  header{display:flex;align-items:center;justify-content:space-between;margin-bottom:18px}
  h1{font-size:20px;margin:0}
  .sub{color:var(--muted);font-size:13px}
  .status{font-size:12px;padding:5px 10px;border-radius:999px;border:1px solid var(--line)}
  .status.ok{color:var(--ok);border-color:#245c43}
  .status.err{color:var(--err);border-color:#6b2b2b}
  .grid{display:grid;grid-template-columns:1.25fr .75fr;gap:18px}
  @media (max-width:900px){.grid{grid-template-columns:1fr}}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}
  .card h2{font-size:13px;letter-spacing:.04em;color:var(--muted);margin:0 0 12px}
  .bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:12px}
  select,input[type=number],input[type=range],button{
    background:var(--panel2);color:var(--text);border:1px solid var(--line);
    border-radius:8px;padding:6px 10px;font:inherit}
  button{background:var(--accent);border-color:var(--accent);cursor:pointer}
  button.secondary{background:var(--panel2);border-color:var(--line)}
  button:disabled{opacity:.55;cursor:not-allowed}
  label{color:var(--muted);font-size:12px;display:flex;gap:6px;align-items:center}
  .editor{display:grid;grid-template-columns:48px 1fr;border:1px solid var(--line);
          border-radius:8px;overflow:hidden;background:#0c1016}
  .gutter{margin:0;padding:12px 8px;text-align:right;color:#4d5b6d;
          font:12px/1.55 ui-monospace,Menlo,Consolas,monospace;user-select:none;
          border-right:1px solid var(--line);white-space:pre;overflow:hidden}
  .editor-area{position:relative;height:440px;min-width:0}
  .mirror,.code-input{position:absolute;inset:0;margin:0;border:0;padding:12px;
          font:13px/1.55 ui-monospace,Menlo,Consolas,monospace;tab-size:4;
          white-space:pre-wrap;word-break:break-word;overflow:hidden}
  .mirror{color:transparent;pointer-events:none;z-index:0}
  #ghost{color:#7d8ca3;background:#1d2733;border-radius:3px}
  textarea.code-input{width:100%;height:100%;resize:none;outline:0;
          background:transparent;color:var(--text);z-index:1;overflow:auto}
  pre#hint{white-space:pre-wrap;word-break:break-word;min-height:280px;
           margin:0;padding:12px;background:#0c1016;border:1px solid var(--line);
           border-radius:8px;font:13px/1.6 ui-monospace,Menlo,Consolas,monospace}
  .metrics{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:14px}
  .metric{background:var(--panel2);border:1px solid var(--line);border-radius:8px;
          padding:8px 10px}
  .metric .k{font-size:11px;color:var(--muted)}
  .metric .v{font-size:15px;font-weight:600}
  .foot{color:var(--muted);font-size:12px;margin-top:10px}
  .err{color:var(--err)}
</style>
</head>
<body>
<div class="wrap">
<header>
  <div>
    <h1>Forge Code Assistant</h1>
    <div class="sub">光标处实时代码补全 · 后端 forge-server</div>
  </div>
  <div id="status" class="status">检查服务中…</div>
</header>

<div class="grid">
  <section class="card">
    <h2>编辑器</h2>
    <div class="bar">
      <select id="lang">
        <option value="python">Python</option>
        <option value="cpp">C++</option>
        <option value="javascript">JavaScript</option>
        <option value="rust">Rust</option>
        <option value="go">Go</option>
        <option value="text">纯文本</option>
      </select>
      <select id="mode">
        <option value="complete">补全光标处</option>
        <option value="review">审查这段代码</option>
        <option value="explain">解释这段代码</option>
      </select>
      <label>max_tokens
        <input id="maxTokens" type="number" min="16" max="1024" step="16" value="192">
      </label>
      <label>temp
        <input id="temp" type="range" min="0" max="1" step="0.1" value="0.1">
      </label>
      <label><input id="realtime" type="checkbox" checked> 实时提示 (1.5s)</label>
      <button id="go">立即提示 (Ctrl+Enter)</button>
      <button id="clear" class="secondary">清空提示</button>
    </div>
    <div class="editor">
      <pre id="gutter" class="gutter"></pre>
      <div class="editor-area">
        <pre id="mirror" class="mirror"></pre>
        <textarea id="code" class="code-input" spellcheck="false"></textarea>
      </div>
    </div>
    <div class="foot">停止输入约 1.5 秒后自动请求；首个 token 到达即显示灰色补全（流式）。
      按 Tab 接受，Esc 丢弃。<br>
      选中代码后按 Ctrl+Enter，可用补全替换选区；实时模式不会因移动光标而请求。</div>
  </section>

  <section class="card">
    <h2>补全 / 提示</h2>
    <pre id="hint">等待请求…</pre>
    <div class="metrics">
      <div class="metric"><div class="k">端到端耗时</div><div class="v" id="mE2e">-</div></div>
      <div class="metric"><div class="k">首 token (TTFT)</div>
        <div class="v" id="mTtft">-</div></div>
      <div class="metric"><div class="k">服务端总耗时</div>
        <div class="v" id="mServer">-</div></div>
      <div class="metric"><div class="k">prefill</div>
        <div class="v" id="mPrefill">-</div></div>
      <div class="metric"><div class="k">prefill / 1k tok</div>
        <div class="v" id="mPrefill1k">-</div></div>
      <div class="metric"><div class="k">decode</div>
        <div class="v" id="mDecode">-</div></div>
      <div class="metric"><div class="k">生成速度</div>
        <div class="v" id="mTps">-</div></div>
      <div class="metric"><div class="k">prompt tokens</div>
        <div class="v" id="mPrompt">-</div></div>
      <div class="metric"><div class="k">completion tokens</div>
        <div class="v" id="mCompletion">-</div></div>
    </div>
    <div class="foot" id="detail"></div>
  </section>
</div>
</div>

<script>
const $ = (id) => document.getElementById(id);
const REALTIME_DEBOUNCE_MS = 1500;
$("code").value = __DEFAULT_CODE__;
let timer = null, seq = 0, controller = null, ghost = null;

function renderMirror() {
  const ta = $("code"), m = $("mirror");
  const pos = Math.min(ta.selectionStart, ta.selectionEnd);
  m.replaceChildren(document.createTextNode(ta.value.slice(0, pos)));
  if (ghost) {
    const s = document.createElement("span");
    s.id = "ghost";
    s.textContent = ghost.text;
    m.appendChild(s);
  }
  m.appendChild(document.createTextNode(ta.value.slice(pos)));
  m.scrollTop = ta.scrollTop;
  m.scrollLeft = ta.scrollLeft;
}
function clearGhost() { ghost = null; renderMirror(); }
function updateGutter() {
  const ta = $("code");
  const n = ta.value.split("\n").length;
  $("gutter").textContent = Array.from({length:n}, (_,i)=>i+1).join("\n");
  $("gutter").scrollTop = ta.scrollTop;
  renderMirror();
}
function acceptGhost() {
  if (!ghost) return false;
  const ta = $("code");
  const {start, end, text} = ghost;
  ta.value = ta.value.slice(0, start) + text + ta.value.slice(end);
  const pos = start + text.length;
  ta.selectionStart = ta.selectionEnd = pos;
  clearGhost();
  updateGutter();
  ta.focus();
  return true;
}
function setStatus(text, cls) {
  $("status").textContent = text;
  $("status").className = "status " + (cls || "");
}
function fmt(ms) {
  if (ms === undefined || ms === null) return "-";
  return ms >= 1000 ? (ms/1000).toFixed(2) + " s" : Number(ms).toFixed(1) + " ms";
}

async function health() {
  try {
    const r = await fetch("/api/health");
    const d = await r.json();
    setStatus(d.ok ? "服务已连接" : "服务未连接", d.ok ? "ok" : "err");
    $("detail").textContent = d.detail || "";
  } catch (e) {
    setStatus("服务未连接", "err");
  }
}

async function complete() {
  const my = ++seq;
  if (controller) controller.abort();
  controller = new AbortController();
  const ta = $("code");
  const selStart = ta.selectionStart, selEnd = ta.selectionEnd;
  const codeAtRequest = ta.value;
  const t0 = performance.now();
  $("hint").textContent = "请求中…";
  $("mTtft").textContent = "-";
  setStatus("生成中…", "");
  $("go").disabled = true;
  let finished = false;
  try {
    const r = await fetch("/api/complete_stream", {
      method:"POST",
      headers:{"Content-Type":"application/json"},
      signal:controller.signal,
      body:JSON.stringify({
        code: ta.value,
        cursor: selStart,
        sel_start: selStart,
        sel_end: selEnd,
        language: $("lang").value,
        mode: $("mode").value,
        max_tokens: parseInt($("maxTokens").value || "192", 10),
        temperature: parseFloat($("temp").value || "0"),
      }),
    });
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      throw new Error(e.error || ("HTTP " + r.status));
    }
    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "", full = "";
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      if (my !== seq) { await reader.cancel(); return; }
      buffer += decoder.decode(value, {stream:true});
      let nl;
      while ((nl = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, nl).trim();
        buffer = buffer.slice(nl + 1);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.ok === false || ev.error) throw new Error(ev.error || "stream error");
        if (typeof ev.delta === "string" && ev.delta) {
          if ($("mTtft").textContent === "-") {
            $("mTtft").textContent = (performance.now() - t0).toFixed(1) + " ms";
            setStatus("生成中 · 已显示首个 token", "");
          }
          full += ev.delta;
          $("hint").textContent = full;
          // Show the grey ghost as soon as the first token arrives instead of
          // waiting for the whole generation to finish.
          if ($("mode").value === "complete" && ta.value === codeAtRequest) {
            ghost = {text:full, start:ev.sel_start ?? selStart, end:ev.sel_end ?? selEnd};
            renderMirror();
          }
        }
        if (ev.done) {
          finished = true;
          full = ev.text || full;
          const u = ev.usage || {};
          $("mE2e").textContent = (performance.now() - t0).toFixed(1) + " ms";
          $("mServer").textContent = fmt(ev.server_ms);
          $("mPrefill").textContent = fmt(u.prefill_ms);
          $("mPrefill1k").textContent = fmt(u.prefill_ms_per_1k);
          $("mDecode").textContent = fmt(u.decode_ms);
          $("mTps").textContent = u.tokens_per_sec
            ? Number(u.tokens_per_sec).toFixed(1) + " t/s" : "-";
          $("mPrompt").textContent = u.prompt_tokens ?? "-";
          $("mCompletion").textContent = u.completion_tokens ?? "-";
          setStatus("完成 · " + (ev.model || "forge-server"), "ok");
        }
      }
    }
    if (my !== seq) return;
    if (!finished) throw new Error("stream ended before completion");
    // Re-apply the final (fence-cleaned) text to the ghost.
    if ($("mode").value === "complete" && full && ta.value === codeAtRequest) {
      ghost = {text:full, start:selStart, end:selEnd};
      renderMirror();
    } else {
      clearGhost();
    }
    $("hint").textContent = full || "(空回复)";
  } catch (e) {
    if (my !== seq) return;
    $("hint").textContent = "请求失败：" + (e && e.message ? e.message : e);
    setStatus("请求失败", "err");
  } finally {
    if (my === seq) $("go").disabled = false;
  }
}

function scheduleRealtime() {
  const ta = $("code");
  if (!$("realtime").checked || ta.selectionStart !== ta.selectionEnd) return;
  clearTimeout(timer);
  timer = setTimeout(complete, REALTIME_DEBOUNCE_MS);
}

$("code").addEventListener("input", () => {
  clearGhost();
  updateGutter();
  scheduleRealtime();
});
$("code").addEventListener("keyup", (e) => {
  // Cursor-only movement invalidates the anchored ghost but must not fire a
  // new upstream request -- that halves avoidable server load.
  if (e.key.startsWith("Arrow") || e.key === "Home" || e.key === "End") clearGhost();
});
$("code").addEventListener("click", clearGhost);
$("code").addEventListener("select", clearGhost);
$("code").addEventListener("scroll", renderMirror);
$("code").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); complete(); return; }
  if (e.key === "Escape") { clearGhost(); return; }
  if (e.key === "Tab") {
    e.preventDefault();
    if (acceptGhost()) return;
    const ta = e.target, s = ta.selectionStart, en = ta.selectionEnd;
    ta.value = ta.value.slice(0, s) + "    " + ta.value.slice(en);
    ta.selectionStart = ta.selectionEnd = s + 4;
    updateGutter();
  }
});
$("go").addEventListener("click", complete);
$("clear").addEventListener("click", () => {
  clearGhost();
  $("hint").textContent = "等待请求…";
  $("detail").textContent = "";
});
$("realtime").addEventListener("change", () => {
  // Opening realtime does not fire a request by itself; the next edit does.
  if (!$("realtime").checked) clearTimeout(timer);
});

updateGutter();
health();
setInterval(health, 10000);
</script>
</body>
</html>
"""


def _prompt(code: str, cursor: int, language: str, mode: str, sel_start: int, sel_end: int) -> str:
    before, after = code[:cursor], code[cursor:]
    line = before.count("\n") + 1
    col = len(before.rsplit("\n", 1)[-1]) + 1
    has_selection = sel_end > sel_start
    if has_selection:
        marked = (
            code[:sel_start]
            + "<SELECTION_START>"
            + code[sel_start:sel_end]
            + "<SELECTION_END>"
            + code[sel_end:]
        )
    else:
        marked = before + "<CURSOR>" + after
    if mode == "complete":
        task = (
            "Output ONLY the short replacement fragment for <SELECTION_START>..."
            "<SELECTION_END>. Do not repeat any code before or after the markers."
            if has_selection
            else "Output ONLY the short fragment to insert at <CURSOR>. "
            "Do not repeat the function signature or existing code."
        )
    elif mode == "review":
        task = "Review the code briefly and list at most 3 concrete issues."
    else:
        task = "Explain the code briefly in Chinese."
    return (
        f"Language: {language}\n"
        f"Cursor: line {line}, column {col}\n"
        f"Task: {task}\n\n"
        f"```{language}\n{marked}\n```"
    )


class Handler(BaseHTTPRequestHandler):
    server_version = "ForgeCodeUI/1.0"
    upstream = "http://127.0.0.1:8090"

    def log_message(self, fmt, *args):  # 保持终端输出干净
        pass

    def _send(self, code, body, content_type="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def _begin_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        # `close_connection` only tells BaseHTTPRequestHandler to close the
        # socket after the handler returns; it must not gate writes.
        self._stream_open = True
        self.close_connection = True

    def _stream_json(self, obj):
        if not getattr(self, "_stream_open", False):
            return
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n"
        try:
            self.wfile.write(data)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self._stream_open = False

    def _read_completion_request(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = 0
        if n <= 0 or n > MAX_BODY_BYTES:
            self._json(413, {"ok": False, "error": "请求为空或代码过大"})
            return None
        try:
            req = json.loads(self.rfile.read(n).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._json(400, {"ok": False, "error": "请求 JSON 无效"})
            return None
        code = req.get("code") or ""
        if not code.strip():
            self._json(400, {"ok": False, "error": "代码为空"})
            return None
        cursor = max(0, min(int(req.get("cursor", len(code))), len(code)))
        sel_start = max(0, min(int(req.get("sel_start", cursor)), len(code)))
        sel_end = max(sel_start, min(int(req.get("sel_end", cursor)), len(code)))
        language = str(req.get("language", "python"))[:24]
        mode = str(req.get("mode", "complete"))
        if mode not in ("complete", "review", "explain"):
            mode = "complete"
        return {
            "code": code,
            "cursor": cursor,
            "sel_start": sel_start,
            "sel_end": sel_end,
            "language": language,
            "mode": mode,
            "max_tokens": max(16, min(int(req.get("max_tokens", 192)), 1024)),
            "temperature": max(0.0, min(float(req.get("temperature", 0.1)), 1.0)),
        }

    def _upstream_request(self, p, stream):
        body = {
            "model": "default",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _prompt(
                        p["code"],
                        p["cursor"],
                        p["language"],
                        p["mode"],
                        p["sel_start"],
                        p["sel_end"],
                    ),
                },
            ],
            "max_tokens": p["max_tokens"],
            "temperature": p["temperature"],
            "stream": stream,
            # Reasoning text is never inserted into the editor; skip streaming it.
            "include_reasoning": False,
        }
        if p["mode"] == "complete":
            # A blank line is a natural stop for a short completion and avoids
            # paying for a long tail the user will discard anyway.
            body["stop"] = ["\n\n"]
        if stream:
            body["stream_options"] = {"include_usage": True}
        return urllib.request.Request(
            self.upstream + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

    @staticmethod
    def _clean_complete_text(text, mode):
        if mode == "complete" and text.strip().startswith("```"):
            # 部分模型仍会包 markdown fence，补全场景去掉更便于直接粘贴。
            lines = text.strip().splitlines()
            if len(lines) > 2:
                return "\n".join(lines[1:-1])
        return text

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = INDEX_HTML.replace("__DEFAULT_CODE__", json.dumps(DEFAULT_CODE))
            self._send(200, html, "text/html; charset=utf-8")
        elif self.path == "/api/health":
            try:
                with urllib.request.urlopen(self.upstream + "/health", timeout=5) as r:
                    detail = r.read(200).decode("utf-8", "replace").strip()
                self._json(200, {"ok": True, "detail": detail or self.upstream})
            except Exception as e:  # noqa: BLE001 - 任何连接失败都归为不可用
                self._json(
                    200,
                    {
                        "ok": False,
                        "detail": f"无法连接 {self.upstream}（{e}）。请先启动 forge-server。",
                    },
                )
        else:
            self._json(404, {"ok": False, "error": "not found"})

    def _handle_stream(self):
        p = self._read_completion_request()
        if p is None:
            return
        try:
            request = self._upstream_request(p, stream=True)
            t0 = time.monotonic()
            self._begin_stream()
            full, usage, model = "", {}, ""
            with urllib.request.urlopen(request, timeout=UPSTREAM_TIMEOUT) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    if chunk.get("error"):
                        err = chunk["error"]
                        raise RuntimeError(err.get("message", str(err)))
                    if chunk.get("model"):
                        model = chunk["model"]
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    piece = (choices[0].get("delta") or {}).get("content") or ""
                    if not piece:
                        continue
                    full += piece
                    self._stream_json(
                        {
                            "ok": True,
                            "delta": piece,
                            "sel_start": p["sel_start"],
                            "sel_end": p["sel_end"],
                            "model": model,
                        }
                    )
            server_ms = (time.monotonic() - t0) * 1000.0
            self._stream_json(
                {
                    "ok": True,
                    "done": True,
                    "text": self._clean_complete_text(full, p["mode"]),
                    "model": model,
                    "usage": usage,
                    "server_ms": server_ms,
                    "sel_start": p["sel_start"],
                    "sel_end": p["sel_end"],
                }
            )
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            self._stream_json(
                {
                    "ok": False,
                    "error": f"推理服务返回 {e.code}: {detail}",
                }
            )
        except Exception as e:  # noqa: BLE001 - 透传给前端展示
            self._stream_json({"ok": False, "error": str(e)})

    def do_POST(self):
        if self.path == "/api/complete_stream":
            self._handle_stream()
            return
        if self.path != "/api/complete":
            self._json(404, {"ok": False, "error": "not found"})
            return
        p = self._read_completion_request()
        if p is None:
            return
        try:
            request = self._upstream_request(p, stream=False)
            t0 = time.monotonic()
            with urllib.request.urlopen(request, timeout=UPSTREAM_TIMEOUT) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            server_ms = (time.monotonic() - t0) * 1000.0

            choice = (payload.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            text = message.get("content") or message.get("reasoning_content") or ""
            self._json(
                200,
                {
                    "ok": True,
                    "text": self._clean_complete_text(text, p["mode"]),
                    "model": payload.get("model", ""),
                    "usage": payload.get("usage", {}),
                    "server_ms": server_ms,
                    "sel_start": p["sel_start"],
                    "sel_end": p["sel_end"],
                },
            )
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            self._json(502, {"ok": False, "error": f"推理服务返回 {e.code}: {detail}"})
        except Exception as e:  # noqa: BLE001 - 透传给前端展示
            self._json(500, {"ok": False, "error": str(e)})


def main():
    ap = argparse.ArgumentParser(description="在线代码编辑器 UI（调用 forge-server）")
    ap.add_argument("--server", default="http://127.0.0.1:8090", help="forge-server 地址")
    ap.add_argument("--host", default="127.0.0.1", help="UI 监听地址")
    ap.add_argument("--port", type=int, default=7861, help="UI 监听端口")
    ap.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = ap.parse_args()

    Handler.upstream = args.server.rstrip("/")
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"UI:           {url}")
    print(f"推理服务:     {Handler.upstream}")
    print("提示: 先在另一个终端启动 forge-server。Ctrl+C 退出。")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
