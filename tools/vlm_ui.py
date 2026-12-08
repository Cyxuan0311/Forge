#!/usr/bin/env python3
"""图片内容识别 UI（单文件，仅用 Python 标准库）。

浏览器上传图片 -> 调用本机 forge-server 的 OpenAI 兼容接口
(/v1/chat/completions) -> 展示识别结果与服务端性能参数。

用法:
    python3 tools/vlm_ui.py                     # 默认连接 http://127.0.0.1:8090
    python3 tools/vlm_ui.py --server http://127.0.0.1:8097 --port 7860

需要在另一个终端先启动 forge-server（带 --mmproj），例如:
    ./build/forge-server -m <model.gguf> --mmproj <mmproj.gguf> \\
        -ngl all -c 8192 -ctk q8_0 -ctv q8_0 --port 8090
"""

import argparse
import json
import threading
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY_BYTES = 40 * 1024 * 1024  # 单次请求上限（base64 图片）
UPSTREAM_TIMEOUT = 900.0  # 上游识别超时（秒）

DEFAULT_PROMPT = "请描述这张图片的内容，并列出其中的主要物体。"

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>图片内容识别</title>
<style>
  :root{
    --bg:#0f1319; --panel:#171d26; --panel2:#1e2631; --line:#2a3441;
    --text:#e6edf5; --muted:#8d9bad; --accent:#4f9cf9; --ok:#2ec27e; --err:#e5534b;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--text);
       font:14px/1.6 -apple-system,"Segoe UI","Noto Sans SC",sans-serif}
  .wrap{max-width:1060px;margin:0 auto;padding:28px 20px 48px}
  h1{font-size:20px;margin:0 0 4px}
  .sub{color:var(--muted);font-size:13px;margin-bottom:22px}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
  @media (max-width:820px){.grid{grid-template-columns:1fr}}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}
  .card h2{font-size:13px;letter-spacing:.04em;color:var(--muted);
           text-transform:uppercase;margin:0 0 12px;font-weight:600}
  #drop{border:2px dashed var(--line);border-radius:10px;min-height:230px;
        display:flex;align-items:center;justify-content:center;text-align:center;
        color:var(--muted);cursor:pointer;transition:.15s;padding:14px;position:relative}
  #drop.hover{border-color:var(--accent);background:#1b2431;color:var(--text)}
  #drop img{max-width:100%;max-height:300px;border-radius:8px;display:none}
  #drop.has img{display:block}
  #drop.has .hint{display:none}
  label.field{display:block;color:var(--muted);font-size:12px;margin:14px 0 6px}
  textarea,input[type=number]{width:100%;background:var(--panel2);color:var(--text);
    border:1px solid var(--line);border-radius:8px;padding:9px 10px;font:inherit;outline:none}
  textarea{resize:vertical;min-height:64px}
  textarea:focus,input:focus{border-color:var(--accent)}
  .row{display:flex;gap:12px}
  .row>*{flex:1}
  button{width:100%;margin-top:16px;padding:11px;border:0;border-radius:9px;
    background:var(--accent);color:#fff;font:inherit;font-weight:600;cursor:pointer}
  button:disabled{opacity:.55;cursor:not-allowed}
  #result{white-space:pre-wrap;min-height:150px;background:var(--panel2);
    border:1px solid var(--line);border-radius:8px;padding:12px;font-size:14px}
  #result:empty::before{content:"识别结果将显示在这里";color:var(--muted)}
  .metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:14px}
  @media (max-width:520px){.metrics{grid-template-columns:repeat(2,1fr)}}
  .tile{background:var(--panel2);border:1px solid var(--line);border-radius:9px;padding:10px 12px}
  .tile .k{color:var(--muted);font-size:11px}
  .tile .v{font-size:17px;font-weight:650;font-variant-numeric:tabular-nums;margin-top:2px}
  .tile .v small{font-size:11px;color:var(--muted);font-weight:400;margin-left:2px}
  .status{margin-top:12px;font-size:12px;color:var(--muted);display:flex;align-items:center;gap:8px}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--muted)}
  .dot.ok{background:var(--ok)} .dot.err{background:var(--err)}
  .err{margin-top:12px;padding:10px 12px;border-radius:8px;border:1px solid var(--err);
       background:#2a1717;color:#ffb4ae;font-size:13px;display:none;white-space:pre-wrap}
  .bar{height:4px;border-radius:2px;background:var(--line);overflow:hidden;margin-top:12px;display:none}
  .bar i{display:block;height:100%;width:30%;background:var(--accent);
         animation:slide 1.1s infinite ease-in-out}
  @keyframes slide{0%{transform:translateX(-100%)}100%{transform:translateX(340%)}}
</style>
</head>
<body>
<div class="wrap">
  <h1>图片内容识别</h1>
  <div class="sub">上传图片，由 forge-server 的多模态模型识别内容，并显示本次推理的性能参数。</div>

  <div class="grid">
    <div class="card">
      <h2>输入</h2>
      <div id="drop">
        <img id="preview" alt="预览">
        <div class="hint">点击选择，或把图片拖到这里<br><span
            style="font-size:12px">支持 PNG / JPEG / WEBP</span></div>
        <input id="file" type="file" accept="image/*" hidden>
      </div>
      <label class="field" for="prompt">提示词</label>
      <textarea id="prompt"></textarea>
      <div class="row">
        <div>
          <label class="field" for="maxTokens">最大生成长度（token）</label>
          <input id="maxTokens" type="number" min="1" max="2048" value="256">
        </div>
        <div>
          <label class="field" for="temperature">温度</label>
          <input id="temperature" type="number" min="0" max="2" step="0.1" value="0">
        </div>
      </div>
      <button id="go" disabled>识别</button>
      <div class="status"><span id="dot" class="dot"></span><span
          id="statusText">正在检查服务…</span></div>
      <div class="bar" id="bar"><i></i></div>
      <div class="err" id="err"></div>
    </div>

    <div class="card">
      <h2>识别结果</h2>
      <div id="result"></div>
      <div class="metrics" id="metrics"></div>
    </div>
  </div>
</div>

<script>
const $ = (id) => document.getElementById(id);
const drop = $("drop"), fileInput = $("file"), preview = $("preview");
let dataUrl = null, imgMeta = null;

$("prompt").value = __DEFAULT_PROMPT__;

function setStatus(text, cls) {
  $("statusText").textContent = text;
  $("dot").className = "dot" + (cls ? " " + cls : "");
}
function showError(msg) {
  const e = $("err");
  e.style.display = msg ? "block" : "none";
  e.textContent = msg || "";
}
function setBusy(on) {
  $("go").disabled = on || !dataUrl;
  $("bar").style.display = on ? "block" : "none";
}

async function checkHealth() {
  try {
    const r = await fetch("/api/health");
    const d = await r.json();
    if (d.ok) { setStatus("服务已连接 · " + d.detail, "ok"); return true; }
    setStatus("无法连接推理服务", "err");
    showError(d.detail || "无法连接推理服务");
    return false;
  } catch (e) {
    setStatus("无法连接推理服务", "err");
    showError(String(e));
    return false;
  }
}

function loadFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) { showError("请选择图片文件"); return; }
  showError("");
  const reader = new FileReader();
  reader.onload = () => {
    dataUrl = reader.result;
    preview.src = dataUrl;
    drop.classList.add("has");
    $("go").disabled = false;
    const im = new Image();
    im.onload = () => {
      imgMeta = {w: im.naturalWidth, h: im.naturalHeight, bytes: file.size, type: file.type};
    };
    im.src = dataUrl;
  };
  reader.readAsDataURL(file);
}

drop.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", (e) => loadFile(e.target.files[0]));
["dragenter", "dragover"].forEach((n) => drop.addEventListener(n, (e) => {
  e.preventDefault(); drop.classList.add("hover");
}));
["dragleave", "drop"].forEach((n) => drop.addEventListener(n, (e) => {
  e.preventDefault(); drop.classList.remove("hover");
}));
drop.addEventListener("drop", (e) => {
  if (e.dataTransfer.files.length) loadFile(e.dataTransfer.files[0]);
});

function tile(k, v, unit) {
  return `<div class="tile"><div class="k">${k}</div>` +
         `<div class="v">${v}${unit ? `<small>${unit}</small>` : ""}</div></div>`;
}

async function recognize() {
  if (!dataUrl) return;
  setBusy(true);
  showError("");
  $("result").textContent = "";
  $("metrics").innerHTML = "";
  setStatus("识别中…", "");
  const body = {
    image: dataUrl,
    prompt: $("prompt").value,
    max_tokens: parseInt($("maxTokens").value || "256", 10),
    temperature: parseFloat($("temperature").value || "0")
  };
  const t0 = performance.now();
  try {
    const r = await fetch("/api/recognize", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body)
    });
    const d = await r.json();
    if (!d.ok) throw new Error(d.error || "识别失败");
    const clientMs = performance.now() - t0;
    const u = d.usage || {};
    $("result").textContent = d.text || "（空结果）";
    const prefill = u.prefill_ms || 0, decode = u.decode_ms || 0;
    const pt = u.prompt_tokens || 0, ct = u.completion_tokens || 0;
    const p1k = pt > 0 ? prefill * 1000 / pt : 0;
    const total = prefill + decode;
    $("metrics").innerHTML =
      tile("端到端耗时", clientMs.toFixed(0), "ms") +
      tile("prefill", prefill.toFixed(0), "ms") +
      tile("prefill / 1k tok", p1k.toFixed(0), "ms") +
      tile("decode", decode.toFixed(0), "ms") +
      tile("生成速度", (u.tokens_per_sec || 0).toFixed(1), "tok/s") +
      tile("服务端总耗时", total.toFixed(0), "ms") +
      tile("prompt tokens", pt, "") +
      tile("completion tokens", ct, "") +
      (imgMeta ? tile("图片", imgMeta.w + "×" + imgMeta.h, "") : "") +
      (imgMeta ? tile("图片大小", (imgMeta.bytes / 1024).toFixed(0), "KB") : "");
    setStatus(`完成 · 模型 ${d.model || "-"}`, "ok");
  } catch (e) {
    showError("识别失败：" + (e && e.message ? e.message : e));
    setStatus("识别失败", "err");
  } finally {
    setBusy(false);
  }
}

$("go").addEventListener("click", recognize);
checkHealth();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "ForgeVLMUI/1.0"
    upstream = "http://127.0.0.1:8090"

    def log_message(self, fmt, *args):  # 保持终端输出干净，只记录错误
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

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = INDEX_HTML.replace("__DEFAULT_PROMPT__", json.dumps(DEFAULT_PROMPT))
            self._send(200, html, "text/html; charset=utf-8")
        elif self.path == "/api/health":
            self._health()
        else:
            self._json(404, {"ok": False, "error": "not found"})

    def _health(self):
        url = self.upstream + "/health"
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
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

    def do_POST(self):
        if self.path != "/api/recognize":
            self._json(404, {"ok": False, "error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BODY_BYTES:
                self._json(413, {"ok": False, "error": "图片数据过大或为空"})
                return
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            image = req.get("image") or ""
            if not image.startswith("data:image/"):
                self._json(400, {"ok": False, "error": "缺少有效的图片数据"})
                return
            prompt = req.get("prompt") or DEFAULT_PROMPT
            max_tokens = max(1, min(int(req.get("max_tokens", 256)), 2048))
            temperature = float(req.get("temperature", 0.0))

            body = {
                "model": "default",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": False,
            }
            data = json.dumps(body).encode("utf-8")
            r = urllib.request.Request(
                self.upstream + "/v1/chat/completions",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(r, timeout=UPSTREAM_TIMEOUT) as resp:
                payload = json.loads(resp.read().decode("utf-8"))

            choice = (payload.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
            self._json(
                200,
                {
                    "ok": True,
                    "text": text,
                    "model": payload.get("model", ""),
                    "usage": payload.get("usage", {}),
                },
            )
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            self._json(502, {"ok": False, "error": f"推理服务返回 {e.code}: {detail}"})
        except Exception as e:  # noqa: BLE001 - 透传给前端展示
            self._json(500, {"ok": False, "error": str(e)})


def main():
    ap = argparse.ArgumentParser(description="图片内容识别 UI（调用 forge-server）")
    ap.add_argument("--server", default="http://127.0.0.1:8090", help="forge-server 地址")
    ap.add_argument("--host", default="127.0.0.1", help="UI 监听地址")
    ap.add_argument("--port", type=int, default=7860, help="UI 监听端口")
    ap.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = ap.parse_args()

    Handler.upstream = args.server.rstrip("/")
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"UI:           {url}")
    print(f"推理服务:     {Handler.upstream}")
    print("提示: 先在另一个终端启动 forge-server（需带 --mmproj 与 -ngl）。Ctrl+C 退出。")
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
