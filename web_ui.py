#!/usr/bin/env python3
"""
流放之路2（PoE2）装备词缀 Agent Web UI

零第三方依赖，直接复用 agent_demo.py 的数据库和工具：
  python3 web_ui.py
  默认访问：http://127.0.0.1:8765
"""
from __future__ import annotations
import hmac
import json
import mimetypes
import os
import secrets
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent_demo import (
    CUSTOM_LOGIC_PATH,
    DATA_PATH,
    DEFAULT_RUNTIME_SETTINGS,
    ENV_PATH,
    TOOLS,
    UNIQUES_PATH,
    ModDatabase,
    build_system_prompt,
    dispatch_tool,
    load_dotenv,
    load_runtime_settings,
    save_runtime_settings,
)
from agent_loop import run_tool_loop
from multi_agent import run_multi_agent
from updater import apply_update, check_for_update, get_local_version

ROOT = Path(__file__).resolve().parent
HTML_PATH = ROOT / "web_ui.html"
UNIQUE_IMG_DIR = ROOT / "output" / "uniques" / "images"
SKILL_ICON_DIR = ROOT / "output" / "skills" / "icons"
ASC_IMG_DIR = ROOT / "output" / "ascendancies" / "images"
EMO_IMG_DIR = ROOT / "output" / "liquid_emotions" / "images"
BASE_IMG_DIR = ROOT / "output" / "bases" / "images"
CRAFTING_IMG_DIR = ROOT / "output" / "crafting" / "images"

load_dotenv(ENV_PATH)
DB = ModDatabase(DATA_PATH, UNIQUES_PATH)
CANCELLED_REQUESTS: set[str] = set()
PROGRESS_LOCK = threading.Lock()
REQUEST_PROGRESS: dict[str, list[str]] = {}
UPDATE_LOCK = threading.Lock()
UPDATE_STATE: dict = {"running": False, "status": "", "error": "", "done": False, "result": None}

# ---------------------------------------------------------------------------
# 本地 API 安全护栏
# - SESSION_TOKEN：每次启动随机生成，只注入到本服务返回的 HTML 中；所有 POST 必须携带。
#   其他网站无法读取该页面内容，因此拿不到 token，也就无法跨站调用本地 API（CSRF）。
# - Host 白名单：防御 DNS 重绑定（恶意域名解析到 127.0.0.1 后伪装成同源）。
# - Origin 校验 + 强制 application/json：拒绝跨站表单 / text/plain 等免预检请求。
# ---------------------------------------------------------------------------
SESSION_TOKEN = secrets.token_urlsafe(32)
TOKEN_HEADER = "X-P2F-Token"
MAX_BODY_BYTES = 8 * 1024 * 1024
ALLOWED_HOSTS: set[str] = set()


def configure_allowed_hosts(port: int) -> None:
    ALLOWED_HOSTS.clear()
    ALLOWED_HOSTS.update({f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"})


configure_allowed_hosts(int(os.environ.get("PORT", "8765")))


def _norm_url(u: str) -> str:
    return (u or "").strip().rstrip("/").lower()


def resolve_llm_endpoint(body: dict) -> tuple[str, str, str | None]:
    """
    解析本次请求使用的 (api_key, base_url, error)。
    安全规则：.env 中的 API Key 只允许发往 .env 中配置的 BASE_URL。
    请求体自带 Key 时才允许自定义 base_url，避免 Key 被转发到任意第三方地址。
    """
    env_key = os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    env_base = os.environ.get("BASE_URL") or os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
    body_key = (body.get("api_key") or "").strip()
    body_base = (body.get("base_url") or "").strip()

    if body_key:
        return body_key, (body_base or env_base), None
    if not env_key:
        return "", "", "请先在左下角「API 设置」填入 API Key（或在 .env 中配置 API_KEY）"
    if body_base and _norm_url(body_base) != _norm_url(env_base):
        return "", "", (
            f"使用 .env 中的 API Key 时只能请求 .env 配置的 BASE_URL（{env_base}）。"
            "如需切换服务商，请在设置中心同时填写该服务商的 API Key。"
        )
    return env_key, env_base, None


def _schedule_self_restart(delay: float = 1.2):
    """更新完成后延迟热重启服务，保持当前端口不变且不重复弹新浏览器标签。"""
    def _do_restart():
        time.sleep(delay)
        args = [sys.executable, "-u", str(ROOT / "web_ui.py"), "--no-browser"]
        if os.name == "nt":
            import subprocess
            subprocess.Popen(args, cwd=str(ROOT))
            os._exit(0)
        else:
            os.execv(sys.executable, args)
    threading.Thread(target=_do_restart, daemon=True).start()


def push_progress(request_id: str, text: str):
    if not request_id:
        return
    with PROGRESS_LOCK:
        lst = REQUEST_PROGRESS.setdefault(request_id, [])
        lst.append(text)
        if len(lst) > 30:
            del lst[:-30]


def run_chat(
    user_messages: list,
    base_url: str,
    api_key: str,
    model: str,
    request_id: str = "",
    concise: bool = True,
    max_steps: int | None = None,
) -> dict:
    # 每次对话动态读取最新 custom_logic.md 与 runtime_settings，修改后立即生效
    rs = load_runtime_settings()
    messages = [{"role": "system", "content": build_system_prompt(concise=concise)}] + list(user_messages)
    res = run_tool_loop(
        DB, messages, TOOLS,
        base_url=base_url, api_key=api_key, model=model,
        max_steps=max_steps or rs["single_max_steps"],
        require_tool_first=rs["require_tool_first"],
        is_cancelled=lambda: bool(request_id and request_id in CANCELLED_REQUESTS),
        on_tool=lambda n, a: push_progress(request_id, f"[单 Agent] 调用 {n}…"),
    )
    if res.cancelled:
        return {"reply": "", "tool_trace": res.tool_trace, "cancelled": True}
    return {
        "reply": res.reply,
        "tool_trace": res.tool_trace,
        "tool_skills": list(res.tool_skills.values()),
        "passive_path": res.passive_path,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write(f"[WebUI] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, obj: dict, status: int = 200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length > MAX_BODY_BYTES:
            raise ValueError("请求体过大")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return obj

    def _host_ok(self) -> bool:
        return (self.headers.get("Host") or "").strip().lower() in ALLOWED_HOSTS

    def _guard_post(self) -> bool:
        """POST 安全校验，失败时已写回 403/415，返回 False。"""
        if not self._host_ok():
            self._send_json({"error": "非法 Host，请通过 http://127.0.0.1 访问", "code": "bad_host"}, 403)
            return False
        origin = self.headers.get("Origin")
        if origin is not None:
            o = urllib.parse.urlparse(origin)
            if o.scheme != "http" or o.netloc.lower() not in ALLOWED_HOSTS:
                self._send_json({"error": "拒绝跨站请求", "code": "bad_origin"}, 403)
                return False
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            self._send_json({"error": "Content-Type 必须为 application/json", "code": "bad_content_type"}, 415)
            return False
        token = self.headers.get(TOKEN_HEADER) or ""
        if not hmac.compare_digest(token.encode("utf-8"), SESSION_TOKEN.encode("utf-8")):
            self._send_json({"error": "页面令牌已失效（服务可能已重启），请刷新页面后重试", "code": "bad_token"}, 403)
            return False
        return True

    def do_GET(self):
        if not self._host_ok():
            self._send_json({"error": "非法 Host，请通过 http://127.0.0.1 访问", "code": "bad_host"}, 403)
            return
        if self.path in ("/", "/index.html"):
            meta = f'<meta name="p2f-token" content="{SESSION_TOKEN}">\n</head>'.encode("utf-8")
            html = HTML_PATH.read_bytes().replace(b"</head>", meta, 1)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/api/config":
            env_key = os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY", "")
            self._send_json({
                "version": get_local_version(),
                "default_base_url": os.environ.get("BASE_URL") or os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
                "default_model": os.environ.get("MODEL", "deepseek-chat"),
                "has_env_key": bool(env_key),
                "stats": {
                    "total_records": len(DB.mods),
                    "category_count": len(DB.categories),
                    "categories": DB.categories,
                    "sources": DB.sources,
                    "unique_count": len(DB.uniques),
                    "unique_tabs": DB.unique_tabs,
                    "unique_classes": DB.unique_classes,
                    "unique_custom_tags": DB.all_custom_unique_tags(),
                    "skill_count": len(DB.skills),
                    "keyword_count": len(DB.keywords),
                    "passive_count": len(DB.passive_valid_list),
                    "anoint_count": len(DB.anoints),
                    "base_count": len(DB.bases),
                    "base_groups": DB.base_groups,
                    "base_categories": DB.base_categories,
                    "vaal_enchant_count": len(DB.vaal_enchants),
                    "crafting_count": len(DB.crafting),
                },
                "unique_index": [
                    {"name": u.get("name", ""), "slug": u.get("slug", ""), "item_class": u.get("item_class", "")}
                    for u in DB.uniques
                    if u.get("name") and u.get("slug")
                ],
                "skill_index": [
                    {"name": s.get("name", ""), "slug": s.get("slug", ""), "category": s.get("category", "")}
                    for s in DB.skills
                    if s.get("name") and s.get("slug")
                ],
                "base_index": [
                    {"name": b.get("name", ""), "slug": b.get("slug", ""), "category": b.get("category", "")}
                    for b in DB.bases
                    if b.get("name") and len(b.get("name", "")) >= 3
                ],
            })
        elif self.path == "/api/hover_data":
            skills_map = {}
            for s in DB.skills:
                icon_f = s.get("icon_file") or ""
                item = dict(s)
                item["icon_web_path"] = f"/skill-icons/{Path(icon_f).name}" if icon_f else ""
                skills_map[s["slug"]] = item
            kw_map = {
                alias: {"name": kw["name"], "description": kw["description"]}
                for alias, kw in DB.keywords_by_alias.items()
            }
            self._send_json({"skills": skills_map, "keywords": kw_map})
        elif self.path == "/api/settings":
            self._send_json({
                "settings": load_runtime_settings(),
                "defaults": DEFAULT_RUNTIME_SETTINGS,
            })
        elif self.path == "/api/update_check":
            self._send_json(check_for_update())
        elif self.path == "/api/update_status":
            with UPDATE_LOCK:
                self._send_json(dict(UPDATE_STATE))
        elif self.path.startswith("/api/chat_progress/"):
            req_id = urllib.parse.unquote(self.path[len("/api/chat_progress/"):]).strip("/")
            with PROGRESS_LOCK:
                steps = list(REQUEST_PROGRESS.get(req_id, []))
            self._send_json({"steps": steps})
        elif self.path == "/api/crafting":
            items = []
            for c in DB.crafting:
                obj = dict(c)
                img_f = c.get("image_file") or ""
                if img_f and (CRAFTING_IMG_DIR / Path(img_f).name).exists():
                    obj["icon_web_path"] = f"/crafting-images/{Path(img_f).name}"
                else:
                    obj["icon_web_path"] = c.get("image_url") or ""
                items.append(obj)
            self._send_json({"total": len(items), "categories": DB.crafting_categories, "items": items})
        elif self.path.startswith("/crafting-images/"):
            fname = Path(urllib.parse.unquote(self.path[len("/crafting-images/"):])).name
            img_path = CRAFTING_IMG_DIR / fname
            if not img_path.exists() or not img_path.is_file():
                self.send_error(404)
                return
            data = img_path.read_bytes()
            ctype, _ = mimetypes.guess_type(str(img_path))
            self.send_response(200)
            self.send_header("Content-Type", ctype or "image/webp")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/api/anoints":
            emos = []
            for e in DB.emotions:
                obj = dict(e)
                obj["icon_web_path"] = f"/emotion-images/{Path(e['icon_file']).name}" if e.get("icon_file") else ""
                emos.append(obj)
            self._send_json({"emotions": emos, "anoints": DB.anoints})
        elif self.path.startswith("/emotion-images/"):
            fname = Path(urllib.parse.unquote(self.path[len("/emotion-images/"):])).name
            img_path = EMO_IMG_DIR / fname
            if not img_path.exists() or not img_path.is_file():
                self.send_error(404)
                return
            data = img_path.read_bytes()
            ctype, _ = mimetypes.guess_type(str(img_path))
            self.send_response(200)
            self.send_header("Content-Type", ctype or "image/webp")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/api/ascendancies":
            items = []
            for a in DB.ascendancies:
                obj = dict(a)
                obj["icon_web_path"] = f"/ascendancy-images/{Path(a['icon_file']).name}" if a.get("icon_file") else ""
                obj["base_icon_web_path"] = f"/ascendancy-images/{Path(a['base_icon_file']).name}" if a.get("base_icon_file") else ""
                items.append(obj)
            self._send_json({"total": len(items), "items": items})
        elif self.path.startswith("/ascendancy-images/"):
            fname = Path(urllib.parse.unquote(self.path[len("/ascendancy-images/"):])).name
            img_path = ASC_IMG_DIR / fname
            if not img_path.exists() or not img_path.is_file():
                self.send_error(404)
                return
            data = img_path.read_bytes()
            ctype, _ = mimetypes.guess_type(str(img_path))
            self.send_response(200)
            self.send_header("Content-Type", ctype or "image/webp")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/api/passive_graph":
            # 只返回主天赋树可连通节点（排除升华孤岛、专精和 DNT），前端 Canvas 60FPS 秒级渲染
            skip_types = {"升华天赋", "升华起点", "专精"}
            nodes_out = {}
            for nid, n in DB.passive_nodes.items():
                if n.get("is_dnt") or n.get("node_type") in skip_types:
                    continue
                if n.get("x") == 0.0 and n.get("y") == 0.0 and not n.get("neighbors"):
                    continue
                an = DB.anoints_by_name.get(n.get("name", ""))
                nodes_out[nid] = {
                    "id": nid,
                    "n": n.get("name", ""),
                    "t": n.get("node_type", "小天赋"),
                    "s": n.get("stats") or [],
                    "x": n.get("x", 0.0),
                    "y": n.get("y", 0.0),
                    "a": an["recipe_str"] if an else "",
                }
            edges_out = []
            seen_e = set()
            for nid in nodes_out:
                for nb in (DB.passive_nodes[nid].get("neighbors") or []):
                    if nb in nodes_out:
                        pair = (nid, nb) if nid < nb else (nb, nid)
                        if pair not in seen_e:
                            seen_e.add(pair)
                            edges_out.append([pair[0], pair[1]])
            self._send_json({
                "nodes": nodes_out,
                "edges": edges_out,
                "class_starts": DB.passive_class_starts,
            })
        elif self.path.startswith("/api/unique/"):
            slug = urllib.parse.unquote(self.path[len("/api/unique/"):]).strip("/")
            item = DB.get_unique_by_slug(slug)
            if not item:
                self._send_json({"error": f"未找到暗金: {slug}"}, 404)
            else:
                self._send_json(item)
        elif self.path.startswith("/api/skill/"):
            slug = urllib.parse.unquote(self.path[len("/api/skill/"):]).strip("/")
            item = DB.get_skill_detail(slug)
            if not item:
                self._send_json({"error": f"未找到技能: {slug}"}, 404)
            else:
                self._send_json(item)
        elif self.path.startswith("/unique-images/"):
            fname = Path(urllib.parse.unquote(self.path[len("/unique-images/"):])).name
            img_path = UNIQUE_IMG_DIR / fname
            if not img_path.exists() or not img_path.is_file():
                self.send_error(404)
                return
            data = img_path.read_bytes()
            ctype, _ = mimetypes.guess_type(str(img_path))
            self.send_response(200)
            self.send_header("Content-Type", ctype or "image/webp")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path.startswith("/assets/"):
            fname = Path(urllib.parse.unquote(self.path[len("/assets/"):])).name
            img_path = ROOT / "assets" / fname
            if not img_path.exists() or not img_path.is_file():
                self.send_error(404)
                return
            data = img_path.read_bytes()
            ctype, _ = mimetypes.guess_type(str(img_path))
            self.send_response(200)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path.startswith("/base-images/"):
            fname = Path(urllib.parse.unquote(self.path[len("/base-images/"):])).name
            img_path = BASE_IMG_DIR / fname
            if not img_path.exists() or not img_path.is_file():
                self.send_error(404)
                return
            data = img_path.read_bytes()
            ctype, _ = mimetypes.guess_type(str(img_path))
            self.send_response(200)
            self.send_header("Content-Type", ctype or "image/webp")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path.startswith("/skill-icons/"):
            fname = Path(urllib.parse.unquote(self.path[len("/skill-icons/"):])).name
            img_path = SKILL_ICON_DIR / fname
            if not img_path.exists() or not img_path.is_file():
                self.send_error(404)
                return
            data = img_path.read_bytes()
            ctype, _ = mimetypes.guess_type(str(img_path))
            self.send_response(200)
            self.send_header("Content-Type", ctype or "image/webp")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/api/custom_logic":
            content = CUSTOM_LOGIC_PATH.read_text(encoding="utf-8") if CUSTOM_LOGIC_PATH.exists() else ""
            self._send_json({
                "content": content,
                "path": str(CUSTOM_LOGIC_PATH),
            })
        else:
            self.send_error(404)

    def do_POST(self):
        if not self._guard_post():
            return
        try:
            body = self._read_json()
        except Exception as e:
            self._send_json({"error": f"请求体解析失败: {e}"}, 400)
            return

        if self.path == "/api/chat":
            api_key, base_url, ep_err = resolve_llm_endpoint(body)
            model = (body.get("model") or "").strip() or os.environ.get("MODEL", "deepseek-chat")
            request_id = (body.get("request_id") or "").strip()
            mode = (body.get("mode") or "auto").strip()
            fast_model = (body.get("fast_model") or "").strip()
            concise = body.get("concise", True) is not False
            user_messages = body.get("messages") or []
            if ep_err:
                self._send_json({"error": ep_err}, 400)
                return
            t0 = time.time()
            if request_id:
                with PROGRESS_LOCK:
                    REQUEST_PROGRESS[request_id] = ["已连接模型，开始处理请求…"]
            try:
                if mode in ("auto", "multi"):
                    res = run_multi_agent(
                        DB,
                        user_messages,
                        base_url,
                        api_key,
                        model,
                        mode=mode,
                        fast_model=fast_model,
                        concise=concise,
                        is_cancelled=lambda: bool(request_id and request_id in CANCELLED_REQUESTS),
                        on_progress=lambda msg: push_progress(request_id, msg),
                    )
                    if res.get("cancelled") and request_id:
                        CANCELLED_REQUESTS.discard(request_id)
                else:
                    push_progress(request_id, "[单 Agent] 正在查库…")
                    res = run_chat(user_messages, base_url, api_key, model, request_id=request_id, concise=concise)
                res["elapsed_sec"] = round(time.time() - t0, 1)
                self._send_json(res)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)
            finally:
                if request_id:
                    CANCELLED_REQUESTS.discard(request_id)
                    with PROGRESS_LOCK:
                        REQUEST_PROGRESS.pop(request_id, None)

        elif self.path == "/api/chat_cancel":
            req_id = (body.get("request_id") or "").strip()
            if req_id:
                CANCELLED_REQUESTS.add(req_id)
            self._send_json({"ok": True})

        elif self.path == "/api/models":
            api_key, base_url, ep_err = resolve_llm_endpoint(body)
            if ep_err:
                self._send_json({"error": ep_err}, 400)
                return
            try:
                import urllib.request
                req = urllib.request.Request(
                    base_url.rstrip("/") + "/models",
                    headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
                    method="GET",
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                ids = sorted({m["id"] for m in (raw.get("data") or []) if isinstance(m, dict) and m.get("id")})
                self._send_json({"models": ids})
            except Exception as e:
                self._send_json({"error": f"拉取模型列表失败: {e}"}, 500)

        elif self.path == "/api/search":
            try:
                kw_str = (body.get("keywords") or "").strip()
                keywords = [k for k in kw_str.split() if k] if kw_str else None
                min_num = body.get("min_number")
                min_num = float(min_num) if min_num not in (None, "") else None
                max_ilvl = body.get("max_ilvl")
                max_ilvl = int(max_ilvl) if max_ilvl not in (None, "") else None
                res = DB.search_mods(
                    keywords=keywords,
                    category=(body.get("category") or "").strip() or None,
                    source=(body.get("source") or "").strip() or None,
                    affix_type=(body.get("affix_type") or "").strip() or None,
                    max_ilvl=max_ilvl,
                    min_number=min_num,
                    limit=100,
                )
                self._send_json(res)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        elif self.path == "/api/search_uniques":
            try:
                kw_str = (body.get("keywords") or "").strip()
                keywords = [k for k in kw_str.split() if k] if kw_str else None
                res = DB.search_uniques(
                    keywords=keywords,
                    item_class=(body.get("item_class") or "").strip() or None,
                    tab=(body.get("tab") or "").strip() or None,
                    custom_tag=(body.get("custom_tag") or "").strip() or None,
                    only_cultivated=bool(body.get("only_cultivated")),
                    limit=60,
                )
                self._send_json(res)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        elif self.path == "/api/passive_path":
            try:
                start = (body.get("start") or "").strip()
                targets = body.get("targets") or []
                if not start or not isinstance(targets, list) or not targets:
                    self._send_json({"error": "需要提供起点 start 和至少一个目标 targets"}, 400)
                    return
                self._send_json(DB.shortest_passive_path(start, targets))
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        elif self.path == "/api/search_skills":
            try:
                kw_str = (body.get("keywords") or "").strip()
                keywords = [k for k in kw_str.split() if k] if kw_str else None
                self._send_json(DB.search_skills(
                    keywords=keywords,
                    category=(body.get("category") or "").strip() or None,
                    gem_color=(body.get("gem_color") or "").strip() or None,
                    limit=80,
                ))
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        elif self.path == "/api/search_bases":
            try:
                kw_str = (body.get("keywords") or "").strip()
                keywords = [k for k in kw_str.split() if k] if kw_str else None
                res = DB.search_bases(
                    keywords=keywords,
                    group=(body.get("group") or "").strip() or None,
                    category=(body.get("category") or "").strip() or None,
                    has_implicit=bool(body.get("has_implicit")),
                    sort_by=(body.get("sort_by") or "req_level").strip(),
                    limit=120,
                )
                for it in res.get("items", []):
                    img_f = it.get("image_file") or ""
                    if img_f and (BASE_IMG_DIR / Path(img_f).name).exists():
                        it["image_web_path"] = f"/base-images/{Path(img_f).name}"
                    else:
                        it["image_web_path"] = it.get("image_url") or ""
                self._send_json(res)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        elif self.path == "/api/search_vaal_enchants":
            try:
                kw_str = (body.get("keywords") or "").strip()
                keywords = [k for k in kw_str.split() if k] if kw_str else None
                res = DB.search_vaal_enchants(
                    category=(body.get("category") or "").strip() or None,
                    group=(body.get("group") or "").strip() or None,
                    keywords=keywords,
                    limit=120,
                )
                self._send_json(res)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        elif self.path == "/api/update_apply":
            with UPDATE_LOCK:
                if UPDATE_STATE["running"]:
                    self._send_json({"ok": False, "error": "正在更新中，请稍候…"}, 409)
                    return
                UPDATE_STATE.update({"running": True, "status": "准备下载更新包…", "error": "", "done": False, "result": None})

            # 安全：下载地址只由服务端从 GitHub Releases API 获取，忽略请求体里的任何 URL
            preserve = body.get("preserve_user_files", True) is not False

            def _worker():
                def _on_status(msg: str):
                    with UPDATE_LOCK:
                        UPDATE_STATE["status"] = msg
                try:
                    res = apply_update(preserve_user_files=preserve, on_status=_on_status)
                    with UPDATE_LOCK:
                        UPDATE_STATE.update({
                            "running": False,
                            "done": True,
                            "result": res,
                            "status": f"已更新至 v{res['new_version']}（更新 {res['updated_files']} 个文件），正在重启服务…",
                        })
                    _schedule_self_restart(1.4)
                except Exception as e:
                    with UPDATE_LOCK:
                        UPDATE_STATE.update({"running": False, "done": False, "error": str(e), "status": ""})

            threading.Thread(target=_worker, daemon=True).start()
            self._send_json({"ok": True, "started": True})

        elif self.path == "/api/unique_tags":
            try:
                slug = (body.get("slug") or "").strip()
                tags = body.get("tags")
                if not slug or not isinstance(tags, list):
                    self._send_json({"error": "需要提供 slug 和 tags 列表"}, 400)
                    return
                saved = DB.set_unique_tags(slug, tags)
                self._send_json({
                    "slug": slug,
                    "tags": saved,
                    "all_tags": DB.all_custom_unique_tags(),
                })
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        elif self.path == "/api/settings":
            try:
                if body.get("reset"):
                    saved = save_runtime_settings(DEFAULT_RUNTIME_SETTINGS)
                else:
                    saved = save_runtime_settings(body.get("settings") or body)
                self._send_json({"ok": True, "settings": saved})
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        elif self.path == "/api/custom_logic":
            try:
                content = body.get("content")
                if not isinstance(content, str):
                    self._send_json({"error": "content 必须是字符串"}, 400)
                    return
                CUSTOM_LOGIC_PATH.parent.mkdir(parents=True, exist_ok=True)
                CUSTOM_LOGIC_PATH.write_text(content, encoding="utf-8")
                self._send_json({"ok": True, "length": len(content)})
            except Exception as e:
                self._send_json({"error": str(e)}, 500)
        else:
            self.send_error(404)


def main():
    import sys
    import webbrowser

    port = int(os.environ.get("PORT", "8765"))
    url = f"http://127.0.0.1:{port}"
    configure_allowed_hosts(port)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"P2F · PoE2 Foundry 已启动：{url}")
    print(f"已加载 {len(DB.mods)} 条词缀、{len(DB.uniques)} 件暗金、{len(DB.skills)} 颗技能宝石。按 Ctrl+C 退出。")

    no_browser = ("--no-browser" in sys.argv) or (os.environ.get("NO_BROWSER", "").strip() in ("1", "true", "True"))
    if not no_browser:
        def _open():
            time.sleep(0.6)
            try:
                webbrowser.open(url)
            except Exception:
                pass
        threading.Thread(target=_open, daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止服务。")


if __name__ == "__main__":
    main()
