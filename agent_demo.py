#!/usr/bin/env python3
"""
流放之路2（PoE2）装备词缀问答 Agent Demo

特点：
- 零第三方依赖（仅使用 Python 标准库），支持任意 OpenAI 兼容接口
  （OpenAI / DeepSeek / 通义千问 / 硅基流动 / Kimi / OpenRouter / Ollama 等）。
- 直接读取 output/poe2_mods.jsonl 与 output/md/00_词缀数据说明.md，
  通过 Function Calling 做精确查询与权重概率计算（不需要向量 RAG）。

使用方式：
  1. 复制 config.example.env 为 .env 并填入你的 API_KEY / BASE_URL / MODEL
  2. 运行交互对话：python3 agent_demo.py
  3. 无 API Key 本地测试工具：python3 agent_demo.py --test-tools
"""
from __future__ import annotations
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "output" / "poe2_mods.jsonl"
UNIQUES_PATH = ROOT / "output" / "uniques" / "poe2_uniques.jsonl"
UNIQUE_TAGS_PATH = ROOT / "output" / "uniques" / "unique_tags.json"
SKILLS_PATH = ROOT / "output" / "skills" / "poe2_skills.jsonl"
KEYWORDS_PATH = ROOT / "output" / "keywords" / "poe2_keywords.jsonl"
PASSIVE_GRAPH_PATH = ROOT / "output" / "passive_tree" / "poe2_passive_graph.json"
ASCENDANCIES_PATH = ROOT / "output" / "ascendancies" / "poe2_ascendancies.jsonl"
EMOTIONS_PATH = ROOT / "output" / "liquid_emotions" / "poe2_emotions.jsonl"
ANOINTS_PATH = ROOT / "output" / "liquid_emotions" / "poe2_anoints.jsonl"
BASES_PATH = ROOT / "output" / "bases" / "poe2_bases.jsonl"
VAAL_ENCHANTS_PATH = ROOT / "output" / "bases" / "poe2_vaal_enchants.jsonl"
CRAFTING_PATH = ROOT / "output" / "crafting" / "poe2_crafting.jsonl"
CUSTOM_LOGIC_PATH = ROOT / "output" / "custom_logic.md"
SETTINGS_PATH = ROOT / "output" / "runtime_settings.json"
DOC_PATH = ROOT / "output" / "md" / "00_词缀数据说明.md"

DEFAULT_RUNTIME_SETTINGS = {
    "temperature": 0.0,
    "require_tool_first": True,
    "single_max_steps": 8,
    "expert_max_steps": 5,
    "limit_mods": 80,
    "limit_uniques": 40,
    "limit_bases": 35,
    "limit_skills": 30,
    "limit_passives": 30,
    "limit_anoints": 30,
    "limit_keywords": 15,
    "limit_mech_uniques": 35,
    "limit_mech_mods": 40,
    "limit_mech_skills": 40,
    "limit_rank_top_n": 20,
}


def load_runtime_settings() -> dict:
    cfg = dict(DEFAULT_RUNTIME_SETTINGS)
    if SETTINGS_PATH.exists():
        try:
            saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for k, v in saved.items():
                    if k in cfg:
                        cfg[k] = v
        except Exception:
            pass
    return cfg


def save_runtime_settings(updates: dict) -> dict:
    cfg = load_runtime_settings()
    for k, v in (updates or {}).items():
        if k not in DEFAULT_RUNTIME_SETTINGS:
            continue
        default_val = DEFAULT_RUNTIME_SETTINGS[k]
        if isinstance(default_val, bool):
            cfg[k] = bool(v)
        elif isinstance(default_val, int):
            try:
                cfg[k] = max(1, min(300, int(v)))
            except (TypeError, ValueError):
                pass
        elif isinstance(default_val, float):
            try:
                cfg[k] = max(0.0, min(2.0, round(float(v), 2)))
            except (TypeError, ValueError):
                pass
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg
ENV_PATH = ROOT / ".env"


# ---------------------------------------------------------------------------
# 1. 配置加载
# ---------------------------------------------------------------------------
def load_dotenv(path: Path):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


# ---------------------------------------------------------------------------
# 2. 词缀数据库（内存加载，1.8 万条约 0.1 秒）
# ---------------------------------------------------------------------------
class ModDatabase:
    def __init__(self, jsonl_path: Path, uniques_path: Path | None = None):
        if not jsonl_path.exists():
            raise FileNotFoundError(f"未找到词缀数据：{jsonl_path}")
        self.mods = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.categories = sorted({m["category"] for m in self.mods})
        self.groups = sorted({m["category_group"] for m in self.mods})
        self.sources = sorted({m["source"] for m in self.mods})

        u_path = uniques_path or UNIQUES_PATH
        if u_path.exists():
            self.uniques = [
                json.loads(line)
                for line in u_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            self.uniques = []
        self.unique_classes = sorted({u["item_class"] for u in self.uniques if u.get("item_class")})
        self.unique_tabs = sorted({u["tab"] for u in self.uniques if u.get("tab")})
        self.unique_tags_path = UNIQUE_TAGS_PATH
        self.unique_tags: dict[str, list[str]] = self._load_unique_tags()

        self.skills = self._load_jsonl(SKILLS_PATH)
        self.skills_by_slug = {s["slug"]: s for s in self.skills if s.get("slug")}
        self.keywords = self._load_jsonl(KEYWORDS_PATH)
        self.keywords_by_alias: dict[str, dict] = {}
        for kw in self.keywords:
            for a in kw.get("aliases") or [kw.get("name", "")]:
                if a:
                    self.keywords_by_alias[a] = kw

        # 天赋树图结构
        if PASSIVE_GRAPH_PATH.exists():
            pg = json.loads(PASSIVE_GRAPH_PATH.read_text(encoding="utf-8"))
            self.passive_nodes: dict[str, dict] = pg.get("nodes", {})
            self.passive_class_starts: dict[str, str] = pg.get("class_starts", {})
            self.passive_valid_list: list[dict] = [
                n for n in self.passive_nodes.values()
                if not n.get("is_dnt") and (n.get("name") or n.get("stats"))
            ]
        else:
            self.passive_nodes = {}
            self.passive_class_starts = {}
            self.passive_valid_list = []

        self.ascendancies = self._load_jsonl(ASCENDANCIES_PATH)
        self.emotions = self._load_jsonl(EMOTIONS_PATH)
        self.anoints = self._load_jsonl(ANOINTS_PATH)
        self.anoints_by_name = {a["name"]: a for a in self.anoints if a.get("name")}
        self.bases = self._load_jsonl(BASES_PATH)
        for b in self.bases:
            b["_metrics"] = self._parse_base_metrics(b)
        self.base_groups = list(dict.fromkeys(b["group"] for b in self.bases if b.get("group")))
        self.base_categories = list(dict.fromkeys(b["category"] for b in self.bases if b.get("category")))
        self.vaal_enchants = self._load_jsonl(VAAL_ENCHANTS_PATH)
        self.vaal_categories = list(dict.fromkeys(v["category"] for v in self.vaal_enchants if v.get("category")))
        self.crafting = self._load_jsonl(CRAFTING_PATH)
        self.crafting_categories = list(dict.fromkeys(c["category"] for c in self.crafting if c.get("category")))

    @staticmethod
    def _load_jsonl(path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def _load_unique_tags(self) -> dict[str, list[str]]:
        if not self.unique_tags_path.exists():
            return {}
        try:
            data = json.loads(self.unique_tags_path.read_text(encoding="utf-8"))
            return {k: list(v) for k, v in data.items() if isinstance(v, list)}
        except Exception:
            return {}

    def set_unique_tags(self, slug: str, tags: list[str]) -> list[str]:
        cleaned = []
        for t in tags:
            t = str(t).strip()
            if t and t not in cleaned:
                cleaned.append(t)
        if cleaned:
            self.unique_tags[slug] = cleaned
        else:
            self.unique_tags.pop(slug, None)
        self.unique_tags_path.parent.mkdir(parents=True, exist_ok=True)
        self.unique_tags_path.write_text(
            json.dumps(self.unique_tags, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return cleaned

    def all_custom_unique_tags(self) -> list[str]:
        return sorted({t for tags in self.unique_tags.values() for t in tags})

    @staticmethod
    def _max_number(text: str) -> float:
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]
        return max(nums) if nums else 0.0

    def list_metadata(self) -> dict:
        by_group = defaultdict(set)
        for m in self.mods:
            by_group[m["category_group"]].add(m["category"])
        return {
            "total_records": len(self.mods),
            "categories_by_group": {g: sorted(v) for g, v in sorted(by_group.items())},
            "sources": self.sources,
            "total_uniques": len(self.uniques),
            "unique_tabs": self.unique_tabs,
            "unique_classes": self.unique_classes,
            "unique_custom_tags": self.all_custom_unique_tags(),
            "total_skills": len(self.skills),
            "total_keywords": len(self.keywords),
            "total_passives": len(self.passive_valid_list),
            "total_ascendancies": len(self.ascendancies),
            "total_anoints": len(self.anoints),
            "total_bases": len(self.bases),
            "base_groups": self.base_groups,
            "base_categories": self.base_categories,
            "total_vaal_enchants": len(self.vaal_enchants),
            "vaal_categories": self.vaal_categories,
            "total_crafting": len(self.crafting),
            "crafting_categories": self.crafting_categories,
        }

    @staticmethod
    def _parse_base_metrics(b: dict) -> dict[str, float]:
        stats = b.get("stats") or {}
        def _num(val: str) -> float:
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(val))]
            if not nums:
                return 0.0
            return sum(nums) / len(nums) if "-" in str(val) or "—" in str(val) else nums[0]

        phys = _num(stats.get("物理伤害", ""))
        aps = _num(stats.get("每秒攻击次数", ""))
        crit = _num(stats.get("暴击率", ""))
        armour = _num(stats.get("护甲", ""))
        evasion = _num(stats.get("闪避值", ""))
        es = _num(stats.get("能量护盾", ""))
        ward = _num(stats.get("符文结界", ""))
        block = _num(stats.get("格挡几率", ""))
        spirit = _num(stats.get("精魂", ""))
        phys_dps = round(phys * aps, 1) if phys and aps else 0.0
        return {
            "phys_dps": phys_dps,
            "aps": aps,
            "crit": crit,
            "armour": armour,
            "evasion": evasion,
            "es": es,
            "ward": ward,
            "block": block,
            "spirit": spirit,
        }

    def search_bases(
        self,
        keywords: list[str] | None = None,
        group: str | None = None,
        category: str | None = None,
        min_req_level: int | None = None,
        max_req_level: int | None = None,
        has_implicit: bool = False,
        sort_by: str = "req_level",
        limit: int = 35,
    ) -> dict:
        """检索 1,764 件 PoE2 装备底材，支持按大类/部位/等级/固有词缀筛选，并按物理 DPS/护甲/闪避/护盾/暴击/攻速/需求等级排序。"""
        kws = [k.lower() for k in (keywords or []) if k]
        g_filter = (group or "").strip()
        c_filter = (category or "").strip()
        matched = []
        for b in self.bases:
            if g_filter and b.get("group") != g_filter:
                continue
            if c_filter and b.get("category") != c_filter and c_filter.lower() not in (b.get("category_slug") or "").lower():
                continue
            lv = b.get("req_level")
            if min_req_level is not None and (lv is None or lv < min_req_level):
                continue
            if max_req_level is not None and (lv is not None and lv > max_req_level):
                continue
            if has_implicit and not (b.get("implicits") or b.get("granted_skills")):
                continue
            if kws:
                hay = " ".join([
                    b.get("name", ""),
                    b.get("name_en", ""),
                    b.get("group", ""),
                    b.get("category", ""),
                    b.get("requirements", ""),
                    " ".join(b.get("properties") or []),
                    " ".join(b.get("implicits") or []),
                    " ".join(b.get("explicits") or []),
                    " ".join(b.get("descriptions") or []),
                    " ".join(b.get("granted_skills") or []),
                ]).lower()
                if not all(k in hay for k in kws):
                    continue
            matched.append(b)

        sb = (sort_by or "req_level").strip().lower()
        if sb in ("phys_dps", "armour", "evasion", "es", "ward", "crit", "aps", "block", "spirit"):
            matched.sort(key=lambda x: ((x.get("_metrics") or {}).get(sb, 0.0), x.get("req_level") or 0), reverse=True)
        elif sb == "req_level_asc":
            matched.sort(key=lambda x: (x.get("req_level") if x.get("req_level") is not None else 999, x.get("name", "")))
        else:
            matched.sort(key=lambda x: (x.get("req_level") or 0, (x.get("_metrics") or {}).get("phys_dps", 0.0)), reverse=True)

        total = len(matched)
        out_items = []
        for b in matched[:limit]:
            row = {k: v for k, v in b.items() if k != "_metrics"}
            row["phys_dps"] = (b.get("_metrics") or {}).get("phys_dps", 0.0)
            out_items.append(row)
        return {
            "matched_count": total,
            "truncated": total > limit,
            "items": out_items,
        }

    def search_vaal_enchants(
        self,
        category: str | None = None,
        group: str | None = None,
        keywords: list[str] | None = None,
        limit: int = 60,
    ) -> dict:
        """检索全量 337 条瓦尔宝珠被腐化附魔（31 个装备与珠宝部位，普通/魔法/稀有/暗金通用）。"""
        kws = [k.lower() for k in (keywords or []) if k]
        c_filter = (category or "").strip()
        g_filter = (group or "").strip()
        matched = []
        for v in self.vaal_enchants:
            if g_filter and v.get("group") != g_filter:
                continue
            if c_filter:
                c_low = c_filter.lower()
                if (
                    c_low != (v.get("category") or "").lower()
                    and c_low not in (v.get("category") or "").lower()
                    and c_low not in (v.get("category_slug") or "").lower()
                ):
                    continue
            if kws:
                hay = " ".join([
                    v.get("group", ""),
                    v.get("category", ""),
                    v.get("text", ""),
                    " ".join(v.get("tags") or []),
                ]).lower()
                if not all(k in hay for k in kws):
                    continue
            matched.append(v)
        total = len(matched)
        return {
            "matched_count": total,
            "truncated": total > limit,
            "note": "同部位底子无论普通/魔法/稀有/暗金品质，瓦尔宝珠腐化出附魔时均从对应部位池抽取。",
            "items": matched[:limit],
        }

    def search_crafting(
        self,
        keywords: list[str] | None = None,
        category: str | None = None,
        limit: int = 40,
    ) -> dict:
        """检索 PoE2 常规工艺物品（蜕变/点金/富豪/增幅/崇高/剥离/混沌/亵渎骨头及 27 种做装预兆）。"""
        kws = [k.lower() for k in (keywords or []) if k]
        c_filter = (category or "").strip()
        matched = []
        for c in self.crafting:
            if c_filter and c.get("category") != c_filter:
                continue
            if kws:
                hay = " ".join([
                    c.get("name", ""),
                    c.get("name_en", ""),
                    c.get("category", ""),
                    c.get("restriction", ""),
                    c.get("summary_effect", ""),
                    " ".join(c.get("explicit_mods") or []),
                    c.get("description", ""),
                ]).lower()
                if not all(k in hay for k in kws):
                    continue
            matched.append(c)
        total = len(matched)
        return {
            "matched_count": total,
            "truncated": total > limit,
            "items": matched[:limit],
        }

    def search_anoints(
        self,
        keywords: list[str] | None = None,
        emotions: list[str] | None = None,
        anoint_only: bool = False,
        include_emotion_items: bool = False,
        limit: int = 30,
    ) -> dict:
        """检索液化情感涂油配方（874 条核心天赋，含 17 条涂油专属天赋），支持按天赋名/效果或按情感材料反查。"""
        kws = [k.lower() for k in (keywords or []) if k]
        emos = [e.lower() for e in (emotions or []) if e]
        matched = []
        for a in self.anoints:
            if anoint_only and not a.get("anoint_only"):
                continue
            if emos:
                # 检查配方里是否包含指定的所有情感关键词（支持多瓶同名匹配计数）
                full_list = [x.lower() for x in (a.get("emotions_full") or [])]
                short_list = [x.lower() for x in (a.get("emotions_short") or [])]
                used = [False] * len(full_list)
                ok = True
                for want in emos:
                    found_idx = -1
                    for idx in range(len(full_list)):
                        if not used[idx] and (want in full_list[idx] or want in short_list[idx]):
                            found_idx = idx
                            break
                    if found_idx < 0:
                        ok = False
                        break
                    used[found_idx] = True
                if not ok:
                    continue
            blob = " ".join([
                a.get("name", ""),
                a.get("english_name", ""),
                a.get("recipe_str", ""),
                " ".join(a.get("stats") or []),
            ]).lower()
            if kws and not all(k in blob for k in kws):
                continue
            matched.append(a)
        out = {
            "matched_count": len(matched),
            "truncated": len(matched) > limit,
            "items": matched[:limit],
        }
        if include_emotion_items:
            out["emotion_items"] = self.emotions
        return out

    def get_ascendancy(self, name: str | None = None) -> dict:
        """获取指定升华（或基础职业下所有升华）的完整大小点、前置依赖链与效果；不传 name 时返回全部 23 个升华目录。"""
        if not name:
            return {
                "total": len(self.ascendancies),
                "items": [
                    {
                        "name": a["name"],
                        "slug": a["slug"],
                        "base_class": a["base_class"],
                        "english_name": a["english_name"],
                        "node_count": a["node_count"],
                    }
                    for a in self.ascendancies
                ],
            }
        q = name.strip().lower()
        hits = [
            a for a in self.ascendancies
            if q in a["name"].lower()
            or q in a["english_name"].lower()
            or q in a["base_class"].lower()
            or q == a["slug"].lower()
        ]
        if not hits:
            return {"error": f"未找到升华或职业 '{name}'", "available": [a["name"] for a in self.ascendancies]}
        return {"matched_count": len(hits), "items": hits}

    def search_passives(
        self,
        keywords: list[str] | None = None,
        node_type: str | None = None,
        ascendancy: str | None = None,
        limit: int = 30,
    ) -> dict:
        """检索天赋树节点（基石/核心/小天赋/升华/珠宝插槽），重要大点优先排前。"""
        kws = [k.lower() for k in (keywords or []) if k]
        type_rank = {"基石天赋": 5, "核心天赋": 4, "升华天赋": 3, "珠宝插槽": 2, "专精": 1, "小天赋": 0}
        hits = []
        for n in self.passive_valid_list:
            if node_type and node_type != n.get("node_type"):
                continue
            if ascendancy and ascendancy not in (n.get("ascendancy") or ""):
                continue
            lines = [n.get("name", ""), n.get("ascendancy", ""), n.get("node_type", "")] + (n.get("stats") or [])
            blob = " ".join(lines).lower()
            if kws and not all(k in blob for k in kws):
                continue
            same_line = sum(1 for ln in lines if kws and all(k in ln.lower() for k in kws))
            score = (10 if same_line > 0 else 0) + type_rank.get(n.get("node_type", ""), 0)
            anoint = self.anoints_by_name.get(n["name"])
            row = {
                "id": n["id"],
                "name": n["name"],
                "node_type": n["node_type"],
                "ascendancy": n.get("ascendancy", ""),
                "stats": n.get("stats") or [],
                "x": n.get("x"),
                "y": n.get("y"),
            }
            if anoint:
                row["anoint_recipe"] = anoint["recipe_str"]
                row["anoint_only"] = anoint.get("anoint_only", False)
            hits.append((score, row))
        hits.sort(key=lambda x: (-x[0], x[1]["name"]))
        return {
            "matched_count": len(hits),
            "truncated": len(hits) > limit,
            "items": [x[1] for x in hits[:limit]],
        }

    def _resolve_passive_node(self, ref: str) -> str | None:
        ref = (ref or "").strip()
        if not ref:
            return None
        if ref in self.passive_nodes:
            return ref
        if ref in self.passive_class_starts:
            return self.passive_class_starts[ref]
        # 精确中文名匹配（优先主树基石/核心/起点，避开重名小天赋）
        priority = {"基石天赋": 5, "核心天赋": 4, "职业起点": 3, "升华天赋": 2, "小天赋": 1}
        exact = [n for n in self.passive_valid_list if n.get("name") == ref]
        if exact:
            exact.sort(key=lambda n: -priority.get(n.get("node_type", ""), 0))
            return exact[0]["id"]
        # 模糊包含匹配
        fuzzy = [n for n in self.passive_valid_list if ref in (n.get("name") or "")]
        if fuzzy:
            fuzzy.sort(key=lambda n: (-priority.get(n.get("node_type", ""), 0), len(n.get("name", ""))))
            return fuzzy[0]["id"]
        return None

    def shortest_passive_path(self, start: str, targets: list[str]) -> dict:
        """
        使用无向图 BFS 计算从起点（职业名/升华名/任意天赋节点）经过 1 个或多个目标天赋的最短路径与所需点数。
        多目标时采用多源 BFS 贪心连通（Steiner 树近似），自动复用已点路径以节省天赋点。
        """
        if not self.passive_nodes:
            return {"error": "未加载天赋树图结构数据"}

        start_id = self._resolve_passive_node(start)
        if not start_id:
            return {
                "error": f"未找到起点 '{start}'",
                "available_classes": sorted(self.passive_class_starts.keys())[:20],
            }

        target_ids = []
        unresolved = []
        for t in (targets or []):
            tid = self._resolve_passive_node(t)
            if tid:
                if tid not in target_ids:
                    target_ids.append(tid)
            else:
                unresolved.append(t)
        if unresolved:
            return {"error": f"以下目标天赋未找到：{unresolved}，请先用 search_passives 查准确名称或 ID"}
        if not target_ids:
            return {"error": "请至少提供一个目标天赋"}

        def bfs_from_set(sources: set[str], goal_set: set[str]) -> list[str] | None:
            q = deque(sources)
            parent: dict[str, str | None] = {s: None for s in sources}
            while q:
                cur = q.popleft()
                if cur in goal_set:
                    path = []
                    node = cur
                    while node is not None:
                        path.append(node)
                        node = parent[node]
                    path.reverse()
                    return path
                cur_node = self.passive_nodes.get(cur)
                if not cur_node:
                    continue
                for nb in cur_node.get("neighbors") or []:
                    if nb in parent:
                        continue
                    nb_node = self.passive_nodes.get(nb)
                    if not nb_node:
                        continue
                    # 寻路不穿行升华孤岛、专精节点以及其他职业的出生点
                    nt = nb_node.get("node_type", "")
                    if nb not in goal_set and nt in ("升华天赋", "升华起点", "专精", "职业起点"):
                        continue
                    parent[nb] = cur
                    q.append(nb)
            return None

        allocated: set[str] = {start_id}
        remaining: set[str] = set(target_ids) - allocated
        legs = []

        while remaining:
            path = bfs_from_set(allocated, remaining)
            if not path:
                return {
                    "error": f"无法在主天赋树上连通以下目标：{[self.passive_nodes[x]['name'] for x in remaining]}（可能是升华专属节点或未连通节点）"
                }
            reached = path[-1]
            remaining.remove(reached)
            new_nodes = [nid for nid in path if nid not in allocated]
            allocated.update(new_nodes)
            legs.append({
                "from": self.passive_nodes[path[0]]["name"] or path[0],
                "to": self.passive_nodes[reached]["name"] or reached,
                "to_id": reached,
                "added_points": len(new_nodes),
                "path": [
                    {
                        "id": nid,
                        "name": self.passive_nodes[nid].get("name", ""),
                        "node_type": self.passive_nodes[nid].get("node_type", ""),
                        "stats": self.passive_nodes[nid].get("stats") or [],
                    }
                    for nid in path
                ],
            })

        start_is_class = self.passive_nodes[start_id].get("node_type") == "职业起点"
        total_points = len(allocated) - (1 if start_is_class else 0)
        notables_on_path = [
            {"id": nid, "name": self.passive_nodes[nid]["name"], "node_type": self.passive_nodes[nid]["node_type"]}
            for nid in allocated
            if self.passive_nodes[nid].get("node_type") in ("基石天赋", "核心天赋", "珠宝插槽")
        ]

        return {
            "start": start,
            "start_node_id": start_id,
            "start_node_name": self.passive_nodes[start_id].get("name", ""),
            "targets": [self.passive_nodes[tid]["name"] for tid in target_ids],
            "total_points_required": total_points,
            "allocated_node_count": len(allocated),
            "notables_and_keystones_passed": notables_on_path,
            "legs": legs,
        }

    def format_unique_item(self, u: dict) -> dict:
        slug = u.get("slug", "")
        img_file = u.get("image_file") or ""
        img_web = f"/unique-images/{Path(img_file).name}" if img_file else ""
        granted = []
        for sk in (u.get("granted_skills") or []):
            s_icon = sk.get("icon_file") or ""
            granted.append({
                "slug": sk.get("slug", ""),
                "name": sk.get("name", ""),
                "icon_web_path": f"/skill-icons/{Path(s_icon).name}" if s_icon else "",
            })
        return {
            "slug": slug,
            "tab": u.get("tab"),
            "name": u.get("name"),
            "english_name": u.get("english_name", ""),
            "base_type": u.get("base_type"),
            "item_class": u.get("item_class"),
            "requirements": u.get("requirements"),
            "properties": u.get("properties") or [],
            "detailed_properties": u.get("detailed_properties") or [],
            "implicit_mods": u.get("implicit_mods") or [],
            "explicit_mods": u.get("explicit_mods") or [],
            "cultivated_mods": u.get("cultivated_mods") or [],
            "flavour_text": u.get("flavour_text", ""),
            "granted_skills": granted,
            "keywords_used": u.get("keywords_used") or [],
            "custom_tags": self.unique_tags.get(slug, []),
            "corrupted": u.get("corrupted", False),
            "url": u.get("url"),
            "image_web_path": img_web,
        }

    def get_unique_by_slug(self, slug: str) -> dict | None:
        for u in self.uniques:
            if u.get("slug") == slug:
                return self.format_unique_item(u)
        return None

    def get_skill_detail(self, slug: str) -> dict | None:
        s = self.skills_by_slug.get(slug)
        if not s:
            return None
        item = dict(s)
        icon_f = s.get("icon_file") or ""
        item["icon_web_path"] = f"/skill-icons/{Path(icon_f).name}" if icon_f else ""

        def resolve_list(slugs: list[str]) -> list[dict]:
            out = []
            for sl in slugs:
                ref = self.skills_by_slug.get(sl)
                if ref:
                    ic = ref.get("icon_file") or ""
                    out.append({
                        "slug": sl,
                        "name": ref.get("name", sl),
                        "gem_color": ref.get("gem_color", ""),
                        "category": ref.get("category", ""),
                        "description": (ref.get("description") or "").split("\n")[0][:90],
                        "icon_web_path": f"/skill-icons/{Path(ic).name}" if ic else "",
                    })
                else:
                    out.append({"slug": sl, "name": sl, "gem_color": "", "category": "", "description": "", "icon_web_path": ""})
            return out

        item["supported_by_items"] = resolve_list(s.get("supported_by") or [])
        item["supported_gems_items"] = resolve_list(s.get("supported_gems") or [])
        return item

    def search_skills(
        self,
        keywords: list[str] | None = None,
        category: str | None = None,
        gem_color: str | None = None,
        limit: int = 30,
    ) -> dict:
        kws = [k.lower() for k in (keywords or []) if k]
        matched = []
        for s in self.skills:
            if category and category != s.get("category"):
                continue
            if gem_color and gem_color not in (s.get("gem_color") or ""):
                continue
            blob = " ".join([
                s.get("name", ""),
                s.get("english_name", ""),
                s.get("category", ""),
                s.get("gem_color", ""),
                s.get("type_line", ""),
                s.get("tags", ""),
                s.get("description", ""),
                " ".join(s.get("properties") or []),
                " ".join(s.get("explicit_mods") or []),
                " ".join(s.get("quality_mods") or []),
            ]).lower()
            if kws and not all(k in blob for k in kws):
                continue
            icon_f = s.get("icon_file") or ""
            item = dict(s)
            item["icon_web_path"] = f"/skill-icons/{Path(icon_f).name}" if icon_f else ""
            matched.append(item)
        return {"matched_count": len(matched), "truncated": len(matched) > limit, "items": matched[:limit]}

    def rank_skills_by_level(
        self,
        level: int = 20,
        metric: str = "attack_multiplier",
        tag_filter: str | None = None,
        top_n: int = 20,
    ) -> dict:
        """
        全量扫描所有 958 个宝石的 Level Effect 等级数值表，按指定等级和指标精确排序（防止大模型靠猜漏掉高倍率/高点伤技能）。
        metric:
          - 'attack_multiplier': 按指定等级的伤害倍率(%)降序排列（攻击技能核心指标）
          - 'spell_damage': 按指定等级的基础伤害数值（如 '造成 X - Y 伤害' 的均值）降序排列（法术技能核心指标）
          - 'mana': 按指定等级的魔力消耗降序排列
        """
        lv_str = str(level)
        ranked = []
        skip_cols = {"等级", "Requires 等级", "力量", "敏捷", "智慧", "魔力"}

        for g in self.skills:
            if tag_filter:
                blob = f"{g.get('type_line', '')} {g.get('tags', '')} {g.get('active_types', '')} {g.get('category', '')}"
                if tag_filter not in blob:
                    continue
            lv = g.get("level_effect") or {}
            headers = lv.get("headers") or []
            rows = lv.get("rows") or []
            target_row = None
            for r in rows:
                if r and r[0].strip() == lv_str:
                    target_row = r
                    break
            if not target_row:
                continue

            best_score = 0.0
            best_col = ""
            best_val = ""
            all_cols = {}

            for h, val in zip(headers[1:], target_row[1:]):
                if not val:
                    continue
                all_cols[h] = val
                if metric == "mana":
                    if h == "魔力":
                        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", val)]
                        if nums:
                            best_score, best_col, best_val = max(nums), h, val
                elif metric == "attack_multiplier":
                    if h in skip_cols or "%" not in val:
                        continue
                    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", val)]
                    if nums and max(nums) > best_score:
                        best_score, best_col, best_val = max(nums), h, val
                elif metric == "spell_damage":
                    if h in skip_cols or "%" in val:
                        continue
                    # 优先匹配带「伤害」的列（如 '造成 1 - 10 闪电伤害'）
                    if "伤害" not in h and "Damage" not in h:
                        continue
                    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", val.replace(",", " "))]
                    if nums:
                        avg = sum(nums) / len(nums)
                        if avg > best_score:
                            best_score, best_col, best_val = avg, h, val

            if best_score > 0:
                ranked.append((best_score, {
                    "name": g.get("name"),
                    "slug": g.get("slug"),
                    "category": g.get("category"),
                    "type_line": g.get("type_line"),
                    "tags": g.get("tags"),
                    "level": level,
                    "metric_column": best_col,
                    "metric_value": best_val,
                    "score": round(best_score, 2),
                    "level_row": all_cols,
                }))

        ranked.sort(key=lambda x: -x[0])
        return {
            "level": level,
            "metric": metric,
            "tag_filter": tag_filter,
            "scanned_gems": len(self.skills),
            "matched_count": len(ranked),
            "top_items": [x[1] for x in ranked[:top_n]],
        }

    def search_keywords(self, query: str, limit: int = 15) -> dict:
        q = (query or "").strip().lower()
        exact, partial = [], []
        for kw in self.keywords:
            aliases = [a.lower() for a in (kw.get("aliases") or [kw.get("name", "")])]
            if q in aliases or q == (kw.get("name") or "").lower():
                exact.append(kw)
            elif q in " ".join(aliases) or q in (kw.get("description") or "").lower():
                partial.append(kw)
        items = (exact + partial)[:limit]
        return {
            "matched_count": len(exact) + len(partial),
            "items": items,
        }

    # 内置 PoE2 同义词映射，避免模型临场忘换近义词
    SYNONYM_MAP = {
        "生命": ["生命上限", "生命"],
        "生命值": ["生命上限", "生命"],
        "血量": ["生命上限", "生命"],
        "魔力": ["魔力上限", "魔力"],
        "蓝量": ["魔力上限", "魔力"],
        "护盾": ["能量护盾"],
        "ES": ["能量护盾"],
        "暴击": ["暴击率", "暴击几率", "暴击伤害"],
        "暴击率": ["暴击率", "暴击几率"],
        "输出": ["伤害", "暴击", "荆棘", "点燃", "流血", "中毒", "腐化之血", "异常"],
        "伤害": ["伤害", "荆棘", "点燃", "流血", "中毒", "腐化之血"],
        "吸血": ["生命偷取"],
        "反伤": ["荆棘"],
        "攻速": ["攻击速度", "技能速度"],
        "施法速度": ["施法速度", "技能速度"],
    }

    def search_mechanism(
        self,
        core_stat: str,
        goal: str = "伤害",
        scope: str = "all",
        limit_uniques: int | None = None,
        limit_mods: int | None = None,
        limit_skills: int | None = None,
    ) -> dict:
        rs = load_runtime_settings()
        limit_uniques = limit_uniques if limit_uniques is not None else rs["limit_mech_uniques"]
        limit_mods = limit_mods if limit_mods is not None else rs["limit_mech_mods"]
        limit_skills = limit_skills if limit_skills is not None else rs["limit_mech_skills"]
        stat_terms = self.SYNONYM_MAP.get(core_stat.strip(), [core_stat.strip()])
        goal_terms = self.SYNONYM_MAP.get(goal.strip(), [goal.strip()]) if goal else []
        mech_patterns = [
            ("缩放型", ["每"]),
            ("转化/附加型", ["相当于", "等同", "转化为", "附加", "造成"]),
            ("消耗/献祭型", ["消耗", "献祭"]),
        ]
        noise_phrases = (
            "生命偷取", "魔力偷取", "每秒再生", "每秒回复",
            "每击败", "每击中一名敌人获得", "吸纳为生命", "每秒失去",
        )

        out = {
            "core_stat": core_stat,
            "expanded_stat_terms": stat_terms,
            "goal": goal,
            "scope": scope,
        }

        # 1. 扫描暗金
        if scope in ("all", "equipment"):
            unique_hits = []
            for u in self.uniques:
                mod_lines = (
                    (u.get("implicit_mods") or [])
                    + (u.get("explicit_mods") or [])
                    + (u.get("cultivated_mods") or [])
                )
                matched_types = []
                matched_lines = []
                has_goal = False
                for ln in mod_lines:
                    if not any(st in ln for st in stat_terms):
                        continue
                    if any(np in ln for np in noise_phrases):
                        continue
                    for mtype, mwords in mech_patterns:
                        if any(mw in ln for mw in mwords):
                            if mtype not in matched_types:
                                matched_types.append(mtype)
                            if ln not in matched_lines:
                                matched_lines.append(ln)
                            if not goal_terms or any(gt in ln for gt in goal_terms):
                                has_goal = True
                if matched_lines:
                    score = (10 if has_goal else 0) + (3 if any(stat_terms[0] in l for l in matched_lines) else 0) + len(matched_lines)
                    fmt = self.format_unique_item(u)
                    unique_hits.append((score, {
                        "name": fmt["name"],
                        "base_type": fmt["base_type"],
                        "item_class": fmt["item_class"],
                        "requirements": fmt["requirements"],
                        "mechanism_types": matched_types,
                        "matched_lines": matched_lines,
                        "explicit_mods": fmt["explicit_mods"],
                        "cultivated_mods": fmt["cultivated_mods"],
                    }))
            unique_hits.sort(key=lambda x: (-x[0], x[1]["name"]))
            out["unique_matched_count"] = len(unique_hits)
            out["uniques"] = [x[1] for x in unique_hits[:limit_uniques]]

        # 2. 扫描普通/稀有/渎灵/增幅器词缀
        if scope in ("all", "equipment"):
            mod_grouped = defaultdict(list)
            for m in self.mods:
                txt = m["text"]
                if not any(st in txt for st in stat_terms):
                    continue
                if any(np in txt for np in noise_phrases):
                    continue
                hit_type = None
                for mtype, mwords in mech_patterns:
                    if any(mw in txt for mw in mwords):
                        hit_type = mtype
                        break
                if not hit_type:
                    continue
                if goal_terms and not any(gt in txt for gt in goal_terms) and hit_type != "消耗/献祭型":
                    continue
                key = (
                    hit_type,
                    m["source"],
                    m["affix_type"],
                    m["name"] or "-",
                    m["level"],
                    txt,
                    m["weight"],
                    "/".join(m["mod_family"]),
                )
                mod_grouped[key].append(m["category"])

            mod_items = []
            for (ht, src, at, name, lv, txt, w, fam), cats in sorted(mod_grouped.items()):
                mod_items.append({
                    "mechanism_type": ht,
                    "source": src,
                    "affix_type": at,
                    "name": name,
                    "level": lv,
                    "text": txt,
                    "weight": w,
                    "mod_family": fam,
                    "categories": sorted(set(cats)),
                })
            out["mod_matched_count"] = len(mod_items)
            out["mods"] = mod_items[:limit_mods]

        # 3. 扫描全量 958 个技能/精神增益/辅助宝石
        if scope in ("all", "skills"):
            skill_hits = []
            for s in self.skills:
                s_lines = (
                    ([s.get("description")] if s.get("description") else [])
                    + (s.get("explicit_mods") or [])
                    + (s.get("quality_mods") or [])
                )
                matched_types = []
                matched_lines = []
                has_goal = False
                for ln in s_lines:
                    if not any(st in ln for st in stat_terms):
                        continue
                    if any(np in ln for np in noise_phrases):
                        continue
                    for mtype, mwords in mech_patterns:
                        if any(mw in ln for mw in mwords):
                            if mtype not in matched_types:
                                matched_types.append(mtype)
                            if ln not in matched_lines:
                                matched_lines.append(ln)
                            if not goal_terms or any(gt in ln for gt in goal_terms):
                                has_goal = True
                if matched_lines:
                    # 真正的自身属性缩放/转化（含「每…附加/提高/获得/总增」或「相当于/等同」）优先于「破损/粉碎敌人护甲」
                    is_true_scaling = any(
                        ("每" in l and any(w in l for w in ("附加", "提高", "获得", "总增", "造成")))
                        or any(w in l for w in ("相当于", "等同", "转化为"))
                        for l in matched_lines
                    )
                    is_enemy_break = all(("破损" in l or "粉碎" in l) and "每" not in l for l in matched_lines)
                    score = (
                        (20 if is_true_scaling else 0)
                        + (10 if has_goal else 0)
                        + (3 if any(stat_terms[0] in l for l in matched_lines) else 0)
                        - (8 if is_enemy_break else 0)
                        + len(matched_lines)
                    )
                    skill_hits.append((score, {
                        "slug": s.get("slug"),
                        "name": s.get("name"),
                        "category": s.get("category"),
                        "type_line": s.get("type_line"),
                        "tags": s.get("tags"),
                        "mechanism_types": matched_types,
                        "matched_lines": matched_lines,
                        "explicit_mods": s.get("explicit_mods") or [],
                    }))
            skill_hits.sort(key=lambda x: (-x[0], x[1]["name"]))
            out["skill_matched_count"] = len(skill_hits)
            out["skills"] = [x[1] for x in skill_hits[:limit_skills]]

        return out

    def search_uniques(
        self,
        keywords: list[str] | None = None,
        exclude_keywords: list[str] | None = None,
        item_class: str | None = None,
        tab: str | None = None,
        custom_tag: str | None = None,
        only_cultivated: bool = False,
        same_line_only: bool = False,
        limit: int = 40,
    ) -> dict:
        """检索传奇（暗金）装备，优先把所有关键词命中在同一条词缀内的装备排在最前面。"""
        matched = []
        kws_lower = [kw.lower() for kw in (keywords or []) if kw]
        ex_lower = [kw.lower() for kw in (exclude_keywords or []) if kw]

        for u in self.uniques:
            slug = u.get("slug", "")
            u_tags = self.unique_tags.get(slug, [])
            if tab and tab != u.get("tab"):
                continue
            if item_class and item_class not in (u.get("item_class") or "") and item_class not in (u.get("base_type") or ""):
                continue
            if custom_tag and custom_tag not in u_tags:
                continue
            if only_cultivated and not u.get("cultivated_mods"):
                continue

            lines = (
                [u.get("name", ""), u.get("base_type", ""), u.get("item_class", "")]
                + u_tags
                + (u.get("properties") or [])
                + (u.get("implicit_mods") or [])
                + (u.get("explicit_mods") or [])
                + (u.get("cultivated_mods") or [])
            )
            blob = " ".join(lines).lower()
            if kws_lower and not all(kw in blob for kw in kws_lower):
                continue
            if ex_lower and any(kw in blob for kw in ex_lower):
                continue

            # 计算单行精准命中数：所有关键词同时出现在同一条词缀里，权重远高于跨行拼凑
            same_line_hits = 0
            if kws_lower:
                for ln in lines:
                    ln_l = ln.lower()
                    if all(kw in ln_l for kw in kws_lower):
                        same_line_hits += 1
            if same_line_only and kws_lower and same_line_hits == 0:
                continue

            matched.append((same_line_hits, self.format_unique_item(u)))

        # 单行命中的装备优先排在前面，防止跨行噪音把核心暗金挤出 limit
        matched.sort(key=lambda x: -x[0])
        items = [x[1] for x in matched]

        return {
            "matched_count": len(items),
            "same_line_matched_count": sum(1 for s, _ in matched if s > 0),
            "truncated": len(items) > limit,
            "items": items[:limit],
        }

    def search_mods(
        self,
        keywords: list[str] | None = None,
        exclude_keywords: list[str] | None = None,
        category: str | None = None,
        category_group: str | None = None,
        source: str | None = None,
        affix_type: str | None = None,
        tag: str | None = None,
        mod_family: str | None = None,
        max_ilvl: int | None = None,
        min_number: float | None = None,
        limit: int = 80,
    ) -> dict:
        """按条件精确检索词缀，并按「来源/前后缀/词条文本」合并装备分类，避免刷屏。"""
        results = []
        for m in self.mods:
            text = m["text"]
            searchable = f"{text} {m['name']} {' '.join(m['mod_family'])} {' '.join(m['tags'])}"
            if keywords and not all(kw in searchable for kw in keywords):
                continue
            if exclude_keywords and any(kw in text for kw in exclude_keywords):
                continue
            if category and category not in m["category"]:
                continue
            if category_group and category_group != m["category_group"]:
                continue
            if source and source not in m["source"]:
                continue
            if affix_type and affix_type != m["affix_type"]:
                continue
            if tag and tag not in m["tags"]:
                continue
            if mod_family and not any(mod_family.lower() in f.lower() for f in m["mod_family"]):
                continue
            if max_ilvl is not None and isinstance(m["level"], int) and m["level"] > max_ilvl:
                continue
            if min_number is not None and self._max_number(text) < min_number:
                continue
            results.append(m)

        # 按 (source, affix_type, name, level, text, weight, mod_family) 聚合装备分类
        grouped = defaultdict(list)
        for m in results:
            key = (
                m["source"],
                m["affix_type"],
                m["name"] or "-",
                m["level"],
                m["text"],
                m["weight"],
                "/".join(m["mod_family"]),
            )
            grouped[key].append(m["category"])

        items = []
        for (src, at, name, lv, txt, w, fam), cats in sorted(
            grouped.items(), key=lambda x: (x[0][0], x[0][1], x[0][3] if isinstance(x[0][3], int) else 0, x[0][4])
        ):
            items.append({
                "source": src,
                "affix_type": at,
                "name": name,
                "level": lv,
                "text": txt,
                "weight": w,
                "mod_family": fam,
                "categories": sorted(set(cats)),
            })

        return {
            "matched_raw_rows": len(results),
            "grouped_count": len(items),
            "truncated": len(items) > limit,
            "items": items[:limit],
        }

    def calc_mod_probability(
        self,
        category: str,
        item_level: int,
        affix_type: str = "前缀",
        source: str = "基础",
        target_keywords: list[str] | None = None,
        existing_families: list[str] | None = None,
    ) -> dict:
        """
        计算指定装备、物品等级、词缀池下，目标词缀的精确出现概率。
        自动处理规则：
        - 渎灵词缀与异界的合并在同一权重池
        - 排除已有词缀族（互斥）
        - 过滤物品等级 > item_level 的词缀
        """
        if category not in self.categories:
            fuzzy = [c for c in self.categories if category in c]
            return {
                "error": f"未找到精确分类 '{category}'",
                "suggestions": fuzzy[:10],
            }

        # 渎灵词缀与异界的合并计算权重
        if source in ("渎灵词缀", "异界的"):
            valid_sources = {"渎灵词缀", "异界的"}
        else:
            valid_sources = {source}

        existing = set(existing_families or [])
        pool = []
        for m in self.mods:
            if m["category"] != category:
                continue
            if m["source"] not in valid_sources:
                continue
            if m["affix_type"] != affix_type:
                continue
            if isinstance(m["level"], int) and m["level"] > item_level:
                continue
            if existing and any(f in existing for f in m["mod_family"]):
                continue
            w = m["weight"]
            if not isinstance(w, (int, float)) or w <= 0:
                continue
            pool.append(m)

        total_weight = sum(m["weight"] for m in pool)
        if total_weight == 0:
            return {
                "category": category,
                "item_level": item_level,
                "sources_used": sorted(valid_sources),
                "affix_type": affix_type,
                "total_weight": 0,
                "pool_size": 0,
                "message": "该条件下没有可随机生成的词缀（权重总和为 0）",
            }

        targets = pool
        if target_keywords:
            targets = [
                m for m in pool
                if all(kw in f"{m['text']} {m['name']} {' '.join(m['mod_family'])}" for kw in target_keywords)
            ]

        target_weight = sum(m["weight"] for m in targets)
        return {
            "category": category,
            "item_level": item_level,
            "sources_used": sorted(valid_sources),
            "affix_type": affix_type,
            "excluded_families": sorted(existing),
            "pool_mod_count": len(pool),
            "total_weight": total_weight,
            "target_mod_count": len(targets),
            "target_weight": target_weight,
            "combined_probability_pct": round(target_weight / total_weight * 100, 4),
            "targets": [
                {
                    "source": m["source"],
                    "name": m["name"] or "-",
                    "level": m["level"],
                    "text": m["text"],
                    "mod_family": m["mod_family"],
                    "weight": m["weight"],
                    "probability_pct": round(m["weight"] / total_weight * 100, 4),
                }
                for m in targets[:30]
            ],
        }


# ---------------------------------------------------------------------------
# 3. Tool Definitions（OpenAI Function Calling 标准格式）
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_metadata",
            "description": "列出数据库中所有装备分组、装备分类名称和词缀来源名称。不确定精确分类名或来源名时调用。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_mods",
            "description": "在 PoE2 装备词缀库中按关键词、部位、来源、前后缀、物品等级、最小数值等条件精确检索词缀。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "必须同时包含的关键词列表（匹配词条文本、词缀名、词缀族、标签），如 ['投射物', '等级'] 或 ['暴击率', '提高']",
                    },
                    "exclude_keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "词条文本中要排除的关键词列表，如 ['伤害']",
                    },
                    "category": {
                        "type": "string",
                        "description": "装备分类名（支持模糊包含），如 '项链'、'头盔'、'法器'、'弓类'",
                    },
                    "category_group": {
                        "type": "string",
                        "description": "装备大类，如 '单手武器'、'双手武器'、'饰品'、'头盔'、'手套'、'鞋子'、'胸甲'、'副手'、'药剂'",
                    },
                    "source": {
                        "type": "string",
                        "description": "词缀来源（支持模糊包含），如 '基础'、'渎灵'、'精华'、'被腐化'、'增幅器'、'异界的'",
                    },
                    "affix_type": {
                        "type": "string",
                        "description": "前后缀类型，如 '前缀'、'后缀'、'被腐化'、'增幅器'",
                    },
                    "tag": {"type": "string", "description": "词缀标签，如 '生命'、'暴击'、'施法'、'速度'"},
                    "mod_family": {"type": "string", "description": "词缀族名称（模糊匹配）"},
                    "max_ilvl": {"type": "integer", "description": "装备物品等级上限（只返回需求等级 <= max_ilvl 的词缀）"},
                    "min_number": {"type": "number", "description": "词条中出现的最大数值需 >= 此值，例如查 30% 暴击率时传 30"},
                    "limit": {"type": "integer", "description": "最多返回多少条聚合结果，默认 80"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc_mod_probability",
            "description": "精确计算某件装备在指定物品等级下，某个词缀池中目标词缀的权重占比和出现概率（自动处理渎灵+异界合池与词缀族互斥）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "description": "精确装备分类名，如 '法器'、'项链'、'头盔(str)'"},
                    "item_level": {"type": "integer", "description": "装备的物品等级，如 65、75、82"},
                    "affix_type": {"type": "string", "description": "'前缀' 或 '后缀'（腐化等填对应来源名）"},
                    "source": {"type": "string", "description": "词缀来源，默认 '基础'；查渎灵/异界会自动合并权重池"},
                    "target_keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "目标词缀关键词列表，如 ['召唤图腾'] 或 ['暴击率']",
                    },
                    "existing_families": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "装备上已经存在的词缀族列表（这些同族词缀会被排除出权重池）",
                    },
                },
                "required": ["category", "item_level", "affix_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_uniques",
            "description": "在 PoE2 传奇（暗金）装备库中检索暗金装备的名称、底子、部位、固有词缀、传奇词缀和 Cultivated 变异词缀。用户询问暗金/传奇装备、某件传奇的效果、或哪些暗金能提供某种机制/属性时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "必须同时包含的关键词列表（匹配装备名、底子、部位和所有词缀文本），如 ['法术', '技能等级'] 或 ['暴击'] 或 ['生机之记']",
                    },
                    "exclude_keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "要排除的关键词列表",
                    },
                    "item_class": {
                        "type": "string",
                        "description": "装备子分类（支持模糊包含），如 '法杖'、'弓'、'头盔'、'胸甲'、'项链'、'戒指'、'护盾'、'珠宝'",
                    },
                    "tab": {
                        "type": "string",
                        "enum": ["武器传奇", "护甲传奇", "其他传奇"],
                        "description": "传奇装备大类",
                    },
                    "custom_tag": {
                        "type": "string",
                        "description": "按用户手动打的自定义标签精确筛选，如 '开荒'、'毕业'、'召唤'",
                    },
                    "only_cultivated": {
                        "type": "boolean",
                        "description": "设为 true 时仅返回拥有 Cultivated 变异词缀的传奇装备",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "最多返回多少件传奇装备，默认 40",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_skills",
            "description": "在独立全量技能与宝石库（poe2_skills.jsonl，共 958 个主动技能/辅助宝石/精神增益/装备自带技能）中查询技能与辅助宝石的详细数值、消耗、暴击率、标签、辅助效果、品质额外效果等。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "技能/辅助宝石名、标签或效果关键词列表，如 ['混沌箭']、['投射物', '连锁']、['暴击']",
                    },
                    "category": {
                        "type": "string",
                        "enum": ["技能宝石", "辅助宝石", "精神/增益宝石"],
                        "description": "按宝石大类筛选",
                    },
                    "gem_color": {
                        "type": "string",
                        "description": "按颜色/属性筛选，如 '力量'、'敏捷'、'智慧'",
                    },
                    "limit": {"type": "integer", "description": "最多返回条数，默认 30"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_skill_detail",
            "description": "获取单个技能/辅助宝石的完整详情，包含 1—40 级等级数值表（Level Effect）、推荐辅助宝石、以及完整的 Supported By（可连辅助宝石）或 Supported Gem（可辅助技能）列表。",
            "parameters": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string", "description": "技能的英文 slug（可先通过 search_skills 获取），如 'Spark'、'Chaos_Bolt'、'Leap_Slam'"},
                },
                "required": ["slug"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rank_skills_by_level",
            "description": "【全量排行必用】扫描全部 958 个技能宝石的 Level Effect 等级表，按指定等级（如 20 级或 40 级）精确排行。用户问「什么技能 X 级伤害倍率最高」「法术基础点伤最高的是哪个技能」「蓝耗最高」时，必须调用此工具，严禁靠猜测几个技能来比较！",
            "parameters": {
                "type": "object",
                "properties": {
                    "level": {"type": "integer", "description": "要对比的技能等级，如 20 或 40"},
                    "metric": {
                        "type": "string",
                        "enum": ["attack_multiplier", "spell_damage", "mana"],
                        "description": "attack_multiplier=攻击伤害倍率(%)排行；spell_damage=法术基础点伤排行；mana=魔力消耗排行",
                    },
                    "tag_filter": {
                        "type": "string",
                        "description": "可选标签过滤，如 '攻击'、'法术'、'投射物'、'近战'、'猛击'",
                    },
                    "top_n": {"type": "integer", "description": "返回前多少名，默认 20"},
                },
                "required": ["level", "metric"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_mechanism",
            "description": "【优先使用】确定性多路机制检索工具：当用户问「堆叠某属性(如生命/魔力/护盾/力量)换取输出/防御」「有哪些装备或技能能把 A 转化/缩放成 B」时，优先调用此工具！它会在后端一次性自动覆盖缩放型(每)、转化/附加型(相当于/等同/转化为/附加/造成)、消耗/献祭型，同时扫描【稀有词缀 + 全部暗金 + 全部 958 个技能/精神增益/辅助宝石】，保证每次结果完整且稳定不漏检。",
            "parameters": {
                "type": "object",
                "properties": {
                    "core_stat": {
                        "type": "string",
                        "description": "核心堆叠属性，如 '生命'、'魔力'、'护盾'、'力量'、'敏捷'、'智慧'、'护甲'、'闪避'",
                    },
                    "goal": {
                        "type": "string",
                        "description": "目标收益方向，如 '输出'、'伤害'、'暴击'、'护盾'、'护甲'，默认 '伤害'",
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["skills", "equipment", "all"],
                        "description": "检索范围：用户只问「什么技能」时必须传 'skills'；只问「什么装备」时必须传 'equipment'；未限定时传 'all'",
                    },
                },
                "required": ["core_stat"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_anoints",
            "description": "查询液化情感（Liquid Emotions）项链涂油配方（共 874 条核心天赋配方，含 17 条仅涂油可获得的专属天赋）以及 27 种液化情感本身的地图/珠宝效果。支持按天赋名/效果查配方，或按手头的情感材料反查能涂什么天赋。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "天赋名或效果关键词，如 ['暴击']、['魔力上限']、['沙漠之蔑']",
                    },
                    "emotions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "按情感材料筛选配方，如 ['愤怒', '愤怒', '愤怒'] 或 ['孤立', '恐惧']",
                    },
                    "anoint_only": {
                        "type": "boolean",
                        "description": "设为 true 时仅返回 17 个「只能通过涂油获得」的专属核心天赋",
                    },
                    "include_emotion_items": {
                        "type": "boolean",
                        "description": "设为 true 时一并返回 27 种液化情感物品的引路石/珠宝工艺效果",
                    },
                    "limit": {"type": "integer", "description": "最多返回条数，默认 30"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ascendancy",
            "description": "获取 PoE2 升华职业的完整天赋分支树（含每个升华节点的深度、前置依赖链与完整词条，方便规划 8 点升华路线）。不传 name 时列出全部 23 个升华职业。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "升华中文名、英文名或基础职业名，如 '风暴编织者'、'泰坦'、'女巫'、'魔巫'",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_passives",
            "description": "在 PoE2 天赋树（5,040 个有效节点）中搜索基石天赋(Keystone)、核心天赋(Notable)、升华天赋、小天赋或珠宝插槽的名称与效果。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "关键词列表，如 ['暴击']、['魔力上限']、['火之化身']、['生命偷取']",
                    },
                    "node_type": {
                        "type": "string",
                        "enum": ["基石天赋", "核心天赋", "升华天赋", "小天赋", "珠宝插槽"],
                        "description": "按天赋节点类型筛选",
                    },
                    "ascendancy": {
                        "type": "string",
                        "description": "按升华名称筛选，如 '风暴编织者'、'泰坦'、'祈求者'、'神谕者'",
                    },
                    "limit": {"type": "integer", "description": "最多返回条数，默认 30"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shortest_passive_path",
            "description": "使用无向图 BFS 算法精确计算天赋树最短路径与所需天赋点数。支持单目标或多目标（自动复用公共过路点）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {
                        "type": "string",
                        "description": "起点：可以是职业名（如 '女巫'、'魔巫'、'战士'、'游侠'、'行者'、'佣兵'、'德鲁伊'）、升华名（如 '风暴编织者'）或任意天赋节点名/ID",
                    },
                    "targets": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "1 个或多个目标天赋名称或 ID（建议先用 search_passives 确认准确名称），如 ['火之化身'] 或 ['火之化身', '异能魔力']",
                    },
                },
                "required": ["start", "targets"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_bases",
            "description": "检索 PoE2 全量 1,764 件装备底材（含武器/护甲/副手/饰品/腰带/药剂/咒符/珠宝），可查最高基础物理 DPS、最高基础护甲/闪避/能量护盾/符文结界/精魂/暴击率/攻速/格挡，以及带特定基底固有词缀或自带技能的底材。问「什么底子 X 最高/最多」时务必传入对应的 sort_by（如 ward 查符文结界、armour 查护甲、es 查能量护盾）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "关键词列表（全部匹配），如 ['投射物']、['能量护盾']、['混沌箭']、['裂隙戒指']",
                    },
                    "group": {"type": "string", "description": "大类筛选：单手武器/双手武器/副手/护甲/饰品/腰带/药剂/珠宝"},
                    "category": {"type": "string", "description": "具体部位分类，如 '弓类'、'法杖'、'盾牌'、'护甲'、'头盔'、'戒指'、'咒符'"},
                    "min_req_level": {"type": "integer", "description": "最低需求等级"},
                    "max_req_level": {"type": "integer", "description": "最高需求等级"},
                    "has_implicit": {"type": "boolean", "description": "为 true 时仅返回带有基底固有词缀或自带技能的底材"},
                    "sort_by": {
                        "type": "string",
                        "enum": ["req_level", "req_level_asc", "phys_dps", "armour", "evasion", "es", "ward", "crit", "aps", "block", "spirit"],
                        "description": "排序方式：req_level(等级降序)/phys_dps(基础物理DPS)/armour(护甲)/evasion(闪避)/es(能量护盾)/ward(符文结界)/crit(暴击率)/aps(攻速)/block(格挡)/spirit(精魂)",
                    },
                    "limit": {"type": "integer", "description": "返回条数上限"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_vaal_enchants",
            "description": "查询 PoE2 全部 31 个装备/珠宝部位的「瓦尔宝珠被腐化附魔」词条池（共 337 条）。同一部位底子无论普通、魔法、稀有还是暗金品质，用瓦尔宝珠腐化出额外附魔时均共用此池。",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "description": "部位名称，如 '弓类'、'法杖'、'长杖'、'盾牌'、'护甲'、'头盔'、'手套'、'鞋子'、'项链'、'戒指'、'腰带'、'红玉珠宝'"},
                    "group": {"type": "string", "description": "大类筛选：单手武器/双手武器/副手/护甲/饰品/腰带/珠宝"},
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "关键词筛选，如 ['额外箭矢']、['技能等级']、['暴击']",
                    },
                    "limit": {"type": "integer", "description": "返回条数上限，默认 60"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_crafting",
            "description": "查询 PoE2 常规做装工艺物品（共 55 件：提升稀有度通货、强化/移除词缀通货、亵渎骨头以及 27 种做装预兆如左旋/右旋/同质化/消减/强效剥离预兆等），用于设计精准做装步骤。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "关键词列表，如 ['崇高']、['预兆']、['剥离']、['亵渎']、['同质化']",
                    },
                    "category": {
                        "type": "string",
                        "enum": ["提升稀有度", "强化或移除词缀", "工艺预兆", "亵渎"],
                        "description": "工艺分类筛选",
                    },
                    "limit": {"type": "integer", "description": "返回条数上限，默认 40"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_keywords",
            "description": "查询 PoE2 官方游戏机制关键词词典（如 死亡凋零、曝露、在场、被包围、致盲、能量护盾等的具体机制定义）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "机制关键词名称，如 '死亡凋零'、'曝露'、'在场'"},
                },
                "required": ["query"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# 4. OpenAI 兼容 API 调用与 Agent 循环
# ---------------------------------------------------------------------------
RETRYABLE_HTTP_CODES = {408, 409, 425, 429, 500, 502, 503, 504}


def call_chat_api(
    base_url: str,
    api_key: str,
    model: str,
    messages: list,
    tools: list | None = None,
    tool_choice: str | None = "auto",
    max_tokens: int | None = None,
    temperature: float | None = None,
    retries: int = 2,
    timeout: int = 120,
) -> dict:
    """
    调用 OpenAI 兼容 /chat/completions。
    - tools 为空时不发送 tools / tool_choice（用于纯文本汇总）
    - 429 / 5xx / 网络错误自动指数退避重试（默认最多重试 2 次）
    """
    url = base_url.rstrip("/") + "/chat/completions"
    temp = load_runtime_settings()["temperature"] if temperature is None else temperature
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": temp,
    }
    if tools:
        payload["tools"] = tools
        if tool_choice:
            payload["tool_choice"] = tool_choice
    if max_tokens:
        payload["max_tokens"] = max_tokens
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    last_err: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            if not isinstance(obj, dict) or not obj.get("choices"):
                err = (obj or {}).get("error") if isinstance(obj, dict) else None
                raise RuntimeError(f"API 返回格式异常：{json.dumps(err or obj, ensure_ascii=False)[:500]}")
            return obj
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:2000]
            last_err = RuntimeError(f"API 请求失败 HTTP {e.code}: {body}")
            if e.code not in RETRYABLE_HTTP_CODES or attempt >= retries:
                raise last_err from e
            retry_after = e.headers.get("Retry-After") if e.headers else None
            delay = float(retry_after) if (retry_after and retry_after.isdigit()) else 1.5 * (2 ** attempt)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last_err = RuntimeError(f"API 网络错误：{e}")
            if attempt >= retries:
                raise last_err from e
            delay = 1.5 * (2 ** attempt)
        time.sleep(min(delay, 15.0))
    raise last_err or RuntimeError("API 请求失败")


def build_system_prompt(concise: bool = True) -> str:
    doc = DOC_PATH.read_text(encoding="utf-8") if DOC_PATH.exists() else ""
    custom_logic = CUSTOM_LOGIC_PATH.read_text(encoding="utf-8").strip() if CUSTOM_LOGIC_PATH.exists() else ""
    logic_block = (
        "\n\n## 用户自定义底层知识与思考引导（请严格按此思路拆解问题和调用工具）\n"
        f"{custom_logic}\n"
        if custom_logic
        else ""
    )
    style_rule = (
        "5. **极致精简风格（默认开启）**：直接给结论与紧凑清单（核心装备/技能名 + 1句关键数值或机制即可）。"
        "最右侧图鉴会自动展示完整装备卡片、技能 1—40 级表和天赋星图，**不要抄写整张装备卡片或写客套过渡语**，总字数尽量精炼。\n"
        if concise
        else "5. **详细模式**：给出完整分析、关键数值对比与配装建议。\n"
    )
    return (
        "你是《流放之路2》（PoE2）装备词缀与传奇（暗金）装备专家助手。\n"
        "你必须严格通过工具查询本地数据库来回答问题，严禁凭记忆编造词缀数值、部位、等级、概率或暗金效果。\n"
        "回答原则：\n"
        "1. **严格紧扣用户提问范围**：用户只问「技能」时，只查只答技能/精神增益/辅助宝石（调用 `search_mechanism` 时传 `scope='skills'`），不要主动列出装备和暗金；用户只问「装备」时，只查只答装备与暗金（传 `scope='equipment'`），不要主动扯无关技能。\n"
        "2. 当用户问「堆叠某属性换取输出/防御」「A 转化/缩放成 B」类机制问题时，必须优先调用 `search_mechanism` 一次性拿全确定性清单，不得遗漏重点命中项。\n"
        "3. 查常规词缀用 search_mods，算概率用 calc_mod_probability，查特定暗金用 search_uniques，查装备底材/面板/基底词缀用 search_bases，查瓦尔宝珠腐化附魔（普通/魔法/稀有/暗金通用）用 search_vaal_enchants，查技能用 search_skills / get_skill_detail，全量等级排行用 rank_skills_by_level，查机制定义用 search_keywords，查天赋/升华/涂油用 search_passives / shortest_passive_path / get_ascendancy / search_anoints。\n"
        "4. **禁止在回复中输出任何 Markdown 图片语法（`![...](...)`）**——右侧图鉴面板会自动联动展示高清装备/技能卡片和图标，正文只需写准确的中文装备名/技能名即可（前端会自动把名称渲染成可点击跳转链接）。\n"
        f"{style_rule}"
        f"{logic_block}\n"
        "以下是普通/稀有装备词缀数据库的完整规则说明：\n"
        "---\n"
        f"{doc}\n"
    )


def dispatch_tool(db: ModDatabase, name: str, args: dict) -> str:
    rs = load_runtime_settings()
    args = dict(args or {})
    if name == "list_metadata":
        res = db.list_metadata()
    elif name == "search_mods":
        args.setdefault("limit", rs["limit_mods"])
        res = db.search_mods(**args)
    elif name == "search_bases":
        args.setdefault("limit", rs["limit_bases"])
        res = db.search_bases(**args)
        compact_bases = []
        for it in res.get("items", []):
            row = {
                "name": it["name"],
                "name_en": it["name_en"],
                "category": it["category"],
                "req_level": it.get("req_level"),
                "requirements": it.get("requirements", ""),
                "properties": it.get("properties", []),
                "implicits": it.get("implicits", []),
            }
            if it.get("phys_dps"):
                row["phys_dps"] = it["phys_dps"]
            if it.get("granted_skills"):
                row["granted_skills"] = it["granted_skills"]
            compact_bases.append(row)
        res = {
            "matched_count": res["matched_count"],
            "truncated": res["truncated"],
            "items": compact_bases,
        }
    elif name == "search_vaal_enchants":
        res = db.search_vaal_enchants(**args)
    elif name == "search_crafting":
        res = db.search_crafting(**args)
        compact_c = []
        for it in res.get("items", []):
            compact_c.append({
                "name": it["name"],
                "category": it["category"],
                "restriction": it.get("restriction", ""),
                "summary_effect": it.get("summary_effect", ""),
                "explicit_mods": it.get("explicit_mods", []),
                "description": it.get("description", ""),
            })
        res = {"matched_count": res["matched_count"], "truncated": res["truncated"], "items": compact_c}
    elif name == "calc_mod_probability":
        res = db.calc_mod_probability(**args)
    elif name == "search_uniques":
        args.setdefault("limit", rs["limit_uniques"])
        res = db.search_uniques(**args)
        # 精简返回给 LLM 的字段，减少 token 噪音，避免模型在长列表里漏看装备（如腐朽迸发）
        compact_items = []
        for it in res.get("items", []):
            row = {
                "name": it["name"],
                "base_type": it["base_type"],
                "item_class": it["item_class"],
                "requirements": it["requirements"],
                "implicit_mods": it["implicit_mods"],
                "explicit_mods": it["explicit_mods"],
                "image_web_path": it["image_web_path"],
            }
            if it.get("cultivated_mods"):
                row["cultivated_mods"] = it["cultivated_mods"]
            if it.get("custom_tags"):
                row["custom_tags"] = it["custom_tags"]
            compact_items.append(row)
        res = {
            "matched_count": res["matched_count"],
            "same_line_matched_count": res.get("same_line_matched_count", 0),
            "truncated": res["truncated"],
            "items": compact_items,
        }
    elif name == "search_skills":
        args.setdefault("limit", rs["limit_skills"])
        res = db.search_skills(**args)
        # 精简返回给 LLM，去掉超长的等级表和 SupportedBy，需查详情时调 get_skill_detail
        compact = []
        for it in res.get("items", []):
            compact.append({
                "slug": it.get("slug"),
                "name": it.get("name"),
                "category": it.get("category"),
                "gem_color": it.get("gem_color"),
                "type_line": it.get("type_line"),
                "tags": it.get("tags"),
                "properties": it.get("properties"),
                "requirements": it.get("requirements"),
                "description": it.get("description"),
                "explicit_mods": it.get("explicit_mods"),
                "quality_mods": it.get("quality_mods"),
                "supported_by_count": len(it.get("supported_by") or []),
                "supported_gems_count": len(it.get("supported_gems") or []),
            })
        res = {"matched_count": res["matched_count"], "truncated": res["truncated"], "items": compact}
    elif name == "get_skill_detail":
        det = db.get_skill_detail(args.get("slug", ""))
        if not det:
            res = {"error": f"未找到技能: {args.get('slug')}"}
        else:
            res = {
                "slug": det.get("slug"),
                "name": det.get("name"),
                "category": det.get("category"),
                "type_line": det.get("type_line"),
                "tags": det.get("tags"),
                "active_types": det.get("active_types"),
                "properties": det.get("properties"),
                "requirements": det.get("requirements"),
                "description": det.get("description"),
                "explicit_mods": det.get("explicit_mods"),
                "quality_mods": det.get("quality_mods"),
                "from_sources": det.get("from_sources"),
                "recommended_supports": det.get("recommended_supports"),
                "level_effect": det.get("level_effect"),
                "supported_by_names": [x["name"] for x in det.get("supported_by_items", [])],
                "supported_gems_names": [x["name"] for x in det.get("supported_gems_items", [])],
            }
    elif name == "rank_skills_by_level":
        args.setdefault("top_n", rs["limit_rank_top_n"])
        res = db.rank_skills_by_level(**args)
    elif name == "search_keywords":
        args.setdefault("limit", rs["limit_keywords"])
        res = db.search_keywords(**args)
    elif name == "search_passives":
        args.setdefault("limit", rs["limit_passives"])
        res = db.search_passives(**args)
    elif name == "shortest_passive_path":
        res = db.shortest_passive_path(**args)
    elif name == "get_ascendancy":
        res = db.get_ascendancy(**args)
    elif name == "search_anoints":
        args.setdefault("limit", rs["limit_anoints"])
        res = db.search_anoints(**args)
    elif name == "search_mechanism":
        res = db.search_mechanism(**args)
    else:
        res = {"error": f"未知工具: {name}"}
    return json.dumps(res, ensure_ascii=False)


def run_agent_turn(
    db: ModDatabase,
    messages: list,
    base_url: str,
    api_key: str,
    model: str,
    max_steps: int | None = None,
) -> str:
    from agent_loop import run_tool_loop  # 延迟导入，避免循环依赖

    rs = load_runtime_settings()
    res = run_tool_loop(
        db, messages, TOOLS,
        base_url=base_url, api_key=api_key, model=model,
        max_steps=max_steps or rs["single_max_steps"],
        require_tool_first=rs["require_tool_first"],
        on_tool=lambda n, a: print(f"  [调用工具] {n}({json.dumps(a, ensure_ascii=False)})"),
    )
    return res.reply


# ---------------------------------------------------------------------------
# 5. CLI 入口与本地自测
# ---------------------------------------------------------------------------
def test_tools_locally(db: ModDatabase):
    print("=== 自测 1：查询 >= 30% 暴击率提高 ===")
    r1 = db.search_mods(keywords=["暴击率", "提高"], exclude_keywords=["伤害"], min_number=30)
    print(f"命中原始记录 {r1['matched_raw_rows']} 条，聚合后 {r1['grouped_count']} 条，前 5 条：")
    for item in r1["items"][:5]:
        print(" ", item)

    print("\n=== 自测 2：查询 投射物技能等级 +2 ===")
    r2 = db.search_mods(keywords=["投射物", "等级"], min_number=2)
    for item in r2["items"]:
        print(f"  [{item['source']}|{item['affix_type']}] ilvl {item['level']} | {item['text']} | w:{item['weight']} | {item['categories']}")

    print("\n=== 自测 3：计算 65 级法器 渎灵前缀 出『召唤图腾』的概率 ===")
    r3 = db.calc_mod_probability(
        category="法器", item_level=65, affix_type="前缀", source="渎灵词缀", target_keywords=["召唤图腾"]
    )
    print(json.dumps(r3, ensure_ascii=False, indent=2))


def main():
    load_dotenv(ENV_PATH)
    db = ModDatabase(DATA_PATH)
    print(f"已加载词缀库：{len(db.mods)} 条记录，{len(db.categories)} 个装备分类。")

    if "--test-tools" in sys.argv:
        test_tools_locally(db)
        return

    api_key = os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("BASE_URL") or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("MODEL", "gpt-4o-mini")

    if not api_key:
        print("\n未检测到 API_KEY！请先复制 config.example.env 为 .env 并填写你的 API 信息，或设置环境变量：")
        print("  export API_KEY='sk-xxx'")
        print("  export BASE_URL='https://api.deepseek.com/v1'")
        print("  export MODEL='deepseek-chat'")
        print("\n想先无 Key 测试本地查询工具，请运行：python3 agent_demo.py --test-tools")
        sys.exit(1)

    print(f"当前模型：{model} ({base_url})")
    print("输入你的问题开始对话（输入 exit 退出，输入 reset 清空上下文）：\n")

    messages = [{"role": "system", "content": build_system_prompt()}]
    while True:
        try:
            user_input = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            break
        if user_input.lower() == "reset":
            messages = [{"role": "system", "content": build_system_prompt()}]
            print("已清空对话上下文。\n")
            continue

        messages.append({"role": "user", "content": user_input})
        try:
            answer = run_agent_turn(db, messages, base_url, api_key, model)
            print(f"\nAgent:\n{answer}\n")
        except Exception as e:
            print(f"\n[错误] {e}\n")
            messages.pop()


if __name__ == "__main__":
    main()
