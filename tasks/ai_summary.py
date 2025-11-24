import json
from openai import OpenAI
from config import OPENAI_API_KEY, OPENAI_BASE_URL

client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)

# ======================
# 新增：支持的关系类型
# ======================
RELATION_TYPES = {
    "包含": "1",
    "相关": "2",
    "顺序": "3",
    "被包含": "4"
}

def build_prompt(file_type, file_content, pointsMaxCount, onePointWordCountMin, onePointWordCountMax):
    
    if file_type == "pdf":
        return f"""
你是一个专业的 PDF 知识点提取助手。
你接收到的文本已经被标记了页码，格式为 [---PAGE_START:页码---]。
请仔细分析以下内容：
--- PDF TEXT ---
{file_content}
--- PDF TEXT END ---

严格按照以下格式输出 JSON 数组（不允许 markdown，不允许 ```json）：

[
  {{"pageNum": N, "knowledgeText": "知识点"}} 
]

硬性要求：
1. **重要：** `pageNum` 必须根据你总结的知识点所在的页码标记 (即 [---PAGE_START:N---]) 来填写。
2. 知识点总数 ≤ {pointsMaxCount}。
3. 每条知识点长度在 {onePointWordCountMin}-{onePointWordCountMax} 个字。
4. 避免重复，只保留高质量核心知识点。
5. 输出严格 JSON，不输出任何解释或额外内容。
"""
    elif file_type == "mp4":
        return f"""
你是一个专业的视频转录总结助手。
请总结以下转录内容：{file_content}

严格按照以下格式输出 JSON（不允许 markdown，不允许 ```json）：

{{
  "summary": [
    {{"time": "mm:ss", "content": "小节内容"}}
  ]
}}

硬性要求：
1. summary 数量 ≤ {pointsMaxCount}。
2. 每个 content 必须是中文，长度 {onePointWordCountMin}-{onePointWordCountMax} 个字。
3. time 格式 mm:ss，按时间顺序。
4. 不输出解释或示例外内容。
"""
    else:
        raise ValueError(f"不支持的文件类型: {file_type}。当前只支持 'mp4' 和 'pdf'。")
        
def summarize(file_content, file_type="mp4", pointsMaxCount=5, onePointWordCountMin=20, onePointWordCountMax=80, progress_callback=None):
    if file_type not in ["mp4", "pdf"]:
        raise ValueError(f"不支持的文件类型: {file_type}。当前只支持 'mp4' 和 'pdf'。")

    if progress_callback:
        progress_callback(55)

    prompt = build_prompt(file_type, file_content, pointsMaxCount, onePointWordCountMin, onePointWordCountMax)

    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
    )

    if progress_callback:
        progress_callback(95)

    raw_text = response.choices[0].message.content

    try:
        result_json = json.loads(raw_text)

        # 视频类型（mp4）的处理
        if file_type == "mp4":
            summary_list = result_json.get("summary", [])
            if isinstance(summary_list, list):
                for item in summary_list:
                    if isinstance(item, dict):
                        content = item.get("content", "")
                        if len(content) > onePointWordCountMax:
                            item["content"] = content[:onePointWordCountMax]
                    else:
                        raise TypeError(f"模型返回的 summary 列表包含非字典元素: {item}")
            else:
                raise TypeError(f"模型返回的 JSON 结构不符合要求：'summary' 键不是列表")

        # PDF 类型的处理
        elif file_type == "pdf": 
            if isinstance(result_json, list):
                for item in result_json:
                    if isinstance(item, dict):
                        text = item.get("knowledgeText", "")
                        if len(text) > onePointWordCountMax:
                            item["knowledgeText"] = text[:onePointWordCountMax]
                    else:
                        raise TypeError(f"模型返回的 PDF 知识点列表包含非字典元素: {item}")
            else:
                raise TypeError(f"模型返回的 JSON 结构不符合要求：PDF 知识点不是数组 (收到: {type(result_json).__name__})")
        
        if progress_callback:
            progress_callback(100)
        return result_json
        
    except json.JSONDecodeError:
        raise ValueError(f"模型返回不是有效 JSON:\n{raw_text}")
    except Exception as e:
        raise ValueError(f"处理模型返回结果时发生错误: {e}")

# ==== 关系同义词归一化（新增） ====
REL_SYNONYMS = {
    "包含": ["包含", "包括", "涵盖", "组成", "由…构成"],
    "相关": ["相关", "有关", "联系", "关联"],
    "顺序": ["顺序", "先于", "后于", "前置", "后继", "流程上在…之后"],
    "被包含": ["被包含", "属于", "隶属于", "是…的一部分", "从属于"],
}
REL_NORM = {alias: k for k, vs in REL_SYNONYMS.items() for alias in vs}

import re, itertools
from collections import defaultdict

BAR_PAT = re.compile(r"\s*[|｜]\s*")  # 兼容半/全角竖线

PROMPT_TEMPLATE = """你是知识图谱专家。给定一组中文概念名称，请基于常识与术语上下位/并列/时序关系，判断它们之间是否存在以下关系之一（仅使用括号内标准写法）：
- 包含（包含）
- 相关（相关）
- 顺序（顺序）
- 被包含（被包含）

请只输出所有合理的三元组，每行格式严格为：
主体 | 关系 | 客体

要求：
1) 主体/客体必须来自给定列表；关系只用上面括号内的标准四个词。
2) 禁止输出任何解释、编号、JSON、代码围栏或多余文本；若无合理关系可留空。
3) 注意“包含/被包含”的方向；“顺序”表示流程/时间先后；“相关”用于非从属、非时序的一般语义联系。

概念列表（{count}项）：
{names}
"""

def _chunked(iterable, n):
    it = iter(iterable)
    while True:
        chunk = list(itertools.islice(it, n))
        if not chunk:
            return
        yield chunk

def _normalize_relation(rel: str) -> str | None:
    r = (rel or "").strip()
    if r in RELATION_TYPES:
        return r
    return REL_NORM.get(r)

def _parse_lines_to_triples(text: str):
    triples = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or ("|" not in line and "｜" not in line):
            continue
        parts = BAR_PAT.split(line)
        if len(parts) != 3:
            continue
        s, rel, o = (p.strip() for p in parts)
        rel_std = _normalize_relation(rel)
        if not (s and o and rel_std):
            continue
        triples.append((s, rel_std, o))
    return triples

def _build_name_index(nodes):
    idx = defaultdict(list)
    for n in nodes:
        if n.get("id") and n.get("name"):
            idx[n["name"]].append(n)
    return idx

def _choose_node_by_name(name_index, name: str):
    cands = name_index.get(name, [])
    return cands[0] if cands else None

def _triples_to_structured(triples, name_index, dedup=True, drop_self_loop=True):
    out, seen = [], set()
    for s_name, rel_name, o_name in triples:
        s_node = _choose_node_by_name(name_index, s_name)
        o_node = _choose_node_by_name(name_index, o_name)
        if not s_node or not o_node:
            continue
        if drop_self_loop and s_node["id"] == o_node["id"]:
            continue
        rel_code = RELION_TYPES[rel_name] if False else RELATION_TYPES[rel_name]  # 保持与你现有枚举一致
        key = (s_node["id"], rel_code, o_node["id"])
        if dedup and key in seen:
            continue
        seen.add(key)
        out.append({
            "startNode": {"startId": s_node["id"], "startName": s_node["name"]},
            "relationType": rel_code,
            "endNode": {"endId": o_node["id"], "endName": o_node["name"]},
        })
    return out

def _call_llm_for_names(client, names, max_tokens=900):
    prompt = PROMPT_TEMPLATE.format(count=len(names), names=", ".join(names))
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


def extract_triples(nodes_array):
    """
    稳健版：把名称分片 -> 让模型按行输出“主体 | 关系 | 客体” -> 结构化 -> 去重
    外部调用与返回结构不变：返回 [{startNode, relationType, endNode}, ...]
    """
    if not nodes_array:
        return []

    # 构建名称索引与列表
    name_index = _build_name_index(nodes_array)
    names = list(name_index.keys())

    # 分片，降低一次性喂太多名词导致跑偏/截断
    collected = []
    for chunk in _chunked(names, 60):
        text = _call_llm_for_names(client, chunk, max_tokens=900)
        triples = _parse_lines_to_triples(text)
        collected.extend(triples)

    # 行文本 -> 结构化；去重&自环过滤
    structured = _triples_to_structured(collected, name_index, dedup=True, drop_self_loop=True)
    return structured


def parse_txt_nodes(text: str):
    """
    兼容：
    - 顶层直接数组: [ {id,name}, ... ]
    - 顶层对象含数组: {"knowledgePointMinis":[...]} / {"nodes":[...]} / {"items":[...]} / {"data":[...]}
    """
    raw = text.lstrip("\ufeff").strip()
    try:
        data = json.loads(raw)
    except Exception as e:
        raise ValueError(f"txt 内容不是合法 JSON：{e}")

    if isinstance(data, list):
        arr = data
    elif isinstance(data, dict):
        arr = None
        for key in ("knowledgePointMinis", "nodes", "items", "data"):
            if key in data and isinstance(data[key], list):
                arr = data[key]
                break
        if arr is None:
            raise ValueError("未在顶层对象中找到节点数组（如 knowledgePointMinis/nodes/items/data）")
    else:
        raise ValueError("txt JSON 顶层必须是数组或对象")

    nodes = []
    for i, item in enumerate(arr, 1):
        if not isinstance(item, dict) or "id" not in item or "name" not in item:
            raise ValueError(f"第 {i} 个元素缺少 id/name：{item}")
        node_id = str(item["id"]).strip()
        node_name = str(item["name"]).strip()
        if not node_id or not node_name:
            raise ValueError(f"第 {i} 个元素 id/name 为空：{item}")
        nodes.append({"id": node_id, "name": node_name})

    # 可选：按 id 去重但保序
    seen, deduped = set(), []
    for n in nodes:
        if n["id"] in seen:
            continue
        seen.add(n["id"])
        deduped.append(n)
    return deduped
