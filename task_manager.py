# -*- coding: utf-8 -*-
"""
任务管理（Redis 持久化版本）
- 统一用 Redis 保存任务状态/进度/结果，避免多进程（调试/多 worker）下的内存不一致
- 进度语义：
  status ∈ {pending, running, success, failed}
  progress ∈ [0, 100]
- 结果保留一段时间（默认 1 小时）后自动过期，不要在完成瞬间删除，否则 /progress 会出现 not_found
"""

import os
import json
import time
import uuid
import shutil
import threading
from typing import Any, Dict, Optional

import redis
import fitz  # PyMuPDF，用于 PDF 文本抽取

from config import (
    REDIS_HOST,
    REDIS_PORT,
    REDIS_USERNAME,
    REDIS_PASSWORD,
    REDIS_USE_SSL,
    REDIS_DB,
)

from logger import logger
from tasks.download import download_file
from tasks.ai_summary import summarize as _summarize
from tasks.ai_summary import extract_triples as _extract_triples

# ------------------------------
# Whisper 模型单例 + 串行化控制（避免多并发 OOM）
# ------------------------------
SEMAPHORE = threading.Semaphore(1)  # 一次只允许一个转写任务进入 GPU 段
_WHISPER_MODEL = None
_WHISPER_DEVICE = None

def _get_whisper(model_size: str):
    """懒加载（单例）Whisper 模型；优先使用 CUDA。"""
    global _WHISPER_MODEL, _WHISPER_DEVICE
    if _WHISPER_MODEL is None:
        import torch
        import whisper
        _WHISPER_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Whisper] loading model={model_size} on {_WHISPER_DEVICE}")
        _WHISPER_MODEL = whisper.load_model(model_size, device=_WHISPER_DEVICE)
    return _WHISPER_MODEL, _WHISPER_DEVICE

# -----------------------------
# Redis 连接
# -----------------------------
def _redis_client() -> redis.Redis:
    from redis.connection import SSLConnection

    conn_kwargs = dict(
        host=REDIS_HOST,
        port=int(REDIS_PORT),
        username=REDIS_USERNAME or None,
        password=REDIS_PASSWORD or None,
        db=int(REDIS_DB) if REDIS_DB is not None else 0,
        decode_responses=True,
        health_check_interval=30,
        socket_keepalive=True,
    )

    if bool(REDIS_USE_SSL):
        pool = redis.ConnectionPool(connection_class=SSLConnection, **conn_kwargs)
    else:
        pool = redis.ConnectionPool(**conn_kwargs)

    return redis.Redis(connection_pool=pool)

R = _redis_client()
TASK_TTL_SECONDS = 3600  # 任务状态保留 1 小时

def test_redis_connection():
    try:
        R.ping()
        logger.info("[task_manager] Redis 连接正常")
    except Exception as e:
        logger.error(f"[task_manager] Redis 连接失败: {e}")

# -----------------------------
# Redis Key/Value 工具
# -----------------------------
def _task_key(task_id: str) -> str:
    return f"task:{task_id}"

def _json_dump(v: Any) -> str:
    """统一把 None 写成 'null' 字符串；dict/list 用 JSON；其余转 str。"""
    if v is None:
        return "null"
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)

def _json_load(v: Optional[str]) -> Any:
    """从 Redis 读出还原：'null'->None；JSON->对象；数字串->数值；其余保留原样。"""
    if v is None:
        return None
    v = v.strip()
    if v == "" or v.lower() == "null":
        return None
    if v.startswith("{") or v.startswith("["):
        try:
            return json.loads(v)
        except Exception:
            return v
    # 尝试数值还原
    try:
        if "." in v:
            return float(v)
        return int(v)
    except Exception:
        return v

def _hset(task_id: str, mapping: Dict[str, Any]):
    key = _task_key(task_id)
    mapping2 = {k: _json_dump(v) for k, v in mapping.items()}
    R.hset(key, mapping=mapping2)
    R.expire(key, TASK_TTL_SECONDS)

# -----------------------------
# 状态读写 API（给路由/流程使用）
# -----------------------------
def set_pending(task_id: str):
    _hset(task_id, {
        "status": "pending",
        "progress": 0,
        "error": None,
        "result": None,
        "created_at": time.time(),
    })

def set_running(task_id: str, **extra):
    data = {"status": "running"}
    data.update(extra)
    _hset(task_id, data)

def update_progress(task_id: str, progress: float):
    # 进度最小 0，最大 100
    p = max(0.0, min(100.0, float(progress)))
    _hset(task_id, {"progress": p, "status": "running"})

def set_success(task_id: str, result: Dict[str, Any]):
    _hset(task_id, {
        "status": "success",
        "progress": 100.0,
        "result": result,
        "finished_at": time.time(),
    })

def set_failed(task_id: str, err: str):
    _hset(task_id, {
        "status": "failed",
        "error": err,
        "finished_at": time.time(),
    })

def get_task_progress(task_id: str) -> Dict[str, Any]:
    key = _task_key(task_id)
    data = R.hgetall(key)
    if not data:
        return {"status": "not_found", "progress": 0}
    # 解析必要字段
    status = data.get("status") or "pending"
    progress = data.get("progress")
    try:
        progress = float(progress) if progress is not None else 0.0
    except Exception:
        progress = 0.0
    return {"status": status, "progress": progress}

def get_task_result(task_id: str) -> Dict[str, Any]:
    key = _task_key(task_id)
    data = R.hgetall(key)
    if not data:
        return {"status": "not_found"}
    out = {}
    for k, v in data.items():
        out[k] = _json_load(v)
    return out

# -----------------------------
# 核心执行流程
# -----------------------------
def _safe_dir(path: str):
    os.makedirs(path, exist_ok=True)
    return path

def _cleanup_download_dir(path: str):
    try:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
            logger.info(f"[task_manager][{os.path.basename(path)}] 成功清理下载目录: {path}")
    except Exception as e:
        logger.warning(f"[task_manager] 清理下载目录失败: {e}")

def _transcribe_mp4_to_text(file_path: str, model_size: str) -> str:
    """
    使用 Whisper 将 MP4 转成中文文本（单例 + 串行化，避免 OOM）。
    """
    model, device = _get_whisper(model_size)
    # 串行化 GPU 调用（防止多线程并发占满显存）
    with SEMAPHORE:
        use_fp16 = (device == "cuda")
        try:
            result = model.transcribe(file_path, language="zh", fp16=use_fp16)
        except TypeError:
            # 部分 whisper 版本不接受 fp16 参数
            result = model.transcribe(file_path, language="zh")
    return result["text"]

def _extract_pdf_text_with_pages(file_path: str) -> str:
    """
    使用 PyMuPDF 抽取 PDF 文本并加页码标记，形如：
    [---PAGE_START:1---]
    本页文本...
    """
    pages = []
    with fitz.open(file_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text")
            pages.append(f"[---PAGE_START:{page_num}---]\n{text}")
    return "\n".join(pages)

def process_task(
    task_id: str,
    file_url: str,
    file_type: str,
    model_size: str,
    pointsMaxCount: int,
    onePointWordCountMin: int,
    onePointWordCountMax: int,
):
    """
    后台线程：下载 -> 转录/解析 -> 总结
    进度策略：
      - 下载阶段：累进至 50%
      - 总结阶段：50% -> 100%
    """
    set_running(task_id, started_at=time.time())

    # 1) 下载
    dl_dir = _safe_dir(os.path.join("downloads", task_id))
    try:
        logger.info(f"[task_manager][{task_id}] 开始下载: {file_url}")
        update_progress(task_id, 5)
        file_path = download_file(file_url, dl_dir)  # 返回本地绝对路径
        update_progress(task_id, 50)
        logger.info(f"[task_manager][{task_id}] 下载完成: {file_path}")
    except Exception as e:
        err = f"下载失败: {e}"
        logger.error(f"[task_manager][{task_id}] {err}")
        set_failed(task_id, err)
        _cleanup_download_dir(dl_dir)
        return

    # 2) 生成 file_content，并总结
    try:
        ft = file_type.lower()
        logger.info(f"[task_manager][{task_id}] 开始解析/总结: type={ft}, model_size={model_size}")

        # 2.1 将文件转为 summarize() 需要的文本内容
        if ft == "pdf":
            file_content = _extract_pdf_text_with_pages(file_path)
        elif ft in ("mp4", "video", "mov", "mkv"):
            # 这里会占用 GPU/CPU，时间较长；你前面日志里的 77.5/97.5/100% 正是这一阶段
            file_content = _transcribe_mp4_to_text(file_path, model_size)
        else:
            raise ValueError(f"不支持的文件类型: {file_type}")

        # 2.2 调用你的 summarize(file_content, file_type, …)
        #     传入一个 progress_callback，让它内部上报 55/95/100 时，映射到总进度（保证不低于 50，不超过 99）
        def _cb(p: float):
            try:
                p = float(p)
            except Exception:
                return
            mapped = max(50.0, min(99.0, p))
            update_progress(task_id, mapped)

        result = _summarize(
            file_content=file_content,
            file_type=ft,
            pointsMaxCount=pointsMaxCount,
            onePointWordCountMin=onePointWordCountMin,
            onePointWordCountMax=onePointWordCountMax,
            progress_callback=_cb,  # 让 ai_summary 内部的 55/95/100 能推进这里的 Redis 进度
        )

        # 2.3 收尾
        update_progress(task_id, 97.5)
        set_success(task_id, result=result if isinstance(result, dict) else {"summary": result})
        update_progress(task_id, 100.0)
        logger.info(f"[task_manager][{task_id}] 任务完成")
    except Exception as e:
        err = f"总结失败: {e}"
        logger.error(f"[task_manager][{task_id}] {err}")
        set_failed(task_id, err)
        # “总结失败”异常分支中新增兜底显存清理
        try:
            import gc, torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass
    finally:
        _cleanup_download_dir(dl_dir)

def create_task(
    file_url: str,
    file_type: str,
    model_size: str,
    pointsMaxCount: int,
    onePointWordCountMin: int,
    onePointWordCountMax: int,
) -> str:
    """
    创建任务并启动后台线程
    """
    task_id = str(uuid.uuid4())
    set_pending(task_id)
    logger.info(f"[task_manager] 任务创建成功: task_id={task_id}")

    t = threading.Thread(
        target=process_task,
        args=(task_id, file_url, file_type, model_size, pointsMaxCount, onePointWordCountMin, onePointWordCountMax),
        daemon=True,
    )
    t.start()
    return task_id

def process_triple_task(task_id: str, nodes_array: list):
    """
    异步执行三元组抽取任务。
    """
    set_running(task_id, started_at=time.time())
    try:
        logger.info(f"[task_manager][{task_id}] 开始抽取三元组，节点数={len(nodes_array)}")
        update_progress(task_id, 20)

        triples = _extract_triples(nodes_array)

        update_progress(task_id, 95)
        set_success(task_id, result={"triples": triples})
        update_progress(task_id, 100)
        logger.info(f"[task_manager][{task_id}] 三元组抽取成功，共 {len(triples)} 条")
    except Exception as e:
        err = f"三元组抽取失败: {e}"
        logger.error(f"[task_manager][{task_id}] {err}")
        set_failed(task_id, err)

def create_triple_task(nodes_array: list) -> str:
    """
    创建三元组任务并启动后台线程
    """
    task_id = str(uuid.uuid4())
    set_pending(task_id)
    logger.info(f"[task_manager] 三元组任务创建成功: task_id={task_id}")

    t = threading.Thread(
        target=process_triple_task,
        args=(task_id, nodes_array),
        daemon=True,
    )
    t.start()
    return task_id
