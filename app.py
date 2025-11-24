# -*- coding: utf-8 -*-
from flask import Flask, request, jsonify
from logger import logger
from tasks.ai_summary import extract_triples

from task_manager import (
    create_task,
    get_task_progress,
    get_task_result,
    test_redis_connection,
    create_triple_task,
)

app = Flask(__name__)

# 启动即测试一次 Redis 连通性，便于排障
test_redis_connection()


@app.post("/submit")
def submit():
    """
    提交任务：
    body: {
      "url": "...",
      "type": "mp4|pdf",
      "model_size": "large|medium|small",
      "pointsMaxCount": 4,
      "onePointWordCountMin": 20,
      "onePointWordCountMax": 80
    }
    """
    try:
        data = request.get_json(force=True, silent=False) or {}
    except Exception:
        return jsonify({"error": "请求体不是合法 JSON"}), 400

    file_url = data.get("url") or data.get("file_url")
    file_type = (data.get("type") or "").strip().lower()
    model_size = (data.get("model_size") or "large").strip()

    pointsMaxCount = int(data.get("pointsMaxCount", 5))
    onePointWordCountMin = int(data.get("onePointWordCountMin", 20))
    onePointWordCountMax = int(data.get("onePointWordCountMax", 80))

    if not file_url:
        return jsonify({"error": "url 不能为空"}), 400
    if file_type not in ("mp4", "pdf", "video", "mov", "mkv"):
        return jsonify({"error": "type 仅支持: mp4/pdf"}), 400

    logger.info(f"[submit] 收到提交请求: url={file_url}, type={file_type}, model_size={model_size}")

    try:
        task_id = create_task(
            file_url=file_url,
            file_type=file_type,
            model_size=model_size,
            pointsMaxCount=pointsMaxCount,
            onePointWordCountMin=onePointWordCountMin,
            onePointWordCountMax=onePointWordCountMax,
        )
        return jsonify({"task_id": task_id}), 200
    except Exception as e:
        logger.exception("[submit] 创建任务失败")
        return jsonify({"error": f"创建任务失败: {e}"}), 500


@app.get("/progress")
def progress():
    task_id = request.args.get("task_id", "").strip()
    if not task_id:
        return jsonify({"error": "缺少 task_id"}), 400

    state = get_task_progress(task_id)
    logger.info(f"[progress] 查询进度 task_id={task_id}, status={state.get('status')}, progress={state.get('progress')}")
    return jsonify({"task_id": task_id, **state}), 200


@app.get("/summary")
def summary():
    task_id = request.args.get("task_id", "").strip()
    if not task_id:
        return jsonify({"error": "缺少 task_id"}), 400

    data = get_task_result(task_id)
    # 与 /progress 保持一致的语义：仅当任务不存在时返回 not_found
    if data.get("status") == "not_found":
        return jsonify({"task_id": task_id, "status": "not_found"}), 200
    return jsonify({"task_id": task_id, **data}), 200

# 三元组抽取路由
@app.post("/extract_triples")
def extract_triples_route():
    try:
        # 仅支持 txt 文件上传
        if "file" not in request.files:
            return jsonify({"error": "请使用 multipart/form-data 上传 txt 文件，字段名为 file"}), 400

        f = request.files["file"]
        if not f.filename.lower().endswith(".txt"):
            return jsonify({"error": "仅支持 .txt 文件（内容为包含 id/name 的 JSON 数组）"}), 400

        text = f.read().decode("utf-8", errors="ignore")

        from tasks.ai_summary import parse_txt_nodes
        nodes_array = parse_txt_nodes(text)

        task_id = create_triple_task(nodes_array)
        logger.info(f"[extract_triples] txt 上传创建任务，task_id={task_id}, 节点数: {len(nodes_array)}")
        return jsonify({"task_id": task_id}), 200

    except Exception as e:
        logger.exception(f"[extract_triples] 任务创建失败: {e}")
        return jsonify({"error": f"任务创建失败: {str(e)}"}), 500




if __name__ == "__main__":
    # 关键：禁用 reloader，避免父/子进程各自一份内存（调试模式会默认开 reloader）
    app.run(host="0.0.0.0", port=6006, debug=False, use_reloader=False, threaded=True)
