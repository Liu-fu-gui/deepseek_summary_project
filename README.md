# DeepSeek AI 文档处理与知识图谱系统

这是一个基于 Flask 的 AI 文档处理系统，集成了 DeepSeek 大模型能力，支持视频和 PDF 文档的智能处理、摘要生成以及知识图谱三元组抽取功能。

## 项目功能

### 1. 文档智能摘要
- **视频文件处理**：自动下载、转录视频内容，并生成时间线式摘要
- **PDF文档处理**：提取 PDF 文本内容，生成带页码标记的知识点摘要
- **可配置参数**：支持自定义摘要数量、每段摘要字数范围

### 2. 知识图谱三元组抽取
- 从节点列表中自动识别并抽取实体间的关系
- 支持多种关系类型：包含、相关、顺序、被包含
- 结构化输出符合知识图谱标准的三元组数据

### 3. 任务管理系统
- 异步任务处理，避免阻塞
- 实时进度查询
- Redis 持久化存储任务状态
- 任务结果自动过期管理

## 技术架构

### 核心组件
- **后端框架**：Flask
- **任务队列**：多线程异步处理
- **数据存储**：Redis
- **AI 模型**：
  - DeepSeek Chat API (用于文本摘要和关系抽取)
  - Whisper (用于视频转文字)
- **文件处理**：PyMuPDF (PDF文本提取)

### 项目结构
```
/root/autodl-tmp/deepseek/
├── app.py                 # Flask 应用入口，API 路由定义
├── config.py              # 配置文件，包含 API 密钥和 Redis 配置
├── task_manager.py        # 任务管理核心，处理任务状态和异步执行
├── logger.py              # 日志工具
├── tasks/                 # 任务实现模块
│   ├── __init__.py
│   ├── ai_summary.py      # AI 摘要和三元组抽取逻辑
│   └── download.py        # 文件下载功能
├── downloads/             # 临时文件下载目录
├── logs/                  # 日志文件目录
└── requirements.txt       # 项目依赖
```

## API 接口

### 1. 提交文档处理任务

**POST /submit**

提交 PDF 或视频文件处理任务，返回任务 ID 用于后续查询。

**请求体**：
```json
{
  "url": "https://example.com/file.pdf",
  "type": "mp4|pdf",
  "model_size": "large|medium|small",
  "pointsMaxCount": 4,
  "onePointWordCountMin": 20,
  "onePointWordCountMax": 80
}
```

**响应**：
```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

### 2. 查询任务进度

**GET /progress?task_id={task_id}**

查询指定任务的处理进度和状态。

**响应**：
```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "running|success|failed|pending",
  "progress": 75.0
}
```

### 3. 获取任务结果

**GET /summary?task_id={task_id}**

获取任务处理结果。任务完成后可查询到摘要内容。

**PDF 任务响应示例**：
```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "success",
  "result": [
    {"pageNum": 1, "knowledgeText": "系统架构概述..."},
    {"pageNum": 2, "knowledgeText": "核心功能模块..."}
  ],
  "progress": 100
}
```

**视频任务响应示例**：
```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "success",
  "result": {
    "summary": [
      {"time": "01:23", "content": "视频开头介绍了..."},
      {"time": "05:47", "content": "接下来讲解了..."}
    ]
  },
  "progress": 100
}
```

### 4. 提取知识图谱三元组

**POST /extract_triples**

上传包含节点信息的 TXT 文件，提取节点间的关系三元组。

**请求**：
- 表单数据，字段名：`file`
- 文件格式：TXT，内容为包含 `id` 和 `name` 的 JSON 数组

**响应**：
```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

**任务结果示例**：
```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "success",
  "result": {
    "triples": [
      {
        "endNode": {"endId": "B", "endName": "实现阶段"},
        "relationType": "3",
        "startNode": {"startId": "A", "startName": "立项阶段"}
      }
    ]
  },
  "progress": 100
}
```

## 快速开始

### 1. 环境准备

确保已安装 Python 3.8+

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置修改

编辑 `config.py` 文件，配置 DeepSeek API 密钥和 Redis 连接信息：

```python
# 配置 DeepSeek API
OPENAI_API_KEY = "your_api_key"
OPENAI_BASE_URL = "https://api.deepseek.com"

# 配置 Redis
REDIS_HOST = "your_redis_host"
REDIS_PORT = 6379
REDIS_USERNAME = "default"
REDIS_PASSWORD = "your_redis_password"
REDIS_USE_SSL = True
```

### 4. 启动服务

```bash
python app.py
```

服务将在 `http://0.0.0.0:6006` 上运行。

## 使用说明

### 处理 PDF 文档

1. 调用 `/submit` 接口提交 PDF 文件 URL
2. 通过 `/progress` 查询处理进度
3. 处理完成后，通过 `/summary` 获取带页码的知识点摘要

### 处理视频文件

1. 调用 `/submit` 接口提交视频文件 URL
2. 通过 `/progress` 查询转录和摘要进度
3. 处理完成后，通过 `/summary` 获取时间线式视频摘要

### 提取知识图谱三元组

1. 准备包含节点信息的 JSON 格式 TXT 文件
2. 调用 `/extract_triples` 接口上传文件
3. 通过 `/progress` 查询处理进度
4. 处理完成后，通过 `/summary` 获取三元组数据

## 注意事项

- 视频转写过程较为耗时，建议合理设置超时时间
- 任务结果默认保留 1 小时后自动过期
- Redis 连接异常会在启动时提示，请确保配置正确
- 支持的文件类型：PDF、MP4、MOV、MKV

## 错误处理

- 任务创建失败：检查请求参数是否正确
- 下载失败：检查文件 URL 是否有效
- 处理失败：查看日志获取详细错误信息
- Redis 连接失败：检查 Redis 配置和网络连接

## 许可证

保留所有权利。