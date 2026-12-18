# 科研文献智能检索与分析平台
![LLM](https://img.shields.io/badge/LLM-Qwen3.8--Flash%20%7C%20Qwen3--VL-blue)
![Agent](https://img.shields.io/badge/Agent-LangGraph%20%7C%20FastAPI-orange)
![Frontend](https://img.shields.io/badge/Frontend-React%2019%20%7C%20Ant%20Design-brightgreen)
![VectorDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-purple)
![Deploy](https://img.shields.io/badge/Deploy-Docker-2496ED)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

面向个人科研、文献综述与实验对比的本地 AI 文献工作台（参考 PaperQA2 架构设计），覆盖 **中英文学术检索 → 多模态识表解析 → 本地向量知识库 → Agent 反思迭代综述 → 精读溯源问答 → Zotero 一键归档** 全流程。

---

## 界面演示

**1. 智能科研调研全流程（多方向分类 + 中英术语扩展 + 论文筛选 + Zotero 联动）**

![智能科研调研全流程](docs/images/demo_research_workflow.png)

**2. 带页码溯源的科研调研报告与右侧 PDF 原页并排对照**

![带页码溯源的科研调研报告与右侧 PDF 原页对照](docs/images/demo_report_traceability.png)

---

## 核心特性

### 1. 智能文献调研 Agent（LangGraph 状态机）
- **中英文学术术语自动扩展**：将中文研究需求（如“射频指纹识别”、“开放集识别”）拆解为英文全称、行业缩写（`RFF / RFFI / SEI / OSR`）与等价同义词，生成多路互补的 arXiv 检索式。
- **动态篇数控制与如实短缺提示**：支持从自然语言或控件解析目标篇数，严格按大模型相关性评分门槛过滤（支持 `严格 ≥7 分` / `适中 ≥6 分` / `宽松 ≥5 分` 三档切换）；高相关文献不足时不以无关文献凑数，并如实提示当前仅找到 N 篇。
- **多轮证据收集与自检反思**：自动检查证据缺口并触发补充检索，最终生成包含 **研究术语映射、代表性论文精读、多论文方法横向对比表、实验数据汇总表、局限性与未来方向** 的结构化报告。

### 2. PDF 深度解析与多模态实验表格提取
- **章节感知与版面分块**：基于 `PyMuPDF` / `PyMuPDF4LLM` 按页保留页码与论文章节（`Abstract / Introduction / Methodology / Experiments / Limitations`），自动过滤高密度矢量绘图页防卡死，并通过 `max_pages` 限制超长文档解析耗时。
- **双通道实验表格召回**：解析阶段完整保护 Markdown 表格，遇无框三线表自动调用视觉大模型（`qwen3-vl-plus`）看图识别为标准表格；检索阶段保底召回 `chunk_type="table"` 块，并在解析层与检索层双重过滤参考文献列表噪声。
- **三重去重与元信息自动补全**：基于 `paper_id`、arXiv 主编号（跨版本）和归一化标题三重判重，自动补全作者、发表年份与期刊/会议（`Venue`）。

### 3. 本地多方向知识库与精读对比问答
- **一文多向分类管理**：支持 1 对多研究方向归属与 AI 一键自动归类，单篇跨领域论文可同时归入多个方向文件夹而底层 PDF 零冗余存储。
- **多论文保底覆盖问答**：针对选中的特定论文、研究方向或全库提问（支持调整覆盖深度），保底为范围内每篇论文召回高相关片段，避免仅少数几篇刷屏。
- **页码上标溯源与并排对照**：回答与报告中的每处引用均渲染为紧凑页码上标，点击直接在右侧非遮挡分栏中对照原文摘录或跳转 PDF 原页，支持 LaTeX 数学公式渲染。

### 4. Zotero 桌面端直连联动与历史持久化
- **Zotero 本地 Connector 联动（`127.0.0.1:23119`）**：无需申请 Web API Key，打开本地 Zotero 客户端即可一键导入标题、作者、期刊/会议、年份、研究方向标签及 **二进制 PDF 原文附件**，支持在前端下拉选择目标 Zotero 文件夹或导出标准 `.bib` 文件。
- **本地 JSON 历史持久化**：调研报告（含完整溯源片段）与精读问答记录自动持久化到 `backend/data/`，刷新或重启后自动还原，并支持历史切换与管理。

---

## 技术栈

| 层级 | 核心技术 |
| --- | --- |
| **前端工作台** | React 19、Ant Design 6、Vite 8、React Markdown（GFM + KaTeX 数学公式） |
| **后端服务** | Python、FastAPI、Uvicorn、SSE 流式响应 |
| **Agent 编排** | LangGraph、LangChain |
| **大模型与向量** | 阿里云百炼（`qwen3.8-flash` 对话推理、`qwen3-vl-plus` 视觉识表、`text-embedding-v3` 向量化） |
| **文档与存储** | PyMuPDF、PyMuPDF4LLM、ChromaDB、arXiv API、OpenAlex API、Zotero Connector v3 |

---

## 项目结构

```text
paper-research-agent/
├── backend/
│   ├── core/
│   │   ├── config.py             # 环境配置、代理分流（NO_PROXY）与路径管理
│   │   ├── llm.py                # 阿里云百炼 LLM / VL / Embedding 初始化
│   │   ├── pdf_parser.py         # PDF 章节分块、矢量页防卡死与视觉识表
│   │   ├── vector_store.py       # ChromaDB 三重去重入库、双通道检索与文献滤波
│   │   ├── paper_metadata.py     # arXiv / OpenAlex 作者与期刊会议元信息补全
│   │   ├── paper_search.py       # arXiv 多检索式召回、大模型相关性打分与 PDF 下载
│   │   ├── agent_graph.py        # LangGraph 科研调研与自检反思工作流
│   │   ├── category_manager.py   # 多对多研究方向管理与 AI 自动归类
│   │   ├── history_manager.py    # 调研报告与精读问答本地 JSON 持久化
│   │   └── zotero_client.py      # Zotero 本地 Connector v3 联动与 BibTeX 导出
│   ├── data/                     # 本地 PDF、ChromaDB 向量库与配置/历史文件
│   ├── main.py                   # FastAPI REST 与 SSE 接口入口
│   ├── .env.example              # 环境变量配置模板
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/client.js         # 后端 API 与 SSE 流式客户端
│   │   ├── components/
│   │   │   ├── PaperSidebar.jsx      # 研究方向树与论文卡片（上传/新入库标记/导出/Zotero）
│   │   │   ├── ResearchPanel.jsx     # 智能科研调研主面板与历史报告管理
│   │   │   ├── ChatPanel.jsx         # 多论文精读对比问答面板
│   │   │   ├── ReferencePane.jsx     # 右侧可拖拽文献原文与 PDF 页码对照栏
│   │   │   ├── CitationMarkdown.jsx  # 页码上标溯源与 KaTeX 公式渲染
│   │   │   └── CitationGroupList.jsx # 按论文分组的引用溯源列表
│   │   ├── App.jsx               # 三栏可拖拽学术工作台主框架
│   │   ├── main.jsx
│   │   └── styles.css
│   └── vite.config.js
└── start_dev.ps1                 # 一键启动脚本
```

---

## 快速启动

### 1. 配置环境变量
复制 `backend/.env.example` 为 `backend/.env`，填入你的阿里云百炼 API Key：
```env
DASHSCOPE_API_KEY=sk-your-actual-key
```
> 若本地访问 `arxiv.org` 较慢，可在 `.env` 中取消注释 `HTTP_PROXY` / `HTTPS_PROXY` 填入本地代理端口；阿里云百炼与本地 Zotero 已默认配置在 `NO_PROXY` 中直连，互不影响。

### 2. 安装依赖
```powershell
# 后端依赖
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 前端依赖
cd ..\frontend
npm install
```

### 3. 启动服务
**方式一：一键脚本启动**（项目根目录执行）：
```powershell
.\start_dev.ps1
```

**方式二：分终端启动**：
1. 终端 1（后端）：
   ```powershell
   .\backend\.venv\Scripts\python.exe .\backend\main.py
   ```
2. 终端 2（前端）：
   ```powershell
   cd frontend
   npm run dev
   ```

启动后访问：
- **科研工作台界面**：`http://127.0.0.1:5173`
- **FastAPI 接口文档**：`http://127.0.0.1:8000/docs`
- 如需同步文献到 Zotero，保持本地 **Zotero 桌面端** 处于打开状态即可（状态检测在页面右上角自动显示）。

---

## Docker 一键部署

无需手动配置 Python 与 Node 环境（需提前安装 Docker）：

```powershell
# 1. 复制配置并填入自己的百炼 Key
Copy-Item backend\.env.example backend\.env

# 2. 一键构建并后台启动（单容器同时提供前后端服务）
docker compose up -d --build
```

- 启动后访问：`http://127.0.0.1:8000`（或 `http://<服务器IP>:8000`）。
- 数据持久化：`./backend/data` 已自动挂载进容器，重启或更新容器都不会丢失论文、向量库和历史记录。
- 国内服务器构建可选传加速源：
  `docker compose build --build-arg NPM_REGISTRY=https://registry.npmmirror.com --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple`
- 本机 Docker 如需连接宿主机 Zotero，可将 `backend/.env` 中的 `ZOTERO_LOCAL_URL` 改为 `http://host.docker.internal:23119`。
