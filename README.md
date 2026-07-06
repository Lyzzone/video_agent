# 视频读取 Agent

这是根据分享对话整理出的本地视频内容识别 Agent v1。它先用 `ffmpeg` 按时间间隔抽帧，再调用本地 `llama-server` 上的 Qwen3-VL 逐帧识别，最后用文本模型生成 Markdown 总结报告。

当前版本还借鉴了 `bilibili-video-notes-skill` 的视频读取方法：讲课/教育视频可以走“全覆盖抽帧 -> OCR + 感知哈希去重 -> 本地 VLM 打分选帧 -> 本地 VLM 提取图中文字/公式/概念 -> 融合字幕和截图内容总结”。模型仍然使用本地 `llama-server`，不改成外部 API。

## 目录结构

```text
video_agent/
├── scripts/
│   ├── run_video_agent.py
│   ├── start_qwen3_text.sh
│   ├── start_qwen3vl.sh
│   └── check_env.py
├── src/video_agent/
│   ├── agent/video_agent.py
│   ├── skills/
│   │   ├── frame_extract_skill.py
│   │   ├── frame_analyze_skill.py
│   │   ├── smart_frame_select_skill.py
│   │   ├── frame_score_skill.py
│   │   ├── subtitle_skill.py
│   │   ├── video_summary_skill.py
│   │   ├── report_skill.py
│   │   └── video_download_skill.py
│   ├── tools/
│   │   ├── ffmpeg_tools.py
│   │   └── file_tools.py
│   └── backends/llama_cpp_openai.py
├── data/videos/
├── data/frames/
└── outputs/video_results/
```

## 1. 安装依赖

```bash
cd /path/to/video_agent
pip install -r requirements.txt
ffmpeg -version
```

如果使用 Python 3.13，`rapidocr-onnxruntime` 会被自动跳过，因为它当前没有 Python 3.13 可用发行版。项目会优先改用 `pytesseract`，需要系统安装 Tesseract：

```bash
apt update
apt install -y tesseract-ocr tesseract-ocr-chi-sim tesseract-ocr-eng
```

如果 Tesseract 也不可用，`--profile lecture` 仍可运行，但智能筛帧会降级为 pHash 去重 + 本地 VLM 打分，不做 OCR 文字量过滤。

如果服务器没有 `ffmpeg`：

```bash
apt update
apt install -y ffmpeg
```

## 2. 配置环境

```bash
cp .env.example .env
vim .env
```

确认 `.env` 里的路径类似：

```bash
LLAMA_CPP_HOME=/path/to/llama.cpp
TEXT_MODEL=/path/to/model_zoo/gguf/qwen3-32b/Qwen3-32B-Q5_K_M.gguf
VLM_MODEL=/path/to/model_zoo/gguf/qwen3vl-32b/Qwen3VL-32B-Instruct-Q8_0.gguf
VLM_MMPROJ=/path/to/model_zoo/gguf/qwen3vl-32b/mmproj-Qwen3VL-32B-Instruct-F16.gguf
```

## 3. 启动两个本地模型服务

一个终端启动文本模型：

```bash
bash scripts/start_qwen3_text.sh
```

另一个终端启动视觉模型：

```bash
bash scripts/start_qwen3vl.sh
```

检查服务：

```bash
python scripts/check_env.py
```

## 4. 具体使用方法

### 4.1 放入待分析视频

建议把视频放到项目的视频目录：

```bash
mkdir -p /path/to/video_agent/data/videos
cp /path/to/your/video.mp4 /path/to/video_agent/data/videos/test.mp4
cd /path/to/video_agent
```

### 4.2 先做 5 帧快速测试

第一次运行建议先限制帧数，确认 `ffmpeg`、VLM 服务、文本模型服务都能跑通：

```bash
python scripts/run_video_agent.py \
  --video /path/to/video_agent/data/videos/test.mp4 \
  --interval-sec 5 \
  --width 768 \
  --max-frames 5 \
  --question "请判断视频主要在讲什么。"
```

### 4.3 完整分析普通视频

完整读取整个视频的意思是：不要加 `--max-frames`。脚本会分析抽出来的全部帧。

```bash
python scripts/run_video_agent.py \
  --video /path/to/video_agent/data/videos/test.mp4 \
  --interval-sec 5 \
  --width 768 \
  --question "请完整分析视频内容，按时间线总结主要事件。"
```

### 4.4 修改每一帧间隔时间

用 `--interval-sec` 控制抽帧间隔，单位是秒。

每 10 秒抽 1 帧，适合长视频粗略总结：

```bash
python scripts/run_video_agent.py \
  --video /path/to/video_agent/data/videos/test.mp4 \
  --interval-sec 10 \
  --width 768
```

每 3 秒抽 1 帧，适合普通讲解视频：

```bash
python scripts/run_video_agent.py \
  --video /path/to/video_agent/data/videos/test.mp4 \
  --interval-sec 3 \
  --width 768
```

每 1 秒抽 1 帧，适合动作变化快的视频，但会明显增加耗时：

```bash
python scripts/run_video_agent.py \
  --video /path/to/video_agent/data/videos/test.mp4 \
  --interval-sec 1 \
  --width 768
```

也可以在 `.env` 中修改默认值：

```bash
FRAME_INTERVAL_SEC=3
```

优先级是：命令行 `--interval-sec` > `.env` 的 `FRAME_INTERVAL_SEC` > 默认值。

### 4.5 分析讲课/PPT/板书类视频

讲课视频推荐用 `--profile lecture`。它会启用全覆盖抽帧、智能筛帧、本地 VLM 打分和图中文字提取。

```bash
python scripts/run_video_agent.py \
  --profile lecture \
  --video /path/to/video_agent/data/videos/lecture.mp4 \
  --interval-sec 10 \
  --width 768 \
  --question "请生成结构化课程笔记，保留关键定义、公式、例题和推导逻辑。"
```

讲课模式默认最终保留 12 张高价值帧。如果想保留更多帧：

```bash
python scripts/run_video_agent.py \
  --profile lecture \
  --video /path/to/video_agent/data/videos/lecture.mp4 \
  --final-frame-count 20 \
  --question "请生成详细课程笔记。"
```

如果不想做最终帧裁剪：

```bash
python scripts/run_video_agent.py \
  --profile lecture \
  --video /path/to/video_agent/data/videos/lecture.mp4 \
  --final-frame-count 0 \
  --question "请完整分析视频内容。"
```

### 4.6 OCR 后端选择

默认使用：

```bash
--ocr-backend auto
```

`auto` 会按顺序尝试 RapidOCR、Tesseract、无 OCR 降级。Python 3.13 环境下推荐安装并使用 Tesseract：

```bash
apt update
apt install -y tesseract-ocr tesseract-ocr-chi-sim tesseract-ocr-eng

python scripts/run_video_agent.py \
  --profile lecture \
  --ocr-backend tesseract \
  --tesseract-lang chi_sim+eng \
  --video /path/to/video_agent/data/videos/lecture.mp4
```

如果不需要 OCR，只想用 pHash 去重 + 本地 VLM 打分：

```bash
python scripts/run_video_agent.py \
  --profile lecture \
  --ocr-backend none \
  --video /path/to/video_agent/data/videos/lecture.mp4
```

### 4.7 融合字幕或转写文件

如果有字幕文件或语音转写文本，可以传给 `--subtitle-file`：

```bash
python scripts/run_video_agent.py \
  --profile lecture \
  --video /path/to/video_agent/data/videos/lecture.mp4 \
  --subtitle-file /path/to/video_agent/data/videos/lecture_subtitles.txt \
  --question "请融合字幕和截图内容生成课程笔记。"
```

### 4.8 分析视频链接

如果安装了 `yt-dlp`，可以直接传视频链接：

```bash
python scripts/run_video_agent.py \
  --url "https://example.com/video" \
  --interval-sec 5 \
  --width 768
```

### 4.9 查看输出结果

运行完成后终端会打印报告路径。默认输出目录为：

```text
outputs/video_results/<video_name>_<run_time>/
├── video_report.md
├── frame_analysis.jsonl
├── selected_frames.jsonl       # 开启 smart-select 时生成
├── vision_scores.jsonl         # 开启 vision-score 时生成
├── final_frames.jsonl          # 设置 final-frame-count 时生成
├── frame_content_extract.jsonl # 开启 extract-frame-content 时生成
├── metadata.json
└── chunk_summaries.md          # 长视频才会生成
```

最主要看：

```text
video_report.md       最终总结报告
frame_analysis.jsonl  每帧视觉分析结果
metadata.json         本次运行参数和输出路径
```

## 5. 常用命令示例

完整读取整个视频的意思是：不要加 `--max-frames`。脚本会分析抽出来的全部帧。

每 5 秒分析 1 帧：

```bash
python scripts/run_video_agent.py \
  --video /path/to/video_agent/data/videos/test.mp4 \
  --interval-sec 5 \
  --width 768 \
  --question "请完整分析视频内容，按时间线总结主要事件。"
```

动作变化快的视频可以改成每 1 秒 1 帧：

```bash
python scripts/run_video_agent.py \
  --video /path/to/video_agent/data/videos/test.mp4 \
  --interval-sec 1 \
  --width 768 \
  --question "请完整分析视频内容，按时间线总结主要事件。"
```

快速 smoke test 可以限制帧数：

```bash
python scripts/run_video_agent.py \
  --video /path/to/video_agent/data/videos/test.mp4 \
  --interval-sec 5 \
  --width 768 \
  --max-frames 5 \
  --question "请判断视频主要在讲什么。"
```

## 6. 讲课视频/视频笔记增强模式

如果视频是讲课、教程、PPT、板书或字幕较多的内容，推荐用 `--profile lecture`。它会按借鉴来的方法自动启用：

- 每 10 秒全覆盖抽帧，除非你显式传 `--interval-sec`
- OCR 过滤低信息帧。默认 `--ocr-backend auto`，优先 RapidOCR，其次 Tesseract，最后无 OCR 降级
- pHash 感知哈希去重
- 本地 Qwen3-VL 给候选帧打分
- 默认保留 12 张高价值帧
- 本地 Qwen3-VL 提取最终帧里的文字、公式、表格和概念
- 本地文本模型融合帧分析、OCR 和可选字幕生成报告

```bash
python scripts/run_video_agent.py \
  --profile lecture \
  --video /path/to/video_agent/data/videos/lecture.mp4 \
  --width 768 \
  --question "请生成结构化课程笔记，保留关键定义、公式、例题和推导逻辑。"
```

如果你希望更接近“完整读取”，不做最终 12 帧裁剪，可以关闭最终帧数限制：

```bash
python scripts/run_video_agent.py \
  --profile lecture \
  --video /path/to/video_agent/data/videos/lecture.mp4 \
  --final-frame-count 0 \
  --question "请完整分析视频内容。"
```

有字幕或转写文件时：

```bash
python scripts/run_video_agent.py \
  --profile lecture \
  --video /path/to/video_agent/data/videos/lecture.mp4 \
  --subtitle-file /path/to/video_agent/data/videos/lecture_subtitles.txt \
  --question "请融合字幕和截图内容生成课程笔记。"
```

本地 `llama-server` 默认建议 `--vision-workers 1`。只有确认视觉模型服务能并发处理时，再提高到 2、4 或更多。

OCR 后端可以显式指定：

```bash
python scripts/run_video_agent.py \
  --profile lecture \
  --ocr-backend tesseract \
  --tesseract-lang chi_sim+eng \
  --video /path/to/video_agent/data/videos/lecture.mp4
```

输出会在：

```text
outputs/video_results/<video_name>_<run_time>/
├── video_report.md
├── frame_analysis.jsonl
├── selected_frames.jsonl       # 开启 smart-select 时生成
├── vision_scores.jsonl         # 开启 vision-score 时生成
├── final_frames.jsonl          # 设置 final-frame-count 时生成
├── frame_content_extract.jsonl # 开启 extract-frame-content 时生成
├── metadata.json
└── chunk_summaries.md   # 长视频才会生成
```

## 7. 后续下载视频能力

已经预留了 `video_download_skill.py`。如果安装了 `yt-dlp`，可以直接用：

```bash
python scripts/run_video_agent.py \
  --url "https://example.com/video" \
  --interval-sec 5 \
  --width 768
```

第一阶段建议先用本地 `--video` 跑通识别、总结、报告生成，再把自动抓取下载视频作为稳定工具接入。
