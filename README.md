# Deep Research Agent V2

面向本地学术论文 PDF 的可追溯研究 Agent。设计见 [docs/PROJECT_V2_DESIGN.md](docs/PROJECT_V2_DESIGN.md)。

**当前进度：完整流程已跑通，留出集评测（3 篇论文、10 个问题、20 次运行）达到了全部 9 项冻结门槛：要点覆盖 58/64，引用正确 38/40，错误结论拦截 15/15，无答案题拒答 3/4，单次最高 $0.171、5.6 分钟。样本小，gold 和抽查都由 Claude 完成，且有 1 次回答用无关内容应付了无答案题。之后加了相关性检查和回答整体检查，修复了解析结构，调整了推断判定，并让被删的结论有一次改写机会。这些修改都没有经过新的完整评测，保留下来的结论也只是推断，需要读者判断。详情和局限见设计文档 §6.4–§6.11。**

## 环境准备

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
```

复制 `.env.example` 为 `.env`，填写 `DEEPSEEK_API_KEY`。

## 运行

对一批论文回答一个研究问题，结果写入 `outputs/run_<时间>`，会产生费用（4 篇约 $0.10–$0.21）：

```bash
.venv/Scripts/python run.py --papers data/papers --question "How do these papers use LLMs to improve GMNER?"
```

检查一次运行的回答能否逐句追溯到原文，不产生费用：

```bash
.venv/Scripts/python eval/check_traceability.py outputs/<运行目录>
```

留出集评测。先导出 gold 供复核；gold 冻结后才能运行，会产生费用：

```bash
.venv/Scripts/python eval/answer_eval.py review
```

```bash
.venv/Scripts/python eval/answer_eval.py run --runs 2
```

```bash
.venv/Scripts/python eval/answer_eval.py score
```

按固定种子抽 40 句，写出 CSV 供人工对照原文判断，不产生费用：

```bash
.venv/Scripts/python eval/answer_eval.py audit
```

日常测试，不调用真实 API：

```bash
.venv/Scripts/python -m pytest
```

解析论文目录，打印质量指标，并把切分结果写入 `outputs/ingest`：

```bash
.venv/Scripts/python scripts/ingest_report.py data/papers --out outputs/ingest
```

检索评测（用到本地缓存的向量和重排模型）：

```bash
.venv/Scripts/python eval/retrieval_eval.py tokens
```

```bash
.venv/Scripts/python eval/retrieval_eval.py apply --reviewer 你的名字
```

```bash
.venv/Scripts/python eval/retrieval_eval.py evaluate
```

用当前的回答校验重判已有运行的句子，会产生少量费用。加 `--question` 可以换成论文答不了的问题：

```bash
.venv/Scripts/python eval/relevance_replay.py outputs/<运行目录> --out outputs/relevance_replay
```

重复判定推断句，看通过率和波动，会产生少量费用：

```bash
.venv/Scripts/python eval/inference_stability.py --label 本次标记 --repeats 3
```

查看推断句的改写效果，结果需要人工阅读，会产生少量费用：

```bash
.venv/Scripts/python eval/repair_replay.py --label 本次标记 --runs outputs/<运行目录>
```

运行对抗样本。加 `--no-llm` 时只跑代码硬校验，不产生费用：

```bash
.venv/Scripts/python eval/adversarial_eval.py
```

运行单任务 Agent 实验，会产生少量费用：

```bash
.venv/Scripts/python eval/loop_experiment.py --runs 3
```

运行单篇全部任务并对比有无审查，会产生费用（4 篇共约 $0.35）：

```bash
.venv/Scripts/python eval/paper_experiment.py --mode papers --out outputs/agent_runs/stage5_fix
```

从上面的 trace 计算同一次运行内审查前后的覆盖变化，不产生费用：

```bash
.venv/Scripts/python eval/review_gain.py --runs-dir outputs/agent_runs/stage5_fix
```

验证 DeepSeek 工具调用，会产生少量费用：

```bash
.venv/Scripts/python scripts/smoke_tool_call.py
```
