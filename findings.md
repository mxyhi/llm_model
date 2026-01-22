# Findings & Decisions（外部知识库）
<!--
  规则：
  - 任何重要发现都写到这里，避免“只在上下文里存在”。
  - 当你做了 2 次以上探索/检索/查看，就应该立刻补充本文件（2-Action Rule）。
-->

## Requirements（来自用户）
- 用户是 Web 前端工程师，希望“干中学”，从第一性原理出发。
- 目标是：学习自己训练一个（大）语言模型，并且可以部署使用。
- 希望先实现完整流程和代码，再迭代优化。

## Environment Snapshot（初始勘察）
- 项目目录：`/Users/langhuam/workspace/self/llm_model`
- 当前目录为空（仅 `.` `..`），非 git 仓库
- Python：3.13.5（未安装 `torch`）
- Node：v25.4.0，npm：11.7.0

## Research Findings
- “从零训练真正的大语言模型”在算力/数据上成本极高；教学上更可行的路径是：
  - 先从第一性原理训练一个**迷你 GPT**跑通闭环（数据→训练→推理→部署）
  - 再升级到对开源基座做 **LoRA 微调**（更接近生产实践）

## 方案对比（按推荐优先级）
1) 迷你 GPT（从零训练）+ FastAPI(SSE) + Web UI  
   - 优点：第一性原理最清晰；代码可控；本地 CPU 也能跑通闭环。  
   - 缺点：模型能力弱，需要更多数据/算力才能“像样”。  

2) 开源基座 + LoRA 微调（Transformers/PEFT）+ 推理引擎（vLLM/llama.cpp）+ Web UI  
   - 优点：结果更实用；更贴近生产；学习“数据工程/对齐/推理优化”。  
   - 缺点：依赖与算力门槛更高；概念也更多，容易在第一步被卡住。  

3) 两条路并行（默认）：先把 1 跑通，再加 2  
   - 优点：既懂原理又能落地；学习曲线更平滑。  
   - 缺点：仓库内容更多，需要更好的工程组织（后续可模块化拆分）。  

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| 字节级 tokenizer（UTF-8 bytes） | 原理最直观，不需要训练词表；可控、易调试；适合教学 |
| Python 侧实现训练与推理 | 生态成熟；推理/训练代码更贴近主流 LLM 工具链 |
| FastAPI + SSE 流式输出 | 前端体验更接近 ChatGPT；SSE 实现简单、兼容性好 |
| 前端 Vite + React + TS | 上手快；TS 可保持接口与数据结构清晰（禁用 any） |
| Web 依赖管理用 pnpm | 依赖解析更稳；本机 npm 在某些依赖树情况下可能报 workspace 协议错误 |
| LoRA 训练 labels 用 offset_mapping 定位 assistant 区间 | Qwen2.5 chat template 缺少 `{% generation %}`，`return_assistant_tokens_mask` 返回全 0；用字符偏移更稳 |

## Open Questions（待用户确认）
1. 你更想优先体验：A 从零训练迷你GPT / B LoRA 微调开源基座 / C 两者都要？
2. 你的硬件：Apple M 系列？是否有 NVIDIA GPU？（决定默认模型大小与训练耗时）

## Resources（后续会补充）
- （待补充）PyTorch 安装与版本兼容说明
- （待补充）LoRA/PEFT/HF Transformers 参考
