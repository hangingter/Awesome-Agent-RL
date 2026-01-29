## GLM-4.5（ARC Foundation Models）：中文阅读笔记（专业版）

### 论文信息
- **标题**：GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models
- **机构/作者**：GLM-4.5 Team（Zhipu AI & Tsinghua University）
- **版本**：arXiv:2508.06471v1（2025-08-08）
- **开源与复现（论文中给出）**：
  - 代码/模型：`https://github.com/zai-org/GLM-4.5`
  - 模型权重：`https://huggingface.co/zai-org/GLM-4.5`
  - 评测工具：`https://github.com/zai-org/glm-simple-evals`

### 一句话总结
GLM-4.5 通过 MoE 架构与“hybrid reasoning（思考/直答双模式）”，配合 23T tokens 的多阶段训练与“专家模型迭代 + 多域 RL + 自蒸馏统一”的后训练流程，试图在 Agentic、Reasoning、Coding 三类 ARC 能力上实现单模型统一并取得强开源指标。

### 论文主张的核心结果（摘要级别）
论文在摘要中报告：
- **模型形态**：MoE；**355B 总参数、32B 激活参数**；支持 **thinking** 与 **direct response** 两种模式。
- **训练规模**：多阶段训练 **23T tokens**；后训练包含专家迭代与 RL。
- **代表性指标**：TAU-Bench 70.1%，AIME 24 91.0%，SWE-bench Verified 64.2%。
- **发布**：GLM-4.5（355B）与 GLM-4.5-Air（106B）。

### 研究动机与问题定义
论文将“通用大模型真正落地生产力”的关键能力归纳为三类强耦合能力：
- **Agentic**：与外部工具/真实世界交互；
- **Reasoning**：多步推理（数学、科学等）；
- **Coding**：真实软件工程任务（代码修复、repo 级任务、终端任务）。
并强调开源领域缺少一个同时覆盖三者的强模型。

### 方法与系统（按论文叙述结构）

#### 1) 预训练：MoE 架构与长上下文扩展
**架构选择与动机**（论文 2.1）：
- 采用 **MoE** 提升训练/推理计算效率；
- 使用 **loss-free balance routing** 与 **sigmoid gates**；
- 相对 DeepSeek-V3、Kimi K2 的设计差异：作者称其**减小宽度、增加深度（更“高”）**，并观察到更深模型在推理能力上更好。

**注意力与推理相关的结构点**（论文 2.1）：
- 自注意力采用 **Grouped-Query Attention + partial RoPE**；
- 对 GLM-4.5（hidden dim 5120）使用 **96 attention heads（约 2.5× 更多 head）**；论文称训练 loss 未必更好，但在 MMLU/BBH 等推理基准上更稳定地提升；
- 引入 **QK-Norm** 稳定 attention logits；
- 引入 **MTP（Multi-Token Prediction）层**以支持推理时 speculative decoding（论文称在两款模型中都使用）。

**数据与清洗（论文 2.2）**：
- 语料来源：网页、社媒、书籍、论文、代码库；
- 网页质量分桶并对高质量 bucket 上采样；并用 **SemDedup** 去除模板化相似网页（仅 MinHash 不足）；
- 多语：来自爬取网页与 Fineweb-2，使用质量分类器上采样高教育价值文档；
- 代码：多阶段过滤与分级；对源代码使用 **Fill-In-the-Middle** 目标；对“代码相关网页”先召回再质量评估、再用 parser 保留代码格式；
- 数学/科学：用大模型打分并训练小分类器预测教育内容比例，上采样高分文档。

**训练配方与长上下文**（论文 2.2/2.3 附近的描述）：
- max seq len：预训练 4,096；mid-training 扩展到 32,768 与 131,072；
- 延长到 32K 时将 RoPE base frequency 从 10,000 调到 1,000,000；
- 训练中涉及 batch size warmup（16M→64M tokens），权重衰减 0.1，且“不用 dropout”等工程选择；
- 图示给出“预训练/中期训练”多阶段：一般预训练语料（15T）+ code&reasoning continual pre-training（7T）+ repo-level code（500B）+ synthetic reasoning（500B）+ long context & agent（100B）等（合计与摘要的 23T 对应）。

#### 2) 后训练总框架：Expert Model Iteration → Unified Training
论文将后训练拆成两阶段（论文第 3 章）：
- **Stage 1（Expert Training）**：构建三个专家域模型：Reasoning / Agent / General chat。
- **Stage 2（Unified Training）**：用自蒸馏把多个专家能力整合到一个“hybrid reasoning generalist”，支持“反思式长推理”和“即时直答”两种模式。

#### 3) SFT（Supervised Fine-Tuning）：冷启动 + 全量蒸馏
论文 3.1 强调：
- **冷启动 SFT**：用少量带 extended CoT 的数据确保专家模型进入 RL 前具备基础能力；
- **Overall SFT**：收集百万级样本覆盖 reasoning、general chat、agentic、long-context 等，并在 **128K context** 下训练；通过蒸馏不同专家输出，让模型学会对不同任务选择“合适的推理强度”，从而形成 hybrid reasoning。

一个较“工程化但关键”的点（论文明确提出）：
- **函数调用模板去 JSON 转义负担**：用 XML-like 的 `<tool_call>` / `<arg_key>` / `<arg_value>` 标签组织参数，减少在参数包含代码段时的转义字符比例，从而降低学习负担，并声称不损害执行性能。

此外还提到若干 SFT 数据策略：
- **rejection sampling 的多级过滤**：去重复/截断/格式不合法；可客观验证的做 correctness check；主观题用 reward model 过滤；工具调用要验证轨迹到达终止状态等。
- **prompt selection + response-level scaling**：过滤“较易”提示、聚焦“hard prompts”，并对 hard prompts 进行多采样（例如 4 responses）可带来额外提升（论文给出幅度区间）。

#### 4) Reasoning RL：基于 GRPO 的变体 + 课程与长度策略
论文 3.2 讨论 reasoning RL（数学/代码/科学等“可验证”任务）：
- RL 算法“基于 GRPO 框架但去掉 KL loss term”（论文原文表述）；
- **difficulty-based curriculum learning**：用 pass@k 等信号区分难度；避免 batch 全 0 或全 1 导致无梯度信号；
- **输出长度策略**：论文强调“**单阶段直接在 64K 输出长度做 RL**”优于逐步从短到长的多阶段 RL；原因是短长度阶段可能让模型“unlearn”长上下文能力，导致性能不可逆下滑。
- **代码/科学 RL 的经验结论**：论文报告其做了受控实验（如 loss 计算方法、数据源筛选等）并展示训练曲线与消融结论。

#### 5) Agentic RL：可验证信号 + group-wise 优化 + 迭代蒸馏
论文 3.3 将 agentic RL 与传统 RLHF 区分开，强调：
- agent 任务的 **verifiability** 提供更密集可靠的 reward，可更好规模化；
- 提到对 web browsing 任务通过对多网页内容的“混淆（obfuscation）”来构造 RL 训练信号；
- 使用 **group-wise policy optimization** 形式的目标（论文给出公式）；
- **Iterative Distillation**：由于 agent RL 训练耗时，采用“RL → 用 RL 模型生成数据做 SFT 蒸馏 → 再 RL”的循环以更高效推性能上限。

#### 6) General RL：对齐与整体能力的“混合 RL”
论文 3.4 将 general RL 描述为融合：
- **rule-based feedback**
- **human feedback（RLHF）**
- **model-based feedback（RLAIF）**
并包含 instruction following、safety、factual correctness 等目标（论文在该部分给出训练曲线示例，如 SysBench-ISR 随 reward 同步提升）。

### 评测与指标（论文强调的 ARC 统一）
论文用 12 个基准做 ARC 综合对比（如 MMLU-Pro、AIME 24、MATH-500、SciCode、GPQA、HLE、LCB、SWE-bench Verified、Terminal-Bench、TAU-Bench、BFCL v3、BrowseComp 等），并在摘要/引言给出代表性结论：
- **Agentic**：TAU-Bench 70.1%；BFCL v3 77.8%；BrowseComp 26.4%（对比 Claude Opus 4 18.8%、o4-mini-high 28.3%）。
- **Reasoning**：AIME 24 91.0%；GPQA 79.1%；LCB(2407-2501) 72.9%；HLE 14.4%。
- **Coding**：SWE-bench Verified 64.2%；Terminal-Bench 37.5%（并宣称接近/超过部分强闭源基线）。

### 局限与我关注的“可能薄弱点”（尽量贴近论文内容）
- **“双模式推理”落地细节**：论文强调通过 SFT 数据配比与统一蒸馏实现“思考/直答”共存，但在可控性（何时切换、如何避免过度思考/不足思考）上，更多依赖数据与训练策略而非显式控制机制。
- **agentic RL 的真实性**：论文提到工具/框架/任务合成与多级过滤，但真实线上系统的 tool 分布、失败模式与长期交互状态可能仍存在 domain gap（论文用“web obfuscation、SWE 可验证测试”等手段缓解，但问题本身仍值得关注）。
- **长上下文 RL 的稳定性与成本**：论文明确指出多阶段长度递增 RL 会带来不可逆退化，说明长上下文能力在 RL 中仍较脆弱；同时 64K 级别 RL 的成本也更高。

### 可复现/可借鉴要点（工程化总结）
- **统一 ARC 的路线**：先做“专家域强化（Reasoning/Agent/Chat）”，再做“统一蒸馏 + 混合 RL”比一开始全任务混训更可控。
- **工具调用模板**：当 function calling 参数常携带代码段时，减少 JSON 转义负担是非常实际的训练质量杠杆。
- **RL 课程设计**：对可验证任务，用难度课程维持 reward 方差，往往是能否继续提升的关键。

