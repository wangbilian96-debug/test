# 大模型应用面试题：工程化、性能与评测

**题目顺序：**

- 1～4：Transformer、训练、解码与幻觉
- 5～10：推理缓存、性能、网关与流式协议
- 11～16：可观测性、评测、Prompt、发布与成本优化
- 17：安全与合规

## 1. Transformer 的整体架构是什么？

**面试简答：** Transformer 用 Attention 代替 RNN 的循环计算。输入 Token 经过 Embedding 和位置编码后，重复通过“多头注意力、残差连接、LayerNorm、前馈网络”组成的 Block，最后映射到词表概率。原始 Transformer 是 Encoder-Decoder：Encoder 双向理解输入，Decoder 使用因果 Self-Attention 并通过 Cross-Attention读取 Encoder；BERT 主要使用 Encoder，GPT 类大模型通常使用 Decoder-Only。Self-Attention 的核心是 `softmax(QK^T / sqrt(d_k))V`，优点是可并行训练、能直接建立长距离依赖，主要问题是标准 Attention 的时间和显存复杂度随序列长度呈平方增长。

**详细解释：**

Transformer 最早用于序列到序列任务。它不再像 RNN 一样按时间步依次传递隐藏状态，而是让序列中的每个 Token 通过 Attention 直接读取其他 Token 的信息。

原始 Encoder-Decoder Transformer 的整体流程是：

```text
源文本
→ Tokenize
→ Token Embedding + Position Encoding
→ N × Encoder Block
                         ┐
目标文本                 │ Encoder 输出
→ Token Embedding        │
→ Shift Right            │
→ N × Decoder Block ←────┘
→ Linear
→ Softmax
→ 下一个 Token 概率
```

### 输入表示

文本先被分词器转换为 Token ID，再通过 Embedding 矩阵转换为连续向量：

\[
X=\operatorname{TokenEmbedding}(\operatorname{token\_ids})
\operatorname{PositionEncoding}
\]

Attention 本身不包含顺序概念，因此必须额外注入位置信息。常见方案包括：

- Sinusoidal Position Encoding：原始 Transformer 使用固定正余弦编码；
- Learned Position Embedding：为每个位置学习一个向量；
- RoPE：旋转 Q 和 K，使 Attention 分数具有相对位置信息，现代 LLM 常用；
- ALiBi：在 Attention 分数中加入与距离相关的偏置。

### Self-Attention

对于输入矩阵 \(X\)，分别通过三个线性变换得到 Query、Key 和 Value：

\[
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
\]

Scaled Dot-Product Attention 为：

\[
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(
\frac{QK^\mathsf{T}}{\sqrt{d_k}}+M
\right)V
\]

可以把它理解为：

1. Query 表示当前 Token 想查询什么；
2. Key 表示每个 Token 可以用什么特征被匹配；
3. \(QK^\mathsf{T}\) 计算 Token 之间的相关性；
4. Softmax 将相关性转换为权重；
5. 对 Value 加权求和，得到融合上下文后的表示。

除以 \(\sqrt{d_k}\) 是为了避免维度增大后点积数值过大，导致 Softmax 过于饱和、梯度变小。\(M\) 是 Mask：

- Encoder 的双向 Self-Attention 通常只屏蔽 Padding；
- Decoder 的 Causal Mask 会屏蔽未来 Token，保证第 \(t\) 个位置只能看到不晚于 \(t\) 的内容；
- 实际模型还会组合 Padding Mask、滑动窗口或其他稀疏 Mask。

### Multi-Head Attention

多头注意力把隐藏维度分成多个子空间，每个 Head 独立计算 Attention：

\[
\operatorname{MHA}(X)
=\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_h)W_O
\]

不同 Head 可以学习不同关系，例如语法依赖、实体指代、局部邻近和长距离关联。多头并不意味着每个 Head 都有人工规定的职责，这些模式是训练中学习出来的。

### Feed-Forward Network

Attention 负责 Token 之间的信息交互，FFN 则对每个 Token 的表示独立进行非线性变换：

\[
\operatorname{FFN}(x)=W_2\,\sigma(W_1x+b_1)+b_2
\]

中间维度通常大于隐藏维度。原始 Transformer 使用 ReLU，现代模型常使用 GELU 或带门控的 SwiGLU。FFN 对每个位置使用相同参数，因此不会直接混合不同 Token。

### 残差连接和 LayerNorm

现代 Decoder-Only 模型常采用 Pre-Norm Block：

\[
X'=X+\operatorname{MHA}(\operatorname{LN}(X))
\]

\[
Y=X'+\operatorname{FFN}(\operatorname{LN}(X'))
\]

残差连接为信息和梯度提供直接通道，使深层网络更容易训练；LayerNorm 稳定各层激活分布。原始 Transformer 使用 Post-Norm，即先执行子层和残差相加，再做 LayerNorm；Pre-Norm 在深层模型中通常更稳定。

一个 Decoder-Only Block 可以概括为：

```text
输入 X
  │
  ├─────────────── Residual ───────────────┐
  ↓                                        │
LayerNorm → Causal Multi-Head Attention → Add
                                               │
  ├─────────────── Residual ───────────────┐  │
  ↓                                        │  │
LayerNorm → FFN / SwiGLU ─────────────────→ Add
                                               │
                                               ↓
                                           输出 Y
```

### 三种主流架构

| 架构 | Attention 特点 | 代表模型 | 典型任务 |
|---|---|---|---|
| Encoder-Only | 双向 Self-Attention | BERT | 分类、Embedding、序列标注 |
| Decoder-Only | 因果 Self-Attention | GPT、Llama、Qwen | 文本生成、对话、代码、大模型 Agent |
| Encoder-Decoder | Encoder 双向；Decoder 因果，并包含 Cross-Attention | 原始 Transformer、T5、BART | 翻译、摘要、条件生成 |

Encoder-Decoder 中，Decoder 通常包含三个子层：

```text
Masked Self-Attention
→ Cross-Attention
→ FFN
```

Cross-Attention 的 Query 来自 Decoder，Key 和 Value 来自 Encoder 输出，使 Decoder 在生成时读取输入文本。

Decoder-Only 模型把指令、上下文和答案拼成一条序列：

```text
[System] [User] [Context] [Assistant Answer]
```

训练时使用 Causal Mask 做 Next Token Prediction；推理时先对完整 Prompt 执行 Prefill 并建立 KV Cache，然后在 Decode 阶段逐 Token 生成。

### 输出层与训练目标

最后一层隐藏状态经过 LayerNorm 和线性映射得到词表 Logits：

\[
\operatorname{logits}=HW_{\text{vocab}}
\]

再通过 Softmax 得到下一个 Token 的概率。许多模型会让输出矩阵与输入 Embedding 共享权重，称为 Weight Tying。

Decoder-Only 预训练通常最小化下一个 Token 的交叉熵：

\[
\mathcal{L}
=-\sum_t\log P(x_t\mid x_1,\ldots,x_{t-1})
\]

训练时可以并行计算所有位置的 Loss，因为完整目标序列已知；推理时后一个 Token 依赖前一个 Token 的实际生成结果，因此必须自回归生成。

### 优势与局限

Transformer 的主要优势是：

- 训练时可对序列位置并行计算；
- 任意两个 Token 之间的信息路径短，便于学习长距离依赖；
- 架构统一，容易扩展参数量、数据量和计算量；
- 可以结合文本、图像、音频等不同模态。

标准 Self-Attention 需要构造 \(n\times n\) 的注意力矩阵，时间和显存复杂度通常为 \(O(n^2)\)。长上下文模型会使用 FlashAttention、Grouped-Query Attention、Multi-Query Attention、滑动窗口、稀疏 Attention、KV Cache 量化或分页管理等技术降低实际开销。

需要注意：KV Cache 优化的是推理时对历史 Token 的重复计算，不会改变模型训练时标准 Attention 的平方复杂度，也不会自动扩大模型支持的最大上下文长度。

---

## 2. 监督学习、监督微调（SFT）和强化学习有什么区别？它们在大模型训练中分别解决什么问题？

**面试简答：** 监督学习是使用带标签数据学习输入到目标输出的范式，SFT 是在预训练模型上用指令和答案数据做监督学习，使模型学会任务格式与基本行为；强化学习则依据奖励优化策略，用于偏好对齐和难以逐 Token 标注的目标。通常先 SFT 获得稳定基础，再用 RLHF、RLAIF 或可验证奖励进一步优化。

**详细解释：**

三者不是完全并列的概念。监督学习是一类学习范式，监督微调是它在预训练模型上的具体应用；强化学习则通过奖励优化模型的行为策略。

```text
监督学习
└── 监督微调 SFT

强化学习
└── RLHF、RLAIF、PPO、GRPO 等
```

### 监督学习与 SFT

监督学习使用成对的输入 `X` 和标准答案 `Y`，通过最小化预测结果与标准答案之间的 Loss 学习映射。SFT 则是在已经完成预训练的模型上，使用指令与标准回答继续进行监督学习。

训练时通常采用 Teacher Forcing：将标准答案的前缀提供给模型，让它逐 Token 预测后续内容，并使用交叉熵损失提高目标 Token 的概率：

```text
Loss = -Σ log P(y_t | X, y_1 ... y_{t-1})
```

例如 Function Calling 的 SFT 样本可以是：

```text
输入：
用户：查询北京天气
工具：get_weather(city: string)

目标：
<tool_call>
{"name":"get_weather","arguments":{"city":"北京"}}
</tool_call>
```

模型由此学习工具调用格式、工具选择、语义到参数的映射、缺参澄清以及工具结果回填。它学到的仍是条件概率分布，并没有在内部生成一个独立的规则式参数抽取器。

### 强化学习

强化学习不要求为每个输入提供唯一标准答案，而是让模型生成回答或执行一段动作，再由奖励模型、规则、环境结果或人工偏好给出 Reward，优化目标是最大化期望奖励：

```text
Prompt → 模型生成行为 → 环境/评估器给出 Reward → 更新策略
```

例如工具调用任务可以设置：

```text
选择正确工具        +2
参数全部正确        +3
成功完成任务        +5
调用不存在的工具    -5
无意义重复调用      -3
```

因此，强化学习更适合优化“什么时候调用、调用顺序是否合理、最终是否完成任务”等决策，而 SFT 更擅长教会模型基础知识、固定协议和标准行为。

| 对比项 | 监督微调 SFT | 强化学习 RL |
|---|---|---|
| 训练信号 | 标准答案 Token | 奖励或偏好 |
| 优化目标 | 模仿目标输出 | 最大化期望奖励 |
| 是否需要完整标准答案 | 通常需要 | 不一定需要 |
| 反馈粒度 | 通常是 Token 级 | 通常是回答或轨迹级 |
| 典型用途 | 格式、知识、基础行为 | 偏好、决策、多步任务 |
| 主要风险 | 继承训练数据偏差 | 奖励投机、训练不稳定 |

大模型常见的训练链路是：

```text
预训练
→ SFT
→ 偏好优化或强化学习
```

预训练通过海量文本的自监督 Next Token Prediction 获得语言、知识、代码和 JSON 能力；SFT 教会模型遵循指令和调用协议；强化学习进一步改善行为选择。强化学习不是 Function Calling 的必要条件，工具调用能力的直接基础通常是预训练能力、工具调用 SFT，以及推理时提供的工具 Schema。

---

## 3. Temperature、Top-K 和 Top-P 如何影响生成？

**面试简答：** Temperature 调整概率分布的尖锐程度，低温更确定，高温更随机；Top-K 只保留概率最高的 K 个 Token；Top-P 保留累计概率达到 P 的最小候选集合，候选数量会动态变化。事实问答和工具调用通常使用低温，创意生成可以适当提高随机性。

**详细解释：**

Temperature 的计算为：

\[
P(x_i)=\operatorname{softmax}(z_i/T)
\]

`T → 0` 时趋近贪心解码，`T > 1` 时分布变平。Top-K 使用固定候选数，在分布很陡或很平时不够自适应；Top-P 按概率质量动态截断。实际推理引擎通常先调整 Logits，再做候选截断与重新归一化，但具体顺序要确认实现。

结构化输出的合法性应由 Grammar、JSON Schema 或约束解码保证，不能只依赖低 Temperature。评测随机采样配置时应固定种子并运行多次，不能根据单个样本下结论。

---

## 4. 为什么大模型会产生幻觉？如何分层缓解？

**面试简答：** 幻觉的根本原因是 Next Token Prediction 优化语言概率，而不直接保证事实正确；训练数据冲突、知识过期、上下文噪声、解码随机性和任务超出能力都会放大问题。缓解要分层：训练提高基础能力，RAG 与工具提供证据，Prompt 要求引用和拒答，生成后验证声明，高风险场景人工审核。

**详细解释：**

先区分无证据编造、证据冲突、错误引用和工具结果误读。不同问题需要不同措施：

- **数据与训练**：清洗冲突数据，通过 SFT 或偏好优化改善拒答和证据使用行为；
- **知识层**：时效事实用 RAG，结构化查询与计算交给数据库、搜索或代码工具；
- **上下文层**：检索结果去重、精排并控制长度，明确可信来源和版本；
- **生成层**：要求 Claim-Evidence Mapping，证据不足时澄清或拒答；
- **验证层**：规则、NLI、外部工具或 Judge 检查事实声明，高风险结论转人工。

降低 Temperature 只能减少随机性，不能创造模型不知道的知识。评测应同时观察正确率、Faithfulness、Calibration、错误引用率、正确拒答率和错误拒答率。

---

## 5. KV Cache 和 Prefix Cache 是什么？

**面试简答：** KV Cache 保存当前请求历史 Token 在各层 Attention 中的 Key/Value，Decode 时复用它来避免重复计算；Prefix Cache 则跨请求复用相同 Prompt 前缀对应的 KV。前者主要降低单次自回归生成成本，后者降低重复系统提示或公共上下文的 Prefill 成本，但都受显存和前缀命中率约束。

**详细解释：**

大模型推理分为：

```text
Prefill：并行处理全部输入，建立 KV Cache
Decode：利用历史 KV，逐个生成输出 Token
```

### KV Cache

Self-Attention 中，当前 Token 的 Query 与历史 Token 的 Key 计算相关性，再加权读取 Value。历史 Token 的 K/V 不会在同一次生成中变化，因此可以缓存：

```text
Prefill：保存输入 Token 1...N 的 K/V
Decode：只计算新 Token 的 Q/K/V，
        读取历史缓存，并追加新的 K/V
```

KV Cache 主要降低 Decode 的重复计算，改善 TPOT。代价是显存随并发、上下文、层数、KV Head 和数据精度增长。常见优化有 Paged KV Cache、低精度 KV、滑动窗口、卸载以及模型结构中的 GQA/MQA。

### Prefix Cache

Prefix Cache 将相同前缀的 KV 跨请求保存：

```text
请求 A：固定前缀 4000 Token + 问题 A
请求 B：固定前缀 4000 Token + 问题 B
```

第一次计算并缓存前缀；第二次只需 Prefill 新问题，因此主要改善 TTFT 和 Prefill 吞吐。

命中通常要求从开头连续的 Token 完全相同，而不是语义相似。Prompt 文本、Chat Template、Tokenizer、工具和示例顺序以及模型版本都可能影响命中。

提高命中率的方法是把稳定的 System Prompt、Few-shot 和工具定义放在前面，将用户 ID、时间戳和问题等动态内容放后面，并固定模板版本。不同租户、模型和 Adapter 必须安全隔离。

| 对比项 | KV Cache | Prefix Cache |
|---|---|---|
| 复用范围 | 同一次生成 | 不同请求 |
| 主要阶段 | Decode | Prefill |
| 主要指标 | TPOT | TTFT |
| 主要代价 | 上下文与并发显存 | 跨请求容量、淘汰和隔离 |

Prefix/Prompt Cache 与“答案缓存、语义缓存”不同：前者复用模型内部 KV，后者直接复用最终答案。

---

## 6. Prefill 是什么？

**面试简答：** Prefill 是生成答案前并行处理全部输入 Prompt、建立 KV Cache 的阶段，通常计算密集并直接影响 TTFT；之后的 Decode 逐 Token 生成，通常更受显存带宽影响。优化 Prefill 可减少输入长度、使用 Prefix Cache、提高批处理效率或采用更合适的模型。

**详细解释：**

Prefill 是模型生成答案前，并行处理完整输入 Prompt 的阶段：

1. 文本先被 Tokenizer 转为 Token ID；
2. 全部输入 Token 经过每层 Transformer；
3. 计算各层 K/V 并写入 KV Cache；
4. 根据最后位置状态生成第一个输出 Token。

输入在开始时全部已知，所以可并行处理；输出 Token 互相依赖，Decode 通常只能按顺序生成。

```text
TTFT =
网络 + 排队 + RAG/工具 + Tokenization
+ Prefill + 首 Token 采样和传输
```

因此 System Prompt、历史和 RAG 上下文越长，Prefill 通常越慢，即使最终答案很短也会影响 TTFT。

优化方式：

- 精简指令、Few-shot、历史和 RAG 内容；
- 使用 Prefix Cache；
- 按长度分桶并限制批次总 Token；
- 使用 Chunked Prefill，把超长输入分块调度，避免独占 GPU。

Chunked Prefill 主要改善调度和公平性，不会减少总输入或必然降低单请求计算量。

---

## 7. 如何降低 TTFT 并提升吞吐量？

**面试简答：** 先把端到端延迟拆成排队、RAG/工具、Prompt 构建、Prefill、Decode、网络和前端渲染，再针对瓶颈优化。降低 TTFT 重点是减少输入 Token、复用 Prefix Cache、降低排队和外部链路耗时；提升吞吐依赖连续批处理、Paged Attention、量化、合理并发和模型路由，并同时监控 P50/P95、tokens/s 与成本。

**详细解释：**

先拆解端到端耗时：

```text
网关排队 + RAG/工具 + Prompt 构建
+ 推理排队 + Prefill + Decode
+ 网络传输 + 前端渲染
```

关注 TTFT、TPOT、端到端 P50/P95/P99、输入/输出 Token、请求/Token 吞吐及 GPU、显存和 KV Cache 指标。

### 主要优化

- **减少输入**：精简 System Prompt 和 Few-shot；压缩历史；RAG 精排去重；工具定义按需暴露。
- **缓存**：缓存高频查询和检索结果；用 Prefix Cache 复用固定前缀的 Prefill。
- **并行**：无依赖的检索和工具调用并行，并给外部服务设置超时与降级。
- **动态批处理**：请求动态加入批次，按长度和 SLA 分队列，平衡吞吐与排队时间。
- **KV Cache**：分页分配以减少显存碎片；监控容量、驱逐和命中。
- **量化**：INT8/INT4 可降低权重显存，但是否更快取决于硬件和内核；必须回归质量。
- **推测解码**：小模型提出多个 Token，大模型并行验证，适合输出长且 Decode 占比高的场景。
- **部署优化**：高效 Attention、算子融合和合适的多卡并行。
- **流式体验**：通过 SSE 尽早返回内容；前端缓冲几十毫秒后批量增量渲染，并支持取消。

优化顺序通常是：测量分段耗时 → 减少无效上下文和外部等待 → 缓存及动态批处理 → 推理内核和量化 → 压测、质量回归与灰度。

---

## 8. 如何设计一个高并发 LLM Gateway？

**面试简答：** Gateway 统一负责鉴权、配额、限流和不同模型的请求响应 Schema，并按能力、SLA、成本和健康状态路由。推理侧使用优先级队列、Continuous Batching 与流式转发，配合缓存、超时、重试、熔断和 Fallback；观测每个租户与模型的 Token、延迟、错误率和单位成功成本。

**详细解释：**

### 接入与调度

接入层验证 API Key 或 OIDC，实施租户级并发、RPM、TPM 和成本预算。调度层区分交互与批处理流量，设置优先级、截止时间、公平性和背压。请求已经超出截止时间时不应继续排队消耗 GPU。

### 统一适配与路由

适配层统一消息、Tool Calling、结构化输出、流式事件和错误码。路由依据模型能力、上下文、区域、SLA、成本与健康状态；高风险任务只允许进入通过验证的模型。限流和超时可有限 Fallback，参数、鉴权与安全拒绝不能盲目切换。

### 缓存与流式

缓存键要包含 Prompt、模型、参数、工具、权限和数据版本，敏感请求默认不跨租户共享。SSE 中继应处理客户端断开、背压和上游取消；一旦向客户端输出部分内容，通常不能透明切换模型重新生成。

容量规划同时关注 TTFT、TPOT、排队时间、KV Cache 显存、吞吐和单位成功请求成本。Continuous Batching 提升吞吐，PagedAttention 减少 KV Cache 碎片，但仍要通过压测确定交互延迟与吞吐的平衡。

---

## 9. SSE 和 WebSocket 有何区别？为何 LLM 多使用 SSE？

**面试简答：** SSE 基于普通 HTTP，服务端单向持续推送文本事件，自动重连且易穿过网关；WebSocket 建立全双工长连接，更适合实时双向交互。LLM 单轮生成通常是客户端提交一次请求、服务端连续返回 Token，因此 SSE 更简单，也更容易与现有 HTTP 基础设施集成。

**详细解释：**

- **SSE**：基于普通 HTTP 响应流，服务端向客户端单向发送 UTF-8 文本事件。
- **WebSocket**：握手后建立全双工连接，双方可主动发送文本或二进制帧。

| 对比项 | SSE | WebSocket |
|---|---|---|
| 方向 | 服务端单向推送 | 全双工 |
| 数据 | 文本事件 | 文本或二进制 |
| HTTP 基础设施 | 容易复用 | 网关需支持升级和长连接 |
| 重连/事件 ID | EventSource 原生支持 | 应用层设计 |
| 适用场景 | 文本生成、状态推送 | 实时语音、协作、高频双向控制 |

LLM 单轮生成通常是：

```text
客户端提交 Prompt → 服务端持续返回 Token
```

本轮主要是单向传输，所以 SSE 足够，而且容易复用 HTTP 网关、鉴权、限流、日志和 Trace。

大模型接口常使用 `POST + fetch + ReadableStream` 消费 `text/event-stream`，而不是原生 EventSource，因为后者不方便发送 JSON Body 和自定义 Header。

客户端可通过 `AbortController` 或关闭连接停止生成，服务端必须继续把取消信号传到推理层释放资源。

SSE 生产注意事项：

- 关闭代理缓冲，设置心跳、首 Token、空闲和总超时；
- 定义事件类型、序号和流内错误；
- 正确处理一个事件被拆成多个网络数据块；
- 监控断连、背压和取消后的资源释放；
- 前端批量增量渲染，而不是每个 Token 重绘。

SSE 并非一定比 WebSocket 快，选择它主要因为通信模型和运维复杂度更匹配。实时语音等持续上传和下载并存的场景更适合 WebSocket。

---

## 10. WebSocket 一定是 HTTP 吗？

**面试简答：** WebSocket 是独立的应用层协议，不等同于 HTTP。传统 HTTP/1.1 WebSocket 通过 Upgrade 请求完成握手，成功后传输 WebSocket Frame；HTTP/2 和 HTTP/3 也有扩展连接方式，但建立后的双向数据仍遵循 WebSocket 语义。

**详细解释：**

WebSocket 是独立的应用层协议。它通常借助 HTTP 完成握手，但连接建立后传输的是 WebSocket Frame，而不是普通 HTTP 请求/响应。

HTTP/1.1 下：

```text
TCP 连接
→ HTTP Upgrade 请求
→ 101 Switching Protocols
→ WebSocket 全双工帧通信
```

- `ws://`：通常为明文 WebSocket over TCP；
- `wss://`：WebSocket over TLS，生产环境通常使用。

HTTP/2 可通过扩展 CONNECT 建立 WebSocket Stream，而不是将整条复用连接执行 `101 Upgrade`；是否使用取决于客户端、服务器和中间网关支持。

需要区分：

- HTTP Keep-Alive：多个请求复用连接，仍是“请求 → 响应”；
- SSE：始终是一个持续的 HTTP 响应流；
- WebSocket：握手后使用独立的双向帧协议。

---

## 11. 如何建设大模型应用可观测性？

**面试简答：** 为每次请求分配统一 `trace_id`，串联网关、检索、Prompt、模型、工具、后处理和用户反馈。指标分为质量、延迟、成本、可靠性和安全五类，日志要记录版本、Token、召回文档、工具结果和错误分类，同时对 Prompt、PII 和密钥做脱敏与权限控制。

**详细解释：**

为每次请求分配 `trace_id`，贯穿：

```text
网关/鉴权
→ 意图识别与 Query 改写
→ 检索、Rerank
→ Prompt 与模型推理
→ 工具调用
→ 后处理、安全审核和用户反馈
```

每个 Span 记录耗时、状态、重试、输入输出摘要及模型、Prompt、索引、工具 Schema 版本。

### 关键指标

- **系统性能**：请求量、错误/超时率、各阶段 P50/P95/P99、TTFT、TPOT、队列、GPU/显存、缓存。
- **成本**：按模型、功能、租户统计输入/输出 Token、单请求和单个成功任务成本。
- **RAG**：Recall@K、MRR、Context Recall、零召回率、重复率、Faithfulness、引用准确率。
- **Agent**：任务完成率、步骤数、工具和参数成功率、重复调用、超预算及人工介入率。
- **业务**：一次解决率、追问率、转人工率、会话放弃率、反馈率和任务转化。
- **安全**：注入、越权、PII 泄露、高风险工具调用和审核误杀/漏检。

日志需脱敏，大文本保存受控引用而非完整复制，并设置访问权限和保留周期。用户不反馈不代表答案正确，应结合离线 Eval、人工抽检和业务结果。

---

## 12. 没有标准答案时如何量化开放式生成质量？

**面试简答：** 先把“好答案”拆成正确性、完整性、相关性、忠实度、风格和安全等维度，并为每档分数定义可观察的 Rubric。结合人工评审、LLM-as-Judge、规则和任务成功指标，使用脱敏真实请求及边界样本建立评测集，同时监控评审一致性和线上用户行为。

**详细解释：**

先把“好答案”拆成业务相关维度，并为 1～5 分定义行为锚点：

- 正确性、相关性、完整性；
- 忠实度和引用；
- 指令遵循及清晰度；
- 安全合规和任务完成度。

评测集来自脱敏真实请求、点踩、事故和边界样本。即使没有唯一答案，也可标注必须覆盖的要点、证据、禁止行为和澄清条件。

### 组合评估

- 格式、Schema、引用、代码和 SQL 使用确定性测试；
- 开放式语义使用 LLM-as-Judge；
- 高风险和抽样结果使用人工评审；
- 线上结合任务成功率、追问率和转人工率。

Judge 可采用单答案评分、A/B Pairwise 或 Pass/Fail。为降低偏差，应隐藏模型身份、随机交换 A/B、固定 Judge 版本和评分规则，并防止候选答案中的提示词注入。

使用专家金标校准 Judge，观察与人工的一致率、分类 Precision/Recall、不同业务切片误差和严重错误漏检率。安全和核心任务采用硬门槛，不能被综合平均分抵消。

---

## 13. LLM-as-Judge 是什么？

**面试简答：** LLM-as-Judge 是让模型依据明确 Rubric 对候选回答评分、分类或成对比较，适合没有唯一标准答案的大规模评测。它需要结构化输出、随机化候选顺序、隐藏模型身份，并用人工标注校准一致性；不能单独用于高风险决策，因为存在位置偏差、自偏好和幻觉。

**详细解释：**

LLM-as-Judge 是让一个大模型按照明确 Rubric，对另一个模型的回答评分、比较或分类：

- **Pointwise**：单个答案按多个维度评分；
- **Pairwise**：比较 A/B 哪个更好；
- **Pass/Fail**：判断是否达到发布或安全门槛。

Judge 输入通常包含用户问题、候选答案、证据和评分标准，输出结构化分数、理由、缺失点和无支持声明。

### Rubric 示例

```text
完整性 5 分：覆盖所有必要要点和限制；
完整性 3 分：主结论可用，但遗漏重要条件；
完整性 1 分：未解决用户问题。
```

常见偏差包括位置偏差、偏爱长答案、文风偏差、自我偏好、知识过期、不稳定和候选答案注入。缓解方式：

- 隐藏模型名称，Pairwise 随机交换 A/B；
- 固定 Judge 模型、温度、Prompt 和结构化输出；
- 各维度独立评分，并提供正反例；
- 格式、数字、引用和代码优先用确定性验证；
- 多 Judge 或人工复核关键样本；
- 使用人工金标校准一致率和严重错误漏检率。

原则是：规则能验证的用规则，工具能执行的用工具，开放式语义判断再使用 Judge，高风险结果保留人工复核。

---

## 14. Prompt Engineering 如何持续迭代？

**面试简答：** 把 Prompt 当代码管理：模板、变量、模型参数和 Tool Schema 都要版本化，并通过离线评测、回归集、灰度发布和线上反馈闭环迭代。每次只改变少量因素，记录失败样本与指标变化，效果下降时可快速回滚。

**详细解释：**

Prompt 应像代码一样进行版本控制、评审、测试、发布和回滚，而不是一次性调通。

### 工程化管理

- 将角色、任务指令、证据模板、工具规范、输出 Schema、Few-shot 和安全规则组件化；
- Prompt 与代码一起进入 Git，并记录不可变版本、内容哈希；
- 运行日志同时记录模型参数、Few-shot、知识库和工具版本；
- 使用 Registry 或配置中心发布，但线上版本必须能映射到 Git 提交。

### 评测与发布

回归集覆盖真实高频请求、长尾表达、多轮、拒答、注入、工具缺参、结构化输出和历史事故。格式、JSON、引用和工具参数优先用代码判断，开放式质量使用 LLM Judge 与人工抽检。

候选版本先做离线回归，再进行影子流量和按用户/会话稳定分桶的 A/B 测试。观察正确率、任务成功率、追问率、安全、延迟和成本，并设置自动回滚护栏。

DSPy 等框架可在训练集、验证集和评分函数明确时优化指令或 Few-shot，但不能替代数据质量、独立测试集和人工审核。

失败不一定靠改 Prompt：证据召回失败应优化 RAG，参数歧义应修改 Tool Schema，确定性业务规则应放入代码。

---

## 15. 模型升级时如何防止效果回退？

**面试简答：** 模型升级要视为整套应用组合的迁移，而不只是替换模型名。固定 Prompt、参数、工具、知识库和后处理做离线回归，再进行影子流量、灰度和 A/B 测试，比较质量、工具调用、延迟、成本与安全指标，并保留版本锁定和一键回滚。

**详细解释：**

把升级视为完整应用组合的版本迁移：

```text
模型 + 参数 + Prompt + Tool Schema
+ 知识库/Embedding/Reranker + 后处理
```

### 流程

1. 冻结当前组合的质量、性能、安全和成本基线。
2. 建立 Golden Set、历史事故集、挑战集和脱敏流量样本。
3. 对比正确性、引用、拒答、工具调用、安全、TTFT、P95/P99 和成本。
4. 核心任务和安全指标设置不可退化门槛，不能只看总体平均分。
5. 先保持旧 Prompt 建立公平基线，再做新模型适配并重新评测。
6. 检查 Tokenizer、采样参数、工具格式、流式事件和上下文长度差异。
7. 依次进行离线回放、影子流量、小流量灰度和全量发布。
8. 按用户或会话稳定分桶，保留旧版本完整回滚能力。

上线后按意图、语言、输入长度和租户观察任务成功率、点踩、工具失败、延迟和成本，并把失败样本加入回归集。

### 完整的评测与发布体系

评测集应按任务和风险分层，由真实流量抽样、专家样例、历史故障和对抗用例组成，并区分训练集、调参集与稳定回归集。格式、引用、工具结果和代码执行优先用确定性规则判断；开放式语义质量使用人工 Rubric 或经过人工金标校准的 LLM Judge。

发布顺序为“离线门禁 → Shadow → 小流量 Canary 或 A/B → 分阶段放量”。每次发布记录模型、Prompt、索引、工具和后处理版本，按租户或会话稳定分桶。线上监控质量代理指标、错误、延迟、Token、安全和业务结果，触发护栏后自动停止放量或回滚。用户反馈经过隐私处理和人工标注后进入新评测集，点赞率不能作为唯一质量指标。

---

## 16. 如何同时优化大模型应用的质量、延迟和成本？

**面试简答：** 先定义质量底线、P95 延迟和单位成功请求成本，建立可复现基线，再按瓶颈优化。常见手段包括 Prompt 与 Context 精简、缓存、RAG 精排、小模型路由、并行工具、批处理、量化和必要时升级强模型；最终选择满足质量约束的帕累托最优方案。

**详细解释：**

把总延迟拆成排队、检索、Prompt 构建、Prefill、Decode、工具和网络时间；把成本拆成输入输出 Token、Embedding、检索、外部 API、GPU 和重试。先优化最大项：

- 减少无效 Prompt、历史和检索噪声，往往能同时提升质量并降低延迟成本；
- 高频稳定请求使用精确缓存，适合的低风险场景再使用语义缓存；
- 简单任务走小模型，低置信度或高风险任务升级强模型；
- 独立检索和工具并行，非交互任务批处理；
- 推理服务使用 Continuous Batching、Prefix Cache、量化和高效 Attention；
- 限制无效重试、Agent 步数和输出长度，以单位成功任务而非单位请求计算成本。

每项优化都要经过离线回归和 Canary，比较质量、P95、成本和安全指标。降低成本不能突破核心任务质量门槛，提升平均质量也不能用严重错误或尾延迟恶化换取。

## 17. 大模型应用有哪些安全与合规风险？

**面试简答：** 主要风险包括提示注入、越权检索、跨租户泄露、PII 与密钥泄露、不安全内容、工具误操作、供应链和日志二次泄露。防御要覆盖输入、检索、模型、工具、输出和存储全链路，落实最小权限、数据分级、沙箱、人工审批、审计以及保留与删除策略。

**详细解释：**

主要风险包括提示词注入、越权检索、跨租户泄露、PII/密钥泄露、不安全输出、工具误操作、日志二次泄露及第三方数据合规。

### 纵深防御

- **身份权限**：服务端执行租户、角色和资源级 ACL；工具使用短期最小权限凭证。
- **输入**：长度和文件限制、规则/敏感词、语义审核、PII/密钥与注入检测。
- **RAG**：外部文档按不可信数据处理，隔离指令与证据，不将其放入最高优先级。
- **工具**：只开放必要工具，Schema 与业务校验；写操作增加预览、确认、幂等和审计。
- **输出**：内容审核、PII/密钥扫描、引用校验、Schema 验证和安全渲染。
- **数据治理**：最小化采集、脱敏、加密、访问控制、保留和删除机制。
- **第三方**：确认数据是否用于训练、保存周期、地域、子处理者和故障降级。

模型和 System Prompt 不是安全边界。高风险操作必须由确定性执行器和人工审批控制。

监控注入、越权、审核拦截和误杀/漏检、高风险调用及跨租户异常，并用多语言、编码绕过、间接注入和工具滥用样本做红队回归。

---
