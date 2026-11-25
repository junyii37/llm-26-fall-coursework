# Quiz 1 复习笔记：Lecture 1–2

**主线：文本 → token ID → 概率模型 → 损失与评估。**

“核心”要求能解释、计算或读懂代码；“重要”要求能辨析；“了解”掌握基本思想即可。优先级依据 slides 的教学重点整理。

## 1. Lecture 1：文本处理与 Tokenization

### 1.1 核心：字符、字节、token 与 type

**Tokenizer 把文本编码为某个词表中的 token ID；模型再用 ID 查 embedding。ID 只是索引，不自带语义。**

| 概念 | 含义 | 例子 |
| --- | --- | --- |
| 可见字符 | 显示出来的符号，可能由多个码点组成 | `e` 加组合重音显示为 `é` |
| Unicode 码点 | 字符的编码值 | `你好🙂` 有 3 个码点 |
| UTF-8 字节 | 存储码点的字节序列 | `你好🙂` 有 10 个字节 |
| Token | 按 tokenizer 规则得到的一次出现 | 按空格切分 `low low lower`，共 3 个 token |
| Type | 不同的单位种类 | 上例有 2 个词 type：`low`、`lower` |

**同一文本的 token 数、type 数都取决于切分规则。** 一个 token 可以包含多个字符，也可以只包含一个字符的部分 UTF-8 字节。

- UTF-8：ASCII 通常 1 字节；`你` 是 3 字节；`🙂` 是 4 字节。
- Byte tokenizer 保留全部 256 个基础字节，便能覆盖可编码的 UTF-8 文本；解码时应先拼接所有 token 的字节，再整体解码。
- 词级切分容易遇到未登录词；码点词表可能很大；字节切分覆盖好但序列长；subword 用可复用片段折中。**Subword 不一定是语言学上的词根或词缀。**

### 1.2 重要：预处理必须明确保留什么

流程：**原始字节 → 解码文本 → 可选规范化 → 预切分 → token ID。**

空格、大小写、标点、换行都可能携带信息。小写化、删标点、`strip()` 等操作可能让原文不可恢复。

- NFC：如把 `e + 组合重音` 合成为 `é`；NFKC 还会把全角 `Ａ` 等兼容形式变成 `A`。规范化不等于“去掉所有重音”。
- Round trip 要说明恢复的是**原始文本**还是**规范化后的文本**。
- 正则提取词不一定覆盖全文；Unicode `\w` 也不等于中文分词。

| 正则写法 | 含义 |
| --- | --- |
| `[A-Z]` / `[^0-9]` | 一个 ASCII 大写字母 / 一个非数字范围字符 |
| `cat\|dog` | 两个候选之一 |
| `?` / `*` / `+` | 前一项出现 0–1 次 / 0 次以上 / 1 次以上 |
| `.` | 默认匹配除换行外的一个字符 |
| `\s` / `\w` | 空白 / 单词字符（含 Unicode 字母、数字、下划线） |

### 1.3 核心：BPE 的训练与编码

**训练：学习词表和有顺序的 merge 规则。**

1. 从基础单位开始，本课实现采用字节。
2. 统计相邻 token pair 的频次；语料中重复序列要按出现次数加权。
3. 选择频次最高的 pair，加入一个新 token，再替换其出现位置。
4. 重复到 merge 预算用完或无 pair 可合并；并列时按约定规则处理。

课堂例子：`low × 5`、`lower × 2`。

| 阶段 | `low` 的切分 | `lower` 的切分 | 加权 token 总数 |
| --- | --- | --- | ---: |
| 初始 | `l o w` | `l o w e r` | 25 |
| 合并 `l o → lo` | `lo w` | `lo w e r` | 18 |
| 合并 `lo w → low` | `low` | `low e r` | 11 |

保留 256 个基础字节，做 2 次 merge 后有 258 个词表条目。课堂 ID 为 `256=lo`、`257=low`，不能混用于别的 tokenizer。

**编码：固定词表，按已保存的 merge 优先级切分新输入，不重新统计频次。**

- 上面的规则把 `lowest` 编为 `low e s t`，即 `[257,101,115,116]`。
- 若先学 `b c → bc`，再学 `a b → ab`，则 `abc → a bc`。BPE 不能随意换成“从左到右最长匹配”。
- **计数允许重叠，替换不允许重叠。** `a a a b × 2`、`a b × 1` 中，`aa` 计数为 4，但只替换 2 次，总 token 数从 10 变成 8。
- Merge 不能跨越实现规定的边界。预切分、空格、词尾标记、独立序列边界都会影响结果；“都用 BPE”不保证输出相同。

### 1.4 重要：算法、特殊 token 与成本

| 方法 | 要记住的区别 |
| --- | --- |
| BPE | 学相邻合并；编码由 merge rank 决定 |
| WordPiece | 标准 BERT 编码采用最长匹配，并有词中延续标记 |
| Unigram | 学片段概率，对不同切分进行评分 |
| SentencePiece | 支持 BPE、Unigram 等的工具包 |

特殊 token 表示角色或消息边界等控制信息，chat template 规定其结构。**输入特殊 token 的文字拼写，不一定等于插入其 ID。**

词表增大可能缩短序列，但 embedding / 输出表更大。完整 self-attention 的位置对数量按序列长度平方增长，长度翻倍，位置对约增至 4 倍；这不是所有推理场景的总运行时间公式。

**比较 tokenizer：固定文本、规范化和边界规则，在 held-out 文本上报告 token 数、UTF-8 bytes/token、词表大小及 round trip。** 压缩率受训练语料和语言影响；token 更少不直接代表模型更准确。

### 1.5 了解：NLP 发展的主线

规则 → 统计学习 → 学习向量表示 → attention / Transformer → 预训练后适配 → 指令跟随与工具使用。BERT 以 masked-token 目标为代表；GPT 以自回归预测为代表。In-context learning 通过提示中的例子引导输出，通常不更新参数；fine-tuning 更新参数。会说出流畅答案不等于答案正确。

## 2. Lecture 2：N-gram、损失与评估

### 2.1 核心：链式法则与有限历史

模型给序列赋概率，也就能逐步预测和生成下一个 token。

$$
p_\theta(w_{1:T})=\prod_{t=1}^{T}p_\theta(w_t\mid w_{<t})
$$

**链式法则是精确恒等式；N-gram 丢弃较早历史才是模型假设。**

| 模型 | 预测时保留的历史 |
| --- | --- |
| Unigram | 无历史 |
| Bigram | 前 1 个 token |
| Trigram | 前 2 个 token |
| N-gram | 前 N−1 个 token |

句首用 BOS 提供上下文：trigram 的第一个词以两个 BOS 为历史。EOS 表示终止，也需要模型赋概率；BOS 通常只作条件，不作为预测目标。独立句子或文档之间重置历史。

### 2.2 核心：MLE、参数规模与稀疏性

令 $$C(h,w)$$ 为历史 $$h$$ 后接 $$w$$ 的次数，$$C(h)=\sum_u C(h,u)$$ 为该历史的预测事件总数。

$$
\hat p(w\mid h)=\frac{C(h,w)}{C(h)}
$$

**分母固定的是历史，而不是正在预测的词。** MLE 在每个历史的概率和为 1 的约束下最大化语料似然，得到相对频率；不是用梯度训练才能成为“模型参数”。

- 词表大小为 $$V$$ 时，完整 bigram 表有 $$V^2$$ 个概率条目；每行有归一化约束，独立自由度为 $$V(V-1)$$。完整 N-gram 条目规模为 $$O(V^N)$$。
- 阶数越高，历史越具体，但参数组合更多、数据越稀疏；不能保证测试效果一直变好。
- 未见过的转移得到 0 概率；一句话只要含一个这样的转移，整句概率就为 0，负对数损失为无穷。
- UNK 处理**词表外的词**；smoothing 处理**没见过的事件**。训练 UNK 概率时，需先把训练中的低频词或词表外词映射为 UNK。

### 2.3 核心：平滑与插值

Add-δ 给每个可预测 token 加同样的伪计数；δ=1 为 Laplace 平滑。

$$
p_\delta(w\mid h)=\frac{C(h,w)+\delta}{C(h)+\delta V}
$$

分母增加 $$\delta V$$，因为对全部 $$V$$ 个候选都加了 δ。Add-one 可能给未见事件分配过多概率。

插值把不同阶的分布混合，缓解高阶稀疏：

$$
p(w\mid a,b)=\lambda_3p_3(w\mid a,b)+\lambda_2p_2(w\mid b)+\lambda_1p_1(w),
\qquad \lambda_i\ge0,\quad\sum_i\lambda_i=1
$$

这里下标表示阶数；slides 的权重下标按项的排列命名，使用时只需声明约定。权重在 dev / held-out 数据上调，不能用 test 调。

**了解 Kneser–Ney：** 低阶分布关注一个词出现在多少种不同历史后，而非只看总频次；如 `Francisco` 很常见，却几乎总跟在 `San` 后。

### 2.4 核心：交叉熵、NLL 与 Perplexity

交叉熵衡量真实分布 $$q$$ 与预测分布 $$p$$ 的匹配：

$$
H(q,p)=-\sum_j q_j\log p_j
$$

训练样本目标通常是 one-hot，因此单个位置的交叉熵简化为**真实目标 token 的负对数概率**。令 $$T$$ 为被评分的预测位置总数，采用自然对数：

$$
L=-\frac1T\sum_{t=1}^{T}\log p_\theta(w_t\mid h_t),
\qquad \mathrm{PPL}=e^L=p_\theta(w_{1:T})^{-1/T}
$$

- **同一测试集、同一切分和评分规则下：** 最大化似然、最小化平均 NLL、最小化 PPL 等价。
- PPL 可理解为“有效候选数”，不是词表中真实候选的计数，也不是期望猜测次数。
- 所有位置都均匀预测 $$V$$ 个候选：$$L=\ln V$$、$$\mathrm{PPL}=V$$。十个数字均匀预测的 PPL 为 10，与序列长度无关。
- 有限损失下 PPL 至少为 1；若给真实目标 0 概率，则 PPL 为无穷。
- 自然对数对应 nats、取指数 $$e^L$$；以 2 为底对应 bits、取 $$2^{H_2}$$。
- **不同 tokenizer 的 token-level PPL 通常不能直接比较。** 即使同样的总负对数似然，token 数不同也会改变平均损失与 PPL。

### 2.5 核心：Bits per byte（BPB）

令 $$B_{\text{bytes}}$$ 为评估文本的 UTF-8 字节数，$$T$$ 为相同评分规则下的预测位置数：

$$
\mathrm{BPB}=\frac{-\sum_t\log_2p_\theta(w_t\mid h_t)}{B_{\text{bytes}}}
=\frac{T}{B_{\text{bytes}}}\log_2\mathrm{PPL}
$$

**BPB = 总预测损失（bits）÷ 文本字节数。** 如总损失 200 bits、文本 100 bytes，则 BPB=2。

- BPB 衡量预测质量；bytes/token 衡量切分压缩，二者不要混淆。
- 跨 tokenizer 比较仍需固定文本、预处理、边界和计分规则；BPB 换用共同的字节单位，不能消除其他评估差异。
- 课程 evaluator 计入 EOS 的损失和预测位置，但 BOS/EOS 不增加文本字节；分母不是原文件大小或 token 数。
- 多文档用**总损失除以总字节数**，不对各文档 BPB 简单平均。

### 2.6 重要：评估、采样与神经模型的动机

**Train 学参数；dev 调模型和超参数；test 留作最终报告。** Intrinsic evaluation 看 LM 的损失 / PPL / BPB；extrinsic evaluation 看下游任务表现。较低 LM 损失不保证每个下游任务都更好。

采样：从 BOS 开始，按当前条件分布抽取下一个 token，追加到历史，直到 EOS。采样按概率随机抽取；argmax 是每次选概率最大项。

NPLM 用 **历史 token 的 embedding → 拼接 → 隐层 → softmax** 预测目标，embedding 与网络共同学习；共享表示帮助缓解稀疏性。Embedding 表规模为 $$Vd$$，整个模型还包括隐层、输出层等参数。

**了解两项实验边界：** 参考模型的低 PPL 只说明文本在该模型下更可预测，不能单独代表高质量；递归替换为生成语料的实验同时改变数据量、内容和截断方式，不能仅凭曲线把退化全归因于“合成数据”。

## 3. 最后自查

优先确保能独立完成以下检查，再回 slides 补细节：

1. 区分可见字符、码点、字节、token、type，解释 byte tokenizer 的 round trip。
2. 手算 BPE 的频次、两次 merge、重叠替换和按 rank 编码。
3. 写出 chain rule、N-gram 假设、MLE、Add-δ 与插值；解释 BOS、EOS、UNK。
4. 在 NLL、PPL、BPB 之间换算，说明比较时必须固定什么。
5. 区分 train/dev/test、采样与 argmax、模型损失与下游表现。

Slides：[Lecture 1](../../slides/lecture-01/slides.md) · [Lecture 2](../../slides/lecture-02/slides.md)
