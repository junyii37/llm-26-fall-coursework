# Quiz 2 复习笔记：Lecture 3–4

**主线：token 查表 → 概率与梯度 → 更长上下文 → attention 选择信息 → 因果性与资源检查。**

范围限定为 **Lecture 3–4**。“核心”要求能解释、计算或读懂代码；“重要”要求能辨析。Lecture 3 部分沿用并补齐之前的 Quiz 1 笔记，重复的训练原理只保留一次。

## 1. Lecture 3：Embedding、PyTorch 与资源计算

### 1.1 核心：三种 embedding 与查表

| 表示 | 随上下文变化？ | 作用 |
| --- | --- | --- |
| Token embedding | 同一表中的同一 ID 查出同一向量 | 模型输入 |
| Contextual state | 会 | 表示当前位置及其上下文 |
| Retrieval embedding | 随被编码的句子 / 文档变化 | 查询与文档的相似度检索 |

设词表大小 $$V$$、向量宽度 $$d$$，输入表 $$E\in\mathbb R^{V\times d}$$。ID 为 $$i$$ 的 token 查出 $$E[i]$$，等价于行 one-hot 向量乘 $$E$$；实际 lookup 不需要构造 one-hot。

例：词表 10 行、宽度 4，IDs 为 `(2,3)`，lookup 输出为 `(2,3,4)`；若显式构造 one-hot，形状为 `(2,3,10)`。

**Tokenizer 的 ID 通常固定；embedding 是模型参数，可以通过目标损失学习。** 静态向量可以训练，“静态”指同一词的表示不随当前上下文变。

### 1.2 重要：经典词向量的联系与区别

分布假设：**出现在相似上下文中的词，往往有相似表示。** 不保证同义；反义词也可能共享上下文。

| 方法 | 核心思想 |
| --- | --- |
| 共现计数 | 记录词与上下文的出现模式 |
| PMI / PPMI | 比较实际共现与独立假设下的期望共现；PPMI 截断负值 |
| SVD | 对加权共现矩阵作低秩近似，得到稠密向量 |
| GloVe | 加权拟合全局对数共现计数 |
| CBOW | 合并周围词的表示，预测中心词 |
| Skip-gram | 用中心词预测周围词 |
| fastText | 用字符 n-gram 特征与词特征组合词向量，帮助罕见词 / 未见词 |

$$
\mathrm{PMI}(w,c)=\log_2\frac{p(w,c)}{p(w)p(c)},
\qquad \mathrm{PPMI}(w,c)=\max(0,\mathrm{PMI}(w,c))
$$

例：共现总数 35，`tea` 行总数 14、`drink` 列总数 15，两者共现 8 次，PMI = log₂(8×35/(14×15)) ≈ 0.415 bits。它衡量相对独立假设的关联强度，不是原始频次。

SVD 的一个选择为 $$X\approx U_k\Sigma_kV_k^\top$$、$$E=U_k\Sigma_k$$。GloVe 的目标不同，不能直接视为同一个 SVD。

CBOW / Skip-gram 的窗口可包含左右两侧，**不等同于因果 next-token LM**。fastText 的重叠字符特征是组合成一个词向量；BPE 是切成一个 token 序列。

余弦相似度为 $$\cos(u,v)=u^\top v/(\lVert u\rVert\lVert v\rVert)$$（非零向量）。邻近或类比成功说明学到某些语料模式，不证明普遍语言理解能力。

### 1.3 核心：负采样与一次梯度

Word2vec 用中心词表和上下文表，点积给出匹配分数。一个正例、一个负例的损失为：

$$
\ell=-\log\sigma(w^\top c_+)-\log\sigma(-w^\top c_-),
\qquad \sigma(s)=\frac1{1+e^{-s}}
$$

负例来自噪声分布，未必是不可能出现的词对。**Sigmoid 判别正负词对，不对全词表归一化；负采样损失不能直接当 LM 的 perplexity。**

$$
\nabla_{c_+}\ell=(\sigma(w^\top c_+)-1)w
$$

例：$$w=(1,0.5)$$、$$c_+=(0.5,1)$$，正例分数为 1，$$\sigma(1)=0.7311$$；梯度为 $$(-0.2689,-0.1345)$$。SGD 减去梯度，在固定 $$w$$ 时会提高正例分数。

中心词表与上下文表在训练中都可以更新。PyTorch 用 autograd 按链式法则算梯度。稳定实现采用 `F.logsigmoid`；直接算 `log(1-sigmoid(s))` 可能因浮点舍入得到无穷损失。

### 1.4 核心：next-token 的形状、目标与 loss

这里 $$B$$ 为 batch size，$$T$$ 为预测位置数，$$V$$ 为输出词表大小，$$d$$ 为 embedding 宽度。

```python
inputs = tokens[:, :-1]       # (B, T)
targets = tokens[:, 1:]       # (B, T)，目标向左对齐一位
h = embedding(inputs)        # (B, T, d)
logits = output(h)           # (B, T, V)
loss = F.cross_entropy(
    logits.reshape(-1, V),   # (B*T, V)
    targets.reshape(-1),    # (B*T,)
)
```

例：原始 `tokens` 为 `(2,5)`，则输入 / 目标 `(2,4)`，embedding `(2,4,4)`，logits `(2,4,10)`，共 8 次预测。

- ID 与类别目标是整数，本课为 `torch.int64`；embedding 权重和结果是浮点数。输入与参数要在同一 device。
- `reshape` 可在需要时复制；`view` 要求兼容 strides。切片可能不连续；flatten 时 logits 和目标的顺序必须一致。
- $$z_j=h^\top W_{out}[j]$$，$$p_j=e^{z_j}/\sum_k e^{z_k}$$；目标损失为 $$-\log p_y$$。
- **`F.cross_entropy` 接收 raw logits，不要先做 softmax。** 内部稳定地结合 log-softmax 与 NLL。
- 全零 logits 得到严格均匀分布，loss 为 $$\ln V$$；随机初始化不一定恰好得到这个值。
- 本课 `Embedding → Linear` 的 TinyLM 只看当前输入 token，是**神经 bigram**；有 embedding 不代表能看到完整前缀。其 logits 矩阵有因子分解 $$EW_{out}^{\top}$$，但不是直接分解共现计数。

### 1.5 核心：训练、评估与梯度流向

```python
optimizer.zero_grad()        # 清除累积梯度
logits = model(inputs)      # 前向
loss = next_token_loss(logits, targets)
loss.backward()             # 计算梯度
optimizer.step()            # 更新参数
```

SGD：$$\theta\leftarrow\theta-\eta\nabla_\theta\ell$$。`backward()` 算梯度，`step()` 才更新参数；PyTorch 默认累积梯度，所以每步要按需要清零。

| 操作 | 作用 |
| --- | --- |
| `model.train()` / `model.eval()` | 切换 dropout 等模块的行为；不直接开关梯度 |
| `torch.no_grad()` | 不记录反向计算图；不等于自动调用 `eval()` |
| 评估步骤 | `eval()` 配合 `no_grad()`，并且不做优化器更新 |

TinyLM 没有 dropout，`eval()` 本身不改变其输出。小 batch 能拟合只证明训练管线可以工作；训练未覆盖的输入仍可能预测很差，两条 held-out toy pair 也不足以代表总体泛化。

**输入 / 输出不绑定：** 仅作为 lookup 使用的输入表，当前损失只向被查到的行传梯度；重复 ID 的贡献相加。全词表 softmax 的输出表则每一行都可能收到梯度。

**Weight tying：** 输入、输出模块引用同一个 Parameter 对象，梯度为 lookup 与输出两条路径的贡献之和。输入里没出现的 token，也可能通过输出路径收到梯度。

$$
\frac{\partial\ell}{\partial W_{out}[j]}=(p_j-\mathbf1[j=y])h
$$

“可能”不等于每行必然非零：零状态或贡献抵消都可产生零梯度。动量、weight decay 还可能让没有新损失梯度的行发生变化。**复制一次权重值不等于 tying；应在建立 optimizer 前绑定。**

### 1.6 核心：参数、存储与计算量

设模型实际分配 $$M$$ 行，宽度为 $$d$$，忽略输出 bias 和其余网络。

| 量 | 计算方法 |
| --- | --- |
| 一张表的参数 | $$Md$$ |
| 输入 / 输出不绑定 | $$2Md$$ 个唯一参数 |
| 输入 / 输出绑定 | $$Md$$ 个唯一参数 |
| 参数张量存储 | 参数数 × 每个数的字节数；bf16/fp16 为 2，fp32 为 4 |
| 全 fp32 Adam 的参数 + 梯度 + 两个矩张量 | 每个参数合计 16 字节 |
| Materialized logits | $$BTM$$ 个数，乘实际 dtype 的字节数 |
| 稠密输出投影的前向计算 | 约 $$2BTdM$$ FLOPs（乘、加各计一次） |

**词表条目数与分配行数可能不同。** 参数按实际 $$M$$ 计算，并要求最大合法 ID 小于 $$M$$；ID 有空洞时，条目数不能直接当表高度。

例：$$M=32{,}000$$、$$d=512$$。

- 一张表有 16,384,000 个参数；不绑定为 32,768,000，绑定为 16,384,000。
- 一张 bf16 表占 32,768,000 bytes = **31.25 MiB**；MiB 的分母是 $$2^{20}$$。
- 全 fp32 Adam 下，该一张表的参数、梯度、两个矩合计 **250 MiB**。这不是总训练显存，还要算激活、临时张量、缓冲等；混合精度方案也可能有不同状态。
- Toy projection：$$B=2,T=4,d=4,M=10$$，输出表 40 个参数、8 个预测位置，约 **640 FLOPs**。权重每个位置都复用，参数数不会随序列长度增加。

更大的词表可能缩短同一文本的 token 序列，但会扩大输入 / 输出表和 logits 的词表轴，需一起比较序列成本与词表成本。

**Tying 节省唯一参数和相关状态，但不会消除全词表 logits 或输出投影。** 检查真实显存时要看实际 dtype、grad 和初始化后的 optimizer state，不能只凭模型名字估计。

## 2. Lecture 4：从 Bigram 到神经上下文模型

### 2.1 核心：固定窗口 NPLM 为什么有用

Lecture 3 的 `Embedding → Linear` 只看最后一个 token。`red key → opens`、`blue key → closes` 的最后一个词相同，bigram 必须给出同一分布；两词窗口可以区分它们。

**固定窗口 NPLM：最近 C 个 token → 查 embedding → 按位置拼接 → 非线性隐层 → vocabulary logits。**

$$
x=[E[w_{t-C+1}];\ldots;E[w_t]],\qquad
h=\tanh(W_hx+b_h),\qquad z=W_oh+b_o
$$

拼接保留窗口内的位置顺序；非线性让网络学习特征之间的相互作用。只有连续的仿射层，可以合并为一个仿射映射。

| 量 | 形状 |
| --- | --- |
| Context IDs | `(B,C)` |
| Embedding lookup | `(B,C,d)` |
| 拼接结果 | `(B,C*d)` |
| Hidden state | `(B,H)` |
| Logits / targets | `(B,V)` / `(B,)` |

例：$$B=2,C=2,d=4,H=8,V=7$$，四个中间形状依次为 `(2,2,4)`、`(2,8)`、`(2,8)`、`(2,7)`。

`BOS red key opens EOS` 的两词窗口为：`BOS red → key`、`red key → opens`、`key opens → EOS`。窗口不得跨越独立文档边界。

### 2.2 核心：损失、训练与诊断

单个目标 $$y$$ 的交叉熵为：

$$
\ell(z,y)=-z_y+\log\sum_j e^{z_j}
$$

**`F.cross_entropy(logits, targets)` 接收 raw logits。** 减去最大 logit 不改变 softmax，却能避免直接指数运算溢出；`logsumexp` 是稳定计算。

例：logits 为 `(1000,1001,999)`，目标下标为 1，loss ≈ **0.4076 nats**。均匀预测七个词的 loss 为 $$\ln7\approx1.9459$$。

训练步骤仍是 **清梯度 → 前向与 loss → backward → optimizer.step**（见 1.5）。NPLM 每个窗口只有一个目标，因此 logits 是 `(B,V)`，targets 是 `(B,)`。

| 现象 | 首先检查 |
| --- | --- |
| `backward()` 失败 | loss 是否 `detach()`；是否关闭梯度记录 |
| Loss 不下降 | 是否 `step()`；学习率；input–target 对齐 |
| Loss / gradient 非有限 | 数值计算、logits / gradient、学习率 |
| 同一输入对应不同目标 | 模型看到的上下文是否足以区分目标 |

`detach()` 切断计算图；`item()` 用于记录数值，不应拿记录后的 Python 数作为反向传播的 loss。梯度默认累积，要按训练步骤清零。

**拟合 tiny batch 是实现检查；泛化需要独立 held-out 数据。** 应先划分文档，再提取重叠窗口，避免相近窗口泄漏到验证集。

### 2.3 重要：RNN、LSTM 与 attention 的动机

| 机制 | 如何利用上下文 | 主要限制 / 特点 |
| --- | --- | --- |
| 固定窗口 NPLM | 拼接最近 C 个 token 的向量 | 看不到窗口之外的信息 |
| RNN | $$h_t=f(h_{t-1},x_t)$$，沿前缀更新状态 | 时间步依赖前一步；远距离梯度经过多次变换 |
| LSTM | 用 cell state 和门控制记忆 | 帮助保留信息，但仍有递归依赖 |
| Attention | 对允许访问的状态进行加权组合 | 每个 query 可以选不同上下文 |

RNN 复用每一步的参数；长距离反向传播涉及 **Jacobian 的乘积**，可能消失或爆炸。`0.9⁵⁰≈0.0052`、`1.1⁵⁰≈117.4` 只是标量示意。

$$
c_t=f_t\odot c_{t-1}+i_t\odot\widetilde c_t
$$

LSTM 的 forget gate 控制保留旧记忆，input gate 控制写入，output gate 控制暴露 cell 信息。门控不保证梯度永不消失。

历史 encoder–decoder 把源序列压缩为一个固定向量，形成瓶颈；attention 保留多个源状态，为每个目标步生成不同的加权 context。**Attention 可以加入 RNN；它并不自动意味着 Transformer。**

## 3. Lecture 4：Attention 与 Causal Mask

### 3.1 核心：Q、K、V 的作用与完整计算

- **Query：** 当前位置用来匹配候选信息的向量。
- **Key：** 被 query 比较，决定权重。
- **Value：** 被加权组合，提供输出内容。

Self-attention 的 Q/K/V 来自同一个序列，但使用各自学习的投影矩阵；query 不是人写的一句问话。

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

$$
S=\frac{QK^\top}{\sqrt{d_k}},\qquad
A=\operatorname{softmax}_{\text{keys}}(S+M),\qquad O=AV
$$

| 张量 | 单头 self-attention 的形状 |
| --- | --- |
| X | `(B,T,d_model)` |
| Q / K | `(B,T,d_k)` |
| V | `(B,T,d_v)` |
| Scores / weights | `(B,T,T)` |
| O | `(B,T,d_v)` |

**行是 query，列是 key；softmax 沿最后一个 key 轴做，每个 query 行的权重和为 1。** Q/K 的宽度须一致，value 的宽度可以不同。

在独立、零均值、单位方差的坐标假设下，点积方差为 $$d_k$$；除以 $$\sqrt{d_k}$$ 控制初始分数的尺度，避免 softmax 过度饱和。这不是训练过程中必须一直成立的分布约束。

稳定的 row-wise softmax 先减去该行最大值，再指数、归一化；输出是 **value 的加权和**，不是 key 的加权和或权重本身。

### 3.2 核心：手算一次 attention

采用 Lecture 4 的三位置例子：$$q_2=(\sqrt2,0)$$、$$d_k=2$$。

| 位置 | Key | Value | Scaled score |
| --- | --- | --- | ---: |
| 1 | `(1,0)` | `(1,0)` | 1 |
| 2 | `(0,1)` | `(0,2)` | 0 |
| 3 | `(1,1)` | `(3,1)` | 1 |

不加 mask：

$$
(a_{21},a_{22},a_{23})=\frac{(e,1,e)}{2e+1}
\approx(0.4223,0.1554,0.4223)
$$

$$
o_2=0.4223(1,0)+0.1554(0,2)+0.4223(3,1)
\approx(1.6893,0.7330)
$$

加 causal mask，query 2 只能看位置 1、2：scores 变为 `(1,0,−∞)`，weights ≈ `(0.7311,0.2689,0)`，输出为 **`(0.7311,0.5379)`**。

若把未来 value 3 从 `(3,1)` 改成 `(13,11)`：masked 输出不变；unmasked 输出两个坐标都增加约 **4.2232**。权重由 Q/K 决定，输出变化来自 V。

### 3.3 核心：为什么先 mask、再 softmax

$$
M_{ij}=\begin{cases}0,&j\le i,\\-\infty,&j>i.\end{cases}
$$

**Causal mask 是含对角线的下三角。** 输入位置 t 的 token 已知，该位置预测的是下一 token，因此读取当前输入不会泄漏答案；读取未来输入才可能暴露目标。

例：输入 `red key opens`，目标 `key opens EOS`；位置 2 的 `key` 预测 `opens`，若访问输入位置 3，就直接看到了答案。

- 先对 `(1,0,1)` 做 softmax，再把未来权重清零，行和只剩约 **0.5777**。
- 先把未来 score 设为 −∞，再 softmax，会在允许位置上重新归一化，行和为 **1**。
- 每行至少保留一个 key；全为 −∞ 的行，其 softmax 未定义，可能产生 NaN。

```python
# q,k: (B,T,dk)；v: (B,T,dv)
scores = q @ k.transpose(-2, -1) / math.sqrt(dk)
allowed = torch.ones(T, T, dtype=torch.bool,
                     device=q.device).tril()  # True 表示允许
scores = scores.masked_fill(~allowed, -torch.inf)
weights = scores.softmax(dim=-1)
output = weights @ v
```

Mask 的布尔含义依接口而定；本课代码约定 `True=允许`，不能直接套用到所有 API。

### 3.4 核心：正确性不能只看 loss 曲线

| 检查 | 暴露的问题 / 预期结果 |
| --- | --- |
| Batched 计算与显式循环比较输出 | 检查转置、分数与加权计算 |
| 比较 Q/K/V 梯度；有限差分 | 前向看似正确，不代表反向实现正确 |
| 检查 row sum 与 reference 输出 | Softmax 轴错误或归一化后清零 |
| 扰动未来输入，比较较早输出 | 发现 reversed mask / 缺失 mask；前缀应不变 |
| 前缀 loss 对未来输入状态的梯度 | 应为零；提供因果路径证据 |
| 每个 query 是否有可用 key | 防止全遮挡行产生 NaN |

小型 float64 张量便于观察数值误差，比较时须声明容差。改动输入位置 3 及以后，位置 1–2 的输出应不变；位置 3 及以后则可能改变。

**位置梯度与共享参数梯度不要混淆：** 前缀 loss 对未来输入状态的梯度为零，不代表对所有“未来 token 对应的 embedding 行”的梯度都为零；同一个 ID 可能在较早位置也被使用，tying 还有输出路径。

### 3.5 重要：解释限制、位置与成本

Attention weight 大，只表示此 head 中该 value 的系数较大。贡献还取决于 value 本身和后续计算，**热力图不能单独解释最终决策**。

对固定 query，把允许的 **K/V 对一起置换**，加权和不变；点积分数本身没有明确的相对距离信息。Causal mask 限制可见性，位置表示进一步提供位置信息。本范围只需理解这个动机。

单头 materialized fp32 score 矩阵有 $$BT^2$$ 个数，占：

$$
4BT^2\ \text{bytes}
$$

B=1 时，T=512 / 1024 / 2048 分别为 **1 / 4 / 16 MiB**。T 翻倍，单张矩阵存储增至 4 倍；这不是总训练显存，实际实现也不一定显式保存完整矩阵。

在语言模型中，**embedding → causal attention → vocabulary readout → shifted-target loss**，上下文计算改变了，next-token 训练目标不变。

## 4. 最后自查

1. 能否从 ID、one-hot、lookup 一直追踪到 logits 和 scalar loss 的形状、dtype？
2. 能否区分静态 / 上下文 / 检索表示、CBOW / Skip-gram、负采样 / vocabulary softmax？
3. 能否计算一个负采样梯度，并说明 `backward()`、`step()`、`eval()`、`no_grad()` 的作用？
4. 能否判断 tying 前后的梯度路径，数唯一参数、Adam 状态、logits 存储和 projection FLOPs？
5. 能否构造两词窗口、解释非线性作用，说明 bigram / NPLM / RNN / LSTM 的上下文限制？
6. 能否手算 scaled scores、softmax weights、weighted values 和 mask 前后的结果？
7. 能否解释对角线为何允许、softmax 为何沿 key 轴，并检查因果性与反向梯度？
8. 能否计算 attention score 存储，区分拟合、泛化和可由实验支持的结论？

Slides：[Lecture 3](../../slides/lecture-03/slides.md) · [Lecture 4](../../slides/lecture-04/slides.md)
