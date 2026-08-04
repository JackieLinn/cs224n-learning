# CS224N Lecture 08：Transformers

> 本讲主题：**Transformers**  
> 本笔记以 CS224N Spring 2024 Lecture 08 课件为主要依据，并合并了本次对话中关于 Self-Attention、矩阵化计算、多头注意力、LayerNorm、Mask、Cross-Attention 和多层 Encoder–Decoder 的追问与澄清。  
> 课件之外、为了帮助理解而补充的内容会明确标注为“补充知识”。

---

## 1. 本讲从 Lecture 07 的哪个问题出发

Lecture 07 学习的是带 Attention 的 RNN/LSTM Seq2Seq：

```text
Encoder RNN / LSTM
        ↓
产生所有 Encoder 隐藏状态
        ↓
Decoder 当前隐藏状态作为 Query
        ↓
Attention 从 Encoder 状态中读取信息
        ↓
Decoder 继续生成目标词
```

Attention 缓解了基础 Seq2Seq 必须把整个源句压缩进一个固定长度向量的问题。

但是，这个模型内部仍然存在 RNN 或 LSTM：

```text
Encoder 仍然逐词更新状态
Decoder 仍然逐词更新状态
Attention 只是帮助 Decoder 读取 Encoder
```

Lecture 08 继续追问：

> 既然 Attention 可以让一个位置直接读取其他位置的信息，我们是否还需要让 RNN 沿着序列一步一步传递状态？

Transformer 的答案是：

> 可以去掉循环结构，让序列中的每个位置直接通过 Self-Attention 与其他位置交换信息。

不过课件也立即给出提醒：

> Attention 并不是全部。完整 Transformer 还需要前馈网络、残差连接、LayerNorm、位置表示、Mask 和多头结构。

---

# 第一部分：为什么从 RNN 转向 Transformer

## 2. Transformer 设计时的三个目标

课件总结了 Transformer 架构的三个设计目标：

1. 不增加，最好降低每层的计算复杂度；
2. 缩短任意两个词之间的信息传播路径；
3. 尽可能增加可以并行执行的计算。

这三个目标分别针对 RNN 的计算成本、长距离依赖和串行计算问题。

---

## 3. RNN 中远距离词语的交互路径很长

考虑句子：

```text
The chef who worked at the restaurant finally ate.
```

其中 `chef` 和 `ate` 在语义上直接相关，但在线性位置上相隔很远。

RNN 必须沿着序列依次传递信息：

```text
chef → 中间隐藏状态 → 中间隐藏状态 → …… → ate
```

先定义：

- $T$：序列长度；
- $h_t$：RNN 在第 $t$ 个时间步的隐藏状态。

RNN 的状态更新为：

```math
h_t=f(x_t,h_{t-1})
```

其中：

- $x_t$：第 $t$ 个输入词的表示；
- $h_{t-1}$：上一个时间步的隐藏状态；
- $f$：RNN、LSTM 或 GRU 的状态更新函数。

距离较远的两个位置，可能需要经过：

```math
O(T)
```

个连续状态才能交互。

这会带来两个问题：

- 信息在传播过程中可能逐渐丢失；
- 梯度需要经过很长路径，长距离依赖更难学习。

Self-Attention 允许任意两个位置在同一层中直接建立联系，因此一层内的最大交互路径长度可以看作：

```math
O(1)
```

这里并不是说整个 Transformer 只需要一次计算，而是说：

> 在同一个 Self-Attention 层中，一个位置可以直接读取任何另一个位置，不必沿序列逐词传递。

---

## 4. RNN 的计算难以并行

RNN 中：

```math
h_t
```

依赖：

```math
h_{t-1}
```

所以必须按照下面的顺序计算：

```text
先计算 h₁
    ↓
再计算 h₂
    ↓
再计算 h₃
    ↓
……
```

在：

```math
h_{t-1}
```

还没有得到时，无法完整计算：

```math
h_t
```

因此，长度为：

```math
T
```

的序列包含：

```math
O(T)
```

个无法并行的顺序步骤。

Self-Attention 不依赖前一个隐藏状态。所有位置的 Query、Key 和 Value 可以通过矩阵乘法一起计算，因此训练时更适合 GPU 和 TPU 的并行硬件。

---

## 5. 每层计算复杂度的比较

先定义：

- $T$：序列长度；
- $d$：隐藏表示维度。

一个简化的复杂度比较是：

### RNN 层

```math
O(Td^2)
```

### Self-Attention 的全位置交互部分

```math
O(T^2d)
```

因此：

- 当：

```math
T\ll d
```

时，Self-Attention 的全位置交互成本可能低于 RNN 的循环变换成本；

- 当序列非常长时：

```math
T^2
```

会成为 Self-Attention 的主要问题。

还要注意，完整 Transformer 层除了 Attention，还有前馈网络，其成本通常也包含：

```math
O(Td^2)
```

所以 Transformer 的优势不只是某个公式的运算次数，更重要的是：

- 大量计算可以并行；
- 远距离位置之间的交互路径更短；
- 架构容易扩大到更大的模型和数据。

---

## 6. Transformer 的影响

课件首先展示了 Transformer 在多个领域产生的影响：

- 原始 Transformer 在机器翻译中取得了更好的 BLEU 分数，并提高训练效率；
- Transformer 后来成为大量 NLP 模型的基础；
- 大语言模型主要建立在 Transformer 上；
- Transformer 也被用于图像、蛋白质结构等任务；
- 随着模型规模、训练数据和计算资源同时扩大，语言模型性能呈现较平滑的 Scaling Law。

这一部分的核心不是记具体排行榜，而是理解：

> Transformer 的并行性、长距离交互能力和可扩展性，使它成为大规模预训练模型的基础架构。

---

# 第二部分：从普通 Attention 到 Self-Attention

## 7. Lecture 07 的 Attention

Lecture 07 的机器翻译 Attention 中：

```text
Query：来自 Decoder
Keys：来自 Encoder
Values：来自 Encoder
```

Decoder 用当前状态询问：

> 为了生成当前目标词，我应该从源句的哪些位置读取信息？

---

## 8. Self-Attention 的变化

Self-Attention 中，Query、Key 和 Value 都来自同一个序列。

例如输入：

```text
The chef cooked the food
```

对单词 `cooked` 来说：

```text
cooked 的 Query
      ↓
与 The、chef、cooked、the、food 的 Key 分别匹配
      ↓
得到对所有位置的注意力权重
      ↓
按照权重汇总所有位置的 Value
      ↓
得到 cooked 的新表示
```

因此：

> Self-Attention 是同一个序列内部的位置之间互相读取信息。

在 Encoder 中，它是源语言序列内部的 Self-Attention。

在 Decoder 中，它是目标语言序列内部的 Self-Attention；由于生成任务不能查看未来目标词，因此 Decoder 使用 Masked Self-Attention。

---

## 9. Query、Key 和 Value 的直觉

课件把 Attention 类比成一个“模糊查表系统”。

普通查表是：

```text
一个 Query
    ↓
精确找到一个 Key
    ↓
返回对应的 Value
```

Attention 则是：

```text
一个 Query
    ↓
分别与所有 Key 计算匹配程度
    ↓
根据匹配程度混合所有 Value
```

三者可以理解为：

- Query：我现在想寻找什么信息？
- Key：我拥有什么特征，可以让别人判断我是否相关？
- Value：如果别人关注我，我真正提供什么内容？

同一个词要产生不同的 Key 和 Value，是因为：

> “判断这个词是否相关的信息”和“这个词实际传递出去的信息”不一定相同。

---

# 第三部分：单头 Self-Attention 的计算

## 10. 本笔记采用的矩阵记号

为了与课件的矩阵形式一致，本笔记把每个 token 表示成一个行向量。

先定义：

- $T$：序列长度；
- $d$：模型输入和输出的表示维度；
- $d_k$：Query 和 Key 的维度；
- $d_v$：Value 的维度；
- $x_i\in\mathbb R^{1\times d}$：第 $i$ 个 token 的输入行向量；
- $X\in\mathbb R^{T\times d}$：把所有 token 表示按行堆叠成的输入矩阵；
- $W^Q\in\mathbb R^{d\times d_k}$：Query 投影矩阵；
- $W^K\in\mathbb R^{d\times d_k}$：Key 投影矩阵；
- $W^V\in\mathbb R^{d\times d_v}$：Value 投影矩阵。

---

## 11. 第一步：计算 Query、Key 和 Value

对于第 $i$ 个 token：

```math
q_i=x_iW^Q
```

```math
k_i=x_iW^K
```

```math
v_i=x_iW^V
```

其中：

- $q_i\in\mathbb R^{1\times d_k}$：第 $i$ 个位置的 Query；
- $k_i\in\mathbb R^{1\times d_k}$：第 $i$ 个位置的 Key；
- $v_i\in\mathbb R^{1\times d_v}$：第 $i$ 个位置的 Value。

投影矩阵：

```math
W^Q,\quad W^K,\quad W^V
```

都是通过训练学习的参数。

矩阵化后：

```math
Q=XW^Q
```

```math
K=XW^K
```

```math
V=XW^V
```

形状分别为：

```math
Q\in\mathbb R^{T\times d_k}
```

```math
K\in\mathbb R^{T\times d_k}
```

```math
V\in\mathbb R^{T\times d_v}
```

---

## 12. 第二步：计算所有 Query–Key 匹配分数

第 $i$ 个位置的 Query 与第 $j$ 个位置的 Key 的点积为：

```math
e_{ij}=q_ik_j^\top
```

其中：

- $i$：当前正在更新的 Query 位置；
- $j$：当前被查询的 Key 和 Value 位置；
- $e_{ij}$：位置 $i$ 对位置 $j$ 的原始注意力分数。

所有位置之间的分数可以通过一次矩阵乘法得到：

```math
E=QK^\top
```

形状为：

```math
E\in\mathbb R^{T\times T}
```

矩阵中：

```math
E_{ij}=e_{ij}
```

所以一个长度为：

```math
T
```

的序列会形成：

```math
T\times T
```

个位置对的匹配分数。

---

## 13. 第三步：对每一行使用 Softmax

对固定的 Query 位置：

```math
i
```

需要在全部 Key 位置之间分配权重。

先定义：

- $\alpha_{ij}$：位置 $i$ 对位置 $j$ 分配的注意力权重；
- $m$：遍历全部 Key 位置的求和下标。

权重为：

```math
\alpha_{ij}
=
\frac{\exp(e_{ij})}
{\sum_{m=1}^{T}\exp(e_{im})}
```

因此，对固定的：

```math
i
```

有：

```math
\sum_{j=1}^{T}\alpha_{ij}=1
```

需要区分：

- 原始分数：

```math
e_{ij}
```

可以是任意实数，不需要加和为：

```math
1
```

- 经过 Softmax 得到的权重：

```math
\alpha_{ij}
```

才会非负并且逐行加和为：

```math
1
```

将所有权重写成矩阵：

```math
A=\mathrm{softmax}(E)
```

其中 Softmax 是对矩阵的每一行分别计算。

---

## 14. 第四步：对 Values 加权求和

位置：

```math
i
```

的新表示为：

```math
o_i
=
\sum_{j=1}^{T}\alpha_{ij}v_j
```

其中：

- $v_j$：位置 $j$ 提供的信息；
- $\alpha_{ij}$：位置 $i$ 给位置 $j$ 分配的读取权重；
- $o_i$：位置 $i$ 的 Self-Attention 输出。

矩阵形式为：

```math
O=AV
```

其中：

```math
O\in\mathbb R^{T\times d_v}
```

因此，基础 Self-Attention 可以写成：

```math
\mathrm{Attention}(Q,K,V)
=
\mathrm{softmax}(QK^\top)V
```

完整流程是：

```text
X
↓
分别投影为 Q、K、V
↓
QKᵀ 一次得到全部位置对的分数
↓
每一行做 Softmax
↓
与 V 相乘
↓
同时得到所有位置的新表示
```

---

## 15. 课件中的记号与常见记号的区别

课件的 Sequence-Stacked 公式写成类似：

```math
XQ,\quad XK,\quad XV
```

并给出：

```math
\mathrm{softmax}\left(XQ(XK)^\top\right)XV
```

课件这里的：

```math
Q,\quad K,\quad V
```

表示三组投影参数矩阵。

很多现代教材则把投影后的矩阵直接命名为：

```math
Q=XW^Q
```

```math
K=XW^K
```

```math
V=XW^V
```

两种记号表达的是同一个计算过程。阅读公式时要先确认字母代表“投影参数”还是“投影后的结果”。

---

# 第四部分：Scaled Dot-Product Attention

## 16. 为什么点积需要缩放

当 Query 和 Key 的维度较大时，它们的点积绝对值容易变大。

先定义：

- $q,k\in\mathbb R^{1\times d_k}$：一个 Query 和一个 Key；
- $q_r,k_r$：二者的第 $r$ 个元素。

点积为：

```math
qk^\top
=
\sum_{r=1}^{d_k}q_rk_r
```

如果各维元素具有相近的方差，那么求和项越多，点积的方差通常越大。

点积数值过大时，Softmax 容易变得非常尖锐：

```text
一个位置的权重接近 1
其他位置的权重接近 0
```

Softmax 进入饱和区域后，梯度可能变得很小，使训练更困难。

---

## 17. 缩放后的公式

因此，将点积分数除以：

```math
\sqrt{d_k}
```

得到：

```math
\mathrm{Attention}(Q,K,V)
=
\mathrm{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
```

这叫：

```math
\text{Scaled Dot-Product Attention}
```

除以：

```math
\sqrt{d_k}
```

的作用是控制点积分数的尺度，使其不会仅仅因为向量维度增加而变得过大。

在多头注意力中，如果总模型维度为：

```math
d
```

头数为：

```math
H
```

每个头的维度通常为：

```math
d_k=\frac{d}{H}
```

所以课件中写的：

```math
\sqrt{\frac{d}{H}}
```

与常见公式中的：

```math
\sqrt{d_k}
```

是同一个量。

---

# 第五部分：为什么 Attention 并不是全部

## 18. Self-Attention 作为网络模块的三个障碍

课件把 Self-Attention 作为深度网络基本模块时的三个问题总结为：

### 问题一：没有内置的顺序概念

解决方法：

```text
加入位置表示
```

### 问题二：主要是在对 Value 做加权组合，缺少逐位置的深层非线性变换

解决方法：

```text
对每个位置应用同一个 Feed-Forward Network
```

### 问题三：生成序列时可能查看未来答案

解决方法：

```text
使用因果 Mask，将未来位置的注意力权重变为 0
```

除此之外，为了堆叠深层网络，还需要：

- 残差连接；
- Layer Normalization；
- Scaled Dot-Product Attention。

---

# 第六部分：Feed-Forward Network

## 19. 为什么 Self-Attention 后还需要 FFN

Self-Attention 的输出是 Values 的加权组合：

```math
o_i
=
\sum_{j=1}^{T}\alpha_{ij}v_j
```

课件强调，单纯堆叠这种“重新加权平均”的操作，不足以提供深层网络所需的表达能力，因此每个 Attention 子层后面会加入前馈神经网络。

需要做一个细微区分：

> Attention 中的 Softmax 本身是非线性的；课件所说的“缺少非线性”，主要是指缺少像 ReLU 或 GELU 这种对每个位置进行特征变换的逐位置非线性网络。

---

## 20. Position-wise FFN

先定义：

- $x_i\in\mathbb R^{1\times d}$：某个位置的输入表示；
- $d_{\mathrm{ff}}$：前馈网络中间层维度；
- $W_1\in\mathbb R^{d\times d_{\mathrm{ff}}}$：第一层权重矩阵；
- $b_1\in\mathbb R^{1\times d_{\mathrm{ff}}}$：第一层偏置；
- $W_2\in\mathbb R^{d_{\mathrm{ff}}\times d}$：第二层权重矩阵；
- $b_2\in\mathbb R^{1\times d}$：第二层偏置。

一个常见写法是：

```math
\mathrm{FFN}(x_i)
=
\mathrm{ReLU}(x_iW_1+b_1)W_2+b_2
```

它具有以下特点：

- 每个 token 分别计算；
- 同一层中的所有 token 共用同一套 FFN 参数；
- 不同 Transformer 层通常有各自的 FFN 参数；
- 所有位置可以并行计算。

可以记成：

> Attention 负责位置之间的信息交流；FFN 负责一个位置内部的特征加工。

---

# 第七部分：残差连接与深层训练

## 21. 残差连接

先定义：

- $x$：某个子层的输入；
- $F(x)$：Self-Attention、Cross-Attention 或 FFN 的输出；
- $y$：加入残差后的表示。

残差连接为：

```math
y=x+F(x)
```

它允许原始输入绕过子层，直接传到更高层。

其直觉是：

> 网络不必每层都彻底重写输入，而是在保留旧信息的基础上学习增量修改。

残差连接可以：

- 防止深层网络轻易丢失重要信息；
- 为梯度提供更直接的传播路径；
- 让深层模型更容易训练。

---

# 第八部分：LayerNorm 与 BatchNorm

## 22. Layer Normalization 做什么

先定义：

- $x\in\mathbb R^d$：一个 token 的隐藏向量；
- $x_r$：向量的第 $r$ 个元素；
- $d$：隐藏维度；
- $\mu$：该 token 隐藏向量的均值；
- $\sigma^2$：该 token 隐藏向量的方差；
- $\epsilon$：防止分母为零的小常数。

均值为：

```math
\mu
=
\frac{1}{d}
\sum_{r=1}^{d}x_r
```

方差为：

```math
\sigma^2
=
\frac{1}{d}
\sum_{r=1}^{d}(x_r-\mu)^2
```

归一化为：

```math
\widehat{x}_r
=
\frac{x_r-\mu}
{\sqrt{\sigma^2+\epsilon}}
```

实际 LayerNorm 通常还包含可学习的缩放和平移：

```math
y_r
=
\gamma_r\widehat{x}_r+\beta_r
```

其中：

- $\gamma_r$：可学习缩放参数；
- $\beta_r$：可学习偏移参数。

LayerNorm 的统计范围通常是：

```text
一个样本
  ↓
一个 token
  ↓
这个 token 的所有隐藏维度
```

因此：

> 一个 token 的 LayerNorm 结果不依赖同一 batch 中其他样本的数值。

---

## 23. BatchNorm 与 LayerNorm 的区别

假设一批序列表示的形状为：

```math
B\times T\times d
```

其中：

- $B$：batch 大小；
- $T$：序列长度；
- $d$：隐藏维度。

### BatchNorm

典型的 BatchNorm 会针对一个特征，跨 batch 中的多个样本计算统计量。

因此：

- 一个样本的结果会受同一 batch 中其他样本影响；
- batch 大小和样本组成会影响统计量；
- 训练时使用当前 batch 的统计量；
- 推理时通常使用训练阶段积累的移动统计量。

### LayerNorm

LayerNorm 对每个 token 自己的隐藏维度计算统计量。

因此：

- 不依赖其他样本；
- batch 大小改变时计算方式不变；
- 训练和推理使用同一种归一化方式；
- 更适合变长文本、小 batch 和自回归生成。

对比可以记成：

| 比较方面 | BatchNorm | LayerNorm |
|---|---|---|
| 主要统计范围 | 同一特征跨多个样本 | 一个 token 的全部隐藏维度 |
| 是否依赖其他样本 | 是 | 否 |
| 是否明显依赖 batch 大小 | 是 | 否 |
| 训练与推理统计方式 | 通常不同 | 相同 |
| Transformer 中的常见选择 | 较少使用 | 标准组件 |

需要特别注意：

> LayerNorm 通常不是把一句话中所有 token 一起归一化，而是对每个 token 的隐藏向量分别归一化。

---

## 24. Add & Norm

原始 Transformer 课件中的 Add & Norm 表示：

1. Add：加入残差连接；
2. Norm：进行 LayerNorm。

原始 Transformer 采用：

```math
\mathrm{LayerNorm}
\left(
x+\mathrm{Sublayer}(x)
\right)
```

这种结构通常称为：

```math
\text{Post-LN}
```

### 补充知识：Pre-LN

很多后来的 Transformer 使用：

```math
x+
\mathrm{Sublayer}
\left(
\mathrm{LayerNorm}(x)
\right)
```

这种结构称为：

```math
\text{Pre-LN}
```

Lecture 08 课件展示的是原始 Transformer 的 Post-LN。Pre-LN 是为了帮助理解现代实现而补充的内容。

---

# 第九部分：位置表示

## 25. Self-Attention 为什么不知道顺序

如果没有额外位置信息，Self-Attention 的计算只依赖 token 表示以及 Query–Key 匹配。

例如：

```text
Man eats small dinosaur.
```

和：

```text
Small dinosaur eats man.
```

包含相同词语，但语义完全不同。

去掉 RNN 后，模型不再天然按顺序处理 token，所以必须显式注入位置信息。

---

## 26. 把位置向量加入输入

位置向量不是从词本身计算出来的，而是根据 token 所在的位置单独生成的。

原始 Transformer 使用固定的正弦、余弦函数。设：

- $i$：token 的位置；
- $d$：模型维度；
- $r$：维度对的编号。

则：

```math
p_{i,2r}
=
\sin
\left(
\frac{i}{10000^{2r/d}}
\right)
```

```math
p_{i,2r+1}
=
\cos
\left(
\frac{i}{10000^{2r/d}}
\right)
```

不同维度使用不同频率，因此每个位置都会得到不同的向量。

另一种常见方法是把每个位置对应的向量直接设为可训练参数，让模型在训练过程中自己学出合适的位置表示。

无论采用哪种方法，位置向量都与词嵌入维度相同。先定义：

- $e_i\in\mathbb R^d$：第 $i$ 个 token 的词嵌入；
- $p_i\in\mathbb R^d$：第 $i$ 个位置的位置向量；
- $x_i^{(0)}\in\mathbb R^d$：送入第一层 Transformer 的输入表示。

之后通过：

```math
x_i^{(0)}
=
e_i+p_i
```

将“词是什么”和“位于哪里”合并起来。

这样每个输入同时包含：

```text
词是什么
+
它位于什么位置
```

位置表示通常在进入第一层 Transformer 时加入。

---

## 27. 原始正弦位置编码

先定义：

- $i$：序列中的位置；
- $d$：模型维度；
- $r$：正弦与余弦维度对的编号；
- $p_{i,2r}$：位置 $i$ 在偶数维度上的值；
- $p_{i,2r+1}$：位置 $i$ 在奇数维度上的值。

原始 Transformer 使用：

```math
p_{i,2r}
=
\sin
\left(
\frac{i}{10000^{2r/d}}
\right)
```

```math
p_{i,2r+1}
=
\cos
\left(
\frac{i}{10000^{2r/d}}
\right)
```

不同维度使用不同周期的正弦和余弦，使每个位置获得独特的向量模式。

课件给出的优点直觉包括：

- 周期性可能比单纯记住绝对编号更灵活；
- 理论上可能帮助处理比训练序列更长的位置。

课件同时指出：

- 它不是可学习参数；
- 实际长度外推并没有最初设想得那么理想。

---

## 28. 相对位置表示

课件还介绍了相对位置的核心思想：

> 在很多语言关系中，“两个词相隔多远、谁在谁前面”可能比“某个词是整句第几个词”更重要。

例如：

```text
cat 位于 eat 前一个位置
```

可能比：

```text
cat 是整句第 2 个词
```

更直接地描述语言关系。

Lecture 08 还简要提到：

- 相对位置 Attention；
- 基于依存句法的位置表示；
- Rotary Embeddings。

这些方法在本讲中没有详细推导，只作为位置表示仍可继续改进的方向。

---

# 第十部分：Multi-Head Attention

## 29. 为什么需要多个注意力头

一个 Attention 头只有一套 Query、Key 和 Value 投影，因此只能在一个表示空间中读取信息。

但同一个 token 可能同时需要关注：

- 主语；
- 宾语；
- 修饰语；
- 指代对象；
- 局部搭配；
- 远距离语义关系。

因此 Transformer 并行计算多个 Attention 头，让不同头可以在不同表示子空间中寻找不同关系。

不能简单规定：

```text
第 1 个头一定学主语
第 2 个头一定学宾语
```

每个头的实际功能由训练过程自动形成。

---

## 30. 每个头的计算

先定义：

- $H$：注意力头数量；
- $\ell$：第 $\ell$ 个头；
- $d$：模型总维度；
- $d_k$：每个头的 Query 和 Key 维度；
- $d_v$：每个头的 Value 维度；
- $W_\ell^Q\in\mathbb R^{d\times d_k}$：第 $\ell$ 个头的 Query 投影；
- $W_\ell^K\in\mathbb R^{d\times d_k}$：第 $\ell$ 个头的 Key 投影；
- $W_\ell^V\in\mathbb R^{d\times d_v}$：第 $\ell$ 个头的 Value 投影。

第 $\ell$ 个头计算：

```math
Q_\ell=XW_\ell^Q
```

```math
K_\ell=XW_\ell^K
```

```math
V_\ell=XW_\ell^V
```

然后：

```math
\mathrm{head}_\ell
=
\mathrm{softmax}
\left(
\frac{Q_\ell K_\ell^\top}{\sqrt{d_k}}
\right)
V_\ell
```

---

## 31. 合并所有头

先定义：

- $W^O$：多头输出投影矩阵；
- $\mathrm{Concat}$：沿特征维度拼接。

所有头先拼接：

```math
H_{\mathrm{cat}}
=
\mathrm{Concat}
\left(
\mathrm{head}_1,
\ldots,
\mathrm{head}_H
\right)
```

再进行输出投影：

```math
\mathrm{MultiHead}(X)
=
H_{\mathrm{cat}}W^O
```

原始 Transformer 通常设置：

```math
d_k=d_v=\frac{d}{H}
```

因此：

```math
H\times\frac{d}{H}=d
```

所有头拼接后，总维度重新回到模型维度：

```math
d
```

---

## 32. 为什么多个头不会简单产生 $H$ 倍成本

虽然有：

```math
H
```

个头，但每个头通常只使用：

```math
\frac{d}{H}
```

维。

实现时可以先一次性计算：

```math
XW^Q\in\mathbb R^{T\times d}
```

然后 reshape 为：

```math
T\times H\times\frac{d}{H}
```

再调整维度顺序，使所有头像一个额外的 batch 维度一样并行计算。

因此：

- 总特征维度仍是：

```math
d
```

- 不会变成：

```math
Hd
```

- 多头计算可以通过批量矩阵运算高效并行；
- 其总成本通常与相同总维度的单头 Attention 处于相同数量级。

但“高效”不等于没有成本。每个头仍然需要形成位置之间的分数矩阵，标准 Self-Attention 仍保留：

```math
O(T^2)
```

的序列长度成本。

---

# 第十一部分：Transformer Encoder

## 33. 一个 Encoder Block 的结构

原始 Transformer 的一个 Encoder block 包含两个主要子层：

```text
输入表示
   ↓
Multi-Head Self-Attention
   ↓
Residual + LayerNorm
   ↓
Position-wise FFN
   ↓
Residual + LayerNorm
```

用抽象函数表示：

### Self-Attention 子层

```math
Z
=
\mathrm{LayerNorm}
\left(
X+\mathrm{MultiHeadSelfAttention}(X)
\right)
```

### FFN 子层

```math
Y
=
\mathrm{LayerNorm}
\left(
Z+\mathrm{FFN}(Z)
\right)
```

原始 Transformer 把 Encoder block 重复：

```math
6
```

次。

这个层数是原始论文的具体配置，不是 Transformer 的定义要求。

---

## 34. Encoder Self-Attention 是否需要因果 Mask

Encoder 在机器翻译中接收完整源语言句子。

因此，每个源语言位置都可以查看全部源语言位置：

```text
Query：来自源语言
Key：来自源语言
Value：来自源语言
```

通常不需要因果 Mask，因为源句不是等待模型预测的答案，而是已经完整给出的输入条件。

但是，批量训练中仍可能需要：

```math
\text{padding mask}
```

用来屏蔽为了补齐长度而加入的：

```text
<PAD>
```

位置。

---

# 第十二部分：Transformer Decoder

## 35. 一个 Decoder Block 的结构

原始 Transformer 的一个 Decoder block 包含三个主要子层：

```text
目标序列表示
      ↓
Masked Multi-Head Self-Attention
      ↓
Residual + LayerNorm
      ↓
Multi-Head Cross-Attention
      ↓
Residual + LayerNorm
      ↓
Position-wise FFN
      ↓
Residual + LayerNorm
```

这三个子层分别负责：

1. 整理已经生成的目标语言前缀；
2. 根据当前目标端需要读取完整源语言；
3. 对合并后的每个位置表示进行非线性加工。

---

# 第十三部分：为什么 Decoder 第一次要 Mask

## 36. Decoder Self-Attention 不能查看未来目标词

机器翻译 Decoder 学习的条件概率是：

```math
P(y_t\mid y_1,\ldots,y_{t-1},x)
```

其中：

- $x$：完整源语言句子；
- $y_t$：当前要预测的目标词；
- $y_1,\ldots,y_{t-1}$：之前已经出现的目标词。

预测：

```math
y_t
```

时，模型不能提前看到：

```math
y_{t+1},y_{t+2},\ldots
```

否则模型可以直接利用正确答案，而没有真正学会自回归生成。

---

## 37. 因果 Mask 的公式

先定义：

- $i$：当前 Query 位置；
- $j$：被读取的 Key 位置；
- $M_{ij}$：因果 Mask。

一种常见写法是：

```math
M_{ij}
=
\begin{cases}
0,&j\le i\\
-\infty,&j>i
\end{cases}
```

Masked Attention 为：

```math
A
=
\mathrm{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}+M
\right)
```

因为：

```math
\exp(-\infty)=0
```

未来位置经过 Softmax 后的权重为：

```math
0
```

课件图中采用目标输出右移后的编号方式，将可见范围写成：

```math
j<i
```

两种写法的核心完全相同：

> 当前目标位置只能读取已经提供的目标前缀，不能读取需要预测的未来答案。

实际实现通常不是在 Softmax 后随意把权重改成零，而是：

```text
先把未来位置的原始分数设置为负无穷
             ↓
再做 Softmax
             ↓
未来位置的权重自然变成 0
```

---

## 38. Outputs shifted right

假设正确目标句是：

```text
The chef ate
```

Decoder 训练输入为：

```text
<START> The chef
```

预测目标为：

```text
The chef ate
```

也就是：

```text
输入 <START> → 预测 The
输入 The     → 预测 chef
输入 chef    → 预测 ate
```

训练时可以一次性把所有位置放进矩阵并行计算，但因果 Mask 会保证每个位置只使用允许看到的目标前缀。

推理时，下一个词还没有产生，所以模型通常仍然需要逐词生成。

---

# 第十四部分：为什么 Cross-Attention 不用因果 Mask

## 39. Cross-Attention 读取的是完整源语言

Cross-Attention 中：

```text
Query：来自 Decoder
Keys：来自 Encoder
Values：来自 Encoder
```

在翻译开始之前，完整源语言句子已经给出。

因此，Decoder 生成任何目标词时，都可以查看源语言的所有位置。

这和“偷看未来目标词”不同：

> Decoder 可以查看完整题目，但不能查看尚未生成的正确答案。

所以 Cross-Attention 不需要目标端的 causal mask。

---

## 40. Cross-Attention 仍可能使用 Padding Mask

更精确地说：

### Decoder Masked Self-Attention

可能同时需要：

- causal mask：屏蔽未来目标词；
- target padding mask：屏蔽目标端填充位置。

### Cross-Attention

不需要 causal mask，但可能需要：

- source padding mask：屏蔽源语言中的填充位置。

因此：

> Cross-Attention 不需要防止查看源句后面的真实词，但不能让模型关注没有实际意义的 PAD token。

---

## 41. Cross-Attention 为什么不会间接包含未来答案

进入 Cross-Attention 的 Decoder 表示，已经先经过 Masked Self-Attention。

流程是：

```text
目标端输入
   ↓
Masked Self-Attention
只包含当前允许看到的目标前缀
   ↓
得到 Decoder Query
   ↓
Cross-Attention
读取完整源语言
```

所以 Query 本身没有未来目标词的信息。

Cross-Attention 虽然可以查看完整源句，却不会因此获得未来目标答案。

---

# 第十五部分：Cross-Attention 的公式

## 42. Query 来自 Decoder，Key 和 Value 来自 Encoder

先定义：

- $S$：源语言序列长度；
- $T$：目标语言序列长度；
- $d$：模型维度；
- $H_{\mathrm{enc}}\in\mathbb R^{S\times d}$：Encoder 最终输出；
- $Z_{\mathrm{dec}}\in\mathbb R^{T\times d}$：Decoder 进入 Cross-Attention 前的表示；
- $W^Q\in\mathbb R^{d\times d_k}$：Cross-Attention 的 Query 投影；
- $W^K\in\mathbb R^{d\times d_k}$：Cross-Attention 的 Key 投影；
- $W^V\in\mathbb R^{d\times d_v}$：Cross-Attention 的 Value 投影。

计算为：

```math
Q=Z_{\mathrm{dec}}W^Q
```

```math
K=H_{\mathrm{enc}}W^K
```

```math
V=H_{\mathrm{enc}}W^V
```

然后：

```math
\mathrm{CrossAttention}
=
\mathrm{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
```

其直觉是：

```text
Decoder：
我现在需要查找什么源语言信息？
        ↓ Query

Encoder：
这是源句中可供匹配和读取的信息
        ↓ Keys 和 Values
```

这正是 Lecture 07 中 Decoder-to-Encoder Attention 的矩阵化、多头版本。

---

# 第十六部分：多层 Encoder 和 Decoder 怎样连接

## 43. Encoder 有多层时使用哪一层输出

假设 Encoder 有：

```math
L
```

层，其输出依次为：

```math
H_{\mathrm{enc}}^{(1)},
H_{\mathrm{enc}}^{(2)},
\ldots,
H_{\mathrm{enc}}^{(L)}
```

在 Lecture 08 介绍的标准原始 Transformer 中，Cross-Attention 通常使用 Encoder 最后一层输出：

```math
H_{\mathrm{enc}}
=
H_{\mathrm{enc}}^{(L)}
```

也就是说，标准结构不是：

```text
Decoder 第 1 层只读取 Encoder 第 1 层
Decoder 第 2 层只读取 Encoder 第 2 层
```

而是：

```text
所有 Decoder block
        ↓
都读取 Encoder 最后一层输出
```

Encoder 最后一层被视为经过所有 Encoder block 加工后的完整源语言表示。

---

## 44. 每个 Decoder Block 都有 Cross-Attention 吗

是。

假设 Decoder 有：

```math
M
```

个 block，那么原始 Encoder–Decoder Transformer 中，每个 Decoder block 都包含自己的 Cross-Attention 子层。

可以画成：

```text
Encoder 最后一层输出
     ├────→ Decoder Block 1 的 Cross-Attention
     ├────→ Decoder Block 2 的 Cross-Attention
     ├────→ Decoder Block 3 的 Cross-Attention
     └────→ Decoder Block M 的 Cross-Attention
```

所以同一份 Encoder 最终表示，会被不同 Decoder 层反复查询。

---

## 45. 不同 Decoder 层为什么不会得到完全一样的结果

虽然每一层读取的是同一份：

```math
H_{\mathrm{enc}}
```

但每个 Decoder 层具有：

- 不同的 Decoder 输入表示；
- 自己独立的 Query 投影；
- 自己独立的 Key 和 Value 投影；
- 自己的多头注意力参数。

先定义：

- $Z^{(\ell)}$：第 $\ell$ 个 Decoder block 进入 Cross-Attention 前的表示；
- $W_\ell^Q,W_\ell^K,W_\ell^V$：该层的投影矩阵。

第 $\ell$ 层计算：

```math
Q^{(\ell)}
=
Z^{(\ell)}W_\ell^Q
```

```math
K^{(\ell)}
=
H_{\mathrm{enc}}W_\ell^K
```

```math
V^{(\ell)}
=
H_{\mathrm{enc}}W_\ell^V
```

然后：

```math
C^{(\ell)}
=
\mathrm{softmax}
\left(
\frac{
Q^{(\ell)}
\left(K^{(\ell)}\right)^\top
}{
\sqrt{d_k}
}
\right)
V^{(\ell)}
```

所以不同层可能从同一份源语言记忆中读取不同信息。

可以类比为：

> 所有 Decoder 层都在查看同一本资料，但每一层提出的问题不同，阅读和提取信息的方式也不同。

---

## 46. 多层结构的整体示意

假设有三个 Encoder block 和三个 Decoder block：

```text
源语言
   ↓
Encoder Block 1
   ↓
Encoder Block 2
   ↓
Encoder Block 3
   ↓
H_enc：最终 Encoder 输出
   ├──────────────────────────────┐
   │                              │
目标前缀                           │
   ↓                              │
Decoder Block 1                   │
  ├─ Masked Self-Attention        │
  ├─ Cross-Attention ←────────────┤
  └─ FFN                          │
   ↓                              │
Decoder Block 2                   │
  ├─ Masked Self-Attention        │
  ├─ Cross-Attention ←────────────┤
  └─ FFN                          │
   ↓                              │
Decoder Block 3                   │
  ├─ Masked Self-Attention        │
  ├─ Cross-Attention ←────────────┘
  └─ FFN
   ↓
词表概率
```

Encoder 输出作为一份固定的源语言记忆，不会被 Decoder 修改；各 Decoder 层使用自己的参数反复读取它。

### 补充知识

后来的某些架构会混合多个 Encoder 中间层，或设计不同层之间的特殊连接。但这不是 Lecture 08 介绍的标准 Transformer。

---

# 第十七部分：三种 Attention 必须区分

## 47. Encoder Self-Attention

```text
Query：Encoder
Key：Encoder
Value：Encoder
```

作用：

> 让源语言序列中的所有位置互相交换信息。

通常：

- 不使用因果 Mask；
- 可能使用源语言 padding mask。

---

## 48. Decoder Masked Self-Attention

```text
Query：Decoder 目标序列
Key：Decoder 目标序列
Value：Decoder 目标序列
```

作用：

> 整理当前已经生成的目标语言前缀。

通常：

- 使用因果 Mask；
- 可能同时使用目标语言 padding mask。

---

## 49. Encoder–Decoder Cross-Attention

```text
Query：Decoder
Key：Encoder
Value：Encoder
```

作用：

> 让 Decoder 根据当前生成需要，从完整源语言表示中读取信息。

通常：

- 不使用因果 Mask；
- 可能使用源语言 padding mask。

一句话区分：

> Masked Self-Attention 回答：“根据已经生成的目标词，我现在知道什么？”

> Cross-Attention 回答：“为了继续生成，我现在应该从完整源句中读取什么？”

---

# 第十八部分：Decoder 输出层

## 50. 从 Decoder 表示得到词表概率

先定义：

- $z_t\in\mathbb R^{1\times d}$：Decoder 最后一层在位置 $t$ 的表示；
- $|V|$：目标词表大小；
- $W_{\mathrm{vocab}}\in\mathbb R^{d\times |V|}$：词表输出矩阵；
- $b_{\mathrm{vocab}}\in\mathbb R^{1\times |V|}$：输出偏置；
- $\ell_t\in\mathbb R^{1\times |V|}$：词表中每个词的原始分数，也叫 logits；
- $p_t\in\mathbb R^{1\times |V|}$：下一个词的概率分布。

线性层为：

```math
\ell_t
=
z_tW_{\mathrm{vocab}}+b_{\mathrm{vocab}}
```

Softmax 为：

```math
p_t
=
\mathrm{softmax}(\ell_t)
```

其中：

```math
p_t(w)
```

表示第 $t$ 个目标位置生成词：

```math
w
```

的概率。

这与 Lecture 05 中语言模型的输出层是同一个基本思想。

---

# 第十九部分：完整 Transformer Encoder–Decoder

## 51. 总体结构

```text
源语言 token
      ↓
Input Embedding + Positional Encoding
      ↓
┌──────────────────────────────────┐
│ Multi-Head Self-Attention        │
│ Residual + LayerNorm             │
│ Position-wise FFN                │  × 多层
│ Residual + LayerNorm             │
└──────────────────────────────────┘
      ↓
Encoder 最后一层输出
      │
      │ 作为每个 Decoder block
      │ Cross-Attention 的 Key / Value
      ↓

右移后的目标语言前缀
      ↓
Output Embedding + Positional Encoding
      ↓
┌──────────────────────────────────┐
│ Masked Multi-Head Self-Attention │
│ Residual + LayerNorm             │
│ Multi-Head Cross-Attention       │  × 多层
│ Residual + LayerNorm             │
│ Position-wise FFN                │
│ Residual + LayerNorm             │
└──────────────────────────────────┘
      ↓
Linear
      ↓
Softmax
      ↓
下一个词的概率分布
```

---

# 第二十部分：Transformer 的主要优势

## 52. 并行训练

所有位置的 Query、Key 和 Value 可以通过矩阵运算同时计算。

相比 RNN 必须按时间顺序更新隐藏状态，Transformer 更适合大规模并行硬件。

---

## 53. 长距离交互路径短

一层 Self-Attention 中任意两个位置都可以直接交互，因此远距离词语之间不必经过许多循环状态。

---

## 54. 每个位置可以动态汇总整句信息

每个 token 都有自己的 Query，因此可以产生自己的注意力分布和上下文相关表示。

---

## 55. 架构容易扩大

Transformer 可以通过增加：

- 模型宽度；
- 层数；
- 训练数据；
- 计算资源；

扩大模型能力。这种可扩展性推动了大规模预训练和大语言模型的发展。

---

# 第二十一部分：Transformer 的主要问题与变体

## 56. Self-Attention 的二次成本

长度为：

```math
T
```

的序列会形成：

```math
T\times T
```

的分数矩阵。

因此标准 Self-Attention 的序列交互成本包含：

```math
O(T^2)
```

项。

序列长度翻倍时，位置对数量大约变成原来的四倍。

---

## 57. 位置表示仍然可以改进

课件提出：

- 绝对位置是否是最佳表示？
- 相对距离是否更重要？
- 能否利用句法关系？
- 能否使用 Rotary Embeddings？

这说明 Transformer 本身没有天然顺序结构，位置建模是一个持续研究的问题。

---

## 58. Linformer

课件简要介绍 Linformer 的核心思路：

> 把 Key 和 Value 的序列长度维度投影到更低维空间，从而减少完整全位置交互的成本。

本讲没有推导其完整公式。

---

## 59. BigBird

BigBird 用稀疏 Attention 代替所有位置之间的完全连接，组合：

- 局部窗口连接；
- 少量全局连接；
- 随机连接。

目标是在降低计算成本的同时，保留局部和长距离信息传播能力。

---

## 60. 架构修改不一定稳定迁移

课件最后提醒：

> 很多看似合理的 Transformer 修改，在不同任务和设置中未必能够稳定提升性能。

所以评价新架构时，不能只看直觉或单个实验，还要检查它能否在多种任务、规模和训练设置中重复取得收益。

---

# 第二十二部分：补充——现代 Transformer 的三种常见形态

> 本节用于帮助把原始机器翻译 Transformer 与现代模型联系起来，属于补充知识。

## 61. Encoder-only

典型结构：

```text
Encoder Self-Attention
```

特点：

- 通常允许双向查看上下文；
- 没有自回归 Decoder；
- 没有标准 Encoder–Decoder Cross-Attention。

BERT 类模型属于这种形态。

---

## 62. Decoder-only

典型结构：

```text
Masked Self-Attention
```

特点：

- 每个位置只能查看过去；
- 直接执行自回归语言建模；
- 没有单独 Encoder，因此普通纯文本模型中没有标准 Encoder–Decoder Cross-Attention。

GPT 类模型属于这种形态。

---

## 63. Encoder–Decoder

典型结构：

```text
Encoder Self-Attention
+
Decoder Masked Self-Attention
+
Cross-Attention
```

经典机器翻译 Transformer 和 T5 类模型属于这种形态。

因此：

> Lecture 08 重点讲的是完整 Encoder–Decoder Transformer，但“Transformer”并不意味着所有模型都必须同时包含 Encoder 和 Decoder。

---

# 第二十三部分：从 Lecture 07 到 Lecture 08 的完整演进

```text
基础 Seq2Seq
   ↓
整个源句被压缩进固定长度向量
   ↓
Lecture 07 加入 Attention
   ↓
Decoder 每一步直接查看所有 Encoder 状态
   ↓
发现 Attention 可以建立任意位置之间的直接联系
   ↓
去掉 RNN 的循环状态
   ↓
让同一序列内部所有位置互相 Attention
   ↓
形成 Self-Attention
   ↓
矩阵化 Q、K、V，实现并行计算
   ↓
使用 1/√dₖ 控制点积尺度
   ↓
使用多个 Attention heads 学习不同关系
   ↓
加入 FFN 提供逐位置非线性变换
   ↓
加入残差连接和 LayerNorm 训练深层网络
   ↓
加入位置表示恢复顺序信息
   ↓
Decoder 使用因果 Mask 防止偷看未来
   ↓
Decoder 通过 Cross-Attention 读取 Encoder
   ↓
得到完整 Transformer Encoder–Decoder
```

---

# 第二十四部分：常见误区

## 64. Transformer 是否只有 Attention

不是。

完整 Transformer 还包括：

- Embedding；
- Positional Encoding；
- Multi-Head Attention；
- FFN；
- Residual Connection；
- LayerNorm；
- Mask；
- Linear；
- Softmax。

---

## 65. Self-Attention 是否只选择一个词

不是。

它通常给所有位置分配连续权重，再对所有 Values 做加权求和。

---

## 66. Attention 原始分数是否加和为 1

不是。

原始分数：

```math
QK^\top
```

中的数可以是任意实数。

只有经过 Softmax 后，固定 Query 对所有 Key 的权重才逐行加和为：

```math
1
```

---

## 67. 多头是否把总隐藏维度扩大为原来的 $H$ 倍

通常不会。

总维度：

```math
d
```

被拆成：

```math
H
```

个维度约为：

```math
d/H
```

的头，拼接后仍回到：

```math
d
```

---

## 68. Encoder 和 Decoder 是否都使用 Self-Attention

在完整 Encoder–Decoder Transformer 中，是。

- Encoder：普通 Self-Attention；
- Decoder：Masked Self-Attention；
- 二者之间：Cross-Attention。

---

## 69. 为什么 Cross-Attention 不需要 causal mask

因为它查看的是已经完整给出的源语言输入，不是未来目标答案。

但它可能需要 source padding mask。

---

## 70. 是否只有第一个 Decoder block 使用 Cross-Attention

不是。

标准原始 Transformer 中，每个 Decoder block 都有自己的 Cross-Attention 子层。

---

## 71. 每个 Decoder block 是否读取不同 Encoder 层

标准原始结构通常不是这样。

所有 Decoder block 通常都读取 Encoder 最后一层输出，但使用不同的 Decoder Query 和各自独立的投影参数。

---

## 72. LayerNorm 是否依赖同一个 batch 中其他样本

不依赖。

它通常对每个 token 自己的隐藏维度计算均值和方差。

BatchNorm 才通常跨 batch 样本计算统计量。

---

# 第二十五部分：最应该记住的内容

## 73. 第一句

> Lecture 07 的 Attention 是 Decoder 查询 Encoder；Lecture 08 的 Self-Attention 是同一个序列中的每个位置查询这个序列中的全部位置。

## 74. 第二句

> Self-Attention 先由输入产生 Query、Key 和 Value，再用 Query–Key 匹配得到权重，最后对 Values 加权求和。

## 75. 第三句

> Scaled Dot-Product Attention 的核心公式是：

```math
\mathrm{Attention}(Q,K,V)
=
\mathrm{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
```

## 76. 第四句

> Multi-Head Attention 使用多套投影，让模型可以在不同表示子空间中同时寻找不同关系。

## 77. 第五句

> Attention 负责位置之间的信息交流，FFN 负责每个位置内部的非线性加工。

## 78. 第六句

> Transformer 去掉 RNN 后失去了天然顺序，因此需要位置表示；Decoder 还必须使用因果 Mask 防止查看未来目标词。

## 79. 第七句

> LayerNorm 通常对每个 token 的隐藏维度独立归一化，不依赖同一 batch 中其他样本。

## 80. 第八句

> 在完整 Encoder–Decoder Transformer 中，Encoder 有自己的 Self-Attention，Decoder 有自己的 Masked Self-Attention，二者通过 Cross-Attention 相连。

## 81. 第九句

> 标准多层结构中，每个 Decoder block 都会通过自己的 Cross-Attention 读取同一份 Encoder 最后一层输出，但由于 Query 和投影参数不同，各层读取到的信息也不同。

## 82. 第十句

> Transformer 的主要优势是并行计算和较短的长距离交互路径，主要问题是标准 Self-Attention 对序列长度具有二次成本。
