# CS224N Lecture 07：Attention 与机器翻译评价

> 课程主题：**Attention and Final Projects; Practical Tips**  
> 本笔记只整理课件前半部分的知识内容：**机器翻译评价和 Attention**。课程项目、作业说明、研究选题与数据来源等内容不包含在本笔记中。  
> 本讲最重要的目标，是理解 Attention 如何解决基础 Seq2Seq 的固定长度信息瓶颈，并为下一讲 Transformer 做准备。

---

## 1. 本讲解决什么问题

Lecture 06 中，我们学习了使用 Encoder–Decoder 架构完成神经机器翻译：

```text
源语言序列
    ↓
Encoder RNN / LSTM
    ↓
固定长度的源句表示
    ↓
Decoder RNN / LSTM
    ↓
目标语言序列
```

这种基础 Seq2Seq 模型存在两个核心问题：

1. 怎样自动评价模型生成的翻译好不好？
2. 怎样避免把整个源语言句子的所有信息都压缩进一个固定长度向量？

Lecture 07 因此分成两部分：

```text
机器翻译评价
    ↓
BLEU

基础 Seq2Seq 的信息瓶颈
    ↓
Attention
    ↓
Decoder 每一步直接查看 Encoder 的全部隐藏状态
```

本讲的核心思想是：

> Attention 允许模型根据当前任务，动态选择输入序列中最相关的信息，而不是始终依赖一个固定不变的句子摘要。

---

# 第一部分：机器翻译评价

## 2. 为什么机器翻译难以评价

机器翻译通常没有唯一正确答案。

例如：

```text
他拒绝了这个提议。
```

可以翻译成：

```text
He rejected the proposal.
He turned down the proposal.
He declined the offer.
```

这些翻译使用的具体词语并不相同，但意思都可能正确。

因此，不能简单要求机器翻译与某一个参考答案逐字相同。我们需要一种自动指标，衡量机器翻译与人类参考翻译在多大程度上相似。

课件介绍的常见指标是：

```math
\text{BLEU}
```

其全称是：

```math
\text{Bilingual Evaluation Understudy}
```

---

## 3. BLEU 的核心思想

BLEU 会把机器生成的翻译与一个或多个由人类写出的参考翻译进行比较。

它主要考虑两部分：

1. 不同长度的 n-gram 精确率；
2. 对过短翻译的惩罚。

课件没有在这一讲详细推导 BLEU 的完整公式，而是重点解释这两个组成部分的直觉。

---

## 4. 什么是 n-gram

先定义：

- $n$：连续词组中包含的词数；
- n-gram：文本中连续出现的 $n$ 个词。

例如句子：

```text
the cat is sleeping
```

它的 1-gram 是：

```text
the
cat
is
sleeping
```

它的 2-gram 是：

```text
the cat
cat is
is sleeping
```

它的 3-gram 是：

```text
the cat is
cat is sleeping
```

BLEU 通常比较：

- 1-gram；
- 2-gram；
- 3-gram；
- 4-gram。

只比较单个词，主要检查词汇是否重合；比较较长的 n-gram，还可以在一定程度上检查局部语序和短语结构。

---

## 5. n-gram 精确率

BLEU 关注的问题是：

> 机器翻译产生的 n-gram 中，有多少也出现在人类参考翻译中？

例如：

```text
参考翻译：the cat is sitting on the mat
机器翻译：the cat is on the mat
```

机器翻译中的很多 1-gram 和 2-gram 也能在参考翻译中找到，所以会获得一定的匹配分数。

BLEU 通常将多个不同阶数 n-gram 的精确率组合起来。课件指出，这种组合使用的是**几何平均**。

使用多个 n-gram 阶数的原因是：

- 1-gram 可以检查是否使用了合适的词；
- 2-gram 和更长的 n-gram 可以部分检查词序；
- 只看长 n-gram 又会过于严格，因此需要组合不同阶数。

---

## 6. 为什么需要过短惩罚

如果只使用精确率，模型可能通过输出很短、很安全的片段获得看似不错的分数。

例如：

```text
参考翻译：the cat is sitting on the mat
机器翻译：the cat
```

机器输出的两个词都出现在参考翻译中，所以精确率可能很高，但这显然不是一条完整翻译。

因此，BLEU 会对过短的机器翻译进行惩罚，称为：

```math
\text{brevity penalty}
```

也就是**长度惩罚**或**简短惩罚**。

它的作用是：

> 防止模型只输出少量容易匹配的词，而省略句子中的大量内容。

---

## 7. BLEU 的优点与局限

### 7.1 BLEU 的优点

BLEU 可以：

- 自动评价大量翻译结果；
- 快速比较多个机器翻译系统；
- 同时考虑词汇重合和局部语序；
- 在机器翻译研究中提供统一的实验指标。

### 7.2 BLEU 的局限

BLEU 的主要问题是：

> 合法的高质量翻译不一定与参考翻译使用相同的词组。

例如：

```text
He rejected the proposal.
He turned down the proposal.
```

它们语义相近，但 n-gram 重合可能不高。

课件中的例子使用了四个人类参考翻译。参考翻译越多，越有可能覆盖不同的合法表达；但是很多数据集实际上只有一个参考翻译，因此评价结果只能在大量句子上“整体来看”比较有意义。

所以：

- BLEU 高，通常说明机器翻译与参考文本的局部表达比较接近；
- BLEU 低，不一定意味着翻译语义一定错误；
- BLEU 更适合比较系统整体表现；
- BLEU 不能完全代替人工评价。

---

# 第二部分：基础 Seq2Seq 的信息瓶颈

## 8. 回顾基础 Encoder–Decoder

先定义：

- $x_1,x_2,\ldots,x_N$：源语言序列；
- $N$：源语言序列长度；
- $h_i$：Encoder 处理到第 $i$ 个源词后得到的隐藏状态；
- $y_1,y_2,\ldots,y_M$：目标语言序列；
- $M$：目标语言序列长度；
- $s_t$：Decoder 在第 $t$ 个时间步的隐藏状态。

Encoder 依次读取：

```math
x_1,x_2,\ldots,x_N
```

并产生：

```math
h_1,h_2,\ldots,h_N
```

基础 Seq2Seq 通常只把最后一个 Encoder 状态：

```math
h_N
```

作为整句话的固定长度表示，再交给 Decoder。

Decoder 根据这个表示逐步产生：

```math
y_1,y_2,\ldots,y_M
```

---

## 9. 什么是 conditioning bottleneck

无论源句包含 5 个词还是 100 个词，基础模型都必须把整句话的信息压缩进同样长度的向量：

```math
h_N
```

这个向量需要同时保存：

- 每个源词的含义；
- 源语言词序；
- 句法结构；
- 指代关系；
- 翻译目标句所需的全部信息。

这就形成了：

```math
\text{conditioning bottleneck}
```

也就是**条件信息瓶颈**。

可以把它类比成：

> 读完一篇长文章以后，文章立刻被收走，只允许你根据脑中留下的一条固定长度笔记逐句翻译。

句子越长，模型越难把所有细节完整地压缩进一个向量。

---

## 10. 固定向量为什么还会影响梯度传播

假设 Decoder 当前生成的词依赖源句开头的信息。

在没有 Attention 的模型中，信息和梯度可能要经过一条很长的路径：

```text
源句开头的隐藏状态
    ↓
Encoder 中后续许多时间步
    ↓
最后一个 Encoder 状态
    ↓
Decoder 中许多时间步
    ↓
当前预测
```

路径越长，越容易出现梯度消失，较早的源语言信息也越难影响当前预测。

Attention 不仅缓解信息瓶颈，也为 Encoder 较早位置和 Decoder 当前预测之间建立了更直接的连接。

---

# 第三部分：Attention 的核心思想

## 11. Attention 在机器翻译中做什么

Attention 的核心思想是：

> Decoder 每生成一个目标词，都重新查看 Encoder 的所有隐藏状态，并重点关注当前最相关的位置。

例如源语言是：

```text
il   a   m'   entarté
```

目标翻译是：

```text
he   hit   me   with   a   pie
```

生成 `he` 时，Decoder 可能主要关注 `il`。

生成 `me` 时，Decoder 可能主要关注 `m'`。

生成 `pie` 时，Decoder 可能主要关注 `entarté`。

因此：

```text
生成 he   → 当前主要查看 il
生成 hit  → 当前主要查看与动作有关的位置
生成 me   → 当前主要查看 m'
生成 pie  → 当前主要查看 entarté
```

Attention 不再要求 Decoder 在整个翻译过程中使用同一个固定源句摘要，而是在每个时间步产生一个新的、针对当前预测的摘要。

---

## 12. Attention 的完整计算顺序

先定义符号。

- $N$：源语言序列长度；
- $h$：Encoder 和 Decoder 隐藏状态的维度；
- $h_i\in\mathbb R^h$：Encoder 在源序列第 $i$ 个位置的隐藏状态；
- $s_t\in\mathbb R^h$：Decoder 在第 $t$ 个时间步的隐藏状态；
- $e_i^t$：第 $t$ 个 Decoder 时间步对第 $i$ 个 Encoder 状态的原始注意力分数；
- $e^t\in\mathbb R^N$：当前时间步所有注意力分数组成的向量；
- $\alpha_i^t$：当前时间步分配给第 $i$ 个 Encoder 状态的注意力权重；
- $\alpha^t\in\mathbb R^N$：所有注意力权重组成的向量；
- $a_t\in\mathbb R^h$：当前时间步的 Attention 输出，也叫 context vector；
- $\mathrm{softmax}$：将一组任意实数转换成非负且总和为 $1$ 的权重；
- $[a_t;s_t]$：将向量 $a_t$ 和 $s_t$ 首尾拼接。

整体计算顺序为：

```text
Encoder 得到 h₁,…,h_N
        ↓
取得当前 Decoder 状态 s_t
        ↓
s_t 分别与每个 h_i 计算匹配分数
        ↓
Softmax 得到注意力分布
        ↓
按照注意力权重汇总所有 h_i
        ↓
得到当前 context vector a_t
        ↓
把 a_t 与 s_t 拼接
        ↓
预测当前目标词
```

---

## 13. 第一步：计算注意力分数

课件首先使用最简单的点积打分。

对于源序列第 $i$ 个位置：

```math
e_i^t
=
s_t^\top h_i
```

这里：

- $s_t^\top$ 是 Decoder 隐藏状态的转置；
- $h_i$ 是第 $i$ 个 Encoder 隐藏状态；
- 两个向量做点积以后得到一个标量；
- 分数越大，表示二者越匹配。

对所有源语言位置计算：

```math
e^t
=
\left[
s_t^\top h_1,
\ldots,
s_t^\top h_N
\right]
\in\mathbb R^N
```

可以理解为：

> 当前 Decoder 状态分别询问每一个 Encoder 状态：“你和我现在要生成的内容有多相关？”

注意：

- $e_i^t$ 可以是任意实数；
- 它可以为正，也可以为负；
- 所有原始分数不要求加和等于 $1$。

---

## 14. 第二步：得到注意力分布

将所有原始分数送入 Softmax：

```math
\alpha^t
=
\mathrm{softmax}(e^t)
\in\mathbb R^N
```

第 $i$ 个位置的权重为：

```math
\alpha_i^t
=
\frac{\exp(e_i^t)}
{\sum_{j=1}^{N}\exp(e_j^t)}
```

先补充定义：

- $j$：遍历全部 Encoder 位置的求和下标；
- $\exp$：指数函数。

经过 Softmax 后：

```math
0<\alpha_i^t<1
```

并且：

```math
\sum_{i=1}^{N}\alpha_i^t=1
```

所以：

```math
\alpha^t
```

是一个注意力分布，也可以看作当前 Decoder 时间步在所有源语言位置之间分配的权重。

### 14.1 Attention 权重与 LSTM 门的区别

LSTM 中的遗忘门、输入门和输出门彼此独立，它们不需要加和为 $1$。

Attention 权重则是把所有位置的分数放进同一个 Softmax 中得到的，因此：

```math
\sum_{i=1}^{N}\alpha_i^t=1
```

也就是说：

> LSTM 的门分别控制不同操作；Attention 权重则是在多个候选位置之间分配当前的关注比例。

---

## 15. 第三步：计算 Attention 输出

使用注意力分布，对 Encoder 的所有隐藏状态进行加权求和：

```math
a_t
=
\sum_{i=1}^{N}
\alpha_i^t h_i
\in\mathbb R^h
```

这里：

- $h_i$：第 $i$ 个位置包含的信息；
- $\alpha_i^t$：当前时间步给该位置分配的权重；
- $a_t$：当前时间步从整个源句读取出的信息摘要。

这个公式可以直接读成：

> 当前源句摘要 = 所有 Encoder 状态按照当前注意力权重进行加权求和。

例如，为了帮助理解，假设：

```math
\alpha^t=
[0.80,0.10,0.05,0.05]
```

那么：

```math
a_t
=
0.80h_1+0.10h_2+0.05h_3+0.05h_4
```

此时：

```math
a_t
```

主要包含：

```math
h_1
```

中的信息，但也保留了其他位置的少量信息。

---

## 16. 为什么叫 soft attention

Attention 并没有强制模型只选择一个位置。

它会给所有 Encoder 状态分配权重：

```math
\alpha_1^t,\alpha_2^t,\ldots,\alpha_N^t
```

有些位置权重很大，其他位置权重很小，但一般不是严格的零或一选择。

因此它叫：

```math
\text{soft attention}
```

也就是**软注意力**。

与之相对的“硬选择”会只选择一个或少数几个位置，而本讲讲解的是可微分的加权求和形式。

---

## 17. 第四步：结合 Attention 输出与 Decoder 状态

得到：

```math
a_t
```

以后，将它与当前 Decoder 隐藏状态：

```math
s_t
```

拼接：

```math
[a_t;s_t]\in\mathbb R^{2h}
```

这里：

- $a_t$：当前从源句中读取的信息；
- $s_t$：Decoder 当前已经生成的历史和内部状态；
- $[a_t;s_t]$：把两种信息合并后的向量。

然后模型使用这个拼接向量继续计算目标词的概率分布。

可以通俗地理解为：

> 预测下一个目标词时，既要考虑“我已经生成了什么”，也要考虑“源句中现在最相关的内容是什么”。

课件还指出，一些具体模型会把上一步的 Attention 输出也输入 Decoder 的下一步。这属于架构选择，不是 Attention 的必要定义。

---

## 18. 每个 Decoder 时间步都会重新计算 Attention

Attention 输出不是固定不变的。

第 $t$ 步使用：

```math
s_t
```

计算：

```math
e^t,\quad\alpha^t,\quad a_t
```

到了下一步，Decoder 状态变成：

```math
s_{t+1}
```

于是会重新计算：

```math
e^{t+1},\quad\alpha^{t+1},\quad a_{t+1}
```

因此 Attention 回答的是：

> 对于我现在准备生成的这个目标词，源句中的哪些部分最重要？

而不是：

> 这句话里哪些词永远最重要？

---

# 第四部分：Attention 为什么有效

## 19. 缓解固定长度信息瓶颈

没有 Attention 时，Decoder 主要依赖一个固定的源句表示。

加入 Attention 后，Decoder 可以在每一步直接访问：

```math
h_1,h_2,\ldots,h_N
```

它不再要求所有源语言信息都必须通过最后一个 Encoder 状态传递。

注意，每一步的：

```math
a_t
```

仍然是固定维度向量，但它是根据当前 Decoder 状态动态产生的。不同目标词对应不同的摘要，因此大幅缓解了所有时间步共享同一个固定摘要的问题。

---

## 20. 缩短信息和梯度传播路径

Attention 为当前 Decoder 状态和每个 Encoder 状态建立直接连接：

```text
较早位置的 Encoder 状态 h_i
            ↓
        Attention
            ↓
       当前目标词预测
```

这条路径比经过整个 Encoder 和许多 Decoder 时间步更短。

因此 Attention：

- 让较早源词的信息更容易到达当前预测；
- 让梯度更容易传回较早的 Encoder 状态；
- 缓解长距离传播造成的梯度消失问题。

Attention 不能保证消除所有梯度问题，但它提供了一条重要的捷径。

---

## 21. 自动学出软对齐

机器翻译需要知道源语言与目标语言的哪些部分对应。

例如：

```text
il       ↔ he
m'       ↔ me
entarté  ↔ hit ... with a pie
```

如果把每个 Decoder 时间步的注意力权重排成矩阵：

- 一条轴表示源语言位置；
- 另一条轴表示目标语言位置；
- 每个格子表示生成某个目标词时，对某个源位置分配的注意力。

这形成了一种：

```math
\text{soft alignment}
```

也就是**软对齐**。

它之所以是软对齐，是因为：

- 一个目标词可以同时关注多个源词；
- 一个源词也可能影响多个目标词；
- 不要求严格的一一对应。

课件强调，模型并没有接受显式的词对齐标签，却可以在翻译训练中自行学出一定程度的对齐关系。

---

## 22. Attention 与可解释性

通过观察：

```math
\alpha_i^t
```

可以看到模型在生成第 $t$ 个目标词时，对哪些源语言位置分配了较高权重。

这为模型提供了一定程度的可视化和可解释性。

不过需要谨慎理解：

> Attention 权重能够展示模型的信息读取模式，但它不一定等于模型决策的完整因果解释。

课件在本讲中主要强调的是 Attention 分布可以帮助观察翻译中的软对齐。

---

# 第五部分：把 Attention 抽象成通用机制

## 23. Query、Values 与 Attention 输出

课件随后把 Attention 从机器翻译中抽象出来。

先定义：

- $N$：可供选择的向量数量；
- $h_i\in\mathbb R^{d_1}$：第 $i$ 个 value 向量；
- $s\in\mathbb R^{d_2}$：query 向量；
- $d_1$：value 的维度；
- $d_2$：query 的维度；
- $e_i$：query 与第 $i$ 个 value 的匹配分数；
- $e\in\mathbb R^N$：所有匹配分数组成的向量；
- $\alpha_i$：第 $i$ 个 value 的注意力权重；
- $\alpha\in\mathbb R^N$：注意力分布；
- $a\in\mathbb R^{d_1}$：Attention 输出，也叫 context vector。

Attention 始终包含三个步骤。

### 第一步：计算 Attention scores

```math
e_1,e_2,\ldots,e_N
```

### 第二步：使用 Softmax 得到 Attention distribution

```math
\alpha
=
\mathrm{softmax}(e)
\in\mathbb R^N
```

### 第三步：对 values 做加权求和

```math
a
=
\sum_{i=1}^{N}
\alpha_i h_i
\in\mathbb R^{d_1}
```

Attention 的通用定义可以总结为：

> 给定一个 query 和一组 values，先计算 query 与各个 value 的匹配程度，再根据匹配程度对 values 进行加权汇总。

这里真正会随 Attention 变体而变化的，主要是第一步：

> 匹配分数应该怎样计算？

Softmax 和加权求和的基本流程通常保持不变。

---

## 24. Query 可以理解成什么

在本讲的机器翻译模型中：

- query 是当前 Decoder 隐藏状态；
- values 是所有 Encoder 隐藏状态；
- Attention 输出是当前 Decoder 时间步需要的源句摘要。

所以：

```math
s_t
```

表达的是：

> Decoder 当前需要查找什么信息？

而：

```math
h_1,\ldots,h_N
```

表达的是：

> 源句中有哪些信息可供读取？

Attention 输出：

```math
a_t
```

则表示：

> 根据当前需要，从所有源语言表示中读取出的加权摘要。

本讲的抽象主要使用 query 和 values；下一讲 Transformer 会进一步明确 Query、Key 和 Value 的角色。

---

# 第六部分：Attention 的不同打分方式

## 25. Basic dot-product attention

先定义：

- $h_i\in\mathbb R^d$：第 $i$ 个 value；
- $s\in\mathbb R^d$：query；
- $e_i\in\mathbb R$：二者的标量匹配分数。

基本点积 Attention 为：

```math
e_i
=
s^\top h_i
```

它要求：

```math
d_1=d_2=d
```

因为只有维度相同，两个向量才能直接做点积。

特点是：

- 公式简单；
- 不需要额外打分参数；
- 计算高效；
- 只能直接比较相同维度的 query 和 value。

前面 Seq2Seq Attention 的例子使用的就是这种打分方式。

---

## 26. Multiplicative attention

Multiplicative attention 也常被称为：

```math
\text{bilinear attention}
```

先定义：

- $s\in\mathbb R^{d_2}$：query；
- $h_i\in\mathbb R^{d_1}$：第 $i$ 个 value；
- $W\in\mathbb R^{d_2\times d_1}$：可训练权重矩阵；
- $e_i\in\mathbb R$：匹配分数。

公式为：

```math
e_i
=
s^\top Wh_i
```

形状为：

```math
s^\top\in\mathbb R^{1\times d_2}
```

```math
W\in\mathbb R^{d_2\times d_1}
```

```math
h_i\in\mathbb R^{d_1}
```

因此最终得到：

```math
e_i\in\mathbb R
```

矩阵：

```math
W
```

使模型能够学习：

> query 和 value 应该通过什么样的关系进行比较。

它也允许：

```math
d_1\neq d_2
```

即 query 和 value 原始维度可以不同。

---

## 27. Reduced-rank multiplicative attention

完整矩阵：

```math
W\in\mathbb R^{d_2\times d_1}
```

可能包含很多参数，因此可以使用低秩分解。

先定义：

- $k$：较小的共享比较空间维度；
- $U\in\mathbb R^{k\times d_2}$：把 query 映射到 $k$ 维；
- $V\in\mathbb R^{k\times d_1}$：把 value 映射到 $k$ 维；
- 通常：

```math
k\ll d_1,d_2
```

打分公式为：

```math
e_i
=
s^\top U^\top Vh_i
```

也可以写成：

```math
e_i
=
(Us)^\top(Vh_i)
```

计算直觉是：

```text
query s
    ↓ U
投影到 k 维

value h_i
    ↓ V
投影到 k 维

两个 k 维向量做点积
    ↓
匹配分数 e_i
```

它用两个较小矩阵代替完整的大矩阵，从而减少参数量和计算量。

---

## 28. Additive attention

Additive attention 来自 Bahdanau、Cho 和 Bengio 的神经机器翻译工作。

先定义：

- $h_i\in\mathbb R^{d_1}$：第 $i$ 个 value；
- $s\in\mathbb R^{d_2}$：query；
- $d_3$：Attention 内部隐藏层的维度；
- $W_1\in\mathbb R^{d_3\times d_1}$：value 的投影矩阵；
- $W_2\in\mathbb R^{d_3\times d_2}$：query 的投影矩阵；
- $v\in\mathbb R^{d_3}$：将内部表示变成标量分数的权重向量；
- $e_i\in\mathbb R$：最终匹配分数。

公式为：

```math
e_i
=
v^\top
\tanh
\left(
W_1h_i+W_2s
\right)
```

计算过程为：

```text
value h_i → W₁h_i
query s   → W₂s
               ↓
             相加
               ↓
             tanh
               ↓
         与向量 v 做点积
               ↓
        得到标量分数 e_i
```

这里：

```math
d_3
```

是一个超参数，也就是模型设计者选择的 Attention 内部维度。

课件特别指出：

> “Additive attention”这个名字并不十分准确，因为它本质上是在使用一个小型前馈神经网络计算匹配分数。

与简单点积相比，它：

- 允许 query 和 value 具有不同维度；
- 使用可训练投影和非线性函数；
- 可以学习更复杂的匹配方式；
- 需要更多参数和计算。

---

## 29. 四种打分方式的对比

| 打分方式 | 公式 | 是否有可训练参数 | 维度要求 | 核心特点 |
|---|---|---:|---|---|
| 基本点积 | $e_i=s^\top h_i$ | 否 | $d_1=d_2$ | 最简单、计算快 |
| Multiplicative | $e_i=s^\top Wh_i$ | 是 | 可不同 | 学习双线性匹配关系 |
| Reduced-rank multiplicative | $e_i=(Us)^\top(Vh_i)$ | 是 | 可不同 | 投影到较低维空间，减少参数 |
| Additive | $e_i=v^\top\tanh(W_1h_i+W_2s)$ | 是 | 可不同 | 使用小型前馈网络学习非线性匹配 |

这些方法的共同流程都是：

```text
计算匹配分数
      ↓
Softmax 得到权重
      ↓
对 values 加权求和
```

它们主要区别在于：

> query 与每个 value 的匹配分数怎样计算。

---

# 第七部分：Attention 与 RNN、LSTM、Transformer 的关系

## 30. Attention 在本讲中没有取代 RNN

Lecture 07 的模型仍然是：

```text
RNN / LSTM Encoder
        +
Attention
        +
RNN / LSTM Decoder
```

三部分的职责不同：

### Encoder RNN / LSTM

按顺序读取源语言，并产生：

```math
h_1,h_2,\ldots,h_N
```

### Decoder RNN / LSTM

按顺序生成目标语言，并维护：

```math
s_t
```

### Attention

在每个 Decoder 时间步，根据：

```math
s_t
```

从：

```math
h_1,h_2,\ldots,h_N
```

中选择性地读取信息。

因此：

> RNN 或 LSTM 负责按顺序更新状态；Attention 负责从一组已有状态中选择当前需要的信息。

---

## 31. Attention 不等于 Transformer

Attention 是一种通用的信息读取机制。

Transformer 则是一套完整的神经网络架构，它把 Attention 提升为主要计算方式，并不再依赖 RNN 沿时间逐步传递隐藏状态。

Lecture 07 讲的是：

```text
RNN Seq2Seq + Attention
```

下一讲才会进入：

```text
Transformer
```

所以它们之间的关系是：

```text
RNN Seq2Seq 的固定向量瓶颈
             ↓
加入 Attention
             ↓
让每一步直接访问整个输入序列
             ↓
进一步思考能否完全不用循环结构
             ↓
Transformer
```

---

# 第八部分：常见误区

## 32. Attention 是不是只选择一个词

不是。

Attention 通常会给所有位置分配连续权重：

```math
\alpha_1,\ldots,\alpha_N
```

只是某些位置权重很大，其他位置权重很小。

---

## 33. 原始 Attention 分数是否加起来等于 1

不需要。

原始分数：

```math
e_1,\ldots,e_N
```

可以是任意实数。

只有经过 Softmax 得到的权重：

```math
\alpha_1,\ldots,\alpha_N
```

才满足：

```math
\sum_{i=1}^{N}\alpha_i=1
```

---

## 34. Attention 输出是不是整个句子唯一的表示

不是。

每个 Decoder 时间步都有自己的：

```math
a_t
```

因此，不同目标词会获得不同的源句摘要。

---

## 35. Attention 是否彻底取消了信息压缩

没有彻底取消。

在每个时间步，模型仍然把多个 Encoder 状态加权汇总为一个固定维度向量：

```math
a_t
```

但这个向量会随 Decoder 时间步变化，不再要求整段翻译始终依赖同一个固定摘要，所以显著缓解了原来的瓶颈。

---

## 36. Attention 权重是不是概率意义上的词对齐真值

不是。

Attention 权重经过 Softmax 后形式上是一个概率分布，但它是模型内部学到的连续权重。

它可以展现一定的软对齐关系，却不代表人工标注的唯一正确词对齐。

---

## 37. Attention 是否自动提供完整解释

不能这样认为。

注意力分布可以帮助观察模型当前读取了哪些位置，但模型的最终预测还受到：

- Decoder 状态；
- 词向量；
- 模型参数；
- 输出层；
- 之前生成的目标词；

等多种因素影响。

因此，Attention 提供的是有价值的观察线索，而不是完整的因果解释。

---

# 第九部分：本讲逻辑主线

```text
机器翻译没有唯一正确表达
            ↓
使用 BLEU 比较机器翻译与参考翻译的 n-gram
            ↓
同时对过短翻译进行惩罚
            ↓
基础 Seq2Seq 把整句压进一个固定长度向量
            ↓
产生 conditioning bottleneck
            ↓
Decoder 每一步直接连接所有 Encoder 隐藏状态
            ↓
当前 Decoder 状态与每个 Encoder 状态计算匹配分数
            ↓
Softmax 得到总和为 1 的注意力分布
            ↓
按照权重汇总 Encoder 状态
            ↓
得到当前时间步的 context vector
            ↓
结合 Decoder 状态预测当前目标词
            ↓
缓解信息瓶颈和梯度传播问题
            ↓
自动产生一定程度的 soft alignment
            ↓
将 Attention 抽象为 query 对 values 的选择性汇总
            ↓
比较点积、乘法、低秩乘法和加法 Attention
            ↓
为下一讲 Transformer 做准备
```

---

# 第十部分：最应该记住的内容

## 38. 第一句

> Attention 的本质是：根据当前 query 判断一组信息中哪些最相关，再按照相关程度把这些信息加权汇总。

## 39. 第二句

> 在本讲的机器翻译模型中，当前 Decoder 隐藏状态是 query，所有 Encoder 隐藏状态是可供读取的 values。

## 40. 第三句

> Attention 的原始分数不需要加和为 $1$；经过 Softmax 后的注意力权重一定是非负的，并且总和为 $1$。

## 41. 第四句

> 每个 Decoder 时间步都会重新计算 Attention，所以不同目标词可以查看源句的不同部分。

## 42. 第五句

> Attention 缓解了基础 Seq2Seq 必须把整个输入压缩进一个固定向量的问题，也缩短了较早 Encoder 状态与当前预测之间的信息和梯度路径。

## 43. 第六句

> Lecture 07 中的 Attention 仍然依附于 RNN/LSTM Encoder–Decoder；Transformer 会在下一讲进一步把 Attention 变成模型的核心结构。
