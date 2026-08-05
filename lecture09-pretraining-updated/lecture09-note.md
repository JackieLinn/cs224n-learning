# CS224N Lecture 09：Pretraining、BERT 与参数高效微调

> 本讲主题：**Pretraining**  
> 本笔记整理了 Lecture 09 的主要知识主线，并合并了本次对话中关于 BERT、Transformer Encoder 的双向性、Prefix-Tuning 和 LoRA 的补充讨论。  
> 其中，BPE、预训练–微调范式、BERT、T5、GPT、In-Context Learning、Scaling Laws、预训练风险等属于本讲核心内容；Prefix-Tuning 和 LoRA 在当前可读取课件中没有直接出现，因此在本笔记中明确标注为“补充知识”。

---

# 一、本讲解决什么问题

Lecture 08 已经建立了 Transformer 架构，但一个刚初始化的 Transformer 并不会自动掌握语言。

它仍然需要学习：

- 词语含义；
- 语法结构；
- 上下文关系；
- 指代；
- 世界知识；
- 任务输出格式。

问题在于，很多下游任务只有少量人工标注数据，不足以从零训练一个大型 Transformer。

因此，现代 NLP 使用：

```math
\text{Pretraining}
```

也就是**预训练**。

整体流程为：

```text
海量无人工任务标签文本
        ↓
预训练通用语言模型
        ↓
得到已经学会语言规律的参数
        ↓
使用少量下游任务数据适配
        ↓
完成分类、问答、翻译、摘要等任务
```

这就是：

```math
\text{Pretraining}
\rightarrow
\text{Finetuning}
```

---

# 二、为什么现代模型使用 Subword Token

## 1. 完整单词词表的问题

如果模型只把完整单词作为 token，就会遇到开放词表问题。

例如：

```text
taaaaasty
laern
Transformerify
```

这些形式可能不在词表中。

传统方法可能把它们全部映射成：

```text
<UNK>
```

这样模型会失去它们内部的结构信息。

此外，很多语言有大量词形变化，同一个词根可能因为：

- 时态；
- 数；
- 性；
- 格；
- 否定；
- 主语或宾语变化；

产生大量不同形式。

因此，现代模型通常使用：

```math
\text{subword token}
```

也就是**子词单元**。

例如：

```text
Transformerify
→ Transformer + ify
```

常见词可以保留为完整 token，罕见词可以拆成更小的部分。

---

# 三、Byte-Pair Encoding

课件介绍的经典子词算法是：

```math
\text{Byte-Pair Encoding，BPE}
```

其基本过程是：

```text
先把词拆成字符
        ↓
统计语料中最常一起出现的相邻单元
        ↓
把最常见的一对合并成一个新 token
        ↓
重新统计
        ↓
继续合并
        ↓
直到达到预定词表大小
```

例如：

```text
l o w
l o w e r
n e w e s t
w i d e s t
```

如果：

```text
e s
```

经常相邻，就可以先合并为：

```text
es
```

如果之后：

```text
es t
```

经常相邻，就继续合并为：

```text
est
```

最终结果是：

- 高频词或词根可能成为完整 token；
- 低频词被拆成多个子词；
- 新词通常仍能分解；
- 模型减少了对 `<UNK>` 的依赖。

相关方法还包括：

- WordPiece；
- SentencePiece；
- 其他子词分词方法。

---

# 四、从预训练词向量到预训练整个模型

## 1. 早期做法：只预训练词向量

早期 NLP 常见流程是：

```text
先训练 Word2Vec 或 GloVe
        ↓
得到预训练词向量
        ↓
把词向量放入随机初始化的神经网络
        ↓
用下游任务数据训练其他参数
```

这种方法有两个明显问题。

第一，词向量通常是静态的。

例如：

```text
I record the record.
```

两个 `record` 的含义不同，但传统静态词向量会给它们相同的初始表示。

第二，只有词向量经过预训练，神经网络其余大量参数仍然随机初始化。

因此，下游任务数据还必须教会模型：

- 语法；
- 上下文语义；
- 长距离关系；
- 指代；
- 任务本身。

而很多任务的数据量并不足以做到这些。

---

## 2. 现代做法：预训练整个 Transformer

现代预训练会训练 Transformer 中的大部分或全部参数。

基本方法是：

```text
从原始文本自动构造预测任务
        ↓
让模型根据上下文恢复缺失内容
或预测下一个 token
        ↓
通过大量文本学习通用语言能力
```

这种训练通常不需要人工逐条标注任务标签，因为监督信号可以从文本本身构造。

因此现在常称为：

```math
\text{Self-Supervised Learning}
```

也就是**自监督学习**。

---

# 五、Pretraining–Finetuning 范式

## 1. 预训练阶段

先定义：

- $\theta$：模型全部参数；
- $\mathcal L_{\mathrm{pre}}(\theta)$：预训练损失；
- $\theta_{\mathrm{pre}}$：预训练完成后的参数。

预训练阶段近似求解：

```math
\theta_{\mathrm{pre}}
\approx
\arg\min_\theta
\mathcal L_{\mathrm{pre}}(\theta)
```

特点是：

- 数据量大；
- 通常没有人工任务标签；
- 计算成本很高；
- 学习通用语言和世界规律。

---

## 2. 微调阶段

再定义：

- $\mathcal L_{\mathrm{task}}(\theta)$：下游任务损失；
- $\theta_{\mathrm{task}}$：微调后的参数。

微调从：

```math
\theta_{\mathrm{pre}}
```

开始，近似求解：

```math
\theta_{\mathrm{task}}
\approx
\arg\min_\theta
\mathcal L_{\mathrm{task}}(\theta)
```

相比从随机参数开始训练，预训练模型通常已经位于一个更容易优化、也更容易泛化的参数区域。

---

# 六、架构决定预训练目标

Lecture 09 的核心框架是：

| 架构 | 能看到的上下文 | 典型预训练方式 | 代表模型 |
|---|---|---|---|
| Encoder | 左右双向上下文 | Masked Language Modeling | BERT |
| Encoder–Decoder | Encoder 双向，Decoder 自回归 | Span Corruption | T5 |
| Decoder | 只能看左侧历史 | Causal Language Modeling | GPT |

---

# 七、BERT：预训练 Transformer Encoder

## 1. BERT 与 Transformer 的关系

最重要的关系是：

> Transformer 是一种网络架构；BERT 是一个使用 Transformer Encoder 构建并预训练的具体模型。

原始 Transformer 是：

```text
Encoder
   ↓
Cross-Attention
   ↓
Decoder
```

BERT 则是：

```text
多层 Transformer Encoder
        ↓
得到每个 token 的上下文化表示
        ↓
用于分类、问答、NER 等任务
```

BERT 的全称是：

```math
\text{Bidirectional Encoder Representations from Transformers}
```

也就是：

> 来自 Transformer 的双向 Encoder 表示。

---

## 2. BERT 保留了什么结构

每个 BERT block 基本就是一个 Transformer Encoder block：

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

先定义：

- $T$：输入序列长度；
- $d$：隐藏维度；
- $X^{(0)}\in\mathbb R^{T\times d}$：进入第一层 BERT 的输入；
- $X^{(\ell)}$：第 $\ell$ 层输出；
- $L$：Encoder 层数。

可以抽象写为：

```math
X^{(\ell)}
=
\mathrm{EncoderBlock}^{(\ell)}
\left(
X^{(\ell-1)}
\right)
```

最后：

```math
X^{(L)}
=
\begin{bmatrix}
h_1^{(L)}\\
h_2^{(L)}\\
\vdots\\
h_T^{(L)}
\end{bmatrix}
```

其中：

```math
h_i^{(L)}
```

是第 $i$ 个 token 的最终上下文化表示。

---

# 八、Transformer Encoder 本身就是双向的

这是一个非常重要的澄清。

## 1. Encoder 没有因果 Mask

原始 Transformer Encoder 的 Self-Attention 通常没有 causal mask。

所以第 $i$ 个 token 可以同时关注：

- 左边 token；
- 自己；
- 右边 token。

可以画成：

```text
左侧 token ← 当前 token → 右侧 token
```

Encoder 可能使用 padding mask 来屏蔽 `<PAD>`，但这和防止查看未来的 causal mask 不一样。

---

## 2. BERT 的双向性从哪里来

BERT 的双向性不是重新发明了一种双向 Attention，而是继承自 Transformer Encoder。

因此更准确的说法是：

> BERT 把原始 Transformer 的双向 Encoder 单独拿出来，并设计 Masked Language Modeling 对它进行大规模预训练。

---

## 3. 为什么经常拿 BERT 和 Decoder/GPT 对比

因为 Decoder 使用因果 Mask。

Decoder 中第 $i$ 个位置只能查看：

```math
x_1,x_2,\ldots,x_i
```

不能查看：

```math
x_{i+1},x_{i+2},\ldots
```

所以 GPT 类模型学习的是：

```math
P(x_i\mid x_1,\ldots,x_{i-1})
```

BERT 则可以同时使用左右上下文恢复被遮住的 token。

因此常见对比是：

```text
Transformer Encoder / BERT
→ 双向 Self-Attention
→ 适合理解完整文本

Transformer Decoder / GPT
→ Causal Masked Self-Attention
→ 适合自回归生成
```

---

# 九、为什么 BERT 不能直接预测原输入词

如果把完整句子交给双向 Encoder：

```text
I went to the store
```

然后要求模型预测 `went`，模型已经可以直接看到 `went` 本身。

这会使任务失去意义。

因此 BERT 先破坏输入，再要求模型恢复原词。

这就是：

```math
\text{Masked Language Modeling，MLM}
```

---

# 十、Masked Language Modeling

先定义：

- $x=(x_1,\ldots,x_T)$：原始 token 序列；
- $M$：被选为预测目标的位置集合；
- $\widetilde{x}$：被破坏后的输入；
- $P(x_i\mid\widetilde{x})$：模型对位置 $i$ 原始 token 的预测概率；
- $J_{\mathrm{MLM}}$：MLM 损失。

训练目标为：

```math
J_{\mathrm{MLM}}
=
-\sum_{i\in M}
\log
P(x_i\mid\widetilde{x})
```

例如：

```text
原句：
I went to the store

输入：
I [MASK] to the [MASK]

预测目标：
went、store
```

BERT 可以利用被遮盖位置左右两边的上下文共同预测原词。

---

# 十一、BERT 的 15% 与 80/10/10 规则

BERT 随机选择大约：

```math
15\%
```

的 token 作为预测目标。

对于这些被选中的 token：

- 80% 替换为 `[MASK]`；
- 10% 替换为随机 token；
- 10% 保持原样。

假设原词是 `went`，可能得到：

```text
I [MASK] to the store
I pizza to the store
I went to the store
```

无论输入如何破坏，训练目标仍然是恢复：

```text
went
```

这样设计的原因是：

- 下游任务通常不会出现 `[MASK]`；
- 避免模型只在看到 `[MASK]` 时才认真建立上下文；
- 让模型学会判断普通 token 是否符合上下文；
- 缩小预训练输入与实际使用输入的差异。

---

# 十二、BERT 的输入表示

BERT 的输入通常由三部分相加：

```math
x_i^{(0)}
=
e_i+p_i+s_i
```

其中：

- $e_i\in\mathbb R^d$：第 $i$ 个 token 的 token embedding；
- $p_i\in\mathbb R^d$：第 $i$ 个位置的 position embedding；
- $s_i\in\mathbb R^d$：该 token 所属句段的 segment embedding；
- $x_i^{(0)}\in\mathbb R^d$：进入第一层 BERT 的表示。

分别表达：

```text
e_i：这个 token 是什么
p_i：它位于哪里
s_i：它属于句子 A 还是句子 B
```

与原始 Transformer 使用固定正弦位置编码不同，原始 BERT 使用的是可学习位置嵌入。

---

# 十三、BERT 的特殊 token

## 1. `[CLS]`

输入开头会加入：

```text
[CLS]
```

例如：

```text
[CLS] The movie was excellent [SEP]
```

经过多层 Self-Attention 后，`[CLS]` 可以读取整段文本的信息。

其最后一层表示：

```math
h_{\mathrm{CLS}}^{(L)}
```

经常用于整段文本分类。

先定义：

- $W$：分类层权重；
- $b$：分类层偏置；
- $\ell$：分类 logits；
- $p$：类别概率。

则：

```math
\ell
=
Wh_{\mathrm{CLS}}^{(L)}+b
```

```math
p
=
\mathrm{softmax}(\ell)
```

---

## 2. `[SEP]`

`[SEP]` 用于分隔句子或文本片段。

单句：

```text
[CLS] The movie was excellent [SEP]
```

句对：

```text
[CLS] Sentence A [SEP] Sentence B [SEP]
```

---

## 3. Segment Embedding

对于句子对输入：

- 句子 A 使用一组 segment embedding；
- 句子 B 使用另一组 segment embedding。

这样模型知道每个 token 属于哪一段文本。

---

# 十四、Next Sentence Prediction

原始 BERT 还使用：

```math
\text{Next Sentence Prediction，NSP}
```

模型接收两个文本片段，并判断第二段是否真实接在第一段后面。

模型使用 `[CLS]` 的最终表示预测：

```text
IsNext
NotNext
```

NSP 原本希望帮助：

- 句子关系判断；
- 自然语言推理；
- 问答；
- 文本对匹配。

后续研究表明，NSP 并不是 BERT 成功所必需的目标。

例如 RoBERTa 移除了 NSP，并通过更多数据和更充分训练获得更好效果。

---

# 十五、BERT 的上下文化表示

传统 Word2Vec 为一个词提供固定向量。

例如：

```text
I went to the bank to deposit money.
I sat on the river bank.
```

两个 `bank` 的初始 token embedding 可能相同，但经过多层 BERT 后：

```math
h_{\text{bank, money}}^{(L)}
\neq
h_{\text{bank, river}}^{(L)}
```

原因是：

- 第一个 `bank` 会关注 `deposit`、`money`；
- 第二个 `bank` 会关注 `river`、`sat`。

因此，BERT 的核心能力之一是：

> 同一个 token 会根据当前上下文得到不同的最终表示。

需要区分：

- 最开始查表得到的 token embedding 是模型参数；
- 真正的上下文化发生在多层 Self-Attention 和 FFN 中。

---

# 十六、BERT 怎样用于下游任务

## 1. 文本分类

```text
[CLS] This movie was wonderful [SEP]
```

使用：

```math
h_{\mathrm{CLS}}^{(L)}
```

通过一个线性层预测类别。

---

## 2. 序列标注

例如 NER。

每个 token 都有自己的最终表示：

```math
h_1^{(L)},h_2^{(L)},\ldots,h_T^{(L)}
```

对第 $i$ 个位置分类：

```math
p_i
=
\mathrm{softmax}
\left(
Wh_i^{(L)}+b
\right)
```

---

## 3. 抽取式问答

输入：

```text
[CLS] 问题 [SEP] 文章 [SEP]
```

BERT 预测：

- 答案开始位置；
- 答案结束位置。

它不是自由生成答案，而是在文章中选择一个连续片段。

---

## 4. 句子对任务

输入：

```text
[CLS] Sentence A [SEP] Sentence B [SEP]
```

通过 `[CLS]` 表示判断：

- entailment；
- contradiction；
- neutral。

---

# 十七、BERT 为什么擅长理解而不擅长直接生成

BERT 训练的是：

```math
P(x_i\mid \text{被破坏后的左右上下文})
```

它不是按照：

```math
P(x_t\mid x_1,\ldots,x_{t-1})
```

从左到右逐词生成。

因此 BERT 更适合：

- 分类；
- 文本理解；
- NER；
- 句子匹配；
- 抽取式问答。

GPT 类 Decoder 更适合：

- 文本续写；
- 对话；
- 摘要；
- 自回归生成。

可以记成：

```text
BERT：
看完整上下文，理解或恢复其中的信息

GPT：
只看左侧上下文，继续生成下一个 token
```

---

# 十八、BERT 与原始 Transformer Encoder 的区别

| 方面 | 原始 Transformer Encoder | BERT |
|---|---|---|
| 最初用途 | 机器翻译源句编码 | 通用文本预训练 |
| 是否连接 Decoder | 是 | 否 |
| 是否参与 Cross-Attention | 输出供 Decoder 查询 | 没有标准 Decoder |
| 位置表示 | 固定正弦/余弦 | 可学习位置嵌入 |
| 特殊 token | 不依赖 BERT 式 `[CLS]`、`[SEP]` | 使用 `[CLS]`、`[SEP]` |
| Segment Embedding | 通常没有 | 有 |
| 训练目标 | 与翻译 Decoder 联合训练 | MLM，原始版本还有 NSP |
| 主要用途 | 为 Decoder 提供源句表示 | 文本理解与下游任务微调 |

因此：

> BERT 的网络积木主要来自 Transformer Encoder，但输入设计、训练目标和使用方式被重新设计了。

---

# 十九、BERT-base 与 BERT-large

## BERT-base

- 层数：

```math
12
```

- 隐藏维度：

```math
768
```

- Attention 头数：

```math
12
```

- 参数量约：

```math
110\text{M}
```

每头维度通常为：

```math
\frac{768}{12}=64
```

---

## BERT-large

- 层数：

```math
24
```

- 隐藏维度：

```math
1024
```

- Attention 头数：

```math
16
```

- 参数量约：

```math
340\text{M}
```

每头维度通常为：

```math
\frac{1024}{16}=64
```

---

# 二十、Encoder–Decoder 预训练：T5

## 1. 为什么使用 Span Corruption

Encoder–Decoder 同时拥有：

- 双向 Encoder；
- 自回归 Decoder。

因此非常适合“破坏输入，再生成缺失内容”。

T5 使用：

```math
\text{Span Corruption}
```

也就是连续片段破坏。

例如：

```text
原文：
Thank you for inviting me to your party last week.

Encoder 输入：
Thank you <X> me to your party <Y> week.

Decoder 输出：
<X> for inviting <Y> last <Z>
```

---

## 2. T5 的训练目标

先定义：

- $\widetilde{x}$：被破坏后的 Encoder 输入；
- $y=(y_1,\ldots,y_M)$：由缺失片段组成的 Decoder 目标；
- $y_{\lt t}$：第 $t$ 步之前的目标 token；
- $J_{\mathrm{T5}}$：训练损失。

则：

```math
J_{\mathrm{T5}}
=
-\sum_{t=1}^{M}
\log
P(y_t\mid y_{\lt t},\widetilde{x})
```

Encoder 双向理解保留内容，Decoder 按顺序生成缺失片段。

---

# 二十一、Decoder 预训练：GPT

## 1. Causal Language Modeling

先定义：

- $x=(x_1,\ldots,x_T)$：训练文本；
- $x_{\lt t}=(x_1,\ldots,x_{t-1})$：当前 token 之前的历史；
- $J_{\mathrm{LM}}$：语言模型损失。

目标为：

```math
J_{\mathrm{LM}}
=
-\sum_{t=1}^{T}
\log
P(x_t\mid x_{\lt t})
```

由于 Decoder 使用因果 Mask，它天然适合这个目标。

---

## 2. GPT 也可以做分类

可以把输入格式化成一个 token 序列，再读取最后一个特殊 token 的表示，接一个线性分类层。

例如：

```text
[START]
Premise
[DELIM]
Hypothesis
[EXTRACT]
```

再使用 `[EXTRACT]` 位置表示完成分类。

---

## 3. GPT 更自然地用于生成

因为预训练时已经学习：

```math
P(x_t\mid x_{\lt t})
```

所以生成任务与预训练方式高度一致。

模型已经学会：

```text
给定前缀
    ↓
预测下一个 token
    ↓
把生成 token 接回输入
    ↓
继续预测
```

---

# 二十二、In-Context Learning

In-context learning 指：

> 把任务说明或少量示例放进输入上下文，让模型根据这些示例完成任务，而不更新模型参数。

例如：

```text
thanks → merci
hello  → bonjour
mint   → menthe
otter  →
```

模型可能生成：

```text
loutre
```

这里：

- 没有梯度下降；
- 模型权重没有改变；
- 示例只是 prompt 的一部分；
- 模型根据当前上下文推断任务。

所以这里的 “learning” 更接近：

> 根据当前上下文临时表现出某种任务行为。

---

# 二十三、Scaling Laws

随着以下因素增加：

- 模型参数量；
- 训练 token 数量；
- 计算资源；

语言模型损失往往呈现较平滑、可预测的下降趋势。

这称为：

```math
\text{Scaling Laws}
```

---

## 1. 模型和数据必须平衡

训练计算量可以粗略理解为：

```math
\text{Training Compute}
\propto
\text{Number of Parameters}
\times
\text{Number of Training Tokens}
```

在固定计算预算下，需要平衡：

```text
更大的模型 + 更少的数据
```

和：

```text
较小的模型 + 更多的数据
```

Chinchilla 的重要结论是：

> 参数更多并不自动代表训练得更好；大模型也需要足够多的训练 token。

---

# 二十四、预训练学到了什么

预训练可能让模型学到：

- 语法；
- 词汇语义；
- 上下文词义；
- 主题关系；
- 指代；
- 情感；
- 一部分世界知识；
- 常见推理模式；
- 常见数字和序列模式。

例如：

```text
Stanford University is located in ______, California.
```

模型可能补出一个符合知识和上下文的地点。

但需要谨慎：

> 模型能补全一个模式，不代表它一定掌握了可靠、通用、与人类相同的推理算法。

---

# 二十五、预训练的风险

模型会学习训练数据中存在的规律，也可能学习不希望它学习的内容。

包括：

- 社会偏见；
- 刻板印象；
- 有害关联；
- 训练文本记忆；
- 隐私信息；
- 版权材料；
- 数据来源不透明。

因此，大规模预训练不仅是技术问题，也涉及：

- 数据授权；
- 隐私；
- 公平性；
- 版权；
- 社会责任。

---

# 二十六、补充知识：为什么需要参数高效微调

> 本节中的 Prefix-Tuning 和 LoRA 属于本次对话中的补充内容；当前可读取 Lecture 09 课件文本没有直接出现这两个术语。

传统全参数微调会更新预训练模型中的大部分或全部参数。

先定义：

- $\theta_0$：基础模型原始参数；
- $\theta_{\mathrm{task}}$：某个任务微调后的参数；
- $\Delta\theta$：任务带来的参数变化。

则：

```math
\theta_{\mathrm{task}}
=
\theta_0+\Delta\theta
```

如果每个任务都保存一份完整模型，会带来很高的：

- 存储成本；
- 训练显存成本；
- 优化器状态成本；
- 模型切换成本。

因此产生了：

```math
\text{Parameter-Efficient Fine-Tuning，PEFT}
```

也就是**参数高效微调**。

共同思想是：

> 冻结基础模型，只训练少量新增参数。

---

# 二十七、Prefix-Tuning

## 1. 核心思想

Prefix-Tuning 不修改基础模型权重，而是学习一组连续的虚拟前缀向量：

```math
p_1,p_2,\ldots,p_m
```

其中：

- $m$：Prefix 长度；
- $p_j$：第 $j$ 个可训练前缀向量。

这些向量不是自然语言 token，而是模型内部的连续表示，因此也叫：

```math
\text{Soft Prefix}
```

---

## 2. Prefix 放在哪里

经典 Prefix-Tuning 通常会在 Transformer 的多个层中，为 Attention 加入可训练的 Key 和 Value 前缀。

先定义第 $\ell$ 层：

- $K^{(\ell)}$：真实 token 的 Key；
- $V^{(\ell)}$：真实 token 的 Value；
- $P_K^{(\ell)}$：该层的 Prefix Key；
- $P_V^{(\ell)}$：该层的 Prefix Value；
- $[\ ;\ ]$：沿序列长度方向拼接。

则：

```math
\widetilde K^{(\ell)}
=
\left[
P_K^{(\ell)};K^{(\ell)}
\right]
```

```math
\widetilde V^{(\ell)}
=
\left[
P_V^{(\ell)};V^{(\ell)}
\right]
```

Attention 变为：

```math
\mathrm{Attention}
\left(
Q^{(\ell)},
\widetilde K^{(\ell)},
\widetilde V^{(\ell)}
\right)
```

所以真实 token 既可以关注任务专用 Prefix，也可以关注原始文本。

---

## 3. 直觉

可以把 Prefix-Tuning 理解为：

> 不改变基础模型的大脑，但在模型每一层都放入一组任务专用的隐式提示。

例如针对摘要任务，Prefix 可能在连续向量空间中编码：

- 更关注主要事件；
- 忽略次要细节；
- 输出简洁文本。

它不会真的保存成自然语言句子，而是分布在可训练向量中。

---

## 4. 因果 Decoder 为什么可以看 Prefix

Prefix 位于真实 token 之前：

```text
Prefix 1, Prefix 2, …, Prefix m, Token 1, Token 2, …
```

因果 Mask 允许真实 token 查看所有前缀位置。

Prefix 不包含未来正确答案，因此不会造成答案泄露。

---

## 5. Prefix-Tuning 的优点

- 基础模型完全冻结；
- 每个任务只保存很小的 Prefix；
- 容易切换任务；
- 适合条件生成和任务控制；
- 少数据时可能减少过拟合。

---

## 6. Prefix-Tuning 的局限

- 增加 Attention 可读取的位置；
- Prefix 越长，计算和显存成本越高；
- 适配能力可能不如直接修改权重；
- 对初始化和 Prefix 长度可能敏感。

---

# 二十八、Prompt-Tuning 与 Prefix-Tuning 的区别

## Prompt-Tuning

通常只在模型输入层加入可训练的 Soft Prompt：

```text
Soft Prompt
    ↓
第一层 Transformer
    ↓
后续正常传播
```

## Prefix-Tuning

通常在多个 Transformer 层中，为 Attention 加入 Prefix Key 和 Prefix Value：

```text
第 1 层 Attention：有 Prefix
第 2 层 Attention：有 Prefix
第 3 层 Attention：有 Prefix
……
```

可以记成：

> Prompt-Tuning 主要在输入端加入软提示；Prefix-Tuning 更直接地把前缀注入多层 Attention。

不同工具库的命名可能不完全一致，实际使用时要查看它具体修改了哪些位置。

---

# 二十九、LoRA

LoRA 的全称是：

```math
\text{Low-Rank Adaptation}
```

也就是**低秩适配**。

它不增加虚拟 token，而是给原有线性层增加一个低秩权重更新。

---

## 1. 普通线性层

先定义：

- $x\in\mathbb R^{d_{\mathrm{in}}}$：输入；
- $W_0\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$：冻结的预训练权重；
- $y\in\mathbb R^{d_{\mathrm{out}}}$：输出。

原始计算为：

```math
y=W_0x
```

全参数微调会更新：

```math
W_0
```

中的全部元素。

---

## 2. LoRA 的核心公式

LoRA 冻结：

```math
W_0
```

只学习低秩更新：

```math
\Delta W
=
\frac{\alpha}{r}BA
```

其中：

- $r$：LoRA 秩；
- $A\in\mathbb R^{r\times d_{\mathrm{in}}}$：降维矩阵；
- $B\in\mathbb R^{d_{\mathrm{out}}\times r}$：升维矩阵；
- $\alpha$：缩放系数。

最终：

```math
y
=
\left(
W_0+
\frac{\alpha}{r}BA
\right)x
```

也可以写成：

```math
y
=
W_0x+
\frac{\alpha}{r}BAx
```

---

## 3. 直觉

LoRA 有两条路径：

```text
原始路径：
x → W₀ → 原模型输出

LoRA 路径：
x → A 降维 → B 升维 → 任务修正

两条路径相加
```

训练时：

- $W_0$ 不更新；
- 只训练 $A$ 和 $B$。

---

## 4. 参数为什么少

完整权重变化需要：

```math
d_{\mathrm{out}}d_{\mathrm{in}}
```

个参数。

LoRA 只需要：

```math
r(d_{\mathrm{in}}+d_{\mathrm{out}})
```

个参数。

假设：

```math
d_{\mathrm{in}}
=
d_{\mathrm{out}}
=
4096
```

且：

```math
r=8
```

完整矩阵参数量约为：

```math
4096\times4096
\approx
16.8\text{ million}
```

LoRA 参数量为：

```math
8(4096+4096)
=
65{,}536
```

约为完整矩阵的：

```math
0.39\%
```

---

## 5. 为什么低秩更新可能足够

LoRA 的核心假设是：

> 针对一个具体任务，模型真正需要改变的方向可能远少于完整参数空间的维度。

基础模型已经掌握大量语言能力，下游任务往往只需要：

- 调整输出习惯；
- 适应特定领域；
- 学习任务格式；
- 强化少量行为方向。

因此低秩矩阵可能足以表达重要变化。

---

## 6. LoRA 通常放在哪里

Transformer 中常见线性矩阵包括：

- Query 投影：

```math
W^Q
```

- Key 投影：

```math
W^K
```

- Value 投影：

```math
W^V
```

- Attention 输出投影：

```math
W^O
```

- FFN 线性层。

例如给 Query 投影加入 LoRA：

```math
Q
=
X
\left(
W_0^Q+
\frac{\alpha}{r}B_QA_Q
\right)
```

具体加在哪些模块，是实际训练中的超参数选择。

---

## 7. LoRA 可以合并到原权重

训练后可以计算：

```math
W_{\mathrm{merged}}
=
W_0+\frac{\alpha}{r}BA
```

然后推理时直接使用：

```math
y=W_{\mathrm{merged}}x
```

这样标准 LoRA 合并后不需要增加额外序列长度，也可以避免额外的分支计算。

如果需要动态切换多个 LoRA，也可以选择不合并。

---

# 三十、Prefix-Tuning 与 LoRA 对比

| 方面 | Prefix-Tuning | LoRA |
|---|---|---|
| 基础模型参数 | 冻结 | 冻结 |
| 新学习的内容 | 连续 Prefix 向量 | 低秩权重变化 |
| 主要作用位置 | Attention 的 Key/Value 前缀 | 线性权重矩阵 |
| 是否增加可关注位置 | 是 | 否 |
| 是否增加上下文长度 | 会增加虚拟位置 | 不会 |
| 是否直接改变有效权重 | 不直接改变原权重 | 通过低秩更新改变有效权重 |
| 是否容易合并 | 通常不能像 LoRA 一样合并 | 可以合并 |
| 直觉 | 给模型任务专用提示 | 给模型权重增加小型修正 |
| 常见用途 | 任务控制、条件生成 | 广泛的领域适配和指令微调 |

最直观地记：

```text
Prefix-Tuning：
给模型每层一张任务提示纸

LoRA：
给部分权重增加一个低秩修正
```

---

# 三十一、它们与 In-Context Learning 的区别

## In-Context Learning

```text
基础模型参数：不更新
任务信息：放进 prompt
是否梯度训练：否
```

## Prefix-Tuning

```text
基础模型参数：冻结
Prefix 参数：更新
是否梯度训练：是
```

## LoRA

```text
基础模型参数：冻结
低秩矩阵 A、B：更新
是否梯度训练：是
```

## Full Fine-Tuning

```text
基础模型的大部分或全部参数：更新
是否梯度训练：是
```

所以：

> Prefix-Tuning 和 LoRA 都是真正的训练方法，需要损失、反向传播和梯度下降；它们不是普通 prompt，也不是 in-context learning。

---

# 三十二、PEFT 为什么降低训练显存

全参数微调通常要为大量参数保存：

- 参数；
- 梯度；
- 优化器一阶状态；
- 优化器二阶状态。

Prefix-Tuning 和 LoRA 只让少量新增参数参与训练，因此可以显著减少：

- 梯度存储；
- Adam 优化器状态；
- 每个任务需要保存的参数量。

但要注意：

> PEFT 不会自动按同样比例消除全部显存。

前向传播和反向传播中的激活值仍可能占用大量显存，特别是在：

- 模型很深；
- 序列很长；
- batch 很大；

的情况下。

---

# 三十三、三类预训练架构的最终对比

## Encoder：BERT

```text
双向 Self-Attention
+
Masked Language Modeling
```

优势：

- 适合理解完整文本；
- 每个位置可以利用左右上下文；
- 擅长分类、抽取、问答和序列标注。

限制：

- 不天然适合连续自回归生成。

---

## Encoder–Decoder：T5

```text
Encoder 双向理解
+
Decoder 自回归生成
```

优势：

- 同时适合理解输入和生成输出；
- 适合翻译、摘要、文本转换。

典型目标：

```math
\text{Span Corruption}
```

---

## Decoder：GPT

```text
Causal Masked Self-Attention
+
Next-Token Prediction
```

优势：

- 天然适合生成；
- 预训练方式和使用方式一致；
- 易于通过 prompt 和 in-context learning 使用；
- 具有很强的规模扩展能力。

---

# 三十四、Lecture 08 到 Lecture 09 的逻辑主线

```text
Lecture 08 建立 Transformer 架构
               ↓
随机初始化模型还不懂语言
               ↓
下游标注数据不足以从头训练
               ↓
使用海量文本预训练整个模型
               ↓
先使用 Subword Token 解决开放词表问题
               ↓
根据架构选择预训练目标
               ↓
Encoder：MLM → BERT
               ↓
Encoder–Decoder：Span Corruption → T5
               ↓
Decoder：Causal LM → GPT
               ↓
通过微调适配下游任务
               ↓
更大模型出现 In-Context Learning
               ↓
Scaling Laws 指导参数、数据与计算平衡
               ↓
模型学到语言、知识与统计规律
               ↓
同时可能继承偏见、隐私和版权风险
               ↓
为了降低微调成本
               ↓
补充：Prefix-Tuning 与 LoRA 等 PEFT 方法
```

---

# 三十五、常见误区

## 1. BERT 是否发明了双向 Transformer

不是。

原始 Transformer Encoder 本身就允许每个位置查看左右上下文。

BERT 的主要创新是使用 MLM 对这个 Encoder 进行大规模预训练。

---

## 2. BERT 是否等于完整 Transformer

不是。

完整原始 Transformer 有 Encoder 和 Decoder。

BERT 只有 Encoder，没有标准 Decoder 和 Cross-Attention。

---

## 3. BERT 的 `[MASK]` 是否会在所有实际任务中出现

通常不会。

`[MASK]` 主要用于 MLM 预训练。

---

## 4. GPT 是否没有 Transformer Decoder 的任何结构

GPT 使用 Decoder-style 的 Masked Self-Attention 和 FFN，但普通 GPT 没有单独 Encoder，因此也没有标准 Cross-Attention 子层。

---

## 5. In-Context Learning 是否更新参数

不更新。

它只是根据当前 prompt 中的示例改变模型的条件输入。

---

## 6. Prefix-Tuning 是否等于写一段自然语言 Prompt

不等于。

Prefix-Tuning 学习的是连续向量，不一定对应可读文字。

---

## 7. LoRA 是否直接训练完整的权重矩阵

不是。

LoRA 冻结原权重，只学习两个小矩阵形成的低秩更新。

---

## 8. PEFT 是否完全不需要反向传播

不是。

Prefix-Tuning 和 LoRA 都需要梯度下降，只是更新参数数量很少。

---

## 9. LoRA 是否一定只加在 Query 矩阵上

不是。

它可以加入 Query、Key、Value、输出投影或 FFN 等不同线性层，具体位置需要根据任务和实现选择。

---

# 三十六、最应该记住的内容

## 第一句

> 预训练是在海量自监督文本上先学习通用语言能力，再通过微调适配具体任务。

## 第二句

> 现代预训练不只学习词向量，而是训练 Transformer 中的大部分或全部参数，使表示能够随上下文变化。

## 第三句

> 架构决定预训练目标：Encoder 使用 MLM，Encoder–Decoder 使用 Span Corruption，Decoder 使用 Causal Language Modeling。

## 第四句

> Transformer Encoder 本身就是双向的；BERT 的双向性继承自 Encoder，BERT 的关键创新是 MLM 预训练。

## 第五句

> BERT 的输入由 Token、Position 和 Segment Embedding 相加，并使用 `[CLS]` 与 `[SEP]` 适配分类和句对任务。

## 第六句

> BERT 更适合理解和抽取，GPT 更适合自回归生成，T5 更适合输入到输出的文本转换。

## 第七句

> In-context learning 不更新参数，而是通过 prompt 中的示例让模型临时表现出某种任务行为。

## 第八句

> Scaling Laws 表明模型、数据和计算通常需要一起合理扩大，而不是只增加参数量。

## 第九句

> Prefix-Tuning 冻结基础模型，并在 Attention 中加入可训练的虚拟 Prefix。

## 第十句

> LoRA 冻结原权重，只学习低秩更新：

```math
\Delta W
=
\frac{\alpha}{r}BA
```

## 第十一句

> Prefix-Tuning 更像给模型任务提示，LoRA 更像给模型权重增加小型低秩修正。

## 第十二句

> 预训练会学习知识和语言规律，也可能继承训练数据中的偏见、隐私和版权问题。
