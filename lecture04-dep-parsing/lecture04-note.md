# Lecture 04 笔记：依存句法分析与神经解析器

> 本讲的核心问题：**单词已经可以表示成向量了，但一个句子的意思还取决于这些词之间怎样连接。依存句法分析就是要找出“谁依赖谁、是什么关系”。**

---

## 1. 为什么学完词向量以后，还要学习句子结构

前几讲主要解决了两个问题：

1. 怎样把离散的单词表示成可以计算的向量；
2. 怎样用神经网络、损失函数和反向传播训练分类器。

但一个句子不是一堆彼此独立的词。

例如：

```text
dog bites man
man bites dog
```

两句话使用了几乎相同的单词，但“谁咬谁”完全不同。

所以仅仅知道：

```text
dog 的向量
bites 的向量
man 的向量
```

还不够。模型还需要理解：

- 哪个词是动作；
- 谁是动作的执行者；
- 谁是动作的承受者；
- 哪个形容词修饰哪个名词；
- 哪个介词短语应该连接到哪个词。

因此，Lecture 04 开始研究：

> **怎样给句子中的词建立有方向、有类型的句法关系。**

---

## 2. 词向量、词性和依存关系不是一回事

以句子为例：

```text
The dog chased cats.
```

### 2.1 词向量

词向量回答的是：

> 这个词大致表示什么？它和哪些词语义相近？

例如：

```text
dog → 一个稠密向量
cat → 一个稠密向量
```

由于 `dog` 和 `cat` 经常出现在相似语境中，它们的向量可能比较接近。

### 2.2 词性标注

词性回答的是：

> 这个词在当前句子里属于什么语法类别？

```text
The      DET
 dog     NOUN
 chased  VERB
 cats    NOUN
```

### 2.3 依存关系

依存关系回答的是：

> 这个词依赖哪个词？它们之间是什么语法关系？

```text
ROOT    → chased   root
chased  → dog      nsubj
dog     → The      det
chased  → cats     obj
```

所以：

```text
dog 是 NOUN             ← 词性
chased → dog, nsubj      ← 依存关系
```

Lecture 04 的主要目标不是预测词性，而是构造依存结构。词性可以作为解析器的输入特征之一。

---

## 3. 什么是依存结构

依存结构可以理解成一张“句子内部的关系图”。

更严格地说，它通常是一棵**有向、有标签的树**。

以句子：

```text
The dog chased cats.
```

为例：

```text
             ROOT
               │
               ▼
             chased
             /    \
       nsubj/      \obj
           ▼        ▼
          dog      cats
           │
       det │
           ▼
          The
```

每条边包含三个部分：

```text
head → dependent, relation
```

例如：

```text
chased → dog, nsubj
```

表示：

- `chased` 是 head，也就是中心词或支配词；
- `dog` 是 dependent，也就是依赖词；
- `nsubj` 表示 `dog` 是 `chased` 的主语。

常见关系包括：

```text
nsubj   主语
obj     宾语
det     限定词
amod    形容词修饰
root    句子根节点关系
```

### 一棵正常依存树通常满足

- 除根节点外，每个词恰好有一个 head；
- 整句话通常只有一个词直接依赖 `ROOT`；
- 不能出现循环；
- 所有词最终连接成一棵完整的树。

例如下面这种结构不合法：

```text
A → B
B → A
```

因为它形成了环。

---

## 4. 为什么依存结构很重要

句子的真正含义不仅由单词决定，也由连接方式决定。

例如：

```text
Scientists count whales from space.
```

`from space` 可能连接到 `count`：

```text
count ← from space
```

意思是：

> 科学家从太空中数鲸鱼。

也可能连接到 `whales`：

```text
whales ← from space
```

意思就像：

> 科学家数那些来自太空的鲸鱼。

单词完全一样，但连接位置不同，句子含义就不同。

这类问题叫 attachment，也就是“附着到哪里”。

---

## 5. Constituency 和 Dependency 的区别

### 5.1 Constituency：短语结构

短语结构分析关注：

> 哪些词组合成一个短语？短语内部还包含哪些更小的短语？

例如：

```text
[NP The big cat] [VP ate [NP fish]]
```

它通常会引入 `NP`、`VP` 等额外的短语节点。

### 5.2 Dependency：依存结构

依存分析直接连接单词：

```text
ate → cat
ate → fish
cat → The
cat → big
```

它关注：

> 哪个词是中心词，哪个词依赖它？

Lecture 04 后半部分的重点是 Dependency Parsing。

---

## 6. 依存结构是结果，解析算法是找结果的方法

要区分三个层次。

### 第一层：最终要得到什么

```text
依存树
```

也就是：

```text
head → dependent + relation label
```

### 第二层：怎样找到这棵树

常见方法包括：

```text
Transition-based Parsing
Graph-based Parsing
```

### 第三层：怎样判断一个动作或一条边好不好

可以使用：

```text
人工规则
线性模型
神经网络
```

因此：

```text
依存结构
    ↑ 最终输出

Transition-based / Graph-based
    ↑ 搜索或构造依存树的方法

神经网络
    ↑ 给动作或依存边打分的模型
```

---

## 7. Transition-based Parsing 是什么

Transition-based Parsing 把构造依存树看成一连串离散动作。

解析器维护三个部分：

```math
(\sigma,\beta,A)
```

其中：

- $\sigma$：stack，栈；
- $\beta$：buffer，尚未处理的词；
- $A$：已经建立的依存边。

初始状态通常是：

```text
栈：     [ROOT]
缓冲区： [句子中的所有词]
依存边： {}
```

然后不断执行动作，直到句法树完成。

---

## 8. Transition-based Parser 的三个基本动作

### 8.1 SHIFT

把 buffer 最前面的词移动到 stack 顶部。

```text
原来：
栈：[ROOT]
缓冲区：[I, ate, fish]

SHIFT 后：
栈：[ROOT, I]
缓冲区：[ate, fish]
```

SHIFT 不建立依存关系，只是把一个词送入当前工作区。

### 8.2 LEFT-ARC

假设栈顶两个词为：

```text
[..., A, B]
```

LEFT-ARC 建立：

```text
B → A
```

即右边的词成为左边词的 head，然后移除左边词。

可以记成：

> **右边指向左边，删除左边。**

### 8.3 RIGHT-ARC

假设栈顶两个词为：

```text
[..., A, B]
```

RIGHT-ARC 建立：

```text
A → B
```

即左边的词成为右边词的 head，然后移除右边词。

可以记成：

> **左边指向右边，删除右边。**

---

## 9. 完整例子：I ate fish

目标依存结构：

```text
ROOT → ate
ate  → I      nsubj
ate  → fish   obj
```

### 初始状态

```text
栈：     [ROOT]
缓冲区： [I, ate, fish]
依存边： {}
```

### 第一步：SHIFT

```text
栈：     [ROOT, I]
缓冲区： [ate, fish]
```

### 第二步：SHIFT

```text
栈：     [ROOT, I, ate]
缓冲区： [fish]
```

现在 `I` 是 `ate` 的主语，所以执行：

### 第三步：LEFT-ARC-nsubj

```text
ate → I
```

状态变为：

```text
栈：     [ROOT, ate]
缓冲区： [fish]
依存边： {ate → I, nsubj}
```

### 第四步：SHIFT

```text
栈：     [ROOT, ate, fish]
缓冲区： []
```

### 第五步：RIGHT-ARC-obj

```text
ate → fish
```

状态变为：

```text
栈：     [ROOT, ate]
缓冲区： []
```

### 第六步：RIGHT-ARC-root

```text
ROOT → ate
```

最终得到完整依存树。

---

## 10. 神经解析器到底做什么

神经网络并不是一次性直接生成整棵依存树。

在 Transition-based Parser 中，神经网络做的是：

> **根据当前 stack、buffer 和已有依存边，预测下一步应该执行哪个动作。**

例如当前状态是：

```text
栈：     [ROOT, dog, chased]
缓冲区： [cats]
```

模型会查看：

- 栈顶词；
- 栈中第二个词；
- buffer 第一个词；
- 它们的词性；
- 已经建立的孩子和依存标签；
- 这些项目对应的 embedding。

然后把这些表示拼接成输入：

```math
x=
[
 e_{\text{word}};
 e_{\text{POS}};
 e_{\text{dependency}};
 \cdots
]
```

送入前馈神经网络：

```math
h=\mathrm{ReLU}(Wx+b_1)
```

再经过 Softmax 得到动作概率：

```math
P(\text{action}\mid\text{当前状态})
=
\mathrm{softmax}(Uh+b_2)
```

输出可能是：

```text
SHIFT                0.05
LEFT-ARC-nsubj       0.90
RIGHT-ARC-obj        0.05
```

于是模型执行：

```text
LEFT-ARC-nsubj
```

建立：

```text
chased → dog, nsubj
```

然后更新解析状态，继续预测下一步动作。

---

## 11. Transition-based 不等于神经解析器

这是非常重要的区分。

### Transition-based 描述的是

> 怎样通过一系列动作构造依存树。

动作包括：

```text
SHIFT
LEFT-ARC
RIGHT-ARC
```

### Neural 描述的是

> 用什么模型判断哪个动作更好。

动作分类器可以是：

- 人工规则；
- 线性分类器；
- 最大熵模型；
- 神经网络。

因此可以存在：

```text
传统 Transition-based Parser
神经 Transition-based Parser
```

Lecture 04 重点讲的是：

```text
Neural Transition-based Dependency Parser
```

也就是用神经网络作为动作分类器。

---

## 12. Graph-based Parsing 是什么

Graph-based Parser 不通过 SHIFT、LEFT-ARC、RIGHT-ARC 一步步构造树。

它的思路是：

> 先给句子中所有可能的依存边打分，再从整体上选出一棵总分最高的合法依存树。

例如对 `dog`，可能的 head 有：

```text
ROOT   → dog
The    → dog
chased → dog
cats   → dog
```

模型会给每条边打分：

```text
ROOT   → dog      0.1
The    → dog     -0.7
chased → dog      4.8
cats   → dog     -1.2
```

一般可以把一条候选边的分数写成：

```math
s(i\rightarrow j,r)
```

其中：

- $i$ 是 head；
- $j$ 是 dependent；
- $r$ 是依存关系标签。

一棵树的总分为：

```math
S(T)
=
\sum_{(i\rightarrow j,r)\in T}
s(i\rightarrow j,r)
```

然后寻找：

```math
T^*
=
\arg\max_{T\in\mathcal T}S(T)
```

意思是：

> 在所有合法依存树中，寻找总分最高的一棵。

---

## 13. Transition-based 和 Graph-based 的区别

### Transition-based

它问：

> 当前状态下，下一步应该做什么？

```text
当前状态
   ↓
预测 SHIFT / LEFT-ARC / RIGHT-ARC
   ↓
更新状态
   ↓
继续预测
```

优点：

- 速度快；
- 过程直观；
- 每一步都可以看成分类问题。

缺点：

- 前面一旦做错，后面可能无法修正；
- greedy 模式容易产生错误累积。

### Graph-based

它问：

> 每条可能的依存边有多合理？怎样组合成整体最好的树？

```text
给所有候选边打分
       ↓
全局寻找总分最高的合法树
```

优点：

- 更容易考虑整棵树的全局质量；
- 不完全依赖某一个局部动作。

缺点：

- 候选边很多；
- 搜索通常更复杂；
- 计算开销可能更大。

---

## 14. Graph-based 和神经网络也不对立

不能错误地理解为：

```text
Transition-based = 神经解析器
Graph-based      = 非神经解析器
```

正确的理解是有两个独立维度。

### 维度一：怎样搜索依存树

```text
Transition-based
Graph-based
```

### 维度二：怎样给动作或边打分

```text
人工规则
线性模型
神经网络
```

所以这些组合都可能存在：

| 搜索方式 | 打分方式 |
|---|---|
| Transition-based | 传统线性分类器 |
| Transition-based | 神经网络分类器 |
| Graph-based | 传统特征模型 |
| Graph-based | 神经网络边打分器 |

现代 Graph-based Parser 也可以完全由神经网络完成候选边打分。

---

## 15. 神经解析器为什么比传统稀疏特征方法更自然

传统解析器常使用大量人工设计的离散特征：

```text
栈顶单词是什么
栈顶词的词性是什么
buffer 第一个词是什么
某个词的左孩子是什么
两个词相距多远
```

这些特征通常非常稀疏，而且相似词之间不能自然共享知识。

例如传统模型会把：

```text
cat
dog
```

看成两个完全不同的离散特征。

神经网络使用稠密 embedding 后，`cat` 和 `dog` 的表示可以比较接近，因此模型在一个词上学到的语法规律，也可能迁移到另一个相似词上。

此外，带非线性的神经网络还能自动学习复杂的特征组合，而不需要人为枚举所有组合。

---

## 16. Greedy Parsing 的问题

最简单的 Transition-based Parser 每一步只选当前概率最大的动作，这叫：

```math
\text{greedy decoding}
```

问题是：

> 前面一旦选错，后面可能无法修复。

例如本来应该 SHIFT，却错误执行 LEFT-ARC，那么错误的依存关系可能已经无法撤销。

常见改进方法包括：

- Beam Search：同时保留多个较好的动作序列；
- 全局训练：评价整条动作序列；
- 使用更强的上下文表示模型。

---

## 17. 如何评价依存解析器

### 17.1 UAS

UAS 是 Unlabeled Attachment Score。

它只检查：

> 每个词连接到的 head 是否正确？

```math
\text{UAS}
=
\frac{\text{head 正确的词数}}{\text{总词数}}
```

### 17.2 LAS

LAS 是 Labeled Attachment Score。

它要求：

> head 和依存关系标签都正确。

```math
\text{LAS}
=
\frac{\text{head 和 label 都正确的词数}}{\text{总词数}}
```

例如正确答案为：

```text
ate → fish, obj
```

模型预测：

```text
ate → fish, nsubj
```

那么：

- head 正确，所以 UAS 算对；
- label 错误，所以 LAS 算错。

通常有：

```math
\text{LAS}\leq\text{UAS}
```

---

## 18. 现代大模型还需要单独训练依存解析器吗

通常不需要。

现代大模型一般不会先单独训练 Word2Vec，再训练一个独立的依存解析器，然后把它们拼起来。

它会把：

- token embedding；
- Attention；
- 前馈网络；
- 输出层；

等大量参数放在同一个模型中，通过“预测下一个 token”等目标进行端到端训练。

在这个过程中：

- 词的表示会被学习；
- 词与词之间的语法、语义关系也会被一起学习；
- 依存结构通常作为一种内部隐式能力出现，而不一定显式输出成一棵树。

不过依存解析器仍然可以作为独立工具，用于句法分析、信息抽取、语言学研究、错误分析等任务。

---

## 19. 那为什么还要学习词向量和依存结构

学习词向量，是为了理解：

> 模型怎样把离散文字变成可以计算、比较和学习的数值表示。

学习依存结构，是为了理解：

> 单词进入句子以后，怎样通过“谁修饰谁、谁是主语、谁是宾语”等关系组合出整体含义。

现代大模型虽然通常不会显式运行独立依存解析器，但它仍然必须在内部学习类似的词义和句法关系。

因此学习这些内容的价值是：

- 理解 NLP 从单词表示发展到句子理解的过程；
- 理解一个模型真正需要捕捉哪些语言结构；
- 为后续学习 RNN、Attention 和 Transformer 打基础；
- 避免只把后面的模型理解成一堆矩阵乘法。

---

## 20. 本讲最核心的几句话

1. **词向量表示一个词大致是什么意思，但句子的含义还取决于词与词之间的结构。**
2. **依存结构就是给每个词寻找 head，并标出它们之间的语法关系。**
3. **Transition-based Parser 通过连续预测动作逐步构造依存树。**
4. **Graph-based Parser 先给候选依存边打分，再整体选择最好的树。**
5. **Transition-based 和 Graph-based 是搜索方法，神经网络是给动作或边打分的工具。**
6. **依存结构是最终答案，解析算法是寻找答案的方法。**
7. **现代大模型通常隐式学习句法结构，但理解依存分析有助于看懂模型到底需要学习什么。**

---

## 21. 一张总流程图

```text
单词序列
   ↓
每个词得到 embedding
   ↓
需要理解词与词之间的语法关系
   ↓
目标：得到依存树
   ↓
┌──────────────────────────────┐
│ Transition-based             │
│ 当前状态 → 预测下一动作       │
│ SHIFT / LEFT-ARC / RIGHT-ARC │
└──────────────────────────────┘
            或
┌──────────────────────────────┐
│ Graph-based                  │
│ 给候选依存边打分             │
│ 全局选择总分最高的合法树      │
└──────────────────────────────┘
   ↓
得到：谁依赖谁 + 依存关系标签
```

