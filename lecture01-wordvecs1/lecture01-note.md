# CS224N Lecture 01 学习笔记：Word2Vec、Softmax、梯度推导与高效训练

> 本笔记主要整理 Lecture 01 中关于 Skip-gram Word2Vec、Softmax 目标函数和梯度推导的内容，并补充窗口边界、Negative Sampling 和 Hierarchical Softmax。
>

---

## 1. Word2Vec 的核心任务

Word2Vec 不会直接规定一个词应该处于向量空间的哪个坐标，而是通过预测任务学习词向量。

Skip-gram 的训练任务是：

> 给定一个中心词，预测它附近实际出现的上下文词。

假设句子是：

```text
I love natural language processing
```

中心词是 `natural`，窗口半径是二，那么训练时会形成四个中心词—上下文词训练对：

```text
(natural, I)
(natural, love)
(natural, language)
(natural, processing)
```

一个训练对记作：

$$
(c,o)
$$

其中：

$$
c:	ext{当前中心词}
$$

$$
o:	ext{当前真实出现的上下文词}
$$

这里的核心思想是：

> 如果两个词经常出现在相似的上下文中，训练会使它们获得相似或相关的向量表示。

---

## 2. Skip-gram 的窗口与训练样本

### 2.1 总目标函数

Lecture 01 中的 Skip-gram 目标函数是：

$$
J(\theta)
=
-\frac{1}{T}
\sum_{t=1}^{T}
\sum_{\substack{-m\le j\le m\\j\ne 0}}
\log P(w_{t+j}\mid w_t;\theta)
$$

各个符号的含义如下。

$$
T:	ext{语料中的位置总数}
$$

$$
t:	ext{当前中心词所在的位置}
$$

$$
w_t:	ext{第 }t\text{ 个位置上的中心词}
$$

$$
m:	ext{窗口半径}
$$

$$
j:	ext{相对于中心位置的偏移量}
$$

$$
w_{t+j}:	ext{偏移 }j\text{ 后得到的上下文词}
$$

$$
\theta:	ext{模型的全部可训练参数}
$$

内层求和表示：对于每一个中心词，都考虑它左右窗口内的上下文词。

---

### 2.2 窗口半径为二时使用哪些位置

当窗口半径为：

$$
m=2
$$

允许的偏移量是：

$$
j\in\{-2,-1,1,2\}
$$

这里没有零，因为目标函数明确要求：

$$
j\ne 0
$$

因此，中心位置本身不会作为自己的上下文位置。

---

### 2.3 会不会使用中心词自己

不会使用同一个位置上的中心词自己，因为：

$$
j=0
$$

被排除了。

但是，这只排除同一个位置，不排除相同的词形出现在另一个位置。

例如：

```text
very very good
```

第一个 `very` 是中心词时，第二个 `very` 是另一个 token，因此下面的训练对是合法的：

```text
(very, very)
```

也就是说：

> 排除的是中心位置，不是禁止中心词与上下文词拥有相同的字符串。

---

### 2.4 句首和句尾如何处理

实际构造训练样本时，边界处的窗口会自然截断，只使用真实存在的位置。

例如，窗口半径是：

$$
m=2
$$

句子的第一个词作为中心词时，左边没有词，因此只使用右边最多两个词。

有效上下文位置可以写成：

$$
\left\{
 w_{t+j}
 \ \middle|\ 
 -m\le j\le m,
 \ j\ne 0,
 \ 1\le t+j\le T
\right\}
$$

因此，句首第一个词通常仍然可以作为中心词，只是它拥有的上下文数量少于句子中间的词。

需要区分两件事：

> 窗口决定哪些词构成真实训练目标；Softmax 决定真实目标需要与哪些候选词竞争。

---

## 3. 为什么每个词有两个向量

对于词表中的每一个词，Skip-gram 定义两套向量。

$$
v_w:	ext{词 }w\text{ 作为中心词时使用的向量}
$$

$$
u_w:	ext{词 }w\text{ 作为上下文候选词时使用的向量}
$$

例如单词 `banking`：

$$
v_{\text{banking}}:	ext{当 banking 是中心词时使用}
$$

$$
u_{\text{banking}}:	ext{当 banking 是上下文候选词时使用}
$$

如果词表大小为：

$$
|V|
$$

每个向量的维度为：

$$
d
$$

那么模型大约包含：

$$
2|V|d
$$

个标量参数。

全部参数可以记为：

$$
\theta
=
\left\{
 v_w,u_w\mid w\in V
\right\}
$$

---

## 4. Softmax 的核心思想

给定一个中心词，模型要给整个词表中的每个候选上下文词分配一个概率。

### 4.1 先计算候选词的匹配分数

对于任意候选词，计算点积：

$$
s_w=u_w^{\top}v_c
$$

其中：

$$
c:	ext{当前中心词}
$$

$$
w:	ext{词表中的一个候选上下文词}
$$

$$
v_c:	ext{中心词 }c\text{ 的中心向量}
$$

$$
u_w:	ext{候选词 }w\text{ 的上下文向量}
$$

点积越大，模型就越倾向于认为候选词和中心词匹配。

但是，点积可以是任意实数，还不是概率。

---

### 4.2 指数化

将分数指数化：

$$
\exp(s_w)
=
\exp(u_w^{\top}v_c)
$$

指数化有两个主要作用：

一是使所有权重为正；二是放大较大分数和较小分数之间的差距。

---

### 4.3 对整个词表归一化

真实上下文词的条件概率为：

$$
P(o\mid c)
=
\frac{\exp(u_o^{\top}v_c)}
{\sum_{w\in V}\exp(u_w^{\top}v_c)}
$$

其中：

$$
o:	ext{当前真实上下文词}
$$

$$
V:	ext{整个词表集合}
$$

分子是正确词的未归一化权重：

$$
\exp(u_o^{\top}v_c)
$$

分母是整个词表所有候选词权重之和：

$$
\sum_{w\in V}\exp(u_w^{\top}v_c)
$$

归一化后满足：

$$
\sum_{w\in V}P(w\mid c)=1
$$

所以 Softmax 的核心思想可以概括为：

> 先为每个候选词计算匹配分数，再将所有候选词的分数转换成一个总和为一的概率分布。

---

### 4.4 分母使用窗口还是整个词表

分母使用的是整个词表：

$$
V
$$

不是当前窗口中的几个词。

因此：

> 窗口负责选择正确答案；整个词表负责提供候选答案。

假设窗口中真实出现的是 `sat`，那么分子使用：

$$
u_{\text{sat}}
$$

但是分母仍然包括词表中的全部候选词，例如：

$$
\exp(u_{\text{cat}}^{\top}v_c)
+
\exp(u_{\text{sat}}^{\top}v_c)
+
\exp(u_{\text{on}}^{\top}v_c)
+
\cdots
$$

---

## 5. 重要符号说明

### 5.1 词表与语料位置

$$
V:	ext{整个词表集合}
$$

$$
|V|:	ext{词表中的词类型数量}
$$

$$
T:	ext{训练语料中的位置总数}
$$

$$
t:	ext{当前中心位置}
$$

$$
w_t:	ext{位置 }t\text{ 上的词}
$$

---

### 5.2 窗口符号

$$
m:	ext{窗口半径}
$$

$$
j:	ext{相对中心位置的偏移量}
$$

$$
w_{t+j}:	ext{偏移位置上的上下文词}
$$

---

### 5.3 单个训练对的符号

$$
c:	ext{当前中心词}
$$

$$
o:	ext{当前真实上下文词}
$$

$$
v_c:	ext{中心词 }c\text{ 的中心向量}
$$

$$
u_o:	ext{真实上下文词 }o\text{ 的上下文向量}
$$

---

### 5.4 求和与求导时的符号

$$
w:	ext{当前选定并准备分析的任意候选词}
$$

$$
u_w:	ext{候选词 }w\text{ 的上下文向量}
$$

$$
x:	ext{遍历整个词表时使用的临时求和下标}
$$

$$
u_x:	ext{求和遍历到词 }x\text{ 时使用的上下文向量}
$$

关键区别是：

$$
o:	ext{真实答案}
$$

$$
w:	ext{当前准备对其向量求导的候选词}
$$

$$
x:	ext{求和过程中依次遍历的临时变量}
$$

求和下标本身没有特殊语义。因此：

$$
\sum_{x\in V}\exp(u_x^{\top}v_c)
=
\sum_{i\in V}\exp(u_i^{\top}v_c)
$$

只是换了一个临时字母，数学含义完全相同。

---

## 6. 从最大似然到负对数损失

### 6.1 整个语料的似然

模型希望真实上下文词在给定中心词时都拥有较高概率，因此整个语料的似然可以写成：

$$
L(\theta)
=
\prod_{t=1}^{T}
\prod_{\substack{-m\le j\le m\\j\ne 0}}
P(w_{t+j}\mid w_t;\theta)
$$

训练希望最大化：

$$
L(\theta)
$$

---

### 6.2 为什么要取对数

乘积不方便求导和数值计算，因此取对数：

$$
\log L(\theta)
=
\sum_{t=1}^{T}
\sum_{\substack{-m\le j\le m\\j\ne 0}}
\log P(w_{t+j}\mid w_t;\theta)
$$

由于对数函数单调递增，最大化原似然和最大化对数似然具有相同的最优点。

---

### 6.3 为什么前面加负号

机器学习通常把问题写成最小化损失，因此定义负平均对数似然：

$$
J(\theta)
=
-\frac{1}{T}
\sum_{t=1}^{T}
\sum_{\substack{-m\le j\le m\\j\ne 0}}
\log P(w_{t+j}\mid w_t;\theta)
$$

核心思想是：

> 如果真实上下文词的预测概率很小，它的负对数损失就很大；训练会推动模型提高真实词的概率。

---

## 7. 单个训练对的损失

为了推导梯度，先只研究一个训练对：

$$
(c,o)
$$

单样本负对数损失定义为：

$$
J_{c,o}
=
-\log P(o\mid c)
$$

Softmax 概率是：

$$
P(o\mid c)
=
\frac{\exp(u_o^{\top}v_c)}
{\sum_{x\in V}\exp(u_x^{\top}v_c)}
$$

定义 Softmax 分母：

$$
Z
=
\sum_{x\in V}\exp(u_x^{\top}v_c)
$$

于是：

$$
J_{c,o}
=
-\log\left(
\frac{\exp(u_o^{\top}v_c)}{Z}
\right)
$$

利用对数商法则：

$$
\log\left(\frac{a}{b}\right)
=
\log a-\log b
$$

以及：

$$
\log\exp(z)=z
$$

可得：

$$
J_{c,o}
=
-u_o^{\top}v_c
+
\log\sum_{x\in V}\exp(u_x^{\top}v_c)
$$

这个式子是后续推导的核心。

第一项：

$$
-u_o^{\top}v_c
$$

会推动真实中心词和真实上下文词的点积增大。

第二项：

$$
\log\sum_{x\in V}\exp(u_x^{\top}v_c)
$$

表示所有候选词之间的竞争和归一化。

---

## 8. 对中心词向量求梯度

现在对中心词向量求导：

$$
\frac{\partial J_{c,o}}{\partial v_c}
$$

从单样本损失出发：

$$
J_{c,o}
=
-u_o^{\top}v_c+
\log Z
$$

---

### 8.1 第一项的导数

$$
\frac{\partial}{\partial v_c}
\left(-u_o^{\top}v_c\right)
=
-u_o
$$

原因是点积展开为：

$$
u_o^{\top}v_c
=
\sum_{i=1}^{d}(u_o)_i(v_c)_i
$$

对整个向量求梯度后，得到：

$$
u_o
$$

再保留原式中的负号，就得到：

$$
-u_o
$$

---

### 8.2 第二项的导数

根据链式法则：

$$
\frac{\partial}{\partial v_c}\log Z
=
\frac{1}{Z}
\frac{\partial Z}{\partial v_c}
$$

而：

$$
Z
=
\sum_{x\in V}\exp(u_x^{\top}v_c)
$$

所以：

$$
\frac{\partial Z}{\partial v_c}
=
\sum_{x\in V}
\frac{\partial}{\partial v_c}
\exp(u_x^{\top}v_c)
$$

对其中一项使用链式法则：

$$
\frac{\partial}{\partial v_c}
\exp(u_x^{\top}v_c)
=
\exp(u_x^{\top}v_c)
\frac{\partial}{\partial v_c}
(u_x^{\top}v_c)
$$

又因为：

$$
\frac{\partial}{\partial v_c}
(u_x^{\top}v_c)
=
u_x
$$

因此：

$$
\frac{\partial Z}{\partial v_c}
=
\sum_{x\in V}
\exp(u_x^{\top}v_c)u_x
$$

代回对数的导数：

$$
\frac{\partial}{\partial v_c}\log Z
=
\frac{
\sum_{x\in V}\exp(u_x^{\top}v_c)u_x
}
{
\sum_{w\in V}\exp(u_w^{\top}v_c)
}
$$

将公共分母移入求和：

$$
\frac{\partial}{\partial v_c}\log Z
=
\sum_{x\in V}
\frac{
\exp(u_x^{\top}v_c)
}
{
\sum_{w\in V}\exp(u_w^{\top}v_c)
}
u_x
$$

前面的分数正是：

$$
P(x\mid c)
$$

所以：

$$
\frac{\partial}{\partial v_c}\log Z
=
\sum_{x\in V}P(x\mid c)u_x
$$

---

### 8.3 合并两部分

最终得到：

$$
\frac{\partial J_{c,o}}{\partial v_c}
=
\sum_{x\in V}P(x\mid c)u_x-u_o
$$

其中：

$$
\sum_{x\in V}P(x\mid c)u_x
$$

是模型按照当前预测概率，对所有候选上下文向量计算的加权平均。

它也可以写成期望：

$$
\mathbb{E}_{x\sim P(\cdot\mid c)}[u_x]
$$

因此，中心向量梯度的核心思想是：

$$
\frac{\partial J}{\partial v_c}
=
\text{模型预测的上下文向量期望}
-
\text{真实上下文向量}
$$

如果研究的是对数似然而不是负对数损失，那么符号相反：

$$
\frac{\partial\log P(o\mid c)}{\partial v_c}
=
u_o-
\sum_{x\in V}P(x\mid c)u_x
$$

也就是：

$$
\text{对数似然梯度}
=
\text{observed}-\text{expected}
$$

而负对数损失是：

$$
\text{负对数损失梯度}
=
\text{expected}-\text{observed}
$$

---

## 9. 对上下文向量求梯度

这一部分最容易被符号绕晕。

现在的问题不是只对真实词向量求导，而是：

> 从词表中任意选定一个候选词，求损失对这个候选词上下文向量的梯度。

当前选定的候选词记作：

$$
w
$$

它对应的上下文向量是：

$$
u_w
$$

要求的梯度是：

$$
\frac{\partial J_{c,o}}{\partial u_w}
$$

仍然从：

$$
J_{c,o}
=
-u_o^{\top}v_c
+
\log\sum_{x\in V}\exp(u_x^{\top}v_c)
$$

出发。

---

### 9.1 为什么会出现求和下标

Softmax 分母包含整个词表：

$$
\sum_{x\in V}\exp(u_x^{\top}v_c)
$$

这里的：

$$
x
$$

只是求和用的临时下标。

例如词表是：

$$
V
=
\{\text{cat},\text{sat},\text{on},\text{mat}\}
$$

那么分母展开为：

$$
\exp(u_{\text{cat}}^{\top}v_c)
+
\exp(u_{\text{sat}}^{\top}v_c)
+
\exp(u_{\text{on}}^{\top}v_c)
+
\exp(u_{\text{mat}}^{\top}v_c)
$$

所以：

$$
u_x
$$

只是表示求和进行到候选词：

$$
x
$$

时使用的上下文向量。

---

### 9.2 条件相等是什么意思

当前真实上下文词是：

$$
o
$$

当前准备对其向量求导的候选词是：

$$
w
$$

条件：

$$
w=o
$$

表示：当前选中的候选词恰好就是真实答案。

例如当前训练对是：

$$
(c,o)
=
(\text{cat},\text{sat})
$$

当研究：

$$
u_{\text{sat}}
$$

时，有：

$$
w=o=\text{sat}
$$

当研究：

$$
u_{\text{on}}
$$

时，有：

$$
w=\text{on}\ne o
$$

因此：

$$
w=o
$$

不是新变量，也不是说两个向量偶然相等，而是在判断两个词表条目是否是同一个词。

---

### 9.3 第一项对上下文向量的导数

第一项是：

$$
-u_o^{\top}v_c
$$

它只含有真实上下文词对应的向量。

因此：

$$
\frac{\partial}{\partial u_w}
\left(-u_o^{\top}v_c\right)
=
\begin{cases}
-v_c,&w=o\\
0,&w\ne o
\end{cases}
$$

用指示函数可以统一写成：

$$
-\mathbf{1}[w=o]v_c
$$

指示函数定义为：

$$
\mathbf{1}[w=o]
=
\begin{cases}
1,&w=o\\
0,&w\ne o
\end{cases}
$$

它的作用只是把两种情况压缩进同一个公式。

---

### 9.4 第二项对上下文向量的导数

令：

$$
Z
=
\sum_{x\in V}\exp(u_x^{\top}v_c)
$$

根据链式法则：

$$
\frac{\partial\log Z}{\partial u_w}
=
\frac{1}{Z}
\frac{\partial Z}{\partial u_w}
$$

求和中只有满足：

$$
x=w
$$

的那一项真正含有当前变量：

$$
u_w
$$

所以：

$$
\frac{\partial Z}{\partial u_w}
=
\exp(u_w^{\top}v_c)v_c
$$

因此：

$$
\frac{\partial\log Z}{\partial u_w}
=
\frac{
\exp(u_w^{\top}v_c)
}
{
\sum_{x\in V}\exp(u_x^{\top}v_c)
}
v_c
$$

分数部分正是：

$$
P(w\mid c)
$$

于是：

$$
\frac{\partial\log Z}{\partial u_w}
=
P(w\mid c)v_c
$$

---

### 9.5 合并两部分

最终得到：

$$
\frac{\partial J_{c,o}}{\partial u_w}
=
\left(
P(w\mid c)-\mathbf{1}[w=o]
\right)v_c
$$

这个公式最好拆成两种情况理解。

---

### 9.6 正确上下文词的情况

当：

$$
w=o
$$

指示函数等于：

$$
\mathbf{1}[w=o]=1
$$

因此：

$$
\frac{\partial J}{\partial u_o}
=
\left(P(o\mid c)-1\right)v_c
$$

梯度下降更新为：

$$
u_o
\leftarrow
u_o-
\eta\left(P(o\mid c)-1\right)v_c
$$

因为概率通常小于一，所以系数通常为负。减去负方向后，会把真实上下文向量朝中心词向量方向拉近，从而增大正确词的点积。

---

### 9.7 错误候选词的情况

当：

$$
w\ne o
$$

指示函数等于：

$$
\mathbf{1}[w=o]=0
$$

所以：

$$
\frac{\partial J}{\partial u_w}
=
P(w\mid c)v_c
$$

梯度下降更新为：

$$
u_w
\leftarrow
u_w-
\eta P(w\mid c)v_c
$$

这会降低错误候选词与中心词的匹配程度。

一个错误词当前被分配的概率越大：

$$
P(w\mid c)
$$

它受到的纠正力度就越大。

---

## 10. 一个完整例子

当前训练对是：

$$
(c,o)
=
(\text{cat},\text{sat})
$$

词表是：

$$
V
=
\{\text{cat},\text{sat},\text{on},\text{mat}\}
$$

正确词概率为：

$$
P(\text{sat}\mid\text{cat})
=
\frac{
\exp(u_{\text{sat}}^{\top}v_{\text{cat}})
}
{
\exp(u_{\text{cat}}^{\top}v_{\text{cat}})
+
\exp(u_{\text{sat}}^{\top}v_{\text{cat}})
+
\exp(u_{\text{on}}^{\top}v_{\text{cat}})
+
\exp(u_{\text{mat}}^{\top}v_{\text{cat}})
}
$$

对正确上下文向量的梯度是：

$$
\frac{\partial J}{\partial u_{\text{sat}}}
=
\left(
P(\text{sat}\mid\text{cat})-1
\right)v_{\text{cat}}
$$

对错误候选词 `on` 的上下文向量的梯度是：

$$
\frac{\partial J}{\partial u_{\text{on}}}
=
P(\text{on}\mid\text{cat})v_{\text{cat}}
$$

对错误候选词 `mat` 的上下文向量的梯度是：

$$
\frac{\partial J}{\partial u_{\text{mat}}}
=
P(\text{mat}\mid\text{cat})v_{\text{cat}}
$$

训练的总体效果是：

> 把正确上下文词拉向中心词，同时把模型当前错误偏好的候选词推远。

---

## 11. 矩阵形式的 Softmax 与交叉熵

将所有上下文向量按行组成矩阵：

$$
U
=
\begin{bmatrix}
u_1^{\top}\\
u_2^{\top}\\
\vdots\\
u_{|V|}^{\top}
\end{bmatrix}
\in
\mathbb{R}^{|V|\times d}
$$

所有候选词的分数组成向量：

$$
z=Uv_c
$$

预测概率分布为：

$$
\widehat{y}
=
\operatorname{softmax}(z)
$$

真实上下文词对应的 one-hot 标签向量记为：

$$
y
$$

单样本交叉熵损失是：

$$
J
=
-y^{\top}\log\widehat{y}
$$

最重要的梯度结果是：

$$
\frac{\partial J}{\partial z}
=
\widehat{y}-y
$$

继续使用链式法则：

$$
\frac{\partial J}{\partial v_c}
=
U^{\top}(\widehat{y}-y)
$$

$$
\frac{\partial J}{\partial U}
=
(\widehat{y}-y)v_c^{\top}
$$

这一组公式的核心思想是：

$$
\text{梯度信号}
=
\text{模型预测}
-
\text{真实标签}
$$

---

## 12. 梯度下降如何更新参数

模型使用梯度下降更新全部参数：

$$
\theta
\leftarrow
\theta-
\eta\nabla_{\theta}J
$$

其中：

$$
\eta:	ext{学习率}
$$

$$
\nabla_{\theta}J:	ext{损失对所有参数的梯度}
$$

完整 Softmax 对一个训练对进行计算时，会涉及：

$$
v_c
$$

以及词表中的全部上下文向量：

$$
\{u_w\mid w\in V\}
$$

这也是完整 Softmax 在大词表上计算昂贵的重要原因。

---

## 13. Negative Sampling

> 本节是对 Lecture 01 相关问题的补充，不是第 29 至第 37 页手写推导的主体。

### 13.1 为什么需要负采样

完整 Softmax 每个训练对都需要计算：

$$
\sum_{w\in V}\exp(u_w^{\top}v_c)
$$

计算复杂度大约为：

$$
O(|V|d)
$$

当词表很大时，这一计算非常昂贵。

Negative Sampling 的思想是：

> 不再让真实词与整个词表竞争，而是只比较一个真实正样本和少量随机负样本。

---

### 13.2 正样本与负样本

真实中心词—上下文词训练对是：

$$
(c,o)
$$

它是正样本。

再从某个噪声分布中抽取若干负样本词：

$$
n_1,n_2,\ldots,n_K
$$

对应的错误词对是：

$$
(c,n_1),(c,n_2),\ldots,(c,n_K)
$$

---

### 13.3 Sigmoid 函数

负采样使用 Sigmoid：

$$
\sigma(z)
=
\frac{1}{1+e^{-z}}
$$

正样本希望：

$$
u_o^{\top}v_c
$$

变大。

负样本希望：

$$
u_{n_k}^{\top}v_c
$$

变小。

---

### 13.4 Negative Sampling 损失

单样本损失是：

$$
J_{\mathrm{NS}}
=
-\log\sigma(u_o^{\top}v_c)
-
\sum_{k=1}^{K}
\log\sigma(-u_{n_k}^{\top}v_c)
$$

第一部分：

$$
-\log\sigma(u_o^{\top}v_c)
$$

鼓励正确词对拥有较大的点积。

第二部分：

$$
-\sum_{k=1}^{K}\log\sigma(-u_{n_k}^{\top}v_c)
$$

鼓励随机错误词对拥有较小的点积。

计算复杂度约为：

$$
O(Kd)
$$

通常：

$$
K\ll |V|
$$

因此比完整 Softmax 快得多。

需要注意：

> Negative Sampling 主要训练“真实词对还是随机假词对”的二分类目标，通常不会直接产生对整个词表归一化的条件概率分布。

---

## 14. Hierarchical Softmax

> 本节同样是补充知识。

Hierarchical Softmax 把词表中的所有词放到一棵二叉树的叶节点上。

预测一个词时，模型不再直接与整个词表比较，而是沿着从根节点到目标词的路径，连续进行若干次二分类。

若目标词的路径经过：

$$
n_1,n_2,\ldots,n_L
$$

个内部节点，并使用：

$$
s_i\in\{+1,-1\}
$$

表示在第：

$$
i
$$

个节点上目标路径对应的正负分支，那么一种常见写法是：

$$
P(w\mid c)
=
\prod_{i=1}^{L}
\sigma(s_i u_{n_i}^{\top}v_c)
$$

其中：

$$
u_{n_i}:	ext{第 }i\text{ 个内部节点的参数向量}
$$

$$
s_i:	ext{目标词路径在该节点要求选择的分支标记}
$$

若二叉树较平衡，路径长度大约是：

$$
L\approx\log_2|V|
$$

因此计算复杂度约为：

$$
O(d\log|V|)
$$

核心思想是：

> 把一次大规模多分类问题，改造成沿树路径进行的一系列二分类问题。

---

## 15. 三种训练方法的比较

完整 Softmax 的复杂度为：

$$
O(|V|d)
$$

它直接产生整个词表上的归一化概率分布。

Hierarchical Softmax 的复杂度为：

$$
O(d\log|V|)
$$

它通过树路径概率定义词的条件概率。

Negative Sampling 的复杂度为：

$$
O(Kd)
$$

它主要用于高效学习词向量，通常不直接给出完整词表上的归一化概率。

---

## 16. 常见混淆点

### 16.1 词表不是窗口

$$
V
$$

表示整个词表。

$$
m
$$

控制当前中心词周围使用多大的窗口。

两者作用完全不同。

---

### 16.2 三个候选词符号的角色不同

$$
o:	ext{当前真实上下文词}
$$

$$
w:	ext{当前准备对其向量求导的候选词}
$$

$$
x:	ext{求和时遍历整个词表的临时变量}
$$

---

### 16.3 条件相等不是一个新变量

$$
w=o
$$

只是判断：当前选中的候选词是否就是当前训练样本的真实上下文词。

---

### 16.4 对数似然与负对数损失的符号相反

对数似然的中心向量梯度是：

$$
\frac{\partial\log P(o\mid c)}{\partial v_c}
=
u_o-
\sum_{x\in V}P(x\mid c)u_x
$$

负对数损失的中心向量梯度是：

$$
\frac{\partial J}{\partial v_c}
=
\sum_{x\in V}P(x\mid c)u_x-u_o
$$

两者互为相反数。

---

### 16.5 排除中心位置不等于禁止相同词形

$$
j\ne 0
$$

只排除中心词自身所在的位置。

如果另一个位置恰好出现相同词形，它仍然可以作为上下文词。

---

## 17. 核心公式速查

### 17.1 Skip-gram 总损失

$$
J(\theta)
=
-\frac{1}{T}
\sum_{t=1}^{T}
\sum_{\substack{-m\le j\le m\\j\ne 0}}
\log P(w_{t+j}\mid w_t;\theta)
$$

### 17.2 Softmax 条件概率

$$
P(o\mid c)
=
\frac{\exp(u_o^{\top}v_c)}
{\sum_{w\in V}\exp(u_w^{\top}v_c)}
$$

### 17.3 单样本负对数损失

$$
J_{c,o}
=
-u_o^{\top}v_c
+
\log\sum_{x\in V}\exp(u_x^{\top}v_c)
$$

### 17.4 对中心词向量的梯度

$$
\frac{\partial J}{\partial v_c}
=
\sum_{x\in V}P(x\mid c)u_x-u_o
$$

### 17.5 对任意上下文词向量的梯度

$$
\frac{\partial J}{\partial u_w}
=
\left(P(w\mid c)-\mathbf{1}[w=o]\right)v_c
$$

### 17.6 矩阵形式

$$
\frac{\partial J}{\partial z}
=
\widehat{y}-y
$$

$$
\frac{\partial J}{\partial v_c}
=
U^{\top}(\widehat{y}-y)
$$

$$
\frac{\partial J}{\partial U}
=
(\widehat{y}-y)v_c^{\top}
$$

### 17.7 Negative Sampling 损失

$$
J_{\mathrm{NS}}
=
-\log\sigma(u_o^{\top}v_c)
-
\sum_{k=1}^{K}
\log\sigma(-u_{n_k}^{\top}v_c)
$$

### 17.8 Hierarchical Softmax 路径概率

$$
P(w\mid c)
=
\prod_{i=1}^{L}
\sigma(s_i u_{n_i}^{\top}v_c)
$$

---

## 18. 一句话理解整套公式

窗口负责决定真实训练对来自哪里；点积负责计算中心词和候选上下文词的匹配分数；Softmax 把整个词表的分数变成概率；负对数损失惩罚正确词概率过低；梯度衡量模型预测与真实答案之间的差异；梯度下降把正确词拉近，并把模型错误偏好的候选词推远。

最核心的数学思想是：

$$
\text{梯度信号}
=
\text{模型当前预测}
-
\text{真实答案}
$$
