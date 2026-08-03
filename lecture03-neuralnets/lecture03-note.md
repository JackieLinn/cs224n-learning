# CS224N Lecture 03 笔记：神经网络、矩阵微积分与反向传播

> 本笔记依据 Lecture 03《Neural net learning: Gradients by hand (matrix calculus) and algorithmically (the backpropagation algorithm)》整理。
>
> 核心目标：理解神经网络如何进行前向计算，以及如何沿计算图反向、高效地计算所有参数的梯度。

---

## 1. 本讲的核心主线

第三讲可以压缩为下面一条链路：

```text
神经网络前向计算
→ 把复杂公式拆成简单运算
→ 用梯度、Jacobian 和链式法则手算导数
→ 复用已经算出的中间梯度
→ 得到反向传播算法
→ 由自动微分框架替我们执行
```

最重要的认识是：

> 反向传播不是一种新的求导规则，而是在计算图上递归、复用地应用链式法则。

---

## 2. 神经网络的一层如何表示

一层神经网络通常先做仿射变换：

```math
z = Wx + b
```

然后逐元素应用非线性函数：

```math
a = f(z)
```

符号说明：

- 输入向量：

```math
x
```

- 权重矩阵：

```math
W
```

- 偏置向量：

```math
b
```

- 激活前的线性结果，也常称为 pre-activation：

```math
z
```

- 激活函数：

```math
f
```

- 该层的输出：

```math
a
```

如果输入维度为：

```math
m
```

隐藏层维度为：

```math
n
```

那么各对象的形状可以写成：

```math
x \in \mathbb{R}^{m \times 1}
```

```math
W \in \mathbb{R}^{n \times m}
```

```math
b \in \mathbb{R}^{n \times 1}
```

```math
z,a \in \mathbb{R}^{n \times 1}
```

矩阵形式的意义是：一次性并行计算整层所有神经元，而不是逐个神经元单独书写公式。

---

## 3. 为什么必须加入非线性函数

假设两层网络都只有线性变换：

```math
h = W_1x
```

```math
y = W_2h
```

代入后得到：

```math
y = W_2W_1x
```

令：

```math
W = W_2W_1
```

那么整个两层网络仍然只是：

```math
y = Wx
```

因此，无论叠多少个纯线性层，最后都能合并成一个线性变换，表达能力没有本质增加。

加入非线性后：

```math
h = f(W_1x+b_1)
```

```math
y = W_2h+b_2
```

网络就不能再简单压缩成一个矩阵乘法，因此能够表示更复杂的非线性函数。

### 3.1 常见激活函数

Sigmoid：

```math
\sigma(z)=\frac{1}{1+e^{-z}}
```

双曲正切与 Sigmoid 的关系：

```math
\tanh(z)=2\sigma(2z)-1
```

ReLU：

```math
\operatorname{ReLU}(z)=\max(z,0)
```

Swish：

```math
\operatorname{Swish}(x)=x\sigma(x)
```

课件给出的 GELU 近似形式为：

```math
\operatorname{GELU}(x)\approx x\sigma(1.702x)
```

课件强调：深层网络通常首先尝试 ReLU；Transformer 中经常使用 GELU 或类似函数。

---

## 4. 神经网络训练与梯度下降

神经网络训练的目标是最小化损失函数：

```math
J(\theta)
```

其中所有模型参数统称为：

```math
\theta
```

梯度下降更新公式是：

```math
\theta^{\text{new}}
=
\theta^{\text{old}}
-
\alpha\nabla_{\theta}J(\theta)
```

其中学习率是：

```math
\alpha
```

梯度表示损失增大最快的方向，因此为了减小损失，需要沿负梯度方向更新。

在深度学习中，参数不仅包括分类器权重，还可能包括词向量等数据表示。

---

## 5. 导数、梯度与 Jacobian

### 5.1 标量对标量

如果函数只有一个输入和一个输出：

```math
f:\mathbb{R}\rightarrow\mathbb{R}
```

使用普通导数：

```math
\frac{df}{dx}
```

它描述输入发生微小变化时，输出大约变化多少。

### 5.2 标量对向量

如果函数有多个输入、一个输出：

```math
f:\mathbb{R}^{n}\rightarrow\mathbb{R}
```

梯度是所有偏导数组成的向量：

```math
\nabla_xf
=
\begin{bmatrix}
\frac{\partial f}{\partial x_1}\\
\frac{\partial f}{\partial x_2}\\
\vdots\\
\frac{\partial f}{\partial x_n}
\end{bmatrix}
```

### 5.3 向量对向量

如果函数有多个输入和多个输出：

```math
f:\mathbb{R}^{n}\rightarrow\mathbb{R}^{m}
```

使用 Jacobian 矩阵：

```math
J_{ij}
=
\frac{\partial f_i}{\partial x_j}
```

Jacobian 的形状是：

```math
m\times n
```

它记录每一个输出分量对每一个输入分量的偏导数。

---

## 6. 链式法则

对于标量复合函数：

```math
y=g(x)
```

```math
L=f(y)
```

有：

```math
\frac{\partial L}{\partial x}
=
\frac{\partial L}{\partial y}
\frac{\partial y}{\partial x}
```

对于向量函数，链式法则对应 Jacobian 的乘法。

反向传播的全部数学基础就是这一规则。

---

## 7. 逐元素激活函数的 Jacobian

假设：

```math
h=f(z)
```

并且激活函数逐元素作用：

```math
h_i=f(z_i)
```

那么不同位置之间互不直接依赖，因此 Jacobian 是对角矩阵：

```math
\frac{\partial h}{\partial z}
=
\operatorname{diag}\left(f'(z)\right)
```

展开后：

```math
\frac{\partial h}{\partial z}
=
\begin{bmatrix}
f'(z_1)&0&\cdots&0\\
0&f'(z_2)&\cdots&0\\
\vdots&\vdots&\ddots&\vdots\\
0&0&\cdots&f'(z_n)
\end{bmatrix}
```

因为它是对角矩阵，实际实现时通常不显式构造整个矩阵，而使用逐元素乘法。

Hadamard 逐元素乘法记作：

```math
\odot
```

---

## 8. 课件中的 NER 神经网络例子

课件以命名实体识别为背景，把中心词及其周围词的词向量拼接成输入。

例如窗口中的词是：

```text
museums  in  Paris  are  amazing
```

拼接输入写成：

```math
x=
\begin{bmatrix}
x_{\text{museums}}\\
x_{\text{in}}\\
x_{\text{Paris}}\\
x_{\text{are}}\\
x_{\text{amazing}}
\end{bmatrix}
```

如果每个词向量维度为：

```math
d
```

那么输入维度为：

```math
x\in\mathbb{R}^{5d\times1}
```

网络先计算隐藏层：

```math
z=Wx+b
```

```math
h=f(z)
```

然后计算一个标量分数：

```math
s=u^Th
```

如果需要二分类概率，可以再使用 Sigmoid：

```math
\hat y=\sigma(s)
```

课件为了集中讲矩阵微积分，先对分数求梯度，而不是继续展开损失函数。

---

## 9. 手算神经网络梯度的步骤

课件给出了三步方法：

1. 把复杂公式拆成简单部分。
2. 写出链式法则。
3. 代入每个局部 Jacobian。

网络拆成：

```math
z=Wx+b
```

```math
h=f(z)
```

```math
s=u^Th
```

目标之一是求偏置的梯度：

```math
\frac{\partial s}{\partial b}
```

链式法则为：

```math
\frac{\partial s}{\partial b}
=
\frac{\partial s}{\partial h}
\frac{\partial h}{\partial z}
\frac{\partial z}{\partial b}
```

各局部 Jacobian 分别为：

```math
\frac{\partial s}{\partial h}=u^T
```

```math
\frac{\partial h}{\partial z}
=
\operatorname{diag}\left(f'(z)\right)
```

```math
\frac{\partial z}{\partial b}=I
```

所以在 Jacobian 的行向量约定下：

```math
\frac{\partial s}{\partial b}
=
u^T\operatorname{diag}\left(f'(z)\right)I
=
u^T\odot f'(z)
```

> 这里使用的是 Jacobian 行向量写法；实际实现通常会把结果转成与偏置同形的列向量。

---

## 10. 误差信号与复用计算

计算不同参数的梯度时，下面这部分会反复出现：

```math
\frac{\partial s}{\partial h}
\frac{\partial h}{\partial z}
```

为了避免重复计算，课件把它缓存为误差信号。

在 Jacobian 行向量约定下，定义：

```math
\delta_{\mathrm{row}}
=
\frac{\partial s}{\partial z}
=u^T\odot f'(z)
```

于是偏置的 Jacobian 可以直接写成：

```math
\frac{\partial s}{\partial b}
=
\delta_{\mathrm{row}}
```

权重梯度也可以继续复用相同的中间量，而不必重新计算从输出到隐藏层的整条链式法则。

这种复用公共梯度的思想，是反向传播高效的关键。

---

## 11. Shape Convention：梯度与参数同形

严格的 Jacobian 形式有时会把矩阵参数展平成长向量，这不方便直接进行参数更新。

课件采用 shape convention：

> 一个参数的梯度，形状应与该参数本身相同。

如果：

```math
W\in\mathbb{R}^{n\times m}
```

那么：

```math
\frac{\partial s}{\partial W}
\in
\mathbb{R}^{n\times m}
```

如果：

```math
b\in\mathbb{R}^{n\times1}
```

那么：

```math
\frac{\partial s}{\partial b}
\in
\mathbb{R}^{n\times1}
```

在 shape convention 下，把误差信号写成列向量：

```math
\delta
=
\frac{\partial s}{\partial z}
=u\odot f'(z)
```

于是常用梯度公式为：

### 对输出层向量求梯度

```math
\frac{\partial s}{\partial u}=h
```

### 对偏置求梯度

```math
\frac{\partial s}{\partial b}=\delta
```

### 对权重矩阵求梯度

```math
\frac{\partial s}{\partial W}
=
\delta x^T
```

### 对输入求梯度

```math
\frac{\partial s}{\partial x}
=
W^T\delta
```

这些公式的形状分别与对应参数或输入相同。

---

## 12. 为什么权重梯度是外积

对于线性层：

```math
z=Wx+b
```

单个权重只影响对应的一个输出分量。

具体来说：

```math
z_i
=
\sum_{j=1}^{m}W_{ij}x_j+b_i
```

因此：

```math
\frac{\partial z_i}{\partial W_{ij}}
=
x_j
```

又因为误差信号中的第一个分量表示：

```math
\delta_i
=
\frac{\partial s}{\partial z_i}
```

所以：

```math
\frac{\partial s}{\partial W_{ij}}
=
\delta_i x_j
```

把所有位置放回矩阵，得到：

```math
\frac{\partial s}{\partial W}
=
\delta x^T
```

其中：

```math
\delta\in\mathbb{R}^{n\times1}
```

```math
x^T\in\mathbb{R}^{1\times m}
```

所以：

```math
\delta x^T
\in
\mathbb{R}^{n\times m}
```

正好与权重矩阵形状一致。

直观上，每个隐藏层误差信号都会与每个输入分量配对，因此自然形成外积。

---

## 13. 计算图是什么

计算图把复杂函数表示为简单运算节点组成的有向图。

- 源节点：输入或参数。
- 内部节点：加法、乘法、最大值、矩阵乘法、激活函数等运算。
- 边：传递每个运算的输出。
- 最终节点：模型输出或标量损失。

前向传播按照拓扑顺序从输入走向输出；反向传播按照相反顺序从输出走回输入。

---

## 14. 单个计算节点的反向传播规则

假设某个节点计算：

```math
y=g(x)
```

最终损失为：

```math
L
```

该节点从后方接收到的上游梯度是：

```math
\frac{\partial L}{\partial y}
```

该节点自己的局部梯度是：

```math
\frac{\partial y}{\partial x}
```

传给前一个节点的梯度是：

```math
\frac{\partial L}{\partial x}
=
\frac{\partial L}{\partial y}
\frac{\partial y}{\partial x}
```

课件将其概括为：

```math
\text{downstream gradient}
=
\text{upstream gradient}
\times
\text{local gradient}
```

名称可能因教材而异，但数学关系始终是链式法则。

---

## 15. 课件计算图例子：完整前向与反向传播

课件使用函数：

```math
f(x,y,z)=(x+y)\max(y,z)
```

给定：

```math
x=1
```

```math
y=2
```

```math
z=0
```

### 15.1 拆成简单节点

定义：

```math
a=x+y
```

```math
b=\max(y,z)
```

```math
f=ab
```

计算图可以概括为：

```text
x ──┐
    ├─ 加法 ─ a ──┐
y ──┘              ├─ 乘法 ─ f
y ──┐              │
    ├─ 最大值 ─ b ─┘
z ──┘
```

### 15.2 前向传播

加法节点：

```math
a=1+2=3
```

最大值节点：

```math
b=\max(2,0)=2
```

乘法节点：

```math
f=3\times2=6
```

最终输出为：

```math
f=6
```

### 15.3 局部梯度

加法节点：

```math
\frac{\partial a}{\partial x}=1
```

```math
\frac{\partial a}{\partial y}=1
```

因为当前：

```math
y>z
```

最大值节点的局部梯度是：

```math
\frac{\partial b}{\partial y}=1
```

```math
\frac{\partial b}{\partial z}=0
```

乘法节点：

```math
\frac{\partial f}{\partial a}=b=2
```

```math
\frac{\partial f}{\partial b}=a=3
```

### 15.4 反向传播

从输出开始：

```math
\frac{\partial f}{\partial f}=1
```

经过乘法节点，传给两个输入的梯度：

```math
\frac{\partial f}{\partial a}
=
1\times2
=
2
```

```math
\frac{\partial f}{\partial b}
=
1\times3
=
3
```

经过最大值节点：

```math
\left.\frac{\partial f}{\partial y}\right|_{\max}
=
3\times1
=
3
```

```math
\frac{\partial f}{\partial z}
=
3\times0
=
0
```

经过加法节点：

```math
\frac{\partial f}{\partial x}
=
2\times1
=
2
```

```math
\left.\frac{\partial f}{\partial y}\right|_{+}
=
2\times1
=
2
```

### 15.5 分支处梯度为什么相加

变量：

```math
y
```

同时通过加法节点和最大值节点影响输出，所以它有两条影响路径。

总梯度是所有路径贡献之和：

```math
\frac{\partial f}{\partial y}
=
2+3
=
5
```

最终结果：

```math
\boxed{
\frac{\partial f}{\partial x}=2,
\qquad
\frac{\partial f}{\partial y}=5,
\qquad
\frac{\partial f}{\partial z}=0
}
```

这里体现了计算图的另一条重要规则：

> 一个变量向外分支到多条路径时，反向传播返回的梯度必须相加。

---

## 16. 常见节点的反向传播直觉

### 16.1 加法节点

如果：

```math
y=x_1+x_2
```

则：

```math
\frac{\partial y}{\partial x_1}=1
```

```math
\frac{\partial y}{\partial x_2}=1
```

所以加法节点会把上游梯度原样分发给每个输入。

### 16.2 乘法节点

如果：

```math
y=x_1x_2
```

则：

```math
\frac{\partial y}{\partial x_1}=x_2
```

```math
\frac{\partial y}{\partial x_2}=x_1
```

所以乘法节点会交换另一个输入的值，并乘到上游梯度上。

### 16.3 最大值节点

如果：

```math
y=\max(x_1,x_2)
```

它会把梯度路由给前向传播时取到最大值的输入，另一个输入得到零梯度。

### 16.4 分支节点

如果同一个变量通过多条路径影响最终输出，则所有路径的梯度贡献相加。

---

## 17. 一般计算图上的反向传播算法

### 17.1 前向传播

1. 按拓扑顺序访问节点。
2. 每个节点根据前驱节点的值计算自己的输出。
3. 保存反向传播会需要的中间结果。
4. 得到最终标量输出或损失。

### 17.2 反向传播

首先初始化：

```math
\frac{\partial L}{\partial L}=1
```

然后：

1. 按拓扑顺序的逆序访问节点。
2. 使用已经得到的后继节点梯度。
3. 乘以当前节点的局部梯度。
4. 如果存在多个后继路径，将各路径贡献相加。
5. 得到所有输入和参数的梯度。

对一个具有多个后继节点的变量，通用形式是：

```math
\frac{\partial L}{\partial x}
=
\sum_{i=1}^{n}
\frac{\partial L}{\partial y_i}
\frac{\partial y_i}{\partial x}
```

正确实现时，反向传播与前向传播具有相同量级的时间复杂度，而不是为每个参数重新执行一次完整求导。

---

## 18. 反向传播为什么高效

错误做法是：为了求每个参数的梯度，都从头重新展开整条链式法则。

这样会重复计算大量公共部分。

正确做法是：

- 先计算靠近输出端的梯度；
- 缓存这些梯度；
- 在继续向前传播时复用它们；
- 一次反向遍历就计算所有参数的梯度。

这与动态规划的思想相似：保存并复用公共子问题的结果。

---

## 19. 自动微分与 PyTorch

课件指出，梯度计算可以从前向传播的符号表达式中自动推断。

每种运算节点需要知道两件事：

1. 如何根据输入计算输出。
2. 收到输出梯度后，如何计算对各输入的梯度。

现代深度学习框架会自动执行整个反向传播过程。

### 19.1 为什么写网络时通常只定义 forward

在 PyTorch 中，执行前向计算时，自动微分系统会记录张量之间的运算关系并建立动态计算图。

当调用：

```python
loss.backward()
```

系统会从损失开始逆序遍历计算图，调用每种运算已经定义好的局部反向规则，并把梯度累积到需要求导的张量中。

参数的梯度通常保存在：

```python
parameter.grad
```

随后优化器执行：

```python
optimizer.step()
```

才真正使用这些梯度更新参数。

因此普通网络层通常只需要定义前向计算。只有实现框架尚未提供反向规则的自定义底层运算时，才需要自己定义对应的反向过程。

---

## 20. 前向传播为什么要保存中间值

以乘法节点为例：

```math
z=xy
```

反向传播需要：

```math
\frac{\partial z}{\partial x}=y
```

```math
\frac{\partial z}{\partial y}=x
```

因此前向传播时必须保存：

```math
x
```

和：

```math
y
```

才能在反向传播时使用。

这就是课件总结中的：

> 前向传播不仅计算结果，也要保存反向传播需要的中间值。

---

## 21. 数值梯度检查

为了检查手写梯度是否正确，可以使用中心差分近似：

```math
f'(x)
\approx
\frac{f(x+h)-f(x-h)}{2h}
```

课件建议使用较小的：

```math
h\approx10^{-4}
```

数值梯度的优点：

- 实现简单；
- 不依赖手写链式法则；
- 可用于检查解析梯度或自定义层。

缺点：

- 只是近似值；
- 非常慢；
- 每检查一个参数，都要重新计算函数值。

因此它适合调试小模型或自定义算子，不适合正常训练。

---

## 22. 容易混淆的几个问题

### 22.1 梯度与 Jacobian 的区别

- 一个标量输出对向量输入求导，常写成梯度。
- 一个向量输出对向量输入求导，使用 Jacobian。
- 实际深度学习实现通常采用梯度与参数同形的 shape convention。

### 22.2 转置为什么这么多

不要只靠背公式。先写出每个对象的维度，再检查矩阵乘法是否合法。

权重梯度必须与权重矩阵同形：

```math
\frac{\partial L}{\partial W}
\in
\mathbb{R}^{n\times m}
```

而：

```math
\delta x^T
\in
\mathbb{R}^{n\times m}
```

所以外积形式自然满足形状要求。

### 22.3 为什么某个变量的梯度要相加

只要一个变量通过多条路径影响最终输出，总导数就是所有路径导数之和。

### 22.4 反向传播是否等于梯度下降

不是。

- 反向传播负责计算梯度。
- 梯度下降或其他优化器负责使用梯度更新参数。

### 22.5 自动微分是否意味着不用理解反向传播

框架可以代替手算，但理解反向传播仍有助于：

- 检查维度和梯度；
- 定位梯度消失或爆炸；
- 编写自定义算子；
- 分析模型为什么没有学到东西；
- 理解参数共享和分支结构中的梯度累积。

---

## 23. 整个训练流程

一次典型训练迭代可以概括为：

```text
1. 清空旧梯度
2. 前向传播得到预测
3. 计算损失
4. 从损失开始反向传播
5. 得到所有参数的梯度
6. 优化器更新参数
```

PyTorch 形式通常是：

```python
optimizer.zero_grad()
prediction = model(inputs)
loss = loss_function(prediction, targets)
loss.backward()
optimizer.step()
```

其中：

- 第一行清空上一次迭代累积的梯度；
- 第二、三行构建并执行前向计算图；
- 第四行执行自动反向传播；
- 第五行根据梯度更新参数。

---

## 24. 核心公式速查

神经网络层：

```math
z=Wx+b
```

```math
h=f(z)
```

输出分数：

```math
s=u^Th
```

激活函数的 Jacobian：

```math
\frac{\partial h}{\partial z}
=
\operatorname{diag}\left(f'(z)\right)
```

列向量形式的误差信号：

```math
\delta
=
\frac{\partial s}{\partial z}
=u\odot f'(z)
```

输出层向量梯度：

```math
\frac{\partial s}{\partial u}=h
```

偏置梯度：

```math
\frac{\partial s}{\partial b}=\delta
```

权重梯度：

```math
\frac{\partial s}{\partial W}
=
\delta x^T
```

输入梯度：

```math
\frac{\partial s}{\partial x}
=
W^T\delta
```

单节点链式法则：

```math
\frac{\partial L}{\partial x}
=
\frac{\partial L}{\partial y}
\frac{\partial y}{\partial x}
```

分支梯度累加：

```math
\frac{\partial L}{\partial x}
=
\sum_i
\frac{\partial L}{\partial y_i}
\frac{\partial y_i}{\partial x}
```

数值梯度：

```math
f'(x)
\approx
\frac{f(x+h)-f(x-h)}{2h}
```

梯度下降：

```math
\theta^{\text{new}}
=
\theta^{\text{old}}
-
\alpha\nabla_{\theta}J(\theta)
```

---

## 25. 最终总结

第三讲最重要的五句话：

1. 神经网络的前向传播，是沿计算图逐节点计算并保存中间结果。
2. 每个节点只需要知道自己的局部导数。
3. 反向传播通过“上游梯度乘局部梯度”递归应用链式法则。
4. 一个变量通过多条路径影响输出时，各路径返回的梯度必须相加。
5. PyTorch 等框架会自动执行反向传播，但理解其原理对于调试和设计模型仍然非常重要。

