# CS224N Lecture 12：Efficient Neural Network Training

> 主题：高效神经网络训练（混合精度、多 GPU 训练、ZeRO/FSDP、LoRA）  
> 本笔记以 Lecture 12 课件为主，并把课件中较快带过的数值表示、通信操作和 ZeRO 流程补充展开。  
> 最需要掌握的主线是：**数值精度决定单个数占多少显存，数据并行决定计算怎样分给多张 GPU，ZeRO/FSDP 决定模型状态怎样分片，LoRA 决定是否还需要训练全部参数。**

---

# 一、整讲内容概览

Lecture 12 分成三部分：

```text
1. Mixed Precision Training
   混合精度训练

2. Multi-GPU Training
   DDP、ZeRO、FSDP

3. Parameter-Efficient Finetuning
   LoRA
```

它们解决的是三个不同问题：

| 问题 | 对应方法 |
|---|---|
| 一个数占用太多显存、计算太慢 | FP16、BF16、混合精度 |
| 模型状态无法放进单张 GPU | ZeRO、FSDP |
| 全参数微调仍然太昂贵 | LoRA 等 PEFT |

先用一句话区分：

- **混合精度**：减少每个数占用的字节数；
- **DDP**：每张卡保存完整模型，但处理不同数据；
- **ZeRO/FSDP**：把重复保存的模型状态分给不同 GPU；
- **LoRA**：冻结基础模型，只训练很小的低秩更新。

---

# 二、计算机怎样存储数值

## 2.1 Bit、Byte 与数据类型

一个 bit 只能取：

```math
0\quad\text{或}\quad1
```

八个 bit 组成一个 byte：

```math
1\text{ byte}=8\text{ bits}
```

因此：

| 类型 | 位数 | 字节数 |
|---|---:|---:|
| FP32 | 32 bits | 4 bytes |
| FP16 | 16 bits | 2 bytes |
| BF16 | 16 bits | 2 bytes |

如果模型有：

```math
P
```

个参数，那么只保存一份 FP32 参数需要：

```math
4P\text{ bytes}
```

而一份 FP16 或 BF16 参数需要：

```math
2P\text{ bytes}
```

---

## 2.2 浮点数是二进制科学计数法

十进制科学计数法例如：

```math
6.25\times10^3
```

二进制浮点数的思想类似：

```math
1.10101_2\times2^3
```

浮点数主要保存三部分：

```text
符号 Sign
指数 Exponent
尾数 Fraction / Mantissa
```

它们分别决定：

- Sign：正数还是负数；
- Exponent：数值能够有多大或多小；
- Mantissa：有效数字有多精细。

最重要的记忆是：

> **Exponent 主要控制范围，Mantissa 主要控制精度。**

可以把浮点数想成一把尺子：

- exponent 决定尺子能够覆盖多远；
- mantissa 决定刻度有多细。

---

## 2.3 FP32、FP16、BF16 的位宽

| 类型 | 符号位 | 指数位 | 尾数位 | 单个数占用 |
|---|---:|---:|---:|---:|
| FP32 | 1 | 8 | 23 | 4 bytes |
| FP16 | 1 | 5 | 10 | 2 bytes |
| BF16 | 1 | 8 | 7 | 2 bytes |

因此：

### FP32

- 范围大；
- 精度高；
- 显存占用大；
- 计算通常更慢。

### FP16

- 只占 2 bytes；
- 尾数比 BF16 多，因此局部精度较好；
- 指数位只有 5 位，动态范围小；
- 小梯度容易 underflow，大数容易 overflow。

### BF16

- 同样只占 2 bytes；
- 指数位与 FP32 一样是 8 位，因此范围接近 FP32；
- 尾数只有 7 位，表示精度比 FP16 粗；
- 神经网络训练中通常比 FP16 更不容易发生范围问题。

课件的实践建议是：

> 硬件支持时，优先使用 BF16 混合精度。

---

# 三、为什么不能直接用纯 FP16 训练

## 3.1 Underflow：太小的数变成零

如果一个梯度小到 FP16 无法表示，它可能被舍入为：

```math
0
```

这叫：

```math
\text{underflow}
```

例如真实梯度是：

```math
10^{-9}
```

如果转换成 FP16 后变成零，那么这个参数就无法得到这部分学习信号。

---

## 3.2 Overflow：太大的数变成无穷

如果数值超出可表示范围，可能变成：

```math
+\infty\quad\text{或}\quad-\infty
```

这叫：

```math
\text{overflow}
```

后续运算还可能出现：

```math
\text{NaN}
```

---

## 3.3 小更新可能被舍入掉

定义：

- $w$：当前参数；
- $\eta$：学习率；
- $g$：梯度。

梯度下降更新是：

```math
w_{\text{new}}=w-\eta g
```

假设：

```math
w=1
```

并且更新量为：

```math
\eta g=0.0001
```

理论结果是：

```math
w_{\text{new}}=0.9999
```

但 FP16 在 1 附近的刻度约为：

```math
2^{-10}\approx0.0009766
```

因为：

```math
0.0001<0.0009766
```

更新后可能仍然被舍入回：

```math
1
```

也就是说：

> 梯度不是零，但参数在低精度中看起来完全没变。

---

# 四、混合精度训练

混合精度的核心思想是：

> 用低精度完成昂贵的大规模矩阵计算，用 FP32 保存需要精确累积和更新的状态。

---

## 4.1 FP32 Master Weights

经典混合精度流程：

1. 保存一份 FP32 主权重；
2. 将其转换为 FP16，供前向和反向计算；
3. 计算低精度梯度；
4. 将梯度转换到 FP32；
5. 在 FP32 主权重上更新；
6. 把新主权重再次转换为 FP16。

```text
FP32 Master Weights
        ↓ 转换
FP16 Model Weights
        ↓
Forward + Backward
        ↓
低精度梯度
        ↓ 转换
FP32 梯度与优化器更新
        ↓
更新 FP32 Master Weights
        ↓ 转换
新的 FP16 Model Weights
```

FP32 Master Weight 解决的是：

> **低精度参数无法保存细小更新的问题。**

但是它不能单独解决梯度在 FP16 中已经变成零的问题。

---

## 4.2 Loss Scaling

定义：

- $L$：原始损失；
- $S$：较大的缩放因子；
- $L_{\text{scaled}}$：缩放后的损失；
- $\theta$：模型参数。

先把损失乘以：

```math
S
```

得到：

```math
L_{\text{scaled}}=SL
```

因为求导具有线性性质：

```math
\nabla_\theta L_{\text{scaled}}
=
S\nabla_\theta L
```

于是原本很小的梯度被放大，更不容易在 FP16 中变成零。

更新前再除以：

```math
S
```

恢复真实梯度尺度。

完整流程：

```text
计算原始 Loss
      ↓
Loss × S
      ↓
Backward
      ↓
得到被放大的低精度梯度
      ↓
转换为 FP32，并除以 S
      ↓
检查 Inf / NaN
      ↓
更新 FP32 Master Weights
```

Loss Scaling 解决的是：

> **小梯度在 FP16 中 underflow 的问题。**

---

## 4.3 Dynamic GradScaler

如果缩放因子：

```math
S
```

太小，梯度仍可能 underflow；如果太大，则可能 overflow。

因此动态缩放器会：

```text
连续若干步没有 Inf / NaN
→ 增大 scale

检测到 Inf / NaN
→ 跳过当前更新并减小 scale
```

BF16 的指数范围较大，因此通常不需要像 FP16 那样使用 GradScaler。

严格来说，BF16 仍然可以表示 Inf 和 NaN，也仍然可能出现数值问题；它只是更不容易因为动态范围不足而失败。

---

# 五、训练时显存里到底有什么

Lecture 12 使用的简化配置是：

- 前向、反向模型参数：FP16；
- 梯度：FP16；
- FP32 Master Weight：FP32；
- Adam 一阶动量：FP32；
- Adam 二阶动量：FP32。

每个参数大致对应：

| 状态 | 作用 | 课件中的精度 | 每参数字节数 |
|---|---|---:|---:|
| 低精度模型参数 | 前向和反向计算 | FP16 | 2 |
| 梯度 | 参数更新方向 | FP16 | 2 |
| Master Weight | 保存精细的真实参数 | FP32 | 4 |
| Adam 一阶动量 $m$ | 梯度移动平均 | FP32 | 4 |
| Adam 二阶动量 $v$ | 梯度平方移动平均 | FP32 | 4 |

总计：

```math
2+2+4+4+4=16\text{ bytes/parameter}
```

若模型有：

```math
P
```

个参数，仅上述模型状态约需：

```math
16P\text{ bytes}
```

这还没有包括：

- activations；
- 临时通信缓冲；
- CUDA context；
- 内存分配器预留空间；
- 输入 batch。

---

## 5.1 Adam 的两个状态

定义：

- $g_t$：第 $t$ 步梯度；
- $m_t$：一阶动量；
- $v_t$：二阶动量；
- $\beta_1,\beta_2$：衰减系数。

一阶动量大致是：

```math
m_t
=
\beta_1m_{t-1}
+
(1-\beta_1)g_t
```

二阶动量大致是：

```math
v_t
=
\beta_2v_{t-1}
+
(1-\beta_2)g_t^2
```

因为这些量会跨很多训练步持续累积，通常用 FP32 保存。

---

## 5.2 关于精度的现实实现说明

课件的显存公式把梯度按 FP16 计算，这是理解 Lecture 12 的标准模型。

真实框架中可能有所不同，例如：

- 参数使用 BF16 而不是 FP16；
- 梯度归约使用 FP32；
- 某些梯度累积使用 FP32；
- 某些数值敏感算子由 autocast 自动切换到 FP32；
- 优化器实现可能不显式维护独立 Master Weight。

因此后面的显存公式是：

> **用来理解趋势的课件简化模型，而不是所有框架的逐字节保证。**

---

# 六、三个通信操作

理解 DDP 和 ZeRO 之前，必须区分三个操作。

---

## 6.1 All-Reduce

假设有四张 GPU，每张卡有自己的局部梯度：

```math
g_0,g_1,g_2,g_3
```

All-Reduce 先求和或平均，再把完整结果发回所有 GPU：

```math
g
=
\frac{g_0+g_1+g_2+g_3}{4}
```

结果是：

```text
GPU 0：完整 g
GPU 1：完整 g
GPU 2：完整 g
GPU 3：完整 g
```

DDP 主要依赖 All-Reduce。

---

## 6.2 Reduce-Scatter

Reduce-Scatter 包含两件事：

1. 把不同 GPU 的结果求和或平均；
2. 把聚合后的完整结果切成若干 shard。

例如完整梯度分成：

```text
gA、gB、gC、gD
```

Reduce-Scatter 后：

```text
GPU 0：gA
GPU 1：gB
GPU 2：gC
GPU 3：gD
```

每张 GPU 只得到自己负责的部分。

---

## 6.3 All-Gather

All-Gather 做相反的事情。

起初：

```text
GPU 0：A
GPU 1：B
GPU 2：C
GPU 3：D
```

All-Gather 后：

```text
GPU 0：A B C D
GPU 1：A B C D
GPU 2：A B C D
GPU 3：A B C D
```

它把分散在各卡上的 shard 临时拼成完整张量。

---

## 6.4 三个操作的最简记忆

```text
All-Reduce：聚合后，每张卡都有完整结果
Reduce-Scatter：聚合后，每张卡只留一部分结果
All-Gather：把各卡的部分拼成完整结果
```

在通信结构上，All-Reduce 可以理解为：

```text
Reduce-Scatter
+
All-Gather
```

---

# 七、DDP：复制模型，只切分数据

DDP 全称：

```math
\text{Distributed Data Parallel}
```

它的核心是：

> 每张 GPU 保存一份完整模型，但处理不同的数据子批次。

---

## 7.1 四张 GPU 的完整例子

假设完整模型被抽象成四组参数：

```text
A、B、C、D
```

它们可以代表四组层参数，而不一定是四个单独标量。

在 DDP 中：

```text
GPU 0：A B C D
GPU 1：A B C D
GPU 2：A B C D
GPU 3：A B C D
```

每张卡还保存完整的：

```text
FP16 模型参数
FP16 梯度
FP32 Master Weights
FP32 Adam m
FP32 Adam v
```

只有数据不同：

```text
GPU 0：mini-batch 0
GPU 1：mini-batch 1
GPU 2：mini-batch 2
GPU 3：mini-batch 3
```

---

## 7.2 DDP 一轮训练的完整流程

### 第一步：同步初始模型

训练开始时，所有 GPU 的模型参数一致：

```text
GPU 0：A B C D
GPU 1：A B C D
GPU 2：A B C D
GPU 3：A B C D
```

### 第二步：并行前向传播

每张 GPU 用自己的数据执行完整模型：

```text
GPU 0：batch 0 → A → B → C → D → loss 0
GPU 1：batch 1 → A → B → C → D → loss 1
GPU 2：batch 2 → A → B → C → D → loss 2
GPU 3：batch 3 → A → B → C → D → loss 3
```

### 第三步：并行反向传播

每张 GPU 计算自己的局部梯度：

```text
GPU 0：gA₀ gB₀ gC₀ gD₀
GPU 1：gA₁ gB₁ gC₁ gD₁
GPU 2：gA₂ gB₂ gC₂ gD₂
GPU 3：gA₃ gB₃ gC₃ gD₃
```

例如参数组 A 的平均梯度为：

```math
g_A
=
\frac{g_{A0}+g_{A1}+g_{A2}+g_{A3}}{4}
```

### 第四步：All-Reduce 梯度

对所有参数组执行 All-Reduce 后：

```text
GPU 0：gA gB gC gD
GPU 1：gA gB gC gD
GPU 2：gA gB gC gD
GPU 3：gA gB gC gD
```

### 第五步：每张 GPU 独立更新完整模型

因为各卡：

- 起始参数相同；
- 聚合梯度相同；
- 优化器状态相同；

所以每张 GPU 更新后得到相同参数：

```text
GPU 0：A' B' C' D'
GPU 1：A' B' C' D'
GPU 2：A' B' C' D'
GPU 3：A' B' C' D'
```

---

## 7.3 DDP 的通信与计算重叠

反向传播是逐层进行的。

当后面某一层的梯度已经算完时，可以立即开始同步该层梯度，同时继续计算前面层的梯度：

```text
计算较前层梯度
      与
同步较后层梯度
      同时进行
```

这可以隐藏一部分通信时间。

---

## 7.4 DDP 的优势与限制

优势：

- 多张 GPU 并行处理更多数据；
- 提高吞吐量；
- 工作机制直观；
- 通信容易与反向传播重叠。

限制：

> 每张 GPU 都保存完整模型状态，因此增加 GPU 数量不会显著降低单卡模型状态显存。

按照课件的简化模型，每张 GPU 仍需：

```math
16P\text{ bytes}
```

所以 DDP 主要解决的是：

> **训练速度和数据吞吐量。**

它不直接解决：

> **模型状态本身放不进单卡。**

---

# 八、ZeRO 的三个 Stage 到底是什么关系

ZeRO 全称：

```math
\text{Zero Redundancy Optimizer}
```

ZeRO 的目标是减少不同 GPU 之间重复保存的状态。

最重要的澄清：

> **ZeRO Stage 1、2、3 是同一思想下的三种可选择配置，不是一次训练中按顺序执行的三个时间步骤。**

实际训练一般会选择：

```text
ZeRO Stage 1
或
ZeRO Stage 2
或
ZeRO Stage 3
```

概念上，Stage 越高，分片越彻底：

```text
Stage 1：切优化器相关状态
Stage 2：再切梯度
Stage 3：再切模型参数
```

可以写成：

```math
\text{Stage 2}
=
\text{Stage 1}
+
\text{Gradient Sharding}
```

```math
\text{Stage 3}
=
\text{Stage 2}
+
\text{Parameter Sharding}
```

---

# 九、ZeRO Stage 1：切分优化器相关状态

Stage 1 切分：

- FP32 Master Weights；
- Adam 一阶动量 $m$；
- Adam 二阶动量 $v$。

但不切分：

- 低精度模型参数；
- 梯度的完整存储需求。

课件把这称为：

```math
\text{Optimizer State Sharding}
```

---

## 9.1 Stage 1 稳定保存的内容

仍然假设参数分成：

```text
A、B、C、D
```

每张 GPU 都保存完整低精度模型参数：

```text
GPU 0：A B C D，FP16
GPU 1：A B C D，FP16
GPU 2：A B C D，FP16
GPU 3：A B C D，FP16
```

而 FP32 主权重和 Adam 状态分片：

```text
GPU 0：A 的 FP32 Master Weight、m、v
GPU 1：B 的 FP32 Master Weight、m、v
GPU 2：C 的 FP32 Master Weight、m、v
GPU 3：D 的 FP32 Master Weight、m、v
```

可以理解为：

```text
GPU 0 是参数 A 的管理员
GPU 1 是参数 B 的管理员
GPU 2 是参数 C 的管理员
GPU 3 是参数 D 的管理员
```

---

## 9.2 Stage 1 一轮训练的完整流程

### 第一步：每张 GPU 前向传播

每张 GPU 使用完整 FP16 模型和自己的数据：

```text
GPU 0：batch 0 → A B C D
GPU 1：batch 1 → A B C D
GPU 2：batch 2 → A B C D
GPU 3：batch 3 → A B C D
```

### 第二步：每张 GPU 计算本地完整梯度

```text
GPU 0：gA₀ gB₀ gC₀ gD₀
GPU 1：gA₁ gB₁ gC₁ gD₁
GPU 2：gA₂ gB₂ gC₂ gD₂
GPU 3：gA₃ gB₃ gC₃ gD₃
```

Stage 1 的显存估算仍按每卡完整梯度计算。

### 第三步：Reduce-Scatter 梯度

聚合所有卡的梯度，但每张 GPU 只接收自己负责的完整聚合分片：

```text
GPU 0：聚合后的 gA
GPU 1：聚合后的 gB
GPU 2：聚合后的 gC
GPU 3：聚合后的 gD
```

例如：

```math
g_A
=
\frac{g_{A0}+g_{A1}+g_{A2}+g_{A3}}{4}
```

### 第四步：各 GPU 更新自己负责的参数

```text
GPU 0：使用 A 的 FP32 主权重、m、v 和 gA，更新 A → A'
GPU 1：使用 B 的 FP32 主权重、m、v 和 gB，更新 B → B'
GPU 2：使用 C 的 FP32 主权重、m、v 和 gC，更新 C → C'
GPU 3：使用 D 的 FP32 主权重、m、v 和 gD，更新 D → D'
```

### 第五步：All-Gather 更新后的参数

此时各卡只更新了部分参数，需要把更新后的低精度参数分片同步给所有 GPU：

```text
GPU 0 提供 A'
GPU 1 提供 B'
GPU 2 提供 C'
GPU 3 提供 D'
        ↓ All-Gather
所有 GPU：A' B' C' D'
```

下一轮训练开始前，每张 GPU 再次拥有相同的完整低精度模型。

---

## 9.3 Stage 1 的精度与显存

每张 GPU 完整保存：

- FP16 参数： $ 2P $ bytes；
- FP16 梯度： $ 2P $ bytes。

被 $G$ 张 GPU 分片保存：

- FP32 Master Weight： $ 4P/G $；
- Adam $m$： $ 4P/G $；
- Adam $v$： $ 4P/G $。

定义：

- $P$：参数数量；
- $G$：GPU 数量。

每卡模型状态显存约为：

```math
4P+\frac{12P}{G}
```

Stage 1 的关键是：

> 完整低精度模型和完整梯度仍然存在，但最昂贵的 12 bytes/parameter 优化器相关状态被分片。

---

# 十、ZeRO Stage 2：再切分梯度

Stage 2 切分：

- FP32 Master Weights；
- Adam $m$；
- Adam $v$；
- 梯度。

但仍不切分：

- 低精度模型参数。

所以每张 GPU 仍保存完整模型：

```text
GPU 0：A B C D
GPU 1：A B C D
GPU 2：A B C D
GPU 3：A B C D
```

但长期保留的梯度分片为：

```text
GPU 0：gA
GPU 1：gB
GPU 2：gC
GPU 3：gD
```

---

## 10.1 Stage 2 为什么不能简单地“不计算其他梯度”

每张 GPU 都需要对自己的数据执行完整模型前向和反向。

因此 GPU 0 虽然最终只负责参数 A，仍然必须计算本地：

```text
gA₀、gB₀、gC₀、gD₀
```

因为反向传播需要完整计算图，不能只跳过其他参数的梯度。

Stage 2 的解决办法不是“不计算”，而是：

> **某一层梯度一旦产生，就立刻通信、分片并释放，不让全模型梯度同时长期驻留。**

---

## 10.2 Stage 2 一轮训练的完整流程

### 第一步：使用完整低精度模型做前向传播

```text
GPU 0：batch 0 → A B C D
GPU 1：batch 1 → A B C D
GPU 2：batch 2 → A B C D
GPU 3：batch 3 → A B C D
```

### 第二步：从最后一层开始反向传播

假设反向先计算参数 D 的梯度：

```text
GPU 0 计算 gD₀
GPU 1 计算 gD₁
GPU 2 计算 gD₂
GPU 3 计算 gD₃
```

### 第三步：D 的梯度立即 Reduce-Scatter

D 由 GPU 3 负责，因此不同 GPU 的 D 梯度被聚合并发送到 GPU 3：

```math
g_D
=
\frac{g_{D0}+g_{D1}+g_{D2}+g_{D3}}{4}
```

结果：

```text
GPU 3 保留聚合后的 gD
其他 GPU 释放本地 D 参数梯度
```

### 第四步：继续计算 C、B、A

```text
计算 C 的梯度
→ Reduce-Scatter 到 GPU 2
→ 释放其他副本

计算 B 的梯度
→ Reduce-Scatter 到 GPU 1
→ 释放其他副本

计算 A 的梯度
→ Reduce-Scatter 到 GPU 0
→ 释放其他副本
```

最终：

```text
GPU 0：gA
GPU 1：gB
GPU 2：gC
GPU 3：gD
```

### 第五步：本地更新参数 shard

```text
GPU 0：更新 A → A'
GPU 1：更新 B → B'
GPU 2：更新 C → C'
GPU 3：更新 D → D'
```

每张卡只需要自己负责参数的：

- FP32 Master Weight；
- Adam $m$；
- Adam $v$；
- 聚合梯度。

### 第六步：All-Gather 新参数

```text
A'、B'、C'、D'
      ↓ All-Gather
所有 GPU：A' B' C' D'
```

---

## 10.3 “Never instantiate the full gradient vector” 怎样理解

课件的表述是：

> Never instantiate the full gradient vector.

更准确的理解是：

> 不让完整的全模型梯度同时长期驻留在每张 GPU 上。

某一层的本地梯度仍会短暂产生，但随即被 Reduce-Scatter 并释放。

因此 Stage 2 的核心是：

```text
逐层计算
逐层通信
逐层释放
```

---

## 10.4 Stage 2 的精度与显存

每张 GPU 完整保存：

- FP16 参数： $ 2P $ bytes。

被 $G$ 张 GPU 分片保存：

- FP16 梯度： $ 2P/G $；
- FP32 Master Weight： $ 4P/G $；
- Adam $m$： $ 4P/G $；
- Adam $v$： $ 4P/G $。

每卡约为：

```math
2P+\frac{14P}{G}
```

Stage 2 最适合的典型情况是：

> 完整的低精度模型参数能放进单卡，但完整梯度和优化器状态太大。

---

# 十一、ZeRO Stage 3 / Full FSDP：连参数也切分

Stage 3 切分：

- 低精度模型参数；
- 梯度；
- FP32 Master Weights；
- Adam $m$；
- Adam $v$。

稳定状态下：

```text
GPU 0：A 的所有状态
GPU 1：B 的所有状态
GPU 2：C 的所有状态
GPU 3：D 的所有状态
```

没有任何一张 GPU 长期保存完整模型。

PyTorch 中与这种思路对应的常见实现是：

```math
\text{Fully Sharded Data Parallel，FSDP}
```

课件把 ZeRO Stage 3 与 Full FSDP 放在一起讲。

---

## 11.1 为什么 Stage 3 不能直接用每卡的一小部分参数计算

普通神经网络的一层矩阵乘法通常需要该层完整参数。

例如第 5 个 Transformer block 的权重分散在四张 GPU 上：

```text
GPU 0：第 5 层参数的 1/4
GPU 1：第 5 层参数的 1/4
GPU 2：第 5 层参数的 1/4
GPU 3：第 5 层参数的 1/4
```

进入这一层之前，需要执行 All-Gather：

```text
四个参数 shard
      ↓ All-Gather
每张 GPU 暂时得到完整第 5 层参数
```

计算完该层后，再释放其他 GPU 的参数部分，只保留自己的 shard。

因此 Stage 3 是：

> **长期分片保存，使用当前层时临时重建。**

---

## 11.2 FSDP Unit

FSDP 通常不会每次把整个模型全部 All-Gather。

而是先把模型划分为多个 FSDP unit，例如：

```text
Unit 1：Transformer Block 1
Unit 2：Transformer Block 2
Unit 3：Transformer Block 3
……
```

计算到哪一个 unit，就临时聚合哪一个 unit 的参数。

unit 太大：

- 临时显存峰值高；
- 通信次数少。

unit 太小：

- 临时显存峰值低；
- 通信次数多；
- 通信开销可能更明显。

因此 unit 划分本身也是显存与通信的权衡。

---

## 11.3 Stage 3 / FSDP 一轮训练的完整流程

假设模型由四个 unit 构成：

```text
A → B → C → D
```

并且每个 unit 的参数都在四张 GPU 上进一步分片。

为方便说明，下面把“负责 A 的状态”写成 GPU 0，但真实 FSDP 通常是每个 unit 都跨所有 GPU 切分，而不是一整层只放在一张卡上。

### 第一步：稳定状态只保存 shard

```text
每张 GPU 只保存各 unit 的一部分低精度参数
每张 GPU 只保存对应 FP32 Master Weight shard
每张 GPU 只保存对应 Adam m、v shard
```

### 第二步：进入 unit A 前 All-Gather 参数

```text
A 的参数 shards
      ↓ All-Gather
每张 GPU 暂时得到完整 A
```

### 第三步：并行执行 A 的前向传播

每张 GPU 用自己的数据通过完整 A：

```text
GPU 0：batch 0 通过 A
GPU 1：batch 1 通过 A
GPU 2：batch 2 通过 A
GPU 3：batch 3 通过 A
```

### 第四步：释放完整 A

A 的前向完成后：

```text
释放临时聚合的非本地 A 参数
每张 GPU 只保留自己的 A shard
```

### 第五步：对 B、C、D 重复

```text
All-Gather B → Forward B → Reshard B
All-Gather C → Forward C → Reshard C
All-Gather D → Forward D → Reshard D
```

### 第六步：反向传播到 D 时重新 All-Gather D

前向完成后，完整 D 已经释放，因此反向时通常要重新聚合：

```text
D 参数 shards
      ↓ All-Gather
每张 GPU 暂时得到完整 D
```

### 第七步：每张 GPU 计算自己的 D 局部梯度

```text
GPU 0：gD₀
GPU 1：gD₁
GPU 2：gD₂
GPU 3：gD₃
```

### 第八步：Reduce-Scatter D 的梯度

不同 GPU 的局部梯度被聚合并切分：

```text
聚合完整 D 梯度
      ↓ Reduce-Scatter
每张 GPU 只保留 D 梯度的对应 shard
```

随后释放完整 D 参数和不属于本卡的梯度。

### 第九步：对 C、B、A 重复

```text
All-Gather C 参数
→ 计算 C 梯度
→ Reduce-Scatter C 梯度
→ 释放

All-Gather B 参数
→ 计算 B 梯度
→ Reduce-Scatter B 梯度
→ 释放

All-Gather A 参数
→ 计算 A 梯度
→ Reduce-Scatter A 梯度
→ 释放
```

### 第十步：各 GPU 更新自己的状态 shard

每张 GPU 使用本地保存的：

- FP32 Master Weight shard；
- Adam $m$ shard；
- Adam $v$ shard；
- 聚合后的梯度 shard；

完成本地更新。

更新后仍然保持分片状态，不需要让所有卡长期保存完整模型。

---

## 11.4 Stage 3 的精度与稳定状态显存

所有主要模型状态都被 $G$ 张 GPU 分片：

```math
\frac{2P+2P+4P+4P+4P}{G}
```

因此稳定状态近似为：

```math
\frac{16P}{G}
```

但实际峰值会更高，因为计算某个 FSDP unit 时，需要临时保存：

- 当前 unit 的完整低精度参数；
- 通信缓冲；
- activations；
- CUDA 和框架开销。

所以：

> Stage 3 的 $ 16P/G $ 是主要模型状态的稳定估算，不是绝对峰值上限。

---

# 十二、DDP 与三个 ZeRO Stage 的完整对比

## 12.1 哪些状态被分片

| 方法 | 低精度参数 | 低精度梯度 | FP32 主权重 | Adam $m$ | Adam $v$ |
|---|---|---|---|---|---|
| DDP | 每卡完整 | 每卡完整 | 每卡完整 | 每卡完整 | 每卡完整 |
| ZeRO 1 | 每卡完整 | 每卡完整 | 分片 | 分片 | 分片 |
| ZeRO 2 | 每卡完整 | 分片 | 分片 | 分片 | 分片 |
| ZeRO 3 / Full FSDP | 分片 | 分片 | 分片 | 分片 | 分片 |

---

## 12.2 通信流程

### DDP

```text
本地反向计算完整梯度
      ↓
All-Reduce 梯度
      ↓
所有 GPU 各自更新完整模型
```

### ZeRO Stage 1

```text
本地反向计算完整梯度
      ↓
Reduce-Scatter 聚合梯度分片
      ↓
各 GPU 更新自己负责的参数 shard
      ↓
All-Gather 新参数
```

### ZeRO Stage 2

```text
逐层产生梯度
      ↓
逐层 Reduce-Scatter
      ↓
逐层释放非本地梯度
      ↓
各 GPU 更新参数 shard
      ↓
All-Gather 新参数
```

### ZeRO Stage 3 / FSDP

```text
当前 unit 参数 All-Gather
      ↓
Forward
      ↓
释放/重新分片参数
      ↓
Backward 前再次 All-Gather 当前 unit 参数
      ↓
计算梯度
      ↓
Reduce-Scatter 梯度
      ↓
本地更新参数 shard
```

---

## 12.3 主要目标

| 方法 | 主要目的 | 典型使用条件 |
|---|---|---|
| DDP | 提高训练吞吐量 | 完整模型状态能放进每张卡 |
| ZeRO 1 | 减少优化器状态重复 | 优化器状态是主要压力 |
| ZeRO 2 | 再减少梯度重复 | 完整低精度模型能放进单卡 |
| ZeRO 3 / FSDP | 让模型参数本身也能跨卡存放 | 低精度模型参数都放不进单卡 |

---

# 十三、用 10 亿参数和 4 张 GPU 算一遍

定义：

```math
P=10^9
```

表示 10 亿参数；

```math
G=4
```

表示四张 GPU。

忽略 activations、临时通信缓冲和框架开销。

---

## 13.1 DDP

每卡：

```math
16P
```

约为：

```math
16\text{ GB/GPU}
```

---

## 13.2 ZeRO Stage 1

每卡：

```math
4P+\frac{12P}{G}
```

代入：

```math
4P+\frac{12P}{4}=7P
```

约为：

```math
7\text{ GB/GPU}
```

---

## 13.3 ZeRO Stage 2

每卡：

```math
2P+\frac{14P}{G}
```

代入：

```math
2P+\frac{14P}{4}=5.5P
```

约为：

```math
5.5\text{ GB/GPU}
```

---

## 13.4 ZeRO Stage 3

每卡稳定模型状态约为：

```math
\frac{16P}{G}
```

代入：

```math
\frac{16P}{4}=4P
```

约为：

```math
4\text{ GB/GPU}
```

---

## 13.5 这个例子告诉我们什么

```text
DDP：16 GB
ZeRO 1：7 GB
ZeRO 2：5.5 GB
ZeRO 3：4 GB
```

Stage 越高，稳定模型状态显存越低。

但 Stage 越高：

- 通信越频繁；
- 等待通信的可能性越高；
- 配置越复杂；
- 临时参数聚合峰值越需要管理。

所以并不是 Stage 3 永远最好。

---

# 十四、通信开销为什么不同

## 14.1 DDP

主要通信：

```math
\text{All-Reduce gradients}
```

---

## 14.2 ZeRO Stage 1 和 2

主要通信：

```text
Reduce-Scatter gradients
+
All-Gather updated parameters
```

课件把这称为：

> memory saved for free

这里的 “free” 不是完全没有成本，而是：

> 与 DDP 的一次 All-Reduce 相比，通信数据量级可以近似相当，却节省了大量显存。

---

## 14.3 ZeRO Stage 3 / FSDP

还需要在前向和反向计算每个 unit 前聚合参数：

```text
参数 All-Gather
+
梯度 Reduce-Scatter
+
参数 All-Gather
```

所以 Stage 3 的通信更频繁。

它用更多通信换取更少的长期显存占用。

---

# 十五、Activations 为什么仍可能导致 OOM

ZeRO 主要分片：

- 参数；
- 梯度；
- 优化器状态。

但是前向传播产生的 activations 仍然需要用于反向传播。

Activation 显存通常随着以下因素增长：

- batch size；
- 序列长度；
- 隐藏维度；
- 层数。

因此即使使用 ZeRO Stage 3，也可能因为 activations 太大而 OOM。

常见解决办法包括：

### 减小 batch size

直接减少每轮保存的中间结果。

### Gradient Accumulation

使用多个小 batch 累积梯度，模拟较大的有效 batch。

### Activation Checkpointing

前向时不保存全部中间激活，反向时重新计算。

它的权衡是：

```text
减少显存
换取额外计算时间
```

---

# 十六、LoRA：不再训练完整参数变化

如果：

- 已经使用 BF16；
- 已经使用 ZeRO Stage 3 / FSDP；
- batch size 已经很小；
- 全参数微调仍然太昂贵；

就可以考虑参数高效微调：

```math
\text{PEFT}
```

Lecture 12 重点介绍：

```math
\text{LoRA}
```

---

## 16.1 全参数微调

定义：

- $\phi_0$：预训练参数；
- $\Delta\phi$：下游任务学习到的参数变化。

全量微调得到：

```math
\phi_{\text{task}}
=
\phi_0+\Delta\phi
```

而：

```math
|\Delta\phi|=|\phi_0|
```

也就是每个任务都可能需要学习和保存一整套模型大小的变化。

---

## 16.2 LoRA 的低秩更新

定义：

- $W_0\in\mathbb R^{d\times k}$：冻结的预训练权重；
- $\Delta W\in\mathbb R^{d\times k}$：任务需要的权重变化；
- $A\in\mathbb R^{r\times k}$：可训练小矩阵；
- $B\in\mathbb R^{d\times r}$：可训练小矩阵；
- $r$：LoRA rank；
- $\alpha$：缩放系数。

LoRA 约束：

```math
\Delta W=\alpha BA
```

所以有效权重为：

```math
W=W_0+\alpha BA
```

并且：

```math
r\ll\min(d,k)
```

训练时：

- $W_0$ 冻结；
- 只更新 $A$ 和 $B$。

很多实现会写成：

```math
\Delta W=\frac{\alpha}{r}BA
```

这是常见缩放约定，低秩思想相同。

---

## 16.3 LoRA 为什么省参数

完整权重变化需要：

```math
dk
```

个参数。

LoRA 只需要：

```math
r(k+d)
```

个参数。

例如：

```math
d=k=4096,
\qquad
r=8
```

完整矩阵参数数目为：

```math
4096\times4096
=
16{,}777{,}216
```

LoRA 参数数目为：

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

## 16.4 LoRA 与 ZeRO/FSDP 的区别

```text
ZeRO / FSDP：
仍然可以进行全参数训练
只是把模型状态分散到多张 GPU

LoRA：
基础模型参数冻结
只训练低秩适配参数
```

它们也可以组合：

```text
BF16
+
FSDP
+
LoRA
```

---

## 16.5 LoRA 没有消除什么

LoRA 减少的是：

- 可训练参数；
- 梯度存储；
- 优化器状态；
- 每个任务 checkpoint 大小。

但不会自动消除：

- 基础模型权重；
- 前向传播计算；
- activations；
- 长序列 Attention 的计算成本。

所以 LoRA 是：

> 微调更便宜，而不是基础模型不再占显存。

---

# 十七、完整实践决策树

Lecture 12 的建议可以整理成：

```text
首先使用 Mixed Precision
        ↓
硬件支持时优先 BF16
        ↓
batch size = 1 能否放入单张 GPU？
```

如果可以：

```text
尝试增大 batch size
或使用 DDP / ZeRO Stage 2 提高多卡训练能力
```

如果不可以：

```text
使用 ZeRO Stage 3 / FSDP
切分参数、梯度和优化器状态
```

如果仍然 OOM：

```text
减少 activation 显存
或放弃全参数微调
使用 LoRA 等 PEFT 方法
```

课件最后给出的简化组合是：

```text
Llama 7B
+
BF16
+
ZeRO Stage 3 / FSDP
+
LoRA
```

---

# 十八、最容易混淆的问题

## 18.1 ZeRO 的三个 Stage 是三个先后步骤吗

不是。

它们是三种分片级别，一次训练通常选择其中一个配置。

---

## 18.2 ZeRO Stage 3 是否等于模型并行

它确实把参数分散保存，但计算时会临时 All-Gather 当前 FSDP unit 的完整参数。

因此它与传统的张量并行、流水线并行不是完全相同概念。

---

## 18.3 Stage 1 为什么说梯度完整，又使用 Reduce-Scatter

Stage 1 的反向过程会形成每张 GPU 对本地数据的完整梯度，显存模型仍按完整梯度估算。

Reduce-Scatter 的作用是把聚合后的参数分片梯度交给负责该分片的 GPU。

Stage 2 的新增点是：

> 梯度产生后立刻按层 Reduce-Scatter 并释放，避免完整全模型梯度长期驻留。

---

## 18.4 Stage 3 是否完全没有完整参数

长期稳定状态没有完整模型副本。

但计算当前 FSDP unit 时，会短暂 All-Gather 该 unit 的完整参数。

---

## 18.5 DDP 为什么不能降低单卡模型状态显存

因为每张 GPU 都保存完整的：

- 参数；
- 梯度；
- FP32 主权重；
- Adam 状态。

它只切分数据。

---

## 18.6 BF16 范围大，为什么还要 FP32 状态

BF16 范围大，但尾数只有 7 位，精细累积能力仍然有限。

Adam 状态和细小参数更新通常仍然更适合 FP32。

---

# 十九、四种方法的仓库类比

把四张 GPU 想成四个仓库。

## DDP

每个仓库都有完整货物和完整账本：

```text
货物完整
本轮修改单完整
长期账本完整
```

只有每个仓库处理的客户订单不同。

## ZeRO Stage 1

货物和本轮修改单仍然完整，但长期账本分开保存：

```text
切分 FP32 主权重和 Adam 状态
```

## ZeRO Stage 2

长期账本分开，本轮修改单也边产生边分发：

```text
切优化器状态
+
切梯度
```

## ZeRO Stage 3

连货物本身也拆开：

```text
切参数
+
切梯度
+
切优化器状态
```

使用某一批货物时，四个仓库临时把那一批拼起来；使用后再拆开。

---

# 二十、全讲知识主线

```text
FP32 训练显存太大
        ↓
使用 FP16 / BF16
        ↓
FP16 有 underflow 和小更新丢失问题
        ↓
Loss Scaling + FP32 Master Weights
        ↓
形成 Mixed Precision Training
        ↓
单卡仍然放不下全部模型状态
        ↓
DDP：复制模型、切分数据
        ↓
DDP 能加速，但单卡状态显存几乎不降
        ↓
ZeRO 1：切优化器相关状态
        ↓
ZeRO 2：再切梯度
        ↓
ZeRO 3 / FSDP：再切模型参数
        ↓
Stage 越高，显存越省，通信越频繁
        ↓
全参数微调仍太贵
        ↓
LoRA：冻结原权重，只训练低秩更新
```

---

# 二十一、最终必须记住的结论

> **Exponent 决定浮点数的动态范围，Mantissa 决定有效数字精度。**

> **FP16 的主要问题是范围小和刻度粗；FP32 Master Weight 解决小参数更新丢失，Loss Scaling 解决小梯度 underflow。**

> **BF16 与 FP32 具有相同数量的指数位，因此范围大，通常比 FP16 更适合现代神经网络训练。**

> **DDP 中每张 GPU 保存完整模型和完整训练状态，只把数据切分。**

> **ZeRO Stage 1 切优化器相关状态，Stage 2 再切梯度，Stage 3 再切参数。它们是三种配置，不是三个时间步骤。**

> **Stage 3 / FSDP 在稳定状态只保存参数 shard，计算某个 unit 时临时 All-Gather 完整参数，反向后通过 Reduce-Scatter 只保留梯度 shard。**

> **ZeRO 主要减少参数、梯度和优化器状态，activation 仍可能造成 OOM。**

> **LoRA 不训练完整权重变化，而是用两个小矩阵构造低秩更新；它可以与 BF16、DDP 或 FSDP 组合。**

---

# 二十二、四种并行方式的图解与步骤拆解

下面用同一套设定，把 Naive DDP、ZeRO Stage 1、ZeRO Stage 2 和 ZeRO Stage 3 再拆一遍。

假设：

- 共有 4 张 GPU：GPU 0、GPU 1、GPU 2、GPU 3；
- 模型总参数量为 $P$；
- 每张 GPU 分配到的数据量为 $ 1/4 $ Batch。

记：

- $P$：模型参数；
- $G$：梯度；
- $OS$：优化器状态，包括 Adam 的 $m, v$，以及 FP32 主权重。

---

## 22.1 Naive DDP：只做数据并行，显存完全不切分

DDP 的核心是：

> 各自算梯度，全局求平均，各自更新。

```text
【1. 前向传播】 每张 GPU 拿各自的数据，用完整的 P(FP16)
              ───> 算出各自的 Loss
      │
      ▼
【2. 反向传播】 根据各自 Loss
              ───> 算出各自局部梯度 G_local(FP16)
      │
      ▼
【3. 通信求和】 4 张 GPU 运行 All-Reduce(求平均)
              ───> 每张 GPU 都拿到全量全局梯度 G(FP16)
      │
      ▼
【4. 优化器计算】每张 GPU 拿着全量 G(FP16)，
                结合各自全量的 m, v(FP32)，
                更新各自全量的 FP32 主权重副本
      │
      ▼
【5. 同步回模型】把更新后的全量 FP32 主权重转回 FP16，
                覆盖赋值给各自全量的模型参数 P(FP16)
```

显存状态：每张 GPU 都存有

```math
100\%\,P
+
100\%\,G
+
100\%\,OS
```

也就是完整参数、完整梯度，以及完整优化器状态。

---

## 22.2 ZeRO Stage 1：切分优化器状态 $OS$

Stage 1 的核心是：

> 优化器分工，每张 GPU 只维护 $ 1/4 $ 参数的更新状态。

```text
【1. 前向传播】 每张 GPU 拿各自的数据，用完整的 P(FP16)
              ───> 算出各自的 Loss
      │
      ▼
【2. 反向传播】 根据各自 Loss
              ───> 算出各自局部梯度 G_local(FP16)
      │
      ▼
【3. 通信求和】 4 张 GPU 运行 All-Reduce(求平均)
              ───> 每张 GPU 都拿到全量全局梯度 G(FP16)
      │
      ▼
【4. 分工更新】 GPU 0 拿 G 的前 1/4，
              结合自己保管的前 1/4 的 m, v(FP32)，
              更新自己保管的前 1/4 的 FP32 主权重副本
              （GPU 1, 2, 3 平行更新各自的 1/4）
      │
      ▼
【5. 拼回全量】 4 张 GPU 将更新后的 1/4 FP32 主权重转回 FP16，
              执行一次 All-Gather 广播拼接
              ───> 每张 GPU 重新得到完整的 P(FP16)
```

显存状态：每张 GPU 存有

```math
100\%\,P
+
100\%\,G
+
25\%\,OS
```

---

## 22.3 ZeRO Stage 2：切分 $OS$ + 梯度 $G$

Stage 2 的核心是：

> 梯度用完即丢，每张 GPU 只保留属于自己的 $ 1/4 $ 梯度。

```text
【1. 前向传播】 每张 GPU 拿各自的数据，用完整的 P(FP16)
              ───> 算出各自的 Loss
      │
      ▼
【2. 反向传播】 根据各自 Loss
              ───> 算出各自局部梯度 G_local(FP16)
      │
      ▼
【3. 规约切分】 4 张 GPU 运行 Reduce-Scatter(求和并分片)
              ───> GPU 0 只保留前 1/4 的全局梯度 G_0(FP16)
                   （丢弃剩下 3/4 梯度以节省显存）
                   （GPU 1, 2, 3 只保留各自的 1/4 梯度）
      │
      ▼
【4. 分工更新】 GPU 0 拿属于自己的 G_0(FP16)，
              结合前 1/4 的 m, v(FP32)，
              更新自己保管的前 1/4 的 FP32 主权重副本
      │
      ▼
【5. 拼回全量】 4 张 GPU 将更新后的 1/4 FP32 主权重转回 FP16，
              执行一次 All-Gather 广播拼接
              ───> 每张 GPU 重新得到完整的 P(FP16)
```

显存状态：每张 GPU 存有

```math
100\%\,P
+
25\%\,G
+
25\%\,OS
```

---

## 22.4 ZeRO Stage 3 / Full FSDP：切分 $OS$ + 梯度 $G$ + 参数 $P$

Stage 3 的核心是：

> 连参数都不留完整备份，算哪一层临时拼哪一层，用完即删。

```text
【1. 按层前向】 算第 L 层时：
              4 张 GPU 运行 All-Gather 临时拼出该层完整的 P_L(FP16)，
              计算完该层的特征图后
              ───> 立刻删除 P_L，只留本地 1/4 参数切片
                   （逐层重复，直到算出 Loss）
      │
      ▼
【2. 按层反向】 算第 L 层梯度时：
              再次 All-Gather 临时拼出该层完整的 P_L(FP16)，
              算出局部梯度后
              ───> 立刻删除 P_L
      │
      ▼
【3. 规约切分】 对第 L 层的梯度运行 Reduce-Scatter
              ───> GPU 0 只保留该层属于自己的 1/4 梯度 G_L(FP16)
      │
      ▼
【4. 分工更新】 GPU 0 拿自己所有的 1/4 梯度，
              结合自己保管的 1/4 的 m, v(FP32)，
              更新自己保管的 1/4 FP32 主权重副本
      │
      ▼
【5. 保持切分】 更新后的 1/4 FP32 主权重转回 FP16，
              覆盖自己的 1/4 参数切片
              【注意】此时不进行拼接！
              全量模型保持 1/4 切分状态，直接进入下一轮训练
```

显存状态：每张 GPU 常驻

```math
25\%\,P
+
25\%\,G
+
25\%\,OS
```

计算某个层时，还会临时增加该层的全量参数。
