# CS224N Lecture 10：Prompting、Instruction Finetuning、RLHF 与 DPO

> 本讲主题：**从语言模型走向能够遵循指令的助手**  
> 本笔记以 CS224N Spring 2024 Lecture 10 课件为主要依据，并合并了本次对话中关于 SFT、Reward Model、Reference Model、Policy Model、RLHF 在线训练、DPO 离线训练，以及模型上线流程的追问与澄清。  
> 课件重点是 Prompting、Instruction Finetuning、RLHF 和 DPO。关于 PPO 内部的 Value Model、生产模型上线流程等内容属于帮助理解的补充，会明确标注。

---

# 一、本讲的核心问题

Lecture 09 讲了如何通过大规模预训练，让语言模型学习语言规律、知识和一定的推理模式。

但是，预训练语言模型的目标只是：

> 根据前文，预测训练文本中最可能出现的下一个 token。

用户真正需要的却是：

> 理解指令，完成任务，给出有帮助、清晰并且符合人类偏好的回答。

二者并不完全相同。

本讲研究的就是下面这条发展路线：

```text
预训练语言模型
      ↓
Zero-Shot / Few-Shot Prompting
      ↓
Instruction Finetuning / SFT
      ↓
收集人类偏好数据
      ↓
RLHF 或 DPO
      ↓
更接近“助手”的语言模型
```

---

# 二、整讲路线图与优缺点

课件最后的 Lecture Plan 总结了三种主要方法。

## 1. Zero-Shot 和 Few-Shot In-Context Learning

### 优点

- 不需要微调，不需要梯度更新；
- 只要修改 Prompt，就能让同一个模型执行不同任务；
- Prompt Engineering 可以改善表现；
- Chain-of-Thought 等提示方法可以帮助复杂推理。

### 缺点

- 上下文窗口能够容纳的信息有限；
- 示例、说明和任务输入都会占用上下文长度；
- Prompt 的微小变化可能导致较大结果差异；
- 很复杂的任务通常不能只靠 Prompt 临时学会，可能仍需要真正的梯度训练。

---

## 2. Instruction Finetuning

### 优点

- 方法直接：使用“指令—理想回答”进行监督学习；
- 训练过程与普通语言模型微调相似，通常比强化学习简单；
- 在大量不同任务上混合训练后，可以泛化到训练时没有见过的新任务；
- 模型不再只会续写，而会逐渐学会理解自然语言任务描述。

### 缺点

- 为大量任务收集高质量示范回答非常昂贵；
- 开放式任务往往没有唯一正确答案；
- 人类写出的示范回答本身可能不是最优答案；
- token 级语言模型损失与“人类真正更喜欢哪个完整回答”之间存在错位。

---

## 3. Optimizing for Human Preferences：RLHF / DPO

### 优点

- 直接使用人类对完整回答的偏好，而不只比较 token 是否与某个标准答案一致；
- 人类只需要比较多个候选回答，不一定要从头写出完美答案；
- 可以从有限的偏好标注中训练一个偏好模型，并将这种偏好推广到更多没有人工标签的新回答；
- 能明显改变模型的回答风格，使回答更完整、清晰、礼貌并更像助手。

### 缺点

- 经典 RLHF 的强化学习训练复杂、昂贵且对超参数敏感；
- 人类偏好并不总是可靠；
- 人们可能偏爱“听起来权威”的错误答案；
- Reward Model 只是对人类偏好的近似，可能比人类偏好本身更加不可靠；
- 过度优化 Reward Model 可能产生 Reward Hacking 和幻觉；
- 标注者的文化、价值观和偏见可能进入最终模型。

这张路线图可以压缩为：

```text
Prompting：不改参数，临时告诉模型做什么
SFT：通过示范，训练模型遵循指令
RLHF / DPO：通过比较，训练模型偏向人类更喜欢的回答
```

---

# 三、从 GPT 到 In-Context Learning

## 1. Zero-Shot Learning

Zero-Shot 指的是：

> 不提供任务示例，也不更新模型参数，只通过任务描述让模型完成任务。

例如：

```text
请把下面的英文翻译成中文：
The weather is nice today.
```

模型根据预训练过程中学到的语言知识，推断当前任务是翻译。

---

## 2. Few-Shot Learning

Few-Shot 指的是：

> 把少量输入—输出示例放进 Prompt，再让模型完成新样本。

例如：

```text
cat → 猫
dog → 狗
apple → 苹果
orange →
```

模型参数并没有变化，只是根据当前上下文识别出了“英文翻译成中文”的任务模式。

因此也叫：

```math
\text{In-Context Learning}
```

这里的“学习”不是梯度学习，而是模型根据上下文临时调整自己的输出行为。

---

## 3. In-Context Learning 与真正微调的区别

### In-Context Learning

```text
任务信息：放在 Prompt 中
参数是否改变：否
是否反向传播：否
有效时间：当前上下文
```

### Finetuning

```text
任务信息：放在训练数据中
参数是否改变：是
是否反向传播：是
有效时间：写入模型参数，后续输入也会受影响
```

---

# 四、Prompting 的局限

课件用多位数加法说明：有些任务对普通 Zero-Shot 或 Few-Shot Prompting 仍然太难，尤其是需要多个中间步骤的任务。

一个模型可能知道每一步局部规则，但如果被要求直接输出最终答案，它可能在没有显式中间过程的情况下失败。

因此产生了：

```math
\text{Chain-of-Thought Prompting}
```

---

# 五、Chain-of-Thought Prompting

## 1. 核心思想

Chain-of-Thought，简称 CoT，是让模型先生成中间推理步骤，再生成最终答案。

例如：

```text
问题：一个杂技演员有 16 个球。一半是高尔夫球，
一半的高尔夫球是蓝色。蓝色高尔夫球有几个？

回答：让我们一步一步思考。
16 个球的一半是 8 个高尔夫球；
8 个高尔夫球的一半是 4 个蓝色高尔夫球；
所以答案是 4。
```

它把原本需要模型一次完成的复杂映射拆成多个较简单的 token 生成步骤。

---

## 2. Few-Shot CoT

Few-Shot CoT 会在 Prompt 中提供带有推理过程的示例：

```text
问题 1 → 中间推理 → 答案 1
问题 2 → 中间推理 → 答案 2
新问题 →
```

模型会模仿示例中的推理格式。

---

## 3. Zero-Shot CoT

Zero-Shot CoT 不需要完整示例，只加入类似下面的提示：

```text
Let's think step by step.
```

模型也可能主动生成中间步骤。

课件强调，CoT 的效果具有明显的模型规模效应：模型足够大时，CoT 才更容易产生显著提升。

---

## 4. Prompt Engineering 的问题

Prompt Engineering 的优点是灵活、无需训练，但也有明显局限：

- Prompt 设计有时像“黑魔法”；
- 不同措辞可能导致完全不同的结果；
- 示例必须放在上下文中，消耗上下文长度；
- Jailbreak 也可以被理解成恶意的 Prompt Engineering；
- 模型并没有真正把任务能力稳定写入参数。

因此，对于需要稳定执行的复杂任务，通常还要进行梯度训练。

---

# 六、Language Modeling 不等于 Assisting Users

预训练语言模型学到的是：

```math
P(y_t\mid y_1,\ldots,y_{t-1})
```

先定义：

- $y_t$：当前需要预测的 token；
- $y_1,\ldots,y_{t-1}$：此前的 token；
- $P(y_t\mid y_1,\ldots,y_{t-1})$：根据前文预测当前 token 的概率。

这个目标要求模型模仿训练文本，但不保证模型会：

- 正确理解用户意图；
- 直接回答问题；
- 拒绝不安全请求；
- 承认自己不知道；
- 给出人类认为最有帮助的答案。

所以课件强调：

> Language modeling 与 assisting users 不是同一个目标。

---

# 七、Instruction Finetuning / SFT

Instruction Finetuning 通常也叫：

```math
\text{Supervised Fine-Tuning，SFT}
```

其训练数据形式是：

```text
指令 + 可选输入 → 理想输出
```

例如：

```text
指令：判断下面评论的情感。
输入：This movie was wonderful.
输出：positive
```

或者：

```text
指令：把下面的句子翻译成法语。
输入：The cat is sleeping.
输出：Le chat dort.
```

---

## 1. SFT 的训练目标

先定义：

- $x$：指令和任务输入；
- $y=(y_1,\ldots,y_T)$：人类提供的理想回答；
- $y_{\lt t}=(y_1,\ldots,y_{t-1})$：回答中第 $t$ 个位置之前的 token；
- $p_\theta$：参数为 $\theta$ 的语言模型；
- $J_{\mathrm{SFT}}(\theta)$：监督微调损失。

则：

```math
J_{\mathrm{SFT}}(\theta)
=
-\sum_{t=1}^{T}
\log p_\theta(y_t\mid x,y_{\lt t})
```

意思是：

> 给定指令和此前的正确回答 token，提高下一个正确 token 的概率。

这通常使用 Teacher Forcing，即训练时把真实的前缀提供给模型。

---

## 2. 为什么要混合许多任务

如果模型只在一个任务上微调，它可能只会执行这一种任务。

Instruction Finetuning 会混合：

- 分类；
- 问答；
- 翻译；
- 摘要；
- 改写；
- 信息抽取；
- 序列标注；
- 推理任务。

模型逐渐学到的不只是某个任务，而是：

> 看到自然语言指令后，推断用户想让自己执行什么操作。

---

## 3. Super-NaturalInstructions

课件举例说明，大规模 Instruction Tuning 数据集可以包含：

- 一千多个任务；
- 数百万示例；
- 分类、序列标注、改写、翻译和问答等多种任务。

数据规模和模型规模对 Instruction Tuning 的效果都很重要。

---

## 4. FLAN-T5

T5 原本是 Encoder–Decoder 模型，并使用 Span Corruption 预训练。

FLAN-T5 在大量指令任务上继续微调，使模型能够更好地执行自然语言指令。

课件给出的核心观察是：

> 模型越大，Instruction Finetuning 带来的提升通常越明显。

---

## 5. 如何评估多任务模型

课件介绍了两类多任务评测：

### MMLU

包含多个知识密集型学科，用来评估模型在不同领域中的知识与理解能力。

### BIG-Bench

包含大量不同类型的任务，用来测试语言模型在广泛能力上的表现。

这些基准希望回答：

> 模型是否真的能在训练时没有见过的任务上泛化？

---

# 八、Instruction Finetuning 为什么仍然不够

## 1. 收集示范数据昂贵

SFT 需要人类提供高质量回答。

如果希望覆盖成千上万个任务，就需要：

- 设计指令；
- 编写示范；
- 检查事实；
- 控制格式；
- 保证不同标注者的一致性。

这些工作成本很高。

---

## 2. 开放任务没有唯一正确答案

例如：

```text
写一个关于小狗和它的宠物蚱蜢的故事。
```

可能有无数个合理答案，无法像分类任务一样提供唯一标签。

---

## 3. token 级错误并不等价

语言模型损失按 token 计算。

但是，从人类角度看，不同错误的严重程度差异很大：

```text
巴黎是法国的首都。
巴黎是德国的首都。
```

第二句可能只改变少数 token，却造成严重事实错误。

而下面两个句子可能 token 不同，但意义几乎相同：

```text
巴黎是法国首都。
巴黎是法国的首都。
```

因此：

> token 是否与示范答案完全一致，不等于整段回答是否真正优秀。

---

## 4. 人类示范也可能是次优的

SFT 的目标是模仿训练答案。

但示范答案可能：

- 不完整；
- 不够清晰；
- 表达普通；
- 存在事实错误；
- 并不是多个候选答案中最好的一个。

所以 SFT 的目标和“满足人类偏好”之间仍有差距。

---

# 九、偏好数据集

RLHF 和 DPO 通常都需要偏好数据。

先定义：

- $x$：用户指令；
- $y^w$：人类更喜欢的回答，winner；
- $y^l$：人类较不喜欢的回答，loser；
- $D$：由偏好比较组成的数据集。

一个样本写成：

```math
(x,y^w,y^l)
```

数据通常这样产生：

```text
给定同一个 Prompt
        ↓
语言模型生成多个候选回答
        ↓
人工比较或排序
        ↓
得到 winner 和 loser
```

---

## 1. 为什么使用成对比较

直接让标注者给回答打分，例如：

```text
回答 A：7.3 分
回答 B：6.8 分
```

会受到个人评分尺度影响。

不同标注者对“7 分”的理解可能完全不同。

相比之下，人们通常更容易回答：

```text
A 和 B 哪个更好？
```

所以课件使用 pairwise comparison，即成对比较。

---

# 十、Reward Model

Reward Model，简称 RM，是经典 RLHF 中额外训练的模型。

它接收：

```text
指令 x + 回答 y
```

输出一个标量：

```math
RM_\phi(x,y)\in\mathbb R
```

先定义：

- $RM_\phi$：参数为 $\phi$ 的奖励模型；
- $x$：指令；
- $y$：候选回答；
- 输出越大，表示奖励模型认为人类越喜欢该回答。

Reward Model 不是在判断“这个 token 对不对”，而是在给**整个回答**打分。

---

## 1. Reward Model 从哪里来

课件没有规定唯一的网络架构。

常见做法是：

```text
预训练或 SFT 语言模型的 Transformer 主体
              ↓
读取完整 Prompt 和回答
              ↓
把原来的词表预测头换成标量输出头
              ↓
输出一个奖励分数
```

因此 Reward Model 通常不是从零开始训练，而是从已有语言模型参数初始化，再用偏好数据训练。

这是实现上的常见做法；课件核心只要求它能够从输入和回答预测标量奖励。

---

# 十一、Bradley–Terry 偏好模型

先定义 Sigmoid 函数：

```math
\sigma(z)
=
\frac{1}{1+\exp(-z)}
```

它把任意实数映射到零和一之间。

Reward Model 将人类更喜欢 winner 的概率写成：

```math
P(y^w\succ y^l\mid x)
=
\sigma
\left(
RM_\phi(x,y^w)-RM_\phi(x,y^l)
\right)
```

其中：

- $y^w\succ y^l$：表示人类更偏好 winner；
- $RM_\phi(x,y^w)$：winner 的奖励分数；
- $RM_\phi(x,y^l)$：loser 的奖励分数；
- 二者差值越大，模型预测 winner 获胜的概率越高。

---

## 1. 数值直觉

如果：

```math
RM_\phi(x,y^w)=8
```

并且：

```math
RM_\phi(x,y^l)=3
```

则分数差为：

```math
8-3=5
```

Sigmoid 输出接近一，表示模型非常确信 winner 更好。

如果两个分数相同，差值为零：

```math
\sigma(0)=0.5
```

表示模型无法区分二者。

---

## 2. Reward Model 损失

先定义：

- $J_{\mathrm{RM}}(\phi)$：奖励模型训练损失；
- $\mathbb E$：对数据集中的偏好样本取平均。

损失为：

```math
J_{\mathrm{RM}}(\phi)
=
-\mathbb E_{(x,y^w,y^l)\sim D}
\left[
\log\sigma
\left(
RM_\phi(x,y^w)-RM_\phi(x,y^l)
\right)
\right]
```

其目标是：

> 让 winner 的分数高于 loser。

如果 winner 分数已经明显更高，损失较小；如果 loser 分数更高，损失较大。

---

# 十二、经典 RLHF 的模型角色

RLHF 全称是：

```math
\text{Reinforcement Learning from Human Feedback}
```

经典 RLHF 通常涉及以下角色。

## 1. SFT Model

来源：

```text
预训练语言模型
      ↓
用“指令—示范回答”进行监督微调
      ↓
SFT 模型
```

SFT 模型已经能够基本遵循指令，是 RLHF 的起点。

---

## 2. Reward Model

来源：

```text
模型生成多个回答
      ↓
人工比较回答
      ↓
偏好数据
      ↓
训练 Reward Model
```

它在强化学习阶段通常保持冻结，只负责给新回答评分。

---

## 3. Reference Model

从 SFT 模型复制得到，并保持冻结。

记作：

```math
p_{\mathrm{ref}}(y\mid x)
```

课件使用：

```math
p^{\mathrm{PT}}(y\mid x)
```

表示初始化模型。实际系统中，它通常是预训练后又经过 SFT 的固定参考模型。

Reference Model 的作用是：

> 防止新的 Policy 为了追求奖励而偏离原来的语言能力太远。

---

## 4. Policy Model

同样从 SFT 模型复制，但它是可训练的。

记作：

```math
p_\theta^{\mathrm{RL}}(y\mid x)
```

其中：

- $\theta$：强化学习阶段需要更新的模型参数；
- $p_\theta^{\mathrm{RL}}(y\mid x)$：Policy 对完整回答 $y$ 的生成概率。

Policy 是 RLHF 最终想得到的语言模型。

---

## 5. 经典 RLHF 的结构

```text
预训练模型
      ↓
SFT
      ↓
SFT 模型
  ├── 冻结 Reference Model
  └── 可训练 Policy Model

偏好数据
      ↓
训练 Reward Model
      ↓
冻结 Reward Model

Policy 生成新回答
      ↓
Reward Model 打分
      ↓
加入 KL 惩罚
      ↓
PPO 更新 Policy
```

需要注意：

> RLHF 不是每一轮都重新创建一个全新语言模型，而是不断更新同一个 Policy checkpoint。

每轮更新后，新的 Policy 再生成下一批回答。

---

# 十三、RLHF 的基础奖励目标

先定义：

- $x$：一个 Prompt；
- $\hat y$：当前 Policy 采样出的回答；
- $RM_\phi(x,\hat y)$：Reward Model 对回答的分数；
- $p_\theta^{\mathrm{RL}}(\hat y\mid x)$：当前 Policy 生成该回答的概率。

最直接的目标是最大化：

```math
\mathbb E_{\hat y\sim p_\theta^{\mathrm{RL}}(\cdot\mid x)}
\left[
RM_\phi(x,\hat y)
\right]
```

意思是：

> 当前 Policy 生成很多回答，希望这些回答的平均奖励越来越高。

---

# 十四、为什么不能只追求 Reward Model 分数

Reward Model 是从有限偏好数据中学习的近似模型，并不完美。

如果 Policy 只追求高奖励，它可能发现一些 Reward Model 的漏洞，例如：

- 回答越来越长；
- 使用过度自信的语气；
- 反复使用标注者喜欢的固定格式；
- 生成表面有帮助但事实错误的内容；
- 输出 Reward Model 喜欢、但人类真正不需要的文本。

这叫：

```math
\text{Reward Hacking}
```

因此必须限制 Policy 不要偏离原始模型太远。

---

# 十五、KL 正则化的 RLHF 目标

先定义：

- $p_\theta^{\mathrm{RL}}(\hat y\mid x)$：当前可训练 Policy 的概率；
- $p_{\mathrm{ref}}(\hat y\mid x)$：冻结 Reference Model 的概率；
- $\beta>0$：控制偏离惩罚强度的系数。

RLHF 的正则化目标为：

```math
\mathbb E_{\hat y\sim p_\theta^{\mathrm{RL}}(\cdot\mid x)}
\left[
RM_\phi(x,\hat y)
-
\beta
\log
\frac{
p_\theta^{\mathrm{RL}}(\hat y\mid x)
}{
p_{\mathrm{ref}}(\hat y\mid x)
}
\right]
```

这个目标包含两种力量。

## 第一项：偏好奖励

```math
RM_\phi(x,\hat y)
```

希望 Policy 产生人类更喜欢的回答。

## 第二项：偏离惩罚

```math
-\beta
\log
\frac{
p_\theta^{\mathrm{RL}}(\hat y\mid x)
}{
p_{\mathrm{ref}}(\hat y\mid x)
}
```

希望 Policy 不要为了奖励而与 Reference Model 差异过大。

---

## 1. 概率比怎样理解

如果：

```math
p_\theta^{\mathrm{RL}}(\hat y\mid x)
>
p_{\mathrm{ref}}(\hat y\mid x)
```

说明新 Policy 相比 Reference 更偏爱这个回答。

此时概率比大于一，对数为正，前面又有负号，所以会扣除一部分奖励。

因此：

> Policy 要明显提高某个回答的概率，必须用足够高的偏好奖励来“支付”这种改变。

---

## 2. 为什么是 KL 散度

先定义 KL 散度：

```math
D_{\mathrm{KL}}
\left(
p_\theta^{\mathrm{RL}}(\cdot\mid x)
\Vert
p_{\mathrm{ref}}(\cdot\mid x)
\right)
=
\mathbb E_{\hat y\sim p_\theta^{\mathrm{RL}}}
\left[
\log
\frac{
p_\theta^{\mathrm{RL}}(\hat y\mid x)
}{
p_{\mathrm{ref}}(\hat y\mid x)
}
\right]
```

所以整个目标可以概括成：

```math
\text{Expected Human-Preference Reward}
-
\beta\times
\text{KL Divergence from Reference}
```

其中：

- $\beta$ 较大：更强调保持接近 Reference；
- $\beta$ 较小：允许 Policy 为了偏好奖励发生更大变化。

---

# 十六、完整回答的概率

RLHF 和 DPO 公式中的回答概率不是单个 token 的概率，而是整段回答的概率。

先定义：

- $y=(y_1,\ldots,y_T)$：完整回答；
- $y_{\lt t}=(y_1,\ldots,y_{t-1})$：回答前缀。

则：

```math
p_\theta(y\mid x)
=
\prod_{t=1}^{T}
p_\theta(y_t\mid x,y_{\lt t})
```

取对数：

```math
\log p_\theta(y\mid x)
=
\sum_{t=1}^{T}
\log p_\theta(y_t\mid x,y_{\lt t})
```

所以实现时通常把回答中各 token 的 log probability 相加。

---

# 十七、PPO 在 RLHF 中做什么

PPO 全称是：

```math
\text{Proximal Policy Optimization}
```

课件没有详细推导 PPO，只强调其总体作用。

在语言模型中可以对应为：

- Policy：当前语言模型；
- Action：每一步选择的 token；
- Trajectory：完整生成回答；
- Reward：Reward Model 分数减去 KL 惩罚。

训练循环是：

```text
当前 Policy 生成一批新回答
          ↓
Reward Model 给回答打分
          ↓
计算 KL 惩罚
          ↓
得到最终奖励
          ↓
PPO 提高高奖励回答的概率
          ↓
更新后的 Policy 继续生成新回答
```

所以 RLHF 通常属于在线或近似在线训练：训练样本会随着 Policy 的变化而变化。

---

## 补充：Value Model

经典 PPO 实现通常还会训练一个 Value Model，也叫 Critic。

它的作用是估计：

> 从当前状态继续生成，最终大约能获得多少奖励。

Value Model 可以帮助降低策略梯度的方差。

课件只把“fitting a value function”列为 RLHF 复杂性的来源，没有展开其数学推导。

---

# 十八、为什么 RLHF 很复杂

课件列出的主要问题包括：

## 1. 计算成本高

训练时需要同时运行：

- Policy；
- Reference Model；
- Reward Model；
- 常见实现中的 Value Model。

---

## 2. 在线采样很慢

每一轮都要让当前 Policy 自回归生成新回答，不能只读取固定数据直接计算损失。

---

## 3. 需要拟合 Value Function

Value Model 自身也要训练，增加了模型数量和训练不稳定性。

---

## 4. 对超参数敏感

例如：

- 学习率；
- PPO clip 范围；
- KL 系数；
- Reward 缩放；
- 采样温度；
- 每轮更新次数。

设置不当可能使模型：

- 几乎没有变化；
- 快速偏离原模型；
- 过度优化 Reward；
- 生成能力退化。

这推动了 DPO 的出现。

---

# 十九、DPO 的基本思想

DPO 全称是：

```math
\text{Direct Preference Optimization}
```

它提出：

> 能不能不单独训练 Reward Model，也不使用 PPO，而是直接使用 winner–loser 数据训练语言模型？

经典 RLHF：

```text
偏好数据
   ↓
训练 Reward Model
   ↓
Reward Model 给新回答打分
   ↓
PPO 更新 Policy
```

DPO：

```text
偏好数据
   ↓
直接构造语言模型损失
   ↓
反向传播更新 Policy
```

DPO 不是凭空删除 Reward Model，而是从 KL 正则化 RLHF 目标中推导出一个隐式奖励表达式。

---

# 二十、DPO 推导第一步：最优 Policy 的闭式解

先定义：

- $R(x,y)$：理想的人类偏好奖励；
- $p_{\mathrm{ref}}(y\mid x)$：冻结参考模型；
- $p^*(y\mid x)$：KL 正则化奖励目标下的最优 Policy；
- $\beta$：KL 惩罚系数；
- $Z(x)$：使所有回答概率加和为一的归一化常数。

RLHF 目标的最优分布可以写成：

```math
p^*(y\mid x)
=
\frac{1}{Z(x)}
p_{\mathrm{ref}}(y\mid x)
\exp
\left(
\frac{1}{\beta}R(x,y)
\right)
```

直觉是：

> 以 Reference Model 为基础，对高奖励回答的概率进行指数放大。

如果奖励上升：

```math
R(x,y)\uparrow
```

那么：

```math
\exp
\left(
\frac{R(x,y)}{\beta}
\right)
```

也会上升，从而提高该回答在最优 Policy 中的概率。

---

# 二十一、将奖励写成概率比

把上式重新整理：

```math
R(x,y)
=
\beta
\log
\frac{
p^*(y\mid x)
}{
p_{\mathrm{ref}}(y\mid x)
}
+
\beta\log Z(x)
```

DPO 使用当前可训练 Policy：

```math
p_\theta(y\mid x)
```

代替未知的最优 Policy，从而定义隐式奖励：

```math
R_\theta(x,y)
=
\beta
\log
\frac{
p_\theta(y\mid x)
}{
p_{\mathrm{ref}}(y\mid x)
}
+
\beta\log Z(x)
```

它的含义是：

> 如果当前 Policy 相对于 Reference 大幅提高了一个回答的概率，那么这个回答具有较高的隐式奖励。

---

# 二十二、为什么归一化常数会消失

偏好数据只关心同一 Prompt 下 winner 和 loser 的奖励差。

计算：

```math
R_\theta(x,y^w)-R_\theta(x,y^l)
```

代入隐式奖励：

```math
R_\theta(x,y^w)-R_\theta(x,y^l)
=
\beta
\log
\frac{
p_\theta(y^w\mid x)
}{
p_{\mathrm{ref}}(y^w\mid x)
}
-
\beta
\log
\frac{
p_\theta(y^l\mid x)
}{
p_{\mathrm{ref}}(y^l\mid x)
}
```

因为 winner 和 loser 使用同一个 Prompt：

```math
x
```

所以两边都有相同的：

```math
\beta\log Z(x)
```

相减后自动抵消。

这一步非常关键：

> DPO 不需要知道归一化常数，也不需要显式训练奖励分数，只需要比较 winner 和 loser 的相对概率变化。

---

# 二十三、DPO 的最终损失

为了让公式更容易理解，先定义：

```math
s_w
=
\log p_\theta(y^w\mid x)
-
\log p_{\mathrm{ref}}(y^w\mid x)
```

其中：

- $s_w$：当前 Policy 相对于 Reference，对 winner 的 log probability 提高了多少。

再定义：

```math
s_l
=
\log p_\theta(y^l\mid x)
-
\log p_{\mathrm{ref}}(y^l\mid x)
```

其中：

- $s_l$：当前 Policy 相对于 Reference，对 loser 的 log probability 提高了多少。

DPO 希望：

```math
s_w>s_l
```

再定义：

```math
\Delta_\theta=s_w-s_l
```

最终损失为：

```math
J_{\mathrm{DPO}}(\theta)
=
-\mathbb E_{(x,y^w,y^l)\sim D}
\left[
\log\sigma
\left(
\beta\Delta_\theta
\right)
\right]
```

完整展开为：

```math
J_{\mathrm{DPO}}(\theta)
=
-\mathbb E_D
\left[
\log\sigma
\left(
\beta
\left[
\log
\frac{
p_\theta(y^w\mid x)
}{
p_{\mathrm{ref}}(y^w\mid x)
}
-
\log
\frac{
p_\theta(y^l\mid x)
}{
p_{\mathrm{ref}}(y^l\mid x)
}
\right]
\right)
\right]
```

---

# 二十四、DPO 损失逐项理解

## 1. winner 项

```math
\log
\frac{
p_\theta(y^w\mid x)
}{
p_{\mathrm{ref}}(y^w\mid x)
}
```

表示：

> 新 Policy 相比 Reference，把 winner 的概率提高了多少。

## 2. loser 项

```math
\log
\frac{
p_\theta(y^l\mid x)
}{
p_{\mathrm{ref}}(y^l\mid x)
}
```

表示：

> 新 Policy 相比 Reference，把 loser 的概率提高了多少。

## 3. 两项之差

DPO 希望 winner 的相对提升大于 loser：

```math
\Delta_\theta>0
```

如果成立，Sigmoid 接近一，损失变小。

如果新 Policy 反而更偏向 loser，差值为负，损失变大，梯度会推动模型：

- 提高 winner 的相对概率；
- 降低 loser 的相对概率。

---

# 二十五、用数值例子理解 DPO

假设：

```math
\log
\frac{
p_\theta(y^w\mid x)
}{
p_{\mathrm{ref}}(y^w\mid x)
}
=1.5
```

并且：

```math
\log
\frac{
p_\theta(y^l\mid x)
}{
p_{\mathrm{ref}}(y^l\mid x)
}
=-0.5
```

则：

```math
\Delta_\theta
=1.5-(-0.5)=2
```

若：

```math
\beta=1
```

则偏好概率为：

```math
\sigma(2)\approx0.88
```

说明当前 Policy 已经明显偏向 winner，损失较小。

反过来，如果：

```math
\Delta_\theta=-2
```

则：

```math
\sigma(-2)\approx0.12
```

损失较大，模型会被推动去提高 winner、降低 loser。

---

# 二十六、为什么 DPO 不是只训练 winner

如果只对 winner 做 SFT，损失可能是：

```math
-\log p_\theta(y^w\mid x)
```

它只告诉模型：

> 提高 winner 的概率。

但它没有明确利用：

- loser 为什么更差；
- winner 应该相对于 loser 提升多少；
- 新模型相对于原模型应该改变多少。

DPO 同时使用 winner、loser 和 Reference，所以学到的是：

> 相对于原模型，更偏向 winner，而不是 loser。

---

# 二十七、DPO 中的 beta

在理论来源中：

```math
\beta
```

是 RLHF 目标中的 KL 惩罚强度。

因此：

- 理论上，较大的 $\beta$ 更强调接近 Reference；
- 较小的 $\beta$ 允许为偏好奖励发生更大改变。

在 DPO 损失中，它同时缩放 winner–loser 的 log-ratio 差值，影响：

- 偏好分类尺度；
- 梯度大小；
- Policy 相对 Reference 的变化程度。

不能只看 DPO 公式中的乘法，就简单理解成“$\beta$ 越大，模型一定变化越大”。它的含义来自原来的 KL 正则化目标。

---

# 二十八、DPO 需要哪些模型

标准 DPO 通常从一个已经 SFT 的模型开始。

```text
SFT 模型
  ├── 冻结 Reference Model
  └── 可训练 DPO Policy
```

需要：

1. 固定的偏好数据集；
2. 一个可训练 Policy；
3. 一个冻结 Reference。

不需要：

- 显式 Reward Model；
- PPO；
- Value Model；
- 训练过程中不断在线生成新回答。

Reference 虽然需要一份模型参数或对应的缓存概率，但它不参与梯度更新。

---

# 二十九、RLHF 与 DPO 是否都需要偏好数据

通常都需要。

共同的偏好数据形式为：

```math
(x,y^w,y^l)
```

区别是它们如何使用这些数据。

## RLHF

```text
固定偏好数据
      ↓
训练 Reward Model
      ↓
当前 Policy 不断生成新的回答
      ↓
Reward Model 为新回答打分
      ↓
PPO 更新 Policy
```

## DPO

```text
固定偏好数据
      ↓
直接计算 Policy 与 Reference 的概率
      ↓
计算 DPO 损失
      ↓
像普通监督训练一样更新 Policy
```

---

# 三十、RLHF 是在线，DPO 是离线吗

可以这样理解，但要加上“经典”或“标准”两个限定词。

## 经典 RLHF

通常属于在线或近似在线训练：

```text
当前 Policy 生成回答
      ↓
Reward Model 打分
      ↓
更新 Policy
      ↓
新的 Policy 再生成下一批回答
```

Policy 变化后，训练中看到的回答分布也会变化。

## 标准 DPO

通常使用提前收集好的固定偏好数据：

```text
固定 winner–loser 数据
      ↓
重复读取不同 batch
      ↓
不断降低 DPO 损失
```

DPO 调整的是模型参数，不是修改数据集中的回答文本。

训练完成后，模型以后生成 winner 类型回答的概率更高，生成 loser 类型回答的概率更低。

课件用一句话概括 DPO 的限制：

> DPO 简单有效，但不利用在线数据。

后续研究存在在线 DPO 和迭代式偏好优化，但不属于本讲讲解的标准 DPO。

---

# 三十一、RLHF 与 DPO 对比

| 方面 | 经典 RLHF | 标准 DPO |
|---|---|---|
| 是否需要偏好数据 | 是 | 是 |
| 是否先做 SFT | 通常是 | 通常是 |
| 是否训练显式 Reward Model | 是 | 否 |
| 是否使用 Reference Model | 是 | 是 |
| 是否使用 PPO | 通常是 | 否 |
| 是否需要 Value Model | PPO 实现通常需要 | 不需要 |
| 训练数据 | 当前 Policy 在线生成的新回答 | 通常是固定偏好数据 |
| 训练形式 | 强化学习奖励最大化 | 类似二分类的监督损失 |
| 复杂度 | 高 | 较低 |
| 主要优点 | 可以对当前 Policy 的新样本持续优化 | 简单、稳定、实现成本低 |
| 主要缺点 | 昂贵、难调、可能 Reward Hacking | 不直接利用在线新数据，依赖固定数据覆盖 |

一句话：

> RLHF 先学习“什么回答能得高分”，再用强化学习追求高分；DPO 直接让模型学习“winner 应该比 loser 更可能”。

---

# 三十二、为什么 DPO 叫 Direct

Reward Model 的损失是：

```math
-\log\sigma
\left(
RM_\phi(x,y^w)-RM_\phi(x,y^l)
\right)
```

DPO 将奖励差替换为 Policy 相对 Reference 的概率比差：

```math
RM(x,y^w)-RM(x,y^l)
\quad\Longrightarrow\quad
\beta\Delta_\theta
```

于是：

```text
偏好标签
   ↓
DPO 损失
   ↓
直接更新语言模型参数
```

中间不再需要显式 RM 和 PPO，所以叫 Direct Preference Optimization。

---

# 三十三、InstructGPT 与 ChatGPT 的课件案例

课件使用 InstructGPT 展示了大规模 Instruction Tuning 与 RLHF 的流程：

```text
预训练语言模型
      ↓
人工示范数据进行 SFT
      ↓
模型生成多个候选回答
      ↓
人工排序
      ↓
训练 Reward Model
      ↓
通过 RLHF 优化 Policy
```

课件也说明，早期 ChatGPT 使用了 Instruction Finetuning 加 RLHF 来训练对话助手。

需要注意：

> 课件没有公开现代生产模型的完整训练配方，商业模型的具体数据、参数和训练步骤往往不会完全公开。

---

# 三十四、经过 RLHF 或 DPO 后会直接上线吗

> 本节是帮助理解“训练模型”和“部署产品”的补充，不是课件公式部分。

RLHF 或 DPO 完成后得到的是候选模型 checkpoint，并不等于可以立刻上线。

通常还需要：

```text
后训练候选模型
      ↓
能力评测
      ↓
事实性评测
      ↓
安全评测和 Red Teaming
      ↓
发现问题后继续训练或增加防护
      ↓
系统指令、工具权限和产品安全层集成
      ↓
分阶段部署
      ↓
上线监控与后续版本迭代
```

所以一个实际助手产品通常是：

```text
后训练模型
+
系统指令
+
工具调用系统
+
安全分类器和权限控制
+
监控与评测机制
```

模型上线后也不会在每次聊天结束时立刻对自身权重进行梯度更新。用户反馈通常经过筛选、整理和训练流程，用于后续新的模型版本。

---

# 三十五、RLHF / DPO 带来的行为变化

课件展示了后训练前后明显的风格差异。

经过偏好训练后，模型通常更倾向于：

- 使用更清楚的结构；
- 给出更详细的解释；
- 使用列表和分段；
- 更直接地回答问题；
- 表现得更礼貌；
- 更像一个交互式助手。

但是，这些变化不一定全部等于真实能力提升。

例如：

> 更流畅、更详细、更有信心的回答，也可能包含事实错误。

所以风格偏好不能代替事实性评估。

---

# 三十六、RLHF 与 Reward Modeling 的局限

## 1. 人类偏好不可靠

人类可能偏爱：

- 更长的回答；
- 更自信的语气；
- 更符合自己立场的内容；
- 表面完整但实际错误的解释。

偏好标签不等于客观真理。

---

## 2. Reward Hacking

如果 Policy 发现某些表面特征能获得高奖励，就可能大量使用它们，而不真正完成任务。

例如：

```text
看起来礼貌、权威、结构完整
            ≠
事实一定正确
```

---

## 3. Reward Model Over-Optimization

随着对 Reward Model 的优化越来越强，模型在 Reward Model 上的分数可能持续提高，但真正的人类满意度可能先上升后下降。

原因是：

> Policy 开始利用 Reward Model 的误差，而不是学习人类真正想要的行为。

KL 惩罚可以缓解这个问题，但不能完全消除。

---

## 4. 幻觉

如果标注者偏爱“有答案”而不是“承认不知道”，模型可能学会：

- 不确定时仍然回答；
- 用自信语言包装错误；
- 编造事实以保持回答完整。

这会加重 hallucination。

---

## 5. 人类偏见与标注者偏见

偏好数据受标注者影响：

- 文化背景；
- 政治观点；
- 价值观；
- 专业知识；
- 工作规范；
- 劳动条件。

所以模型学到的“人类偏好”实际上可能只是特定人群和标注流程中的偏好。

---

## 6. Reward Model 比人类偏好更加不可靠

Reward Model 不是人类本身，而是对有限偏好数据的函数拟合。

因此存在两层误差：

```text
真实世界中什么是好回答
        ↓ 第一层近似
标注者给出的偏好
        ↓ 第二层近似
Reward Model 学到的偏好函数
```

这就是课件最后所说：

> Human preferences are fallible; models of human preferences even more so.

---

# 三十七、DPO 是否解决了全部问题

没有。

DPO 解决的是：

- 不需要显式 Reward Model；
- 不需要 PPO；
- 训练更接近普通监督学习；
- 成本和复杂度更低。

但它仍然依赖：

- 偏好数据质量；
- winner 和 loser 的覆盖范围；
- 标注者偏见；
- Reference Model 的质量；
- 固定离线数据是否代表模型部署后的真实输入。

因此：

> DPO 简化了优化流程，但没有自动解决偏好数据本身的问题。

---

# 三十八、What’s Next

课件最后指出，RLHF 和偏好优化仍然是快速发展的领域。

## 1. RL from AI Feedback

使用 AI 模型提供部分反馈，减少全部由人类标注的成本。

例如 Constitutional AI 的直觉是：

```text
模型产生回答
      ↓
根据一组原则批评回答
      ↓
根据批评修改回答
      ↓
使用修改后的数据继续训练
```

---

## 2. 使用模型自己的输出继续训练

模型可以生成：

- 推理过程；
- 代码；
- 候选答案；
- 自我修正。

再从中筛选高质量输出，作为新训练数据。

课件提到 Self-Taught Reasoner 等方向。

---

## 3. 个性化语言模型

不同用户可能具有不同偏好。

统一的 Reward Model 可能把所有人压缩为一种平均偏好，因此后续研究还会探索：

- 用户个性化；
- 多元价值观；
- 可控助手行为；
- 不同用户群体的偏好差异。

---

## 4. RLHF 不能解决所有问题

课件明确提醒，大模型的很多问题未必能单靠 RLHF 解决，例如：

- 模型规模与计算成本；
- 幻觉；
- 知识过时；
- 基础推理能力不足；
- 数据质量问题。

偏好训练主要改变模型行为，不会自动赋予模型原本不存在的知识和能力。

---

# 三十九、从语言模型到助手的完整演进

```text
大规模预训练
   ↓
模型学会文本续写、知识和语言模式
   ↓
模型规模增大
   ↓
出现 Zero-Shot 与 Few-Shot In-Context Learning
   ↓
通过 Prompt 指定任务
   ↓
CoT 等 Prompt Engineering 改善复杂推理
   ↓
但上下文有限，复杂任务不稳定
   ↓
Instruction Finetuning / SFT
   ↓
模型通过大量示范学会遵循指令
   ↓
但示范昂贵，token 损失与人类偏好不一致
   ↓
收集 winner–loser 偏好数据
   ↓
经典 RLHF：
SFT → Reward Model → Policy + Reference → PPO
   ↓
Reward Model 分数 + KL 惩罚
   ↓
但强化学习复杂且容易 Reward Hacking
   ↓
DPO：
用 Policy / Reference 概率比表示隐式奖励
   ↓
直接使用偏好分类损失更新 Policy
   ↓
得到更简单的离线偏好优化方法
```

---

# 四十、常见误区

## 1. Prompting 是否会更新模型参数

不会。

Prompting 和 In-Context Learning 只改变当前输入上下文。

---

## 2. Instruction Tuning 是否等于 RLHF

不等于。

Instruction Tuning 是监督学习，模仿示范回答；RLHF 使用偏好和强化学习继续优化。

---

## 3. RLHF 是否每轮都重新训练一个全新模型

不是。

通常从 SFT 模型复制出一个 Policy，并不断迭代更新同一个 Policy。

每轮新产生的是回答样本，不是从头创建的新模型。

---

## 4. Reward Model 是否在 PPO 阶段不断重新训练

经典流程中通常不会。

Reward Model 先用偏好数据训练，然后在 Policy 优化阶段冻结并负责打分。

实际系统可能迭代更新偏好数据和 RM，但这不是课件中的基本单轮流程。

---

## 5. DPO 是否不需要偏好数据

需要。

它仍然需要 winner–loser 比较，只是不训练显式 Reward Model。

---

## 6. DPO 是否不需要额外模型

它通常需要：

- 可训练 Policy；
- 冻结 Reference。

但不需要 Reward Model、PPO 和 Value Model。

---

## 7. DPO 是否会修改数据集中的回答

不会。

它修改的是模型参数，使未来生成概率发生变化。

---

## 8. DPO 是否完全脱离 RLHF

不是。

DPO 的公式正是从 KL 正则化 RLHF 目标的闭式最优解推导出来的。

---

## 9. Reward Model 分数高是否代表回答一定真实

不代表。

Reward Model 只预测偏好，可能把流畅、自信误认为正确。

---

## 10. 经过 RLHF 或 DPO 是否能直接上线

通常不能。

还需要能力、安全、事实性、红队测试和产品系统集成。

---

# 四十一、最应该记住的内容

## 第一句

> 预训练教模型预测文本；Instruction Finetuning 教模型遵循指令；RLHF 和 DPO 教模型更偏向人类喜欢的回答。

## 第二句

> Zero-Shot 和 Few-Shot In-Context Learning 不更新参数，优点是灵活，缺点是上下文有限且复杂任务不稳定。

## 第三句

> SFT 使用“指令—示范回答”进行普通交叉熵训练，简单有效，但示范数据昂贵，而且 token 级目标不等于人类整体偏好。

## 第四句

> RLHF 和 DPO 通常都需要同一个形式的偏好数据：

```math
(x,y^w,y^l)
```

## 第五句

> Reward Model 通过 winner 与 loser 的分数差学习偏好：

```math
J_{\mathrm{RM}}(\phi)
=
-\mathbb E_D
\left[
\log\sigma
\left(
RM_\phi(x,y^w)-RM_\phi(x,y^l)
\right)
\right]
```

## 第六句

> 经典 RLHF 从 SFT 模型复制 Policy 和 Reference，使用冻结 Reward Model 给 Policy 在线生成的新回答打分，再通过 PPO 更新 Policy。

## 第七句

> RLHF 的目标是最大化偏好奖励，同时使用 KL 惩罚防止 Policy 偏离 Reference 太远。

## 第八句

> 标准 DPO 不训练显式 Reward Model，也不用 PPO，而是在固定偏好数据上直接更新 Policy。

## 第九句

> DPO 比较的是 winner 与 loser 相对于 Reference 的概率变化，而不是只提高 winner 的绝对概率。

## 第十句

> DPO 的核心损失是：

```math
J_{\mathrm{DPO}}(\theta)
=
-\mathbb E_D
\left[
\log\sigma
\left(
\beta
\left[
\log
\frac{
p_\theta(y^w\mid x)
}{
p_{\mathrm{ref}}(y^w\mid x)
}
-
\log
\frac{
p_\theta(y^l\mid x)
}{
p_{\mathrm{ref}}(y^l\mid x)
}
\right]
\right)
\right]
```

## 第十一句

> RLHF 是“生成新回答—Reward Model 打分—强化学习更新”的在线循环；标准 DPO 是“固定偏好数据—计算分类式损失—反向传播更新”的离线训练。

## 第十二句

> 人类偏好会出错，Reward Model 还会进一步近似这些偏好，因此 Reward Hacking、幻觉和价值观偏差是偏好训练的核心风险。
