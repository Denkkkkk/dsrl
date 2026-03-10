# `ActionChunkWrapper` 代码解释

对应源码位置：
[env_utils.py:250](/data/lidongquan-data/dsrl/env_utils.py:250)

## 这段代码整体在做什么

`ActionChunkWrapper` 的作用是：

把“策略一次输出的一大段动作”拆成多个底层环境动作，按顺序执行。

也就是说，外层 RL/策略看到的是：

- 一次 `step(action_chunk)`

但底层真实环境实际执行的是：

- `act_steps` 次 `env.step(single_action)`

这就是所谓的 `action chunk`。

---

## 为什么要这么做

在扩散策略或机器人控制里，模型常常不是每次只预测 1 个动作，而是预测未来连续若干步动作。

比如：

- `act_steps = 4`
- 单个底层动作维度是 `7`

那么外层策略一次给出来的动作形状其实就是：

- `4 x 7`

这段 wrapper 的工作，就是把这 `4` 个动作依次喂给底层环境。

---

## 逐段解释

### `__init__`

```python
def __init__(self, env, cfg, max_episode_steps=300):
```

这里包装一个已有环境 `env`，并读配置里的 `cfg.act_steps`。

关键成员：

- `self.env`
  - 底层真实环境
- `self.act_steps`
  - 每次外层动作里包含多少个子动作
- `self.max_episode_steps`
  - 底层环境最多允许执行多少个单步动作

### 动作空间扩展

```python
self.action_space = spaces.Box(
    low=np.tile(env.action_space.low, cfg.act_steps),
    high=np.tile(env.action_space.high, cfg.act_steps),
    dtype=np.float32
)
```

这一步把原来底层环境的单步动作空间复制 `act_steps` 次。

例如：

- 原始环境动作维度：`7`
- `act_steps=4`

那么 wrapper 后的动作维度就变成：

- `28`

也就是把 4 个动作拼成一个长向量。

### 观测空间处理

```python
if isinstance(env.observation_space, spaces.Dict):
    self.observation_space = env.observation_space
else:
    self.observation_space = spaces.Box(
        low=-np.ones(cfg.obs_dim),
        high=np.ones(cfg.obs_dim),
        dtype=np.float32
    )
```

这里不改变观测本身，只是沿用底层环境的观测空间定义。

分两种情况：

- 如果底层环境是 `Dict` 观测，就直接沿用
- 如果是普通向量观测，就手动构造一个 `Box`

### `reset`

```python
def reset(self, seed=None):
    obs = self.env.reset(seed=seed)
    self.count = 0
    return obs, {}
```

做两件事：

- 调底层环境 `reset`
- 把内部计数器 `self.count` 清零

这个 `count` 统计的是：

- 真实执行了多少个底层 action step

不是外层 chunk step 数。

---

## `step` 是核心

### 1. 先把输入动作 reshape 成动作序列

```python
if len(action.shape) == 1:
    action = action.reshape(self.act_steps, -1)
```

外层策略常常输出一个一维长向量，比如：

- shape = `(28,)`

这里把它变成：

- shape = `(4, 7)`

这样后面就能逐个子动作执行。

### 2. 准备收集每个子动作的结果

```python
obs_ = []
reward_ = []
done_ = []
info_ = []
```

因为一个 chunk 里会连续执行多个底层动作，所以每个子动作都会返回一份：

- `obs_i`
- `reward_i`
- `done_i`
- `info_i`

这里先把它们都收集起来。

### 3. 逐个执行子动作

```python
for i in range(action.shape[0]):
    self.count += 1
    obs_i, reward_i, done_i, info_i = self.env.step(action[i])
```

这是真正的关键逻辑。

对于一个 chunk 里的每个子动作：

- `self.count += 1`
  - 记录底层真实步数 +1
- `self.env.step(action[i])`
  - 把当前这个子动作送进底层环境执行

然后把每一步结果存起来。

注意：

这里即使某一步已经 `done=True`，循环也没有立刻 `break`。

也就是说，这段实现默认会把整段 chunk 跑完，再统一整理结果。

这是一种实现选择，但也意味着：

- 如果底层环境在 `done` 后不允许继续 `step`
- 或者希望 `done` 后立即停止执行后续子动作

那这里就可能需要额外处理。

---

## 一个 chunk 执行完后，如何汇总结果

### 1. 观测取最后一步

```python
obs = obs_[-1]
```

chunk 执行完后，只返回最后一个子动作后的观测。

这符合“外层一步对应一整段动作执行完之后的状态”这个语义。

### 2. 奖励累加

```python
reward = sum(reward_)
```

整个 chunk 的奖励等于：

- 这一段里所有底层 step 奖励之和

### 3. 终止标志取最大值

```python
done = np.max(done_)
```

只要 chunk 里的任何一步 `done=True`，整个外层 step 就算 `done=True`。

### 4. `info` 取最后一步

```python
info = info_[-1]
```

返回最后一个子动作对应的 `info`。

---

## 最大步数控制

```python
if self.count >= self.max_episode_steps:
    done = True
```

这里的 `max_episode_steps` 是按底层真实 step 计数的。

例如：

- `max_episode_steps = 300`
- `act_steps = 4`

那么外层一个 episode 最多大约能跑：

- `300 / 4 = 75` 个 chunk step

所以你在外层训练里看到的 episode 长度，和底层物理执行步数不是一个概念。

---

## `terminal_observation`

```python
if done:
    info['terminal_observation'] = obs
```

如果 episode 结束，就把终止时观测额外写进 `info`。

这是很多 RL 框架常见的约定，原因是：

- 有些向量化环境或自动 reset 逻辑会在 episode 结束后立刻切到下一个 episode
- 这时如果不单独保存终止观测，训练代码可能拿不到真正的 terminal state

---

## 返回值为什么是 5 个

```python
return obs, reward, done, False, info
```

这是 Gymnasium 风格：

- `obs`
- `reward`
- `terminated`
- `truncated`
- `info`

这里代码把：

- `done` 放在 `terminated`
- `truncated` 固定写成 `False`

也就是说，它没有细分：

- 任务真正完成 / 失败终止
- 时间上限截断

而是统一都塞进了 `done`

这在工程上能跑，但语义上不够精细。

---

## `render` 和 `close`

### `render`

```python
def render(self, **kwargs):
    return self.env.render(**kwargs)
```

直接转发给底层环境。

### `close`

```python
def close(self):
    return
```

当前这里什么也没做。

更稳妥的写法通常是：

```python
def close(self):
    return self.env.close()
```

否则底层环境如果有资源需要释放，这里不会帮你关掉。

---

## 这段代码在项目里的作用

它是顶层 RL 训练链路里非常关键的一层。

在 [train_dsrl.py](/data/lidongquan-data/dsrl/train_dsrl.py:107) 里，环境创建后会被这层 wrapper 包起来。

所以：

- RL 策略的一个“动作”
- 实际上对应多个底层机器人/仿真动作

这和扩散策略常见的“预测未来一个 action chunk”是对齐的。

---

## 你作为初学者最应该记住的 3 点

1. `ActionChunkWrapper` 不是改模型，而是改“环境接口语义”。  
2. 外层一步不等于底层一步，外层一步 = 一整个动作块。  
3. `max_episode_steps` 这里统计的是底层真实 step，不是 chunk step。  

---

## 这段实现里值得注意的风险点

1. `done` 后没有立刻 `break`  
   如果底层环境不允许终止后继续 `step`，这里可能出问题。

2. `truncated` 永远是 `False`  
   语义上没有区分“自然终止”和“超时截断”。

3. `close()` 没有调用底层 `env.close()`  
   可能遗漏资源释放。

如果你后面要做代码质量改进，这 3 个点最值得优先处理。
