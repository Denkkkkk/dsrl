# ALOHA Action Target QA

Updated: 2026-03-06

## Q1. 这个项目在 robomimic 仿真任务里，训练目标是绝对动作还是相对动作？

结论：两种都支持，不是单一答案，取决于具体 task config。

- 非 `_abs` 配置学的是相对 / delta controller action。
- `_abs` 配置学的是绝对 controller action。
- 这里的 `robomimic action` 不是“绝对 joint angle vs 相对 joint angle”这个概念，而是 robosuite / robomimic 控制器动作，通常更接近末端控制量加 gripper，而不是直接的关节角命令。

代码依据：

- 默认的 diffusion transformer hybrid 训练配置直接指向 `lift_image_abs`：
  - `diffusion_policy/diffusion_policy/config/train_diffusion_transformer_hybrid_workspace.yaml:3`
- 非 absolute 版本示例：
  - `diffusion_policy/diffusion_policy/config/task/square_image.yaml:25`
  - 其中 `abs_action: False`
- absolute 版本示例：
  - `diffusion_policy/diffusion_policy/config/task/square_image_abs.yaml:25`
  - 其中 `abs_action: True`
- 数据集加载器会根据 `abs_action` 决定是否把 raw robomimic action 转成 absolute action：
  - `diffusion_policy/diffusion_policy/dataset/robomimic_replay_image_dataset.py:42`
  - `diffusion_policy/diffusion_policy/dataset/robomimic_replay_image_dataset.py:223`
- absolute action 的来源是把环境 controller 的 `control_delta=False` 后，根据每个状态把 delta action 转成绝对 goal pose：
  - `diffusion_policy/diffusion_policy/common/robomimic_util.py:22`
  - `diffusion_policy/diffusion_policy/common/robomimic_util.py:24`
  - `diffusion_policy/diffusion_policy/common/robomimic_util.py:49`

所以，robomimic 这套框架本身既支持 delta，也支持 absolute；不能简单说“项目里 robomimic 一律预测绝对动作”或“一律预测相对动作”。

## Q2. 当前这个 ALOHA 真机预训练任务，预测的是绝对 joint angle 还是相对 joint angle？

结论：当前 ALOHA `close_the_lowest_drawer` 这条预训练链，训练目标更接近“14 维绝对关节命令”，不是相对 joint delta。

原因有三层：

1. ALOHA 数据集 loader 并不会对 `/action` 做任何“delta -> absolute”或“absolute -> delta”的重解释。

- 直接从 HDF5 读 `action`：
  - `diffusion_policy/diffusion_policy/dataset/aloha_hdf5_image_dataset.py:50`
  - `diffusion_policy/diffusion_policy/dataset/aloha_hdf5_image_dataset.py:221`
  - `diffusion_policy/diffusion_policy/dataset/aloha_hdf5_image_dataset.py:244`

2. 真机回放 / 采集侧，`publish_action(..., mapping="raw")` 会把 14 维向量原样发到左右臂 joint topic，没有做 delta 累加。

- 原样发送：
  - `diffusion_policy/tools/aloha_real_common.py:185`
  - `diffusion_policy/tools/aloha_real_common.py:197`

3. 采集落盘时，保存到 HDF5 的 `action` 就是当时实际下发出去的 `s["action"]`。

- 直接保存：
  - `diffusion_policy/tools/aloha_real_common.py:273`
  - `diffusion_policy/tools/aloha_real_common.py:282`
  - `diffusion_policy/tools/aloha_real_common.py:310`

额外做了一次数值核对：

- 对 `datasets/close_the_lowest_drawer/episode_0.hdf5` 检查后，
  - `mean(|action[t] - qpos[t]|) = 0.03039`
  - `mean(|action[t] - qpos[t+1]|) = 0.02287`
- 这说明 `action[t]` 比当前关节角 `qpos[t]` 更接近下一时刻的关节角 `qpos[t+1]`，和“下一步绝对关节命令”这一解释是一致的。

所以，按当前实现理解，ALOHA 这条 img-only 预训练链是在学一个 14 维绝对 joint command，而不是 joint delta。

## Q3. 我想把训练目标改成相对 joint angle，这个方向合理吗？

结论：合理，但要明确这已经不再是“严格复现论文”，而是“在不改网络结构和主超参前提下，改变动作语义”。

优点：

- target 数值范围通常更小。
- 相邻帧动作天然更连续，更容易加安全限幅。
- 对真机 rollout 更友好，尤其是当前模型很弱、训练步数只有 3500 的情况下。

代价：

- 你改的是 supervision 语义，不是纯 rollout 外挂；这会偏离原论文实验定义。
- 当前 `imgonly` 配置没有把 `qpos` 输入给 policy，只给了 4 路图像：
  - `diffusion_policy/diffusion_policy/config/task/aloha_close_lowest_image_only.yaml:5`
  - `diffusion_policy/diffusion_policy/config/task/aloha_close_lowest_image_only.yaml:42`
- 如果训练目标改成 `dq = q_target - q_current`，那模型必须只靠图像去隐式推断当前关节状态。由于机械臂本体在画面里，这不是不可能，但会让“delta target 是否更容易学”这件事不再是绝对成立。

我的判断：

- 如果目标是“让真机先安全跑起来”，改成相对 joint target 是合理方向。
- 如果目标是“严格保留论文复现实验定义”，不要改训练 target，而应该只改 rollout 控制层。

## Q4. 在不改网络结构和主超参的前提下，还有什么更稳妥的解决办法？

有，而且我建议先做 rollout 层安全封装，再决定要不要改训练 target。

### 方案 A. 对 absolute 输出做每关节增量限幅

推荐优先级最高。

做法：

- 仍然让 policy 预测绝对关节命令 `q_pred`
- 真机实际发送时改成
  - `dq = clip(q_pred - q_curr, -dq_max, dq_max)`
  - `q_cmd = q_curr + dq`

这样做的好处：

- 不改训练语义，最接近论文复现。
- 直接消除“大步跳变”导致的乱动。
- `dq_max` 可以按每个关节单独设，严格绑定真机安全速度上限。

这本质上是一个 rollout-side slew-rate limiter。

### 方案 B. 再叠一层低通 / EMA 平滑

做法：

- `q_cmd_t = alpha * q_cmd_new + (1 - alpha) * q_cmd_{t-1}`

建议：

- 先做方案 A，再视情况叠加这个。
- 单独只做 EMA 不够，因为大跳变还是会穿透，只是变慢。

### 方案 C. 用 tracking error 做强制熔断，而不是仅记录

当前 rollout 已经有 tracking error guardrail，但它主要是检测，不是预防：

- `diffusion_policy/tools/aloha_real_collect_rollouts.py:188`
- `diffusion_policy/tools/aloha_real_collect_rollouts.py:194`
- `diffusion_policy/tools/ALOHA_REAL_ROLLOUT_GUARDRAILS.md:46`

当前实现里也没有真正对关节命令做 joint clip，`clip_ratio` 基本只是在比较 `sent` 和 `pred` 是否不同：

- `diffusion_policy/tools/aloha_real_collect_rollouts.py:210`
- `diffusion_policy/tools/aloha_real_collect_rollouts.py:211`

所以建议：

- 真正增加 joint delta clip / velocity cap
- tracking error 一旦连续超阈值，立刻停，不要继续 rollout

### 方案 D. 冷启动阶段做 command mixing

适合模型一开始非常差的时候。

做法：

- `q_cmd = (1 - beta) * q_curr + beta * q_pred`
- 起步时 `beta` 很小，比如 `0.05 ~ 0.2`
- 只有在 tracking 稳定时再慢慢增大

这比直接发原始 `q_pred` 安全得多。

### 方案 E. 如果最终还是改训练目标，优先改成“delta target + rollout 累加”，而不是“直接发 delta 到驱动”

推荐语义：

- 训练目标：`dq_target = q_next - q_curr`
- 部署时：
  - `dq = clip(dq_pred, -dq_max, dq_max)`
  - `q_cmd = q_curr + dq`

不要做成“模型输出一个未限幅的 delta，直接发给机械臂”。
正确方式始终应该保留 rollout-side 限幅和熔断。

## Q5. 当前最务实的建议是什么？

如果目标是尽快安全地在真机上 rollout：

1. 先不改训练集和模型，先在 rollout 层加：
   - 每关节 delta clip
   - tracking error 熔断
   - 可选 EMA 平滑
2. 如果这样之后仍然不稳，再把训练 target 改成 relative joint target。
3. 即便改成 relative target，rollout 层的限幅和熔断也仍然必须保留。

原因：

- rollout 层限幅是安全问题，必须独立存在。
- 改 target 只能降低学习难度，不能替代安全控制。

## 一句话版本

- `robomimic` 里既有 delta 任务，也有 absolute 任务；不是单一答案。
- 你当前这条 ALOHA img-only 预训练链，学的是 14 维绝对 joint command。
- 直接把弱模型输出原样发到真机当然危险。
- 想兼顾复现和安全，最先该做的是 rollout-side per-joint delta clip / rate limit。
- 想进一步减小 target 范围，可以把训练目标改成 relative joint delta，但这已经不是严格原论文语义。

## Q6. `python train_dsrl.py --config-path=cfg/robomimic --config-name=dsrl_square.yaml` 训练时，预测的是相对动作还是绝对动作？环境反馈的是当前机械臂的绝对 joint angle 吗？

结论先说：

- 最终送进 `square` 环境的是 7 维相对 / delta controller action。
- 但这里的“相对”不是 relative joint angle，而是 robosuite `OSC_POSE` controller 的 delta action。
- 当前训练代码里，策略拿到的环境观测也不是“机械臂当前绝对 joint angle”；传给策略的是 23 维低维状态：`robot0_eef_pos + robot0_eef_quat + robot0_gripper_qpos + object`。
- 更严格一点说，`dsrl_na` 本身直接预测的还不是这 7 维动作，而是 diffusion 的 noise action；随后再通过预训练 diffusion base policy 解码成真正执行的 7 维动作块。

分开看会更清楚：

### 1. 这条 `dsrl_square` 训练链最终执行的是 relative action，不是 absolute action

- `cfg/robomimic/dsrl_square.yaml` 里 `action_dim: 7`、`obs_dim: 23`：
  - `cfg/robomimic/dsrl_square.yaml:25`
  - `cfg/robomimic/dsrl_square.yaml:26`
- 对应的 robomimic 官方 `square_lowdim` task 也是：
  - `abs_action: False`
  - `action_dim: 7`
  - `diffusion_policy/diffusion_policy/config/task/square_lowdim.yaml:3`
  - `diffusion_policy/diffusion_policy/config/task/square_lowdim.yaml:4`
  - `diffusion_policy/diffusion_policy/config/task/square_lowdim.yaml:11`
- 反过来，absolute 版本 `square_lowdim_abs.yaml` 的动作维度是 10，不是 7，所以你现在跑的不是 absolute 版本：
  - `diffusion_policy/diffusion_policy/config/task/square_lowdim_abs.yaml:3`
  - `diffusion_policy/diffusion_policy/config/task/square_lowdim_abs.yaml:4`
  - `diffusion_policy/diffusion_policy/config/task/square_lowdim_abs.yaml:10`

所以单看 config 就已经能判断：

- 这次训练最终要和环境交互的动作语义是 non-abs / relative。

### 2. 但它不是“相对 joint angle”，而是 `OSC_POSE` controller 的 delta action

- `square` 环境元数据里 controller 明确是 `OSC_POSE`，而且 `control_delta: true`：
  - `dppo/cfg/robomimic/env_meta/square.json:1`
- 这说明环境接收的是操作空间 controller action：
  - 更接近末端位姿增量 + gripper
  - 不是 7 个关节角的绝对位置命令
  - 也不是 7 个关节角的 delta 命令

因此这里不要把“relative action”误解成“relative joint angle”。
在这个 `square` robomimic 任务里，它本质上是 relative controller action。

### 3. `dsrl_na` 自己直接学的是 noise，再由 diffusion 解码成动作

- `dsrl_square.yaml` 用的是 `algorithm: dsrl_na`：
  - `cfg/robomimic/dsrl_square.yaml:17`
- DSRL 的 `predict_diffused()` 先用 RL policy 产出 action，然后立刻把这个张量送进 `self.diffusion_policy(...)`，解码成最终动作：
  - `stable-baselines3/stable_baselines3/dsrl/dsrl.py:485`
  - `stable-baselines3/stable_baselines3/dsrl/dsrl.py:497`
  - `stable-baselines3/stable_baselines3/dsrl/dsrl.py:498`
- 这个 diffusion base policy 在 `utils.py` 里接收的是：
  - `state`
  - `noise_action`
  - 然后返回 `samples.trajectories`
  - `utils.py:17`
  - `utils.py:19`
  - `utils.py:22`
  - `utils.py:23`
- 并且 `dsrl_square` 加载的 square 预训练 diffusion base policy 本身也是 7 维 action：
  - `cfg/robomimic/dsrl_square.yaml:9`
  - `dppo/cfg/robomimic/pretrain/square/pre_diffusion_mlp.yaml:14`
  - `dppo/cfg/robomimic/pretrain/square/pre_diffusion_mlp.yaml:16`

所以更精确地说：

- RL 部分学的是“如何选 noise”
- diffusion base policy 把 noise 解码成 4 步 × 7 维 controller action chunk
- 真正送进环境执行的，仍然是 relative controller action

### 4. 环境反馈给策略的不是当前机械臂绝对 joint angle

- `dsrl_square.yaml` 里低维观测键明确写的是：
  - `robot0_eef_pos`
  - `robot0_eef_quat`
  - `robot0_gripper_qpos`
  - `object`
  - `cfg/robomimic/dsrl_square.yaml:47`
  - `cfg/robomimic/dsrl_square.yaml:53`
- robomimic lowdim wrapper 也是把这些 key 直接拼成 `state`：
  - `dppo/env/gym_utils/wrapper/robomimic_lowdim.py:22`
  - `dppo/env/gym_utils/wrapper/robomimic_lowdim.py:26`
  - `dppo/env/gym_utils/wrapper/robomimic_lowdim.py:86`
  - `dppo/env/gym_utils/wrapper/robomimic_lowdim.py:89`
- 上层 `ObservationWrapperRobomimic` 最终只是取 `raw_obs['state'].flatten()` 给策略：
  - `env_utils.py:83`
  - `env_utils.py:84`
  - `env_utils.py:87`
  - `env_utils.py:90`

所以当前策略看到的是：

- 末端位置 `eef_pos`
- 末端姿态 `eef_quat`
- gripper 的 `qpos`
- 物体状态 `object`

不是 Panda 7 个 arm joints 的绝对角度。

更准确一点说：

- 环境内部的 simulator 当然维护着关节绝对位置
- 但当前这套训练代码没有把 arm joint angles 作为 policy observation 暴露出来
- 当前 observation 里唯一和 joint 更接近的是 `robot0_gripper_qpos`，它只是 gripper，不是整条机械臂 7 个关节

## 一句话回答这个问题

- 你这条 `dsrl_square` 训练链，最终执行的是 relative controller action，不是 absolute joint angle。
- 这里的“relative”指 `OSC_POSE` delta control，不是 relative joint angle。
- 环境反馈给策略的也不是当前机械臂绝对 joint angle，而是 `eef pose + gripper qpos + object state` 组成的 23 维 lowdim observation。

## Q7. 这 23 维 lowdim observation 里的 `eef_pos + eef_quat + gripper_qpos + object` 分别是什么意思？输出末端控制量 delta 是否还需要 IK 解算成关节角？

结论先说：

- 这 23 维不是 joint state，而是“末端状态 + 夹爪状态 + 任务物体状态”。
- 按当前 `square` 数据和配置，对应关系可以理解为：
  - `robot0_eef_pos`: 3 维，末端执行器位置
  - `robot0_eef_quat`: 4 维，末端执行器姿态四元数
  - `robot0_gripper_qpos`: 2 维，夹爪两个手指的开合位置
  - `object`: 14 维，任务相关物体状态打包向量
- 对 `robomimic square` 这条仿真训练链来说，不需要你在 policy 外面再手工接一个 IK 解算器。
- 但从控制体系上讲，任务空间 delta action 最终一定要被环境里的 controller 映射到底层关节 / 力矩层；只是这一步已经由 robosuite 的 `OSC_POSE` controller 内部处理了，不需要你的训练代码自己做。

### 1. 这 23 维观测在代码里是怎么来的

- robomimic 默认低维观测就是：
  - `robot0_eef_pos`
  - `robot0_eef_quat`
  - `robot0_gripper_qpos`
  - `object`
  - `/home/mobilealoha/miniconda3/envs/dsrl/lib/python3.9/site-packages/robomimic/scripts/generate_paper_configs.py:65`
  - `/home/mobilealoha/miniconda3/envs/dsrl/lib/python3.9/site-packages/robomimic/scripts/generate_paper_configs.py:72`
- 你这个仓库处理 robomimic 数据时，也是按这几个 key 直接拼接 observation：
  - [dppo/script/dataset/process_robomimic_dataset.py](/home/mobilealoha/文档/lidongquan-data/dsrl/dppo/script/dataset/process_robomimic_dataset.py#L101)
  - [dppo/script/dataset/process_robomimic_dataset.py](/home/mobilealoha/文档/lidongquan-data/dsrl/dppo/script/dataset/process_robomimic_dataset.py#L121)
  - [dppo/script/dataset/process_robomimic_dataset.py](/home/mobilealoha/文档/lidongquan-data/dsrl/dppo/script/dataset/process_robomimic_dataset.py#L137)
- robomimic 环境包装器里，`object` 明确就是 `di["object-state"]`，其余 robot 相关项则直接从 robosuite 观测字典里取出来：
  - [/home/mobilealoha/miniconda3/envs/dsrl/lib/python3.9/site-packages/robomimic/envs/env_robosuite.py](/home/mobilealoha/miniconda3/envs/dsrl/lib/python3.9/site-packages/robomimic/envs/env_robosuite.py#L194)
  - [/home/mobilealoha/miniconda3/envs/dsrl/lib/python3.9/site-packages/robomimic/envs/env_robosuite.py](/home/mobilealoha/miniconda3/envs/dsrl/lib/python3.9/site-packages/robomimic/envs/env_robosuite.py#L205)

### 2. 每一项具体怎么理解

#### `robot0_eef_pos`

- eef = end effector，末端执行器。
- 这是末端在笛卡尔空间里的位置，一般就是 `x, y, z` 三个数。
- 它描述“手现在在空间哪里”，不是关节角。

#### `robot0_eef_quat`

- 这是末端姿态的 4 维四元数表示。
- 它描述“手当前朝向哪里”，也不是关节角。
- 用四元数是为了避免欧拉角奇异性。

#### `robot0_gripper_qpos`

- 这是夹爪关节位置，不是整条机械臂 7 个 arm joints。
- 对 Panda 夹爪来说，通常会是左右两个手指各一个位置量，所以是 2 维。
- 它反映夹爪当前张开 / 闭合程度。

#### `object`

- 这是任务相关的物体状态向量。
- 当前仓库里能直接确认的是：
  - 它来自 robosuite 的 `object-state`
  - 在 `square` 任务里它被直接当成一个扁平向量拼进 observation
- 结合 `obs_dim: 23`、前三项维度 `3 + 4 + 2`，以及本地 `log/robomimic/square/train.npz` 的数值核对，可以确定这里的 `object` 是 14 维。
- 但当前仓库没有把这 14 维进一步拆成字段名列表，所以这里不能负责任地逐维命名。
- 结合环境名 `NutAssemblySquare`，合理推断它包含方形 nut / peg 的位置、姿态以及若干相对几何量；但这是推断，不是当前仓库直接给出的字段定义：
  - [dppo/cfg/robomimic/env_meta/square.json](/home/mobilealoha/文档/lidongquan-data/dsrl/dppo/cfg/robomimic/env_meta/square.json#L1)

所以从语义上，这 23 维更像：

- 机械臂手在什么位置、什么朝向
- 夹爪张多大
- 目标物体当前在什么状态

而不是：

- Panda 7 个关节角
- Panda 7 个关节速度

### 3. 输出末端 delta，是否还需要 IK 解成关节角？

要分“谁来做”。

#### 对当前这个 robomimic / robosuite 仿真环境

- 不需要你在 policy 外面再手写一个 IK 解算器。
- 因为环境配置里 controller 已经是 `OSC_POSE`，而且 `control_delta: true`：
  - [dppo/cfg/robomimic/env_meta/square.json](/home/mobilealoha/文档/lidongquan-data/dsrl/dppo/cfg/robomimic/env_meta/square.json#L1)
- 从这个配置还能看出：
  - 前 6 维是 task-space 控制量
  - `output_max / output_min` 给的是位置和姿态增量范围
  - 再加 1 维 gripper 动作，总共就是 7 维 action
- 所以 policy 只需要输出：
  - 末端位置 delta
  - 末端姿态 delta
  - gripper 命令

然后 robosuite controller 会在环境内部把它变成底层可执行控制。

#### 但从控制原理上

- 任务空间末端控制不可能“凭空执行”，底层一定存在从末端目标到机器人关节 / 力矩层的映射。
- 只是这里这层映射已经封装在 `OSC_POSE` controller 里了。
- 它更像“controller 内部的任务空间到关节空间求解 / 雅可比映射 / 动力学控制”，而不是要求你的训练代码再单独跑一遍外部 IK。

#### 如果换成真机接口只接受 joint angle / joint command

- 那就需要额外一层控制桥接。
- 也就是说，如果你的 robot API 只收关节角，那你不能把 `eef delta` 直接发给它。
- 这时就必须在部署侧增加：
  - IK / 微分 IK / Jacobian 映射，或者
  - 一个能直接接受 task-space command 的笛卡尔控制器

所以真正准确的说法是：

- 在当前 robomimic `square` 仿真里，不需要你自己额外接 IK。
- 但在一个只接受 joint command 的真实机器人系统里，当然需要某种 task-space -> joint-space 的控制映射层。

## 一句话版本

- `eef_pos` 是手的位置，`eef_quat` 是手的朝向，`gripper_qpos` 是夹爪开合，`object` 是任务物体状态。
- 这 23 维不是机械臂 7 个关节角。
- 当前 `square` 仿真环境用的是 `OSC_POSE + control_delta=true`，所以 policy 输出末端 delta 后，环境内部 controller 会负责往底层控制映射。
- 你不需要在这条仿真训练链里自己再写一个外部 IK；只有在真实部署接口只接受 joint command 时，才需要额外的 IK / 控制桥接层。

## Q8. `object` 这种 14 维任务物体状态，不就是纯纯作弊吗？

如果你的标准是“策略不能直接看到 simulator 里的物体真值状态，而应该只靠相机 / 可用传感器自己推断”，那答案是：

- 对，`object` 属于 privileged state。
- 在“纯视觉”或“真实机器人可部署”这个标准下，它确实可以叫作弊。

但如果你的标准是“是否符合这个 benchmark 赛道的约定”，那答案要分开说：

- 在 robomimic 的 `lowdim / state-based` 赛道里，这不叫作弊，而是任务定义本来就给了 state observation。
- 在 `image` 赛道里，如果还把 `object` 塞进去，那就会明显变成“带 privileged state 的 hybrid 设置”，不再是严格意义上的 image-only / vision-only。

### 1. 为什么说 `object` 是 privileged state

- `square_lowdim` 官方配置明确把 `object` 放进 observation：
  - [diffusion_policy/diffusion_policy/config/task/square_lowdim.yaml](/home/mobilealoha/文档/lidongquan-data/dsrl/diffusion_policy/diffusion_policy/config/task/square_lowdim.yaml#L7)
- robomimic 环境包装器里，`object` 直接来自 simulator observation 里的 `object-state`：
  - [/home/mobilealoha/miniconda3/envs/dsrl/lib/python3.9/site-packages/robomimic/envs/env_robosuite.py](/home/mobilealoha/miniconda3/envs/dsrl/lib/python3.9/site-packages/robomimic/envs/env_robosuite.py#L194)
  - [/home/mobilealoha/miniconda3/envs/dsrl/lib/python3.9/site-packages/robomimic/envs/env_robosuite.py](/home/mobilealoha/miniconda3/envs/dsrl/lib/python3.9/site-packages/robomimic/envs/env_robosuite.py#L195)

这类信息的本质是：

- 物体在哪里
- 物体怎么朝向
- 甚至可能包含一些和目标相关的相对量

这些东西在仿真里可以直接读真值，在真机上通常拿不到同等质量的“免费真值”。
所以从“感知公平性”角度，它当然是 privileged。

### 2. 但 lowdim benchmark 本来就在研究“已知状态下的控制 / 策略学习”

- robomimic / diffusion_policy 一直把 `lowdim` 和 `image` 分成不同 task config。
- `square_lowdim` 是 state-based 赛道：
  - [diffusion_policy/diffusion_policy/config/task/square_lowdim.yaml](/home/mobilealoha/文档/lidongquan-data/dsrl/diffusion_policy/diffusion_policy/config/task/square_lowdim.yaml#L1)
- `square_image` 是 image 赛道，而且官方这个 image config 里没有 `object`，只保留了图像加 proprioception：
  - [diffusion_policy/diffusion_policy/config/task/square_image.yaml](/home/mobilealoha/文档/lidongquan-data/dsrl/diffusion_policy/diffusion_policy/config/task/square_image.yaml#L5)
  - [diffusion_policy/diffusion_policy/config/task/square_image.yaml](/home/mobilealoha/文档/lidongquan-data/dsrl/diffusion_policy/diffusion_policy/config/task/square_image.yaml#L18)

所以更准确的说法是：

- `lowdim` 任务不是“不作弊”，而是“默认允许 privileged state”。
- 它研究的是控制 / 行为学习，不是感知。

### 3. 你当前这条 `dsrl_square` 配置，确实是吃了 privileged state

- 你现在的 `cfg/robomimic/dsrl_square.yaml` 在 lowdim wrapper 里包含 `object`：
  - [cfg/robomimic/dsrl_square.yaml](/home/mobilealoha/文档/lidongquan-data/dsrl/cfg/robomimic/dsrl_square.yaml#L48)
  - [cfg/robomimic/dsrl_square.yaml](/home/mobilealoha/文档/lidongquan-data/dsrl/cfg/robomimic/dsrl_square.yaml#L53)

所以如果你的目标是：

- “这个策略应该像真机一样，只能靠相机和自身关节 / 末端信息判断物体”

那这条 `lowdim` 训练链确实不满足这个标准。

### 4. 更重要的是：你这个仓库的 `hybrid_image` 现在也带了 `object`

- `cfg/robomimic/dsrl_square.yaml` 的 `robomimic_image` wrapper 里也把 `object` 放进了 `low_dim_keys`：
  - [cfg/robomimic/dsrl_square.yaml](/home/mobilealoha/文档/lidongquan-data/dsrl/cfg/robomimic/dsrl_square.yaml#L54)
  - [cfg/robomimic/dsrl_square.yaml](/home/mobilealoha/文档/lidongquan-data/dsrl/cfg/robomimic/dsrl_square.yaml#L58)
- 这意味着你这里所谓的 image / hybrid_image，并不是官方 `square_image.yaml` 那种“图像 + proprioception”，而是“图像 + proprioception + privileged object state”。

这点很关键，因为：

- 官方 `square_image.yaml` 只有：
  - `agentview_image`
  - `robot0_eye_in_hand_image`
  - `robot0_eef_pos`
  - `robot0_eef_quat`
  - `robot0_gripper_qpos`
  - 没有 `object`
  - [diffusion_policy/diffusion_policy/config/task/square_image.yaml](/home/mobilealoha/文档/lidongquan-data/dsrl/diffusion_policy/diffusion_policy/config/task/square_image.yaml#L5)
  - [diffusion_policy/diffusion_policy/config/task/square_image.yaml](/home/mobilealoha/文档/lidongquan-data/dsrl/diffusion_policy/diffusion_policy/config/task/square_image.yaml#L18)

所以你这个仓库当前的 `hybrid_image`，从严格 benchmark 口径看，比官方 image 设定更强，也更不公平。

### 5. ALOHA 那条 image-only 配置，反而更接近你说的“别作弊”

- 当前 ALOHA image-only 配置只有 4 路图像，没有额外 lowdim / object 真值：
  - [diffusion_policy/diffusion_policy/config/task/aloha_close_lowest_image_only.yaml](/home/mobilealoha/文档/lidongquan-data/dsrl/diffusion_policy/diffusion_policy/config/task/aloha_close_lowest_image_only.yaml#L5)
  - [diffusion_policy/diffusion_policy/config/task/aloha_close_lowest_image_only.yaml](/home/mobilealoha/文档/lidongquan-data/dsrl/diffusion_policy/diffusion_policy/config/task/aloha_close_lowest_image_only.yaml#L18)

所以如果你心里的标准是：

- “不要给 simulator 真值物体状态”

那 ALOHA 这条 `image_only` 反而更接近这个标准。

### 6. 我的判断

- 如果你是做 robomimic lowdim benchmark 复现，那 `object` 不叫作弊，叫 state-based 设定。
- 如果你是想研究“靠视觉泛化到真机”，那 `object` 基本就是作弊。
- 如果你想要一个更像真实部署的 robomimic 设置，至少应该把 `object` 从 observation 里拿掉。
- 更严格一点，可以做成官方 image 那样：
  - 图像
  - 机器人 proprioception（`eef_pos / eef_quat / gripper_qpos`）
  - 不给 `object`

## 一句话版本

- 站在“纯视觉 / 真机可部署”角度，`object` 就是 privileged state，确实算作弊。
- 站在 robomimic `lowdim` benchmark 角度，它不是作弊，而是赛道定义。
- 你当前这条 `dsrl_square` 不只是 lowdim 有 `object`，连 `hybrid_image` 也有，这比官方 `square_image` 更不公平。
- 如果你要做更像真实机器人的设置，第一步就是把 `object` 从 observation 里去掉。


