# Uncertainty-aware Real2Sim for Robust Robot Learning：RoboSimStudio × Real2Worlds2Real 整合研究与代码改造方案（V2）

> **研究方向：Agentic Uncertainty-aware Real2Sim2Real for Robust
> Deformable Object Manipulation**\
> **中文：面向鲁棒可变形物体操作的智能体不确定性感知 Real2Sim2Real
> 框架**\
> **主仿真底座：**
> [`robosimstudio/robosimstudio`](https://github.com/robosimstudio/robosimstudio)\
> **流程与方法参考：**
> [`real2worlds2real/real2worlds2real`](https://github.com/real2worlds2real/real2worlds2real)\
> 原方案 RoboSimStudio
> 代码基线：`81f38a35c385bf8dc67485a61f7d1311d434ebe5`（2026-11-25）\
> V2 交叉复核快照：RoboSimStudio
> `c418751a39d524c67cb117af9ba20bb1f27c5efb`（2026-12-08）；Real2Worlds2Real
> `789c25a7978f16bcf15826f52f3e142a93f0dabb`（2026-12-07）\
> V2 更新日期：2026-12-08

------------------------------------------------------------------------

## 0. 文档目的与结论先行

本文不是 RoboSimStudio
的一般性介绍，而是一次面向研究落地的代码级架构审查。目标是回答五个问题：

1.  RoboSimStudio 当前有哪些实际存在的 Package、模块入口和执行流程？
2.  从真实视频到仿真场景，再到 Robot Policy
    执行和评估，数据具体如何流动？
3.  哪些功能可以直接复用，哪些功能目前并不存在、需要我们实现？
4.  如何将 **Physical Parameter Ambiguity → Uncertainty Estimation →
    Simulation Ensemble → Robust Robot Learning → Real Feedback** 融入
    Agentic Real2Sim2Real？
5.  如何设计 Agent、Skill Library、Harness
    和实验数据结构，使系统不仅能自动运行，而且结果可复现、可验证、可发表？

### 0.1 核心结论

**RoboSimStudio
值得作为基础框架，但不应把它当作已经完成了我们研究方法的系统。**

代码和论文已经提供了相当完整的底层能力：

-   `robosimstudio`：Scene、Robot、Sim、Physics
    Composition、状态读取和仿真执行。
-   `robosimstudio_materials`：Cloth、Rod/Cable、Soft Body
    等可变形物体及材料参数。
-   `robosimstudio_real2sim_agent`：基于 `scene.py` 热重载、浏览器页面和
    CLI 的 Agent 驱动 Real2Sim 工作接口。
-   `robosimstudio_policy_agent`：Graph-as-Policy（GaP）、Robot/Sim
    Tools、Skill Registry 接入和策略执行。
-   `robosimstudio_bench`：Task、Env、Reward、Episode、Policy
    Rollout、结果记录和批量评估。
-   Newton 与外部求解器：MuJoCo-Warp、VBD、MPM、SuperDex、Genesis
    等多物理仿真能力。

但在审查的代码路径中，尚未发现专门实现以下研究能力的模块：

-   对物理模型类别和参数进行联合后验推断：`p(m, θ | D)`。
-   参数可辨识性、多峰后验、参数相关性和模型不确定性分析。
-   基于真实观测约束的 Posterior-based Domain Randomization。
-   根据预期信息增益选择真实物理探测动作的 Active Identification。
-   将物理后验显式传递给下游 Robot Training 的统一接口。
-   根据真机反馈更新物理后验，并触发有依据的重新训练。

因此，**研究创新应落在 Uncertainty-aware Physics Identification、Active
Physical Exploration 和 Posterior-guided Robust Robot
Learning，而不是简单地"再做一个 Agentic Real2Sim"或"再加一层 Domain
Randomization"。**

### 0.2 一句话架构建议

保留 RoboSimStudio 作为 Multi-Physics Simulation + Live Real2Sim +
GaP/Benchmark 基础；新增独立的 `robosimstudio_uncertainty` 和
`robosimstudio_research_harness`，再由一个 Orchestrator 通过结构化
Skills 调度它们。

### 0.3 V2 跨仓库结论

V2 不推翻原方案，而是明确两个项目的分工：

-   **RoboSimStudio 负责主要的三维软体仿真、Solver
    Composition、多参数环境构建和任务执行。**
-   **Real2Worlds2Real 提供值得借鉴的 Physics Process
    Plan、参数候选搜索、物理证据记录、Station/Campaign
    和策略评估结构。**
-   需要新增一个独立的 Uncertainty-aware Research
    Layer，把观测、候选搜索、后验估计、仿真集合和策略训练连接起来。

特别注意：Real2Worlds2Real 的 `physics/process` 当前绑定 Isaac Sim
5.1，其现有模型并不是通用的 3D Soft Body 材料参数反演器；它的 `beam.py`
和 `strain.py`
是有明确适用条件的专用视频物理分析工具。因此，本研究不应直接把整个
Real2Worlds2Real Runtime 搬入 RoboSimStudio。

关于这一职责分工、代码路径、接口和实施顺序的完整说明见本文 V2 新增的第
21--30 节。

------------------------------------------------------------------------

## 1. 我们的核心 Idea：从物理参数歧义到鲁棒机器人学习

### 1.1 问题背景

给定一段真实世界中的可变形物体交互视频 `D`，Real2Sim
需要估计物体的几何、材料参数、接触参数、边界条件和仿真求解器配置。

传统做法通常最终选出一组参数：

\[ `\theta`{=tex}\^\* =
`\arg`{=tex}`\min`{=tex}\_`\theta `{=tex}L(S(m,`\theta`{=tex}),D) \]

其中：

-   `m`：物理模型类别，包括材料本构模型、Solver、Contact Model 等。
-   `θ`：该模型下的物理参数。
-   `S(m, θ)`：由该模型和参数生成的仿真结果。
-   `D`：真实世界观测。
-   `L`：真实观测与仿真结果之间的误差。

问题是：有限视频通常不足以唯一确定物理模型和参数。可能存在多组不同参数，甚至不同物理模型，都能拟合同一段已观测视频：

\[ (m_1,`\theta`{=tex}\_1)
`\ne `{=tex}(m_2,`\theta`{=tex}\_2),`\qquad`{=tex}
L(S(m_1,`\theta`{=tex}\_1),D)
`\approx `{=tex}L(S(m_2,`\theta`{=tex}\_2),D) \]

但这些候选模型在**未观测的动作、接触条件、速度、载荷和初始状态**下，可能产生不同的动力学预测。

如果 Real2Sim 只保留一个 MAP 参数解，Robot
就可能在一个并不代表真实世界的单一动力学环境中训练，进而学到依赖该仿真器特性的动作策略，造成
Sim-to-Real Gap。

### 1.2 我们的核心想法

不要把 Real2Sim
的输出限定为单一物理参数解，而是刻画观测条件下合理的物理模型与参数不确定性，并把这种不确定性传递到下游
Robot Learning。

核心目标可以写成：

\[ `\boxed{p(m,\theta,\eta\mid D)}`{=tex} \]

其中 `η` 表示需要共同考虑的 nuisance variables，例如：

-   初始状态和边界条件；
-   实际施加的力、力矩或机器人动作误差；
-   相机内外参、尺度和物体跟踪误差；
-   物体与桌面、夹爪之间的接触状态；
-   仿真模型本身无法表达的模型误差（model discrepancy）。

这比单独写 `p(θ | D)` 更严谨，因为视频中的差异未必都由材料参数造成。

### 1.3 三个 Research Questions

**RQ1 --- Physical Model and Parameter Uncertainty**\
如何从有限真实观测中识别多组可能的物理模型和参数，并量化参数之间的相关性、多峰性与可辨识性？

**RQ2 --- Uncertainty Propagation and Active Identification**\
如何把 Real2Sim
中的模型/参数不确定性转化为经过观测约束的仿真模型集合，并主动选择能够区分候选模型的物理探测动作？

**RQ3 --- Posterior-guided Robust Robot Learning**\
如何利用物理后验分布训练和评估 Robot
Policy，使其对合理的动力学变化、未见交互条件以及真实世界偏差具有更强的鲁棒性和泛化能力？

### 1.4 需要验证的核心假设

-   **H1：**
    对某些可变形物体任务，单段或有限段视频确实存在多个观测误差相近、但未见动作预测明显不同的物理模型/参数解。
-   **H2：** 从真实观测约束的后验分布中采样，比单一 MAP
    参数训练更能覆盖真实动力学不确定性。
-   **H3：** Posterior-based Randomization 相比随意设置参数区间的
    Uniform Domain
    Randomization，能以更少的无效环境覆盖更有意义的动力学变化。
-   **H4：** Task-aware Sampling 和 Active Identification
    可以把计算或真实探测资源集中在会改变 Robot 决策的关键不确定性上。
-   **H5：**
    在后验支持范围内训练得到的策略，在真实机器人上的成功率、最差情况表现或风险敏感指标上优于单一模型训练基线。

**重要边界：**
物理参数不等于任务表现。参数数值不同不一定会影响某个任务；参数不接近真实材料值也不一定导致任务失败。真正要研究的是不确定性对任务相关动力学预测和
Policy 行为的影响。

------------------------------------------------------------------------

## 2. 研究范围建议：先聚焦 Deformable Objects，不做全物体通用框架

### 2.1 推荐定位

建议把论文的研究对象定义为：

**Deformable Object Manipulation（可变形物体操作）**，第一阶段以
Rope/Cable、Cloth、Sponge/Foam 中的一到两类为实验对象。

不建议第一篇工作同时覆盖 Rigid Body、Articulated
Object、Deformable、Fluid、Granular
等所有物体类型。不同物体的状态表示、本构模型、求解器、接触模型和可辨识性问题差异很大，容易让论文变成一个庞大的工程集成项目。

但系统接口应保持 Solver-agnostic 和 Material-agnostic，方便以后扩展。

### 2.2 为什么先做 Deformable

可变形物体的动力学通常同时受到以下因素影响：

-   弹性、弯曲、拉伸、剪切、扭转；
-   阻尼、黏弹性、滞回和塑性；
-   密度、质量分布和几何离散化；
-   物体与夹爪、桌面、其他物体之间的摩擦和接触；
-   锚定、夹持、边界条件和外力输入。

不同因素之间可能存在耦合。例如，同一形变可能由材料刚度、施加力、阻尼、接触约束或边界条件共同决定。这使
Physical Ambiguity 成为一个有实际研究价值的问题。

### 2.3 代码层面的对象选择

  ------------------------------------------------------------------------------------------------------------------------------------------
  对象                RoboSimStudio 中的实现                                         适合做什么                         建议
  ------------------- -------------------------------------------------------------- ---------------------------------- --------------------
  Rope/Cable/Rod      `robosimstudio_materials/rod/`；胶囊链和 Cable Joint；默认由   拉伸、弯曲、扭转、摩擦、释放恢复   **最适合做低成本
                      VBD 处理                                                                                          MVP**

  Cloth               `robosimstudio_materials/cloth.py`；粒子/网格布料，可走 VBD    弯曲、折叠、摩擦、自接触           第二个实验对象
                      或外部引擎                                                                                        

  Sponge/Volumetric   `robosimstudio_materials/soft.py`；四面体体积模型，`GENERIC`   Young's modulus、Poisson           **最适合做与原论文
  Soft Body           下路由到 SuperDex                                              ratio、密度、阻尼、接触            Sponge Case
                                                                                                                        对齐的验证**
  ------------------------------------------------------------------------------------------------------------------------------------------

### 2.4 我建议的实验顺序

1.  **Rope/Cable 作为第一阶段算法 MVP。**
    几何状态可以用中心线和关键点描述，方便做轨迹误差、形变误差、拉伸/弯曲预测和主动探测。它在
    RoboSimStudio 中走 VBD，反复构建和扫参相对直接。
2.  **Sponge 作为主要扩展验证。**
    它直接对应体积软体材料参数，和我们最初提出的 Soft Body Parameter
    Ambiguity 更贴近；但它依赖 SuperDex
    外部求解器和跨引擎耦合，实验成本更高。
3.  如果时间只允许一个对象：若论文主张强调"体积软体材料物理参数不确定性"，优先
    Sponge；若要先验证后验估计和主动辨识算法，优先 Rope/Cable。

注意：RoboSimStudio 的 Rod/Cable
是胶囊链/关节模型，不等同于完整三维连续体 FEM Soft
Body。论文中应明确称为 deformable rod/cable，不能把它当作 sponge
的物理模型证据。

------------------------------------------------------------------------

## 3. RoboSimStudio 仓库结构与各 Package 职责

仓库不是一个单体仿真器，而是多个边界相对清楚的 Package。

``` text
robosimstudio/
├── robosimstudio/                    # 核心 Scene / Sim / Physics / Robot API
│   ├── scene/                        # Scene 编译、Entity、Physics Composition
│   ├── specs/                        # Scene、Material、Physics、Task 等声明式规格
│   ├── core/                         # Pipeline、调度、Readback、Tuning、Bus
│   ├── engines/                      # Newton / SuperDex / Genesis 等求解器集成
│   ├── solvers/                      # 求解器、IK、规划、渲染
│   ├── robots/                       # Robot Embodiment 和 Robot Entity
│   └── sim/                          # Sim 环境和 Scene API
│
├── robosimstudio_materials/          # Cloth / Rod / Soft / Bag / Tape 等材料和物体
├── robosimstudio_studio/             # Viser 浏览器交互、Inspector、Live Session
├── robosimstudio_real2sim_agent/     # Live Real2Sim 页面、CLI、Socket、检查工具
├── robosimstudio_bench/              # Task / Env / Reward / Runner / Evaluation
├── robosimstudio_policy_agent/       # Graph-as-Policy、Connector、Tools、Skill Registry
├── examples/                         # 示例场景、Benchmark、Live Real2Sim 工作目录
└── pyproject.toml                    # 依赖、可选 extra、GaP Skill Registry 路径
```

### 3.1 Package 责任边界

  --------------------------------------------------------------------------------------------------------------------------
  Package                          主要职责                                             我们应如何使用
  -------------------------------- ---------------------------------------------------- ------------------------------------
  `robosimstudio`                  仿真核心、场景编译、物理组合、机器人接口、状态读取   尽量复用，少改底层

  `robosimstudio_materials`        材料模型、几何离散化、材料参数、Particle Probe       作为物理参数空间和候选材料模型来源

  `robosimstudio_studio`           浏览器页面、交互控制、参数 Inspector                 人工检查和 Human-in-the-loop

  `robosimstudio_real2sim_agent`   外部 Coding Agent 操作 Live Scene 的 CLI/API         复用为场景搭建与可视化调试 Harness

  `robosimstudio_policy_agent`     GaP Workflow 执行、机器人工具、技能注册              复用为 Robot Skill / Policy 执行接口

  `robosimstudio_bench`            标准任务环境、奖励、Episode、Rollout、结果           复用为训练环境适配和评估 Harness
  --------------------------------------------------------------------------------------------------------------------------

### 3.2 两种 Agent 必须区分

RoboSimStudio 中至少有两种不同的 Agent 角色：

1.  **外部 Coding Agent / Real2Sim Agent**：例如 Codex 或 Claude
    Code，在仿真进程外编辑 `scene.py`、运行
    `./ctl`、观察仿真并修正场景。`robosimstudio_real2sim_agent`
    是它的交互接口，不是一个自带 LLM 的完整 Agent Runtime。
2.  **Robot Policy Agent / GaP**：运行在 `Env` 上，通过
    `workflow.json`、Script Nodes 和 Robot/Sim Tools
    驱动机器人执行任务。`robosimstudio_policy_agent` 是这个 Policy
    Runtime 的适配层。

我们的系统需要二者，但不能把二者混为一谈。前者负责构建和辨识仿真，后者负责机器人任务执行；传统
PPO/SAC 则是另一类参数化 Policy Training 方法。

------------------------------------------------------------------------

## 4. 现有 Real2Sim 的代码级入口和数据流

### 4.1 入口文件

  ----------------------------------------------------------------------------------------------------------------------------------------------------
  文件                                         入口/职责                                        说明
  -------------------------------------------- ------------------------------------------------ ------------------------------------------------------
  `robosimstudio_real2sim_agent/__main__.py`   `python -m robosimstudio_real2sim_agent`         将命令行交给 `ctl.main()`

  `ctl.py`                                     `build_parser()`、`build_request()`、`main()`    CLI 子命令解析、Unix Socket 请求、等待和输出

  `serve.py`                                   `main()`、`config_from_args()`                   启动 LiveServer 和 StudioConfig

  `server.py`                                  `LiveServer`                                     页面生命周期、Scene 加载、热重载、命令调度

  `scenefile.py`                               `run_scene_file()`、`Loaded`、`helper_files()`   执行 `scene.py` 并编译出 `Scene` / `Sim`

  `wire.py`                                    `ControlSocket`、`request()`                     CLI 与 LiveServer 之间的 JSON Lines Unix Socket 协议

  `page.py`                                    `LiveSession`                                    把 Studio 页面和 LiveServer 的 Scene/Sim 连接起来

  `frames.py`                                  `cut()`、`timeline.json`                         视频抽帧、联系表和时间锚点

  `compare.py` / `checks.py`                   视觉比较和场景 Gate                              比较渲染与参考图，检查有限性、穿透、漂移等

  `physics.py`                                 Physics Replay                                   通过对照回放检查仿真任务是否依赖不合理约束或物理捷径
  ----------------------------------------------------------------------------------------------------------------------------------------------------

源码：[`__main__.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_real2sim_agent/__main__.py)、[`ctl.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_real2sim_agent/ctl.py)、[`serve.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_real2sim_agent/serve.py)、[`server.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_real2sim_agent/server.py)。

### 4.2 Live Real2Sim 的真实执行链

``` mermaid
flowchart TD
    A[真实视频 / 图片] --> B[./ctl new twin --ref clip]
    B --> C[生成 twin/scene.py、ref/、REPORT.md、ctl]
    C --> D[./ctl up]
    D --> E[serve.py 创建 LiveServer]
    E --> F[LiveServer.open_page]
    F --> G[scenefile.run_scene_file]
    G --> H[执行 scene.py，要求绑定 rss.Scene]
    H --> I[Scene.build / compile_scene]
    I --> J[Sim + ScenePipeline]
    J --> K[LiveSession / Viser 浏览器]
    L[Coding Agent 修改 scene.py] --> M[文件 Watcher 检测保存]
    M --> N[LiveServer.reload / load / swap]
    N --> K
    K --> O[./ctl snapshot / compare / check / play / physics]
    O --> P[Agent 读取 JSON、图像、日志]
    P --> L
```

核心代码路径：

1.  `./ctl new` 在 twin 目录中创建 `scene.py`、`REPORT.md`、`ctl` 和
    `ref/`。这是一份可打包的场景工程。
2.  `./ctl up` 启动 `serve.py`，后者构造 `LiveServer`。
3.  `LiveServer.open_page()` 通过 `run_scene_file()` 执行 `scene.py`。
4.  `run_scene_file()` 要求脚本最终绑定一个 `rss.Scene`；如果没有绑定
    `sim`，就调用 `scene.build()` 构建仿真。
5.  `LiveServer` 把 Scene/Sim 放入 LiveSession，并通过 Unix Socket 接收
    CLI 请求。
6.  `LiveServer` 监听 `scene.py` 及其目录下的辅助 Python
    文件；保存后重新加载并替换当前 Scene。
7.  Coding Agent 通过 `./ctl` 观察状态、抽帧、渲染、比较、执行
    Routine、检查物理合理性。

### 4.3 当前 CLI 能力清单

  ------------------------------------------------------------------------------------------------------------
  命令                    代码中的作用                                        对我们研究的价值
  ----------------------- --------------------------------------------------- --------------------------------
  `new`                   创建独立 Twin 目录                                  组织每个实验的 Scene 和
                                                                              Reference

  `up`                    启动 Live 页面                                      场景构建和人工检查

  `status`                查看 Scene、错误、运行状态                          Harness 状态检查

  `reload`                重建 Scene                                          参数或场景修改后重建

  `ref frames`            从视频抽帧并生成 `timeline.json`                    建立时间锚点和观测集

  `snapshot`              当前仿真渲染 PNG                                    可视化检查

  `compare`               渲染和参考图对比                                    几何/位置/面积/重叠等视觉误差

  `check`                 Build、Finite、Camera、Objects、Penetration、Rest   仿真构建 Gate
                          Drift 检查                                          

  `play`                  播放 Scene 中绑定的 Routine，可录制 take            重放动作、采集仿真轨迹

  `physics`               对 Routine 做多种物理诊断回放                       检查物理捷径和不合理约束

  `eval`                  在 LiveServer 进程中执行 Python                     快速 Probe、扫参和读取仿真状态

  `camera fit`            根据世界点和图像像素拟合相机                        避免把相机误差当成物理参数误差

  `log`                   读取 compare/check/take/snapshot 记录               实验追踪
  ------------------------------------------------------------------------------------------------------------

### 4.4 现有 `check` 和 `physics` 的区别

这是研究设计中非常重要的区别：

-   `./ctl check` 主要检查 Scene
    是否能构建、状态是否有限、相机是否匹配、对象是否存在、穿透是否超限、静置时是否漂移。
-   `./ctl physics` 会将绑定的 Routine 分别以
    `written`、`frozen`、`open`、`built`、`heavy`、`drop`、`plain`
    等模式重放，检查机器人冻结后物体是否仍移动、张开手指后任务是否仍成功、摩擦和力矩是否过于理想化、是否存在
    Weld/Attachment/Latch/Motor 等物理捷径。

**`ctl physics` 不是物理参数估计器，也不是 Bayesian System
Identification。** 它是很有价值的物理合理性审计工具。我们的 Posterior
Inference 需要在它之外新增。

### 4.5 `ctl eval` 的重要安全边界

`server.cmd_eval()` 会在 LiveServer 的 Scene 命名空间中执行 Python
代码，提供 `sim`、`scene`、`session`、`np`、`rss`
等对象。它适合开发者进行探测、测量和参数扫掠，但本质上是对仿真进程的代码执行入口。

因此：

-   可以把 `ctl eval` 用于受信任研究者的交互式调试。
-   不建议让长期运行的 Orchestrator 无约束地生成并执行任意 Python。
-   研究 Harness 应优先暴露结构化、白名单化的工具接口，例如
    `run_replay()`、`sample_parameters()`、`collect_metrics()`，而不是直接给
    Agent 任意 `eval` 权限。
-   真机控制不能通过 LLM
    任意执行代码的方式开放；必须有独立的控制器、安全限幅和人工授权。

------------------------------------------------------------------------

## 5. Scene、Physics 和 Materials 的代码级数据流

### 5.1 Scene 构建入口

核心 API 位于 `robosimstudio/sim/scene.py`：

-   `rss.Scene(...)` 创建一个 Scene。
-   `scene.add(spec)` 添加 Robot、Rigid Object、Deformable
    Object、Camera、Region 等。
-   `scene.build(...)` 调用 `compile_scene()`，返回 `Sim`。
-   `Scene.with_physics(...)` 可以修改 Scene 使用的 `ArrangementSpec`。

概念代码：

``` python
import robosimstudio as rss
from robosimstudio.specs.physics import GENERIC

scene = rss.Scene(cell="bench_075", physics=GENERIC, name="deformable_test")
robot_ref = scene.add(rss.robot("yam_i2rt"))
# 添加 rope / cloth / sponge 等材料 Spec
sim = scene.build(control_mode="joint_position")
```

真实物体的具体构造函数应以对应 `robosimstudio_materials`
示例和当前注册接口为准。`Scene`
本身是声明式的，不直接负责某个物体的内部离散化。

### 5.2 Scene Compiler 的实际顺序

`robosimstudio/scene/compiler.py` 的 `compile_scene()` 有固定编译顺序：

1.  选择设备和物理平台。
2.  在 Entity 导入前注册各 Backend 所需的 Custom Attributes。
3.  Entity 根据 Spec 向 Newton ModelBuilder
    构建几何、粒子、关节和碰撞体。
4.  构建 Actuation、对象索引和关节映射。
5.  处理模型属性、材质和碰撞配置。
6.  Finalize Newton Model。
7.  将 Entity Bind 到模型，并写入 Model-level Material 参数。
8.  调用 Physics Composer，构建 Solver Islands、Coupling
    Channels、Collision Routing、Solver 和 Schedule。
9.  创建 `ScenePipeline`。
10. 调用 `on_scene_ready()`，执行 Soft/Cloth 等物体的 settle，并记录
    reset rest state。
11. 建立 Handles，返回 `CompiledScene`。

这说明我们的物理参数采样最好发生在**Scene 编译之前**，或者通过明确支持的
Live/Recapture 参数更新接口完成；不能假设任意 Spec
字段都能在仿真中直接修改。

### 5.3 Physics Architecture：Newton、Solver、Coupler 的关系

不要把 Newton、VBD、MuJoCo-Warp、SuperDex 当成同一层级的概念。

-   **Newton**：统一的仿真框架/模型和求解器生态，RoboSimStudio
    使用它组织模型状态、求解器和仿真执行。
-   **MuJoCo-Warp**：Newton 体系中用于机器人关节和刚体动力学的 Solver。
-   **VBD**：Newton 中的 Vertex Block Descent Solver，适合
    Cloth、Rod/Cable 等可变形表示。
-   **MPM**：Newton 的 Material Point Method Solver，仓库用于
    granular、liquid、dough 等粒子材料。
-   **SuperDex**：外部 FEM/Soft Body 求解器，通过 Host Engine/Cosim
    Bridge 与 Newton 场景耦合。
-   **Genesis**：另一个可选外部引擎，通过自己的 Bridge/Runtime 与 Newton
    耦合。
-   **Coupler**：负责不同 Solver Island 之间交换姿态、接触信息和力反馈。

关键配置数据结构是 `ArrangementSpec`：

``` text
ArrangementSpec
├── control_hz
├── substeps
├── gravity
├── use_cuda_graph
├── backends: domain -> BackendSpec
├── coupling: CouplerSpec
├── collision: CollisionSpec
└── overrides
```

`BackendSpec` 描述 Solver alias/dotted path、构造参数和 substeps。每个
Entity 通过 `SimRequirements` 声明自己的 Domain、状态类型和接触角色。

`scene/physics/compose.py` 的 Composer 大致完成：

1.  从 Entity 构建 Interaction Graph。
2.  根据 Arrangement 将实体分配到 Solver Islands。
3.  找出不同 Island 之间需要耦合的 Channels。
4.  构建碰撞对和 Routing。
5.  构建单 Solver 或 Coupled Solver。
6.  建立 Substep Schedule / Hooks。
7.  生成 `PhysicsManifest`。

这套数据驱动的结构非常适合我们做 Model
Hypothesis：候选模型不应只是一组材料参数，也可以包括
Backend、Coupler、Contact Model 和数值设置。

### 5.4 `GENERIC` 的真实默认配置：对实验很重要

`robosimstudio/specs/arrangement.py` 中的 `GENERIC`
并不是"所有物体都用同一个 Solver"。它当前大致是：

  Domain            默认 Backend                       说明
  ----------------- ---------------------------------- -----------------------------
  `articulated`     MuJoCo-Warp                        Robot/Articulated Dynamics
  `soft`            SuperDex（2 个 engine substeps）   体积软体 FEM 外部引擎
  `granular`        MPM                                颗粒材料
  `liquid`          MPM                                液体
  `dough`           MPM                                可塑性材料
  `*` 其他 Domain   VBD                                Cloth、Rod/Cable 等默认路径

因此：

-   `rss.sponge(...)` 产生的是 `soft` Domain，`GENERIC` 下走 SuperDex。
-   Rope/Cable 的 Rod 实现走 VBD 的关节/胶囊链路径。
-   Cloth 默认也会走 VBD，但某些抓取场景需要特定的 one-way coupling 和
    full-surface contact 配置。

`GENERIC`
文档明确说明它是一个可运行但未针对具体任务调优的通用配置；某些任务需要自己声明
Coupling 和 Collision 参数。

### 5.5 Material Specs：我们可以直接利用的物理参数空间

#### A. Volumetric Soft Body：`robosimstudio_materials/soft.py`

核心类：

-   `SoftMaterialSpec`
-   `SoftSpec`
-   `EntitySoft`
-   `EntitySoftSuperdex`
-   `sponge()`

`SoftMaterialSpec` 暴露的参数包括：

  参数                  含义                  单位/备注
  --------------------- --------------------- ------------------
  `young`               Young's Modulus       Pa
  `poisson`             Poisson Ratio         无量纲
  `density`             密度                  kg/m³
  `mass_damping`        质量阻尼              1/s
  `stiffness_damping`   刚度阻尼              s
  `friction`            与碰撞物的摩擦        Coulomb friction
  `contact_penalty`     接触惩罚系数          Pa/m
  `contact_padding`     接触 Padding          m
  `contact_threshold`   接触阈值              m
  `contact_smoothing`   接触平滑参数          m
  `friction_falloff`    低速摩擦衰减          m/s
  `boundary_samples`    接触边界采样配置      离散化设置
  `sdf_resolution`      SDF 分辨率            m
  `particle_radius`     粒子显示/Probe 半径   m

`young` 和 `poisson` 会转换为 Lamé 参数 `(mu, lambda)`，写入 Newton
Model 的 tetrahedral material；SuperDex Bridge
读取模型中的材料信息和其他 actor parameters。

**一个与我们研究高度相关的发现：** `soft.py` 对 `SOFT_FOAM` 和
`FIRM_FOAM` 的注释明确说明，这些泡沫材料记录没有
`CalibrationSpec`，其默认材料参数不是在该项目中通过真实材料测量得到的，而是参考公开范围给出的默认值。这为我们研究"从观测中估计物理不确定性"提供了非常直接的实验切入点。

#### B. Rope/Cable：`robosimstudio_materials/rod/spec.py` 和 `rod/entity.py`

`RodSpec` 暴露：

-   几何：`length`、`radius`、`segments`、`nodes`；
-   材料/动力学：`density`、`stretch_ke/kd`、`bend_ke/kd`、`shear_ke/kd`、`twist_ke/kd`；
-   塑性/滞回：`dahl_eps_max`、`dahl_tau`；
-   接触：`contact_ke/kd`、`contact_gap`、`mu_cable`、`mu_gripper`、`mu_surface`；
-   约束：`anchors`、`allow_grasp_latch` 等。

代码注释说明 Rod 是由多个重叠 Capsule 组成的 Cable Joint
Chain，而不是体积 FEM。它适合研究弯曲、拉伸、扭转和接触/摩擦不确定性。

#### C. Cloth：`robosimstudio_materials/cloth.py`

`ClothMaterialSpec` 包含：

-   `tri_ke`、`tri_ka`、`tri_kd`：面内拉伸/面积/阻尼；
-   `edge_ke`、`edge_kd`：弯曲刚度/阻尼；
-   `areal_density`：面密度；
-   `friction`、`contact_ke`、`contact_kd`：接触参数；
-   `shell`、`thickness`、`core_shear_modulus`、`core_lame_lambda`、`core_damping`：厚度壳和体积核心参数。

它提供了丰富的材料参数，但 Cloth 抓取与折叠会涉及自接触、接触面、摩擦和
Coupling 的额外复杂性。

### 5.6 参数更新成本：LIVE / RECAPTURE / REBUILD

RoboSimStudio 的 `ui(tier=...)` 和 `Tunable`
机制把参数变更分为不同成本：

-   **LIVE**：可以直接写入正在运行的模型/求解器状态。
-   **RECAPTURE**：需要更新 Solver 模型并可能重新捕获 CUDA Graph。
-   **REBUILD**：需要重新构建 Scene / Solver。

例如，Soft Body 的 `SoftMaterialSpec` 中大部分关键材料参数是
`REBUILD`，而 `particle_radius` 是 `LIVE`。Rod 的部分材料参数是
`RECAPTURE`，塑性参数则有自己的建模约束。

这意味着我们的后验采样不能简单地"每个时间步随机一个参数"。对许多软体材料参数，必须在
Episode 开始前采样并构建环境，或者实现明确的参数更新/重建策略。

此外，Spec 的 UI `range` 只是合法/交互范围，不应直接当成 Bayesian
Prior。Prior 应由材料知识、实验测量、文献范围和传感器误差共同确定。

### 5.7 最值得复用的底层扩展接口

  ------------------------------------------------------------------------------------------------------------------------
  接口                        用途                                                              对我们有什么帮助
  --------------------------- ----------------------------------------------------------------- --------------------------
  `ArrangementSpec` /         声明 Solver 和数值参数                                            构造 Model Hypothesis
  `BackendSpec`                                                                                 

  `register_backend()`        注册 Solver alias、能力和参数 Schema                              扩展求解器或参数描述

  `register_domain()`         声明物理 Domain 和状态类型                                        新物体类型接入

  `SimRequirements` /         Entity 声明需求和外部引擎输入                                     连接候选材料模型和 Solver
  `HostActor`                                                                                   

  `PhysicsProgram.manifest`   保存 Composition 结果                                             记录实验真实使用的
                                                                                                Solver/Island/Coupling

  `PhysicsProgram.apply()`    尝试更新运行中 Backend/Coupling 参数                              对支持 Live/Recapture
                                                                                                的参数做快速试验

  `CosimBridge`               外部引擎接口：tick、attach_pipeline、capture_rest、restore_rest   后续新 FEM/Neural
                                                                                                Simulator 接入

  `ScenePipeline.snapshot`    批量状态 Readback                                                 计算动力学误差和后验似然

  `ParticleProbe` / Entity    读取变形物体状态                                                  构建观测指标
  Probe                                                                                         
  ------------------------------------------------------------------------------------------------------------------------

**建议：第一阶段不要自己重写 Solver。**
我们的创新是物理不确定性建模和下游学习，优先复用现有材料与
Solver，只有在现有模型表达能力不够时再扩展 Physics Backend。

------------------------------------------------------------------------

## 6. Robot Training：RoboSimStudio 现有的 Policy 和 Benchmark 能力

### 6.1 `robosimstudio_bench.Env` 是任务环境，不是单纯的 Scene

`Env` 继承自 `Sim`，将编译后的 Scene 包装成可评分的任务环境：

-   `reset(episode_id)`：开始 Episode；若 Episode 的 `model_key`
    变化则重建模型，否则尽可能只重置状态。
-   `step(action)`：执行一个控制周期，返回
    Observation、Reward、Terminated、Truncated、Info。
-   `evaluate()`：读取状态、更新 Deformable Probes，并调用 Task
    Evaluator。
-   `add_step_observer()`：在每个控制步后收集日志/轨迹，包括工具内部发生的控制步。

Observation Contract 包括：

-   `proprio`：关节角、夹爪、末端位姿；
-   `objects`：刚体位姿；
-   `deformables`：可变形物体的摘要状态；
-   `cameras`：RGB、Depth、Segmentation（取决于 Renderer）；
-   `instruction`、`step`、`sim_time`。

### 6.2 Policy 的抽象接口

`robosimstudio_bench/solutions/base.py` 的 `SolutionBase` 规定：

-   `reset(obs, info)`；
-   `get_action(obs)`；
-   `on_step(obs, reward, info)`；
-   `row_extras()`；
-   `close()`。

`robosimstudio_bench/run/runner.py` 中的 `rollout()` 会执行：

``` text
env.reset()
policy.reset()
循环：
    action = policy.get_action(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    policy.on_step(obs, reward, info)
记录 Episode 结果
```

这是一套可以复用的 Policy Execution / Evaluation 接口。

### 6.3 GaP：Graph-as-Policy 的实际作用

`robosimstudio_policy_agent` 是 RoboSimStudio 对 Graph-as-Policy Runtime
的适配层。它包含：

-   `graph_solution.py`：`SolutionGraph`，加载并执行 `workflow.json`；
-   `graphs.py`：Graph Script 的定位、Skill Bundle 解析和 staging；
-   `skills.py`：Skill Registry 的查找和解析；
-   `connector.py`：Robot/Sim/Geometry/Perception/Motion/Grasp Tools
    注册；
-   `facade.py`：把 GaP Runtime 的请求转换为 `Env`
    的状态读取和动作执行；
-   `sim_tools.py`：读取对象、区域、粒子、Deformable
    状态、成功条件等仿真工具。

GaP 的 Policy 是一个可执行的技能图/工作流，而不是 PPO/SAC
那样通过梯度更新的神经网络策略。

因此：

-   GaP 非常适合复用现有的 Robot Skills、工具执行、策略迭代和实验流程。
-   GaP 可以作为我们第一阶段的 Policy Baseline。
-   但如果论文要证明对标准深度强化学习的泛化提升，仍应加入 PPO/SAC
    等参数化 RL Policy 的实验。

在当前检查的代码路径中，我没有发现一个可以直接当作通用 PPO/SAC
训练器使用的完整实现。`Env`、`RunnerEval`、`RunnerFleet` 和
`SolutionGraph` 可以复用，但 RL 算法训练、Replay Buffer、Policy
Gradient、Vectorized Rollout 等仍应视为需要单独集成的部分。

### 6.4 GaP 的 Tool 和 Skill Registry

GaP 区分：

-   **Tool**：底层可调用能力，例如
    `robot.move_cartesian`、`sim.get_particle_state`、`motion.plan`。
-   **Skill**：由一个或多个 Tool/Script
    组成、可以复用的操作技能或子流程。
-   **Workflow Graph**：将不同 Skill 和 Script Node 组织为任务级
    Policy。

`pyproject.toml` 的 `[tool.gap]` 将 `../open-robot-skills` 作为默认
Registry。`robosimstudio_policy_agent/skills.py` 负责解析
Registry，`graphs.py` 会根据 workflow 中 subgraph 的 `skill` 字段定位
Bundle Script。

需要注意：**RoboSimStudio 仓库本身不等于自带了完整的 open-robot-skills
内容库。** 代码要求外部 Skill Registry；缺少时应按文档克隆对应 checkout
或设置 `GAP_SKILLS_PATH`。

### 6.5 两种 Skill Library 必须分开设计

我们的研究建议保留两个不同的 Skill 层：

**A. Agent Skills（给 Orchestrator/Coding Agent 使用）**

例如：

-   `build-deformable-scene`
-   `analyze-identifiability`
-   `estimate-physics-posterior`
-   `design-active-probe`
-   `generate-simulation-ensemble`
-   `run-robust-policy-training`
-   `diagnose-sim2real-failure`
-   `update-physics-posterior`

每个 Skill 应包含：`SKILL.md`、输入/输出 Schema、可调用的确定性 Python
工具、成功条件、失败条件和测试。

**B. Robot Skills（给 GaP/Robot Policy 使用）**

例如：

-   `grasp-rope`
-   `pull-rope`
-   `route-cable`
-   `fold-cloth`
-   `compress-sponge`
-   `wipe-with-sponge`

它们描述机器人实际如何操作物体，最终通过 GaP Graph、Tool 和控制器执行。

不要把"估计 Young's Modulus 的 Agent Skill"和"机器人抓取海绵的 Robot
Skill"放进同一个语义层。

### 6.6 Privilege Boundary：训练和部署必须严格区分

`robosimstudio_policy_agent` 已经提供 `privileged=True/False`
的边界机制：

-   Privileged 模式可以使用 `sim.*` 等仿真 Ground Truth
    工具，适合场景调试、训练辅助、生成监督信号。
-   Non-privileged 模式会过滤 `sim.*` 和带 `privileged` Tag 的工具。
-   `contract.py` 通过 Allowlist 限制可传给真实机器人/外部 Policy 的
    Observation 字段，避免把
    `particle_q`、`object_poses`、`success`、`reward`
    等仿真真值泄露给部署策略。

对我们的研究尤其重要：如果训练时 Actor
使用了真实机器人无法获取的物体粒子真值，那么必须明确这是 privileged
training；最终部署时 Actor 的输入仍应限制在真实可获得的
RGB-D、相机标定和机器人本体感知上。后续可研究 Asymmetric
Actor-Critic，但不能把仿真 Ground Truth 当成普通真实 Observation。

------------------------------------------------------------------------

## 7. 现有系统与我们的研究缺口

  -------------------------------------------------------------------------------------------------
  能力                    RoboSimStudio 当前已有        我们需要新增/加强
  ----------------------- ----------------------------- -------------------------------------------
  视频抽帧、时间锚点      `frames.py`                   自动化观测集构建、数据质量和分割

  相机拟合                `camera fit`                  相机不确定性进入联合估计或先验校准

  场景/几何重建           Coding Agent + Scene API      结构化几何不确定性和误差记录

  Solver/Material 配置    `ArrangementSpec`、Material   Model Hypothesis 和模型比较
                          Specs                         

  参数调节                Inspector、Tunable、Agent 改  后验推断、可辨识性、参数相关性
                          Scene                         

  物理 sanity check       `ctl check`、`ctl physics`    Posterior Predictive Check 和 held-out
                                                        dynamics validation

  参数变化                论文中的物理参数/空间变化     受真实观测约束的 Posterior Sampling

  Active Probing          有交互页面和仿真控制基础      预期信息增益驱动的真实探测动作规划

  GaP Policy              已有                          接收后验样本并在多个候选动力学中训练/评估

  RL Policy               Env/Runner 可适配             PPO/SAC 等训练器及高吞吐并行接口

  真机反馈                论文案例有失败视频驱动 Scene  结构化 Failure Diagnosis、Posterior Update
                          修改                          和策略更新

  Harness                 LiveServer、Bench Runner、GaP 跨阶段状态机、实验版本、统计 Gate
                          Trace                         和安全授权
  -------------------------------------------------------------------------------------------------

### 7.1 为什么"普通 Domain Randomization"不够作为创新

RoboSimStudio 论文已经在 Sponge Wiping 案例中改变海绵 Young's
Modulus（例如 6、20、100 kPa）并生成多个空间布局，再使用 GaP
根据仿真反馈改进策略。因此，以下流程本身不够构成我们主要创新：

1.  从视频搭建仿真；
2.  随机化 Young's Modulus / Friction；
3.  在多个仿真环境中优化 Policy；
4.  部署到真实机器人。

我们的区别应当是：

**随机化分布由 Real2Sim 的观测后验决定，而不是人为随意设置；并且 Agent
能判断何时需要主动采集新观测、哪些不确定性对任务有影响，以及真实反馈应如何更新后验。**

### 7.2 原论文已经完成的部分和我们不能重复宣称的贡献

RoboSimStudio 原论文已展示：

-   Coding Agent 从手机视频构建多物理仿真；
-   MuJoCo-Warp 与 SuperDex 的多物理耦合；
-   对 Sponge 刚度和空间布局进行变化；
-   GaP 使用仿真反馈改进 Wiping Policy；
-   将策略部署到真实机器人；
-   根据真机失败视频修改仿真中的固定/自由约束。

因此，"Agentic Real2Sim2Real"本身不是新贡献。原论文的 Limitations
也指出，Agentic Sim2Real 仍是单任务 Pilot
Study，量化评估主要还需要系统扩展。我们的工作可以围绕不确定性建模、主动辨识、任务相关鲁棒训练和定量真机泛化评价展开。

------------------------------------------------------------------------

## 8. 建议的目标系统架构

### 8.1 总体架构

``` mermaid
flowchart TD
    A[Real Video / Demonstration / Force Data] --> B[Observation & Geometry Pipeline]
    B --> C[Initial RoboSimStudio Scene]
    C --> D[Baseline Replay & Visual/Physics Gates]
    D --> E[Physics Hypothesis Generator]
    E --> F[Posterior Inference: p(m, theta, eta | D)]
    F --> G{Task-relevant uncertainty high?}
    G -- Yes --> H[Active Probe Planner]
    H --> I[Safe Real-world Probe / New Observation]
    I --> F
    G -- No / Posterior adequate --> J[Posterior Simulation Ensemble]
    J --> K[GaP / RL Policy Training]
    K --> L[Robustness & OOD Evaluation]
    L --> M{Deployment Gate passed?}
    M -- No --> E
    M -- Yes --> N[Human-approved Sim2Real Deployment]
    N --> O[Real Robot Rollout]
    O --> P[Failure / Success / Force / Vision Feedback]
    P --> Q[Posterior Update + Policy Revision]
    Q --> F
```

### 8.2 Agent 设计：一个 Orchestrator + 专用 Skills 优先

建议第一版不要实现六个自由对话的独立 LLM Agent。优先采用：

-   一个 **Central
    Orchestrator**：维护实验状态、解释目标、规划下一步、选择 Skill、检查
    Gate。
-   多个 **Specialized Skills**：各自完成有明确输入输出的工作。
-   多个 **Deterministic
    Tools**：负责数值计算、仿真运行、数据读取和统计检验。
-   一个 **Research
    Harness**：记录每一步输入、输出、版本、日志和验证结果。

后续当需要并行执行、上下文隔离或不同模型专长时，再将部分 Skill 拆成独立
Agent。

### 8.3 推荐的 Agent/Skill 职责

  ---------------------------------------------------------------------------------------------------------
  模块                    主要职责                                           不应该做的事
  ----------------------- -------------------------------------------------- ------------------------------
  Orchestrator            工作流规划、调度、状态迁移、判断是否进入下一阶段   自己猜物理参数数值

  Scene Agent             物体/机器人/场景几何和相机重建                     把视觉匹配当成物理正确

  Physics Agent           选择 Model                                         用 LLM 文本判断代替数值推断
                          Hypotheses、发起后验估计、解释不可辨识性           

  Experiment Agent        从候选安全动作中选最有信息量的探测实验             直接输出不受限的真机力矩指令

  Policy Agent            选择 GaP/RL 训练流程、配置训练和评估               把 privileged Ground Truth
                                                                             当部署输入

  Evaluation Agent        汇总 held-out prediction、任务成功率、OOD          只凭一张渲染图宣布物理正确
                          和真机偏差                                         
  ---------------------------------------------------------------------------------------------------------

### 8.4 Coding Agent 和 Robot Policy 的执行隔离

建议两个 Runtime：

1.  **Offline/Research Orchestrator Runtime**：可以创建
    Scene、采样参数、运行仿真、调用训练和评估任务；高权限工具由 Harness
    白名单管理。
2.  **Robot Execution Runtime**：只允许调用经过批准的 Robot Skills
    和安全控制器；默认不允许任意 Python 执行，也不允许访问仿真 Ground
    Truth。

这既符合 RoboSimStudio 当前 `real2sim_agent` 与 `policy_agent`
的分层，也避免把研究 Agent 的代码执行权限带入真机控制。

------------------------------------------------------------------------

## 9. 新增的核心模块：Uncertainty-aware Physics Layer

建议将新方法封装为独立 Package，而不是一开始就把所有算法写进
`robosimstudio/` 核心目录。

### 9.1 推荐代码目录

``` text
robosimstudio_uncertainty/
├── __init__.py
├── schemas/
│   ├── observation.py          # Real2Sim Observation Dataset
│   ├── hypothesis.py           # Model Hypothesis
│   ├── parameter.py            # Parameter Definition / Prior
│   ├── posterior.py            # Posterior Samples / Weights / Diagnostics
│   └── experiment.py           # Experiment Manifest
│
├── data/
│   ├── video_loader.py
│   ├── timeline_loader.py
│   ├── tracking.py
│   ├── segmentation.py
│   ├── action_log.py
│   └── split.py
│
├── inference/
│   ├── prior.py
│   ├── parameter_space.py
│   ├── simulator_runner.py
│   ├── likelihood.py
│   ├── map_multistart.py
│   ├── abc_smc.py
│   ├── posterior_sampler.py
│   └── model_comparison.py
│
├── diagnostics/
│   ├── identifiability.py
│   ├── parameter_correlation.py
│   ├── posterior_predictive.py
│   └── sensitivity.py
│
├── active/
│   ├── probe_library.py
│   ├── acquisition.py
│   ├── safety_constraints.py
│   └── probe_executor.py
│
├── ensemble/
│   ├── sampler.py
│   ├── scene_factory.py
│   ├── env_factory.py
│   └── manifest.py
│
├── training/
│   ├── posterior_env.py
│   ├── gymnasium_adapter.py
│   ├── robust_objective.py
│   ├── gap_adapter.py
│   └── policy_evaluator.py
│
└── tests/
    ├── test_known_parameter_recovery.py
    ├── test_posterior_coverage.py
    ├── test_model_key_rebuild.py
    ├── test_episode_parameter_stationarity.py
    └── test_privilege_boundary.py
```

如果先做最小版本，可以只实现 `schemas/`、`inference/` 中的 MAP
Multi-start、`diagnostics/`、`ensemble/`，不要一开始就把
ABC、SBI、MCMC、Active Learning、PPO、SAC 全部做完。

### 9.2 核心数据结构

建议至少有以下对象：

**`ObservationDataset`**

-   `video_path` / frame timestamps；
-   camera intrinsics/extrinsics；
-   object masks / keypoints / centerline / tracked particles；
-   robot action / joint trajectory / end-effector trajectory；
-   force/torque/contact readings（若有）；
-   initial state、boundary conditions；
-   train/validation/test action split。

**`PhysicsHypothesis`**

-   `model_id`：物理模型类别；
-   `arrangement_spec`：RoboSimStudio Arrangement；
-   `backend_by_domain`：各 Domain Solver；
-   `material_spec`：对应物体的材料 Spec；
-   `contact_spec`：接触参数；
-   `nuisance_variables`：初始状态、相机、载荷等；
-   `prior_log_prob`：先验概率。

**`PosteriorResult`**

-   candidate hypotheses / parameter samples；
-   sample weights / log likelihood；
-   posterior mode / credible interval；
-   parameter correlation；
-   convergence / effective sample size（适用时）；
-   posterior predictive validation；
-   rejected samples 和失败原因。

**`ExperimentManifest`**

-   repo commit、代码 hash、Scene hash；
-   Newton/SuperDex/Genesis 版本；
-   GPU/device、control_hz、substeps；
-   原始数据 ID、数据切分、相机标定；
-   每次仿真使用的 `PhysicsManifest`；
-   随机种子、参数样本、Policy checkpoint；
-   运行日志、Metric 和结果文件。

### 9.3 Likelihood 设计

不建议只用视频 RGB Pixel Loss。对 Deformable
Objects，推荐把可观测误差拆开：

\[ L = w_p L\_{`\mathrm{position}`{=tex}} + w_s
L\_{`\mathrm{shape}`{=tex}} + w_t L\_{`\mathrm{temporal}`{=tex}} + w_c
L\_{`\mathrm{contact}`{=tex}} + w_f L\_{`\mathrm{force}`{=tex}} \]

其中：

-   `L_position`：物体中心、关键点、端点或中心线位置误差；
-   `L_shape`：Silhouette、Mask IoU、Chamfer Distance、形变轮廓误差；
-   `L_temporal`：速度、加速度、恢复时间、形变时序误差；
-   `L_contact`：接触事件、滑动/粘连、接触位置和释放时刻；
-   `L_force`：只有在有可靠力/力矩传感器数据时才加入。

一种可能的概率形式：

\[ p(D`\mid `{=tex}m,`\theta`{=tex},`\eta`{=tex})
`\propto `{=tex}`\exp`{=tex}`\left`{=tex}(-`\frac{1}{2}`{=tex}e^T`\Sigma`{=tex}^{-1}e`\right`{=tex})
\]

`e` 是多模态观测误差，`Σ`
表示各观测量噪声和相关性。权重/噪声不能只凭经验随意指定，应通过观测噪声、重复实验和验证集校准。

### 9.4 从简单到复杂的推断路线

**MVP：Multi-start MAP + Candidate Ensemble**

1.  定义合理的物理参数空间和先验范围。
2.  采用多个初值运行参数优化。
3.  保存误差接近的多个局部解，而不是只保留最优值。
4.  在 held-out 动作下比较候选模型预测差异。
5.  统计参数相关性和多峰性。

**第二阶段：ABC / SMC / Bayesian Inference**

用真实观测的 Summary Statistics 和仿真 Summary Statistics
进行近似后验推断，保留样本权重和多峰分布。

**第三阶段：Simulation-based Inference（SBI）**

当仿真调用成本较高、参数维度较高时，可训练条件密度模型近似
`p(θ | D)`，但必须做好 Simulation Budget、训练/验证分割和 Posterior
Calibration。

**模型不确定性：** 不同 Solver/本构模型的参数空间通常不相同。不能简单把
VBD 的一个 stiffness 数值等同于 FEM 的 Young's
Modulus。需要分别估计模型内参数，再通过共同可观测动力学行为做 Model
Comparison。

### 9.5 可辨识性分析

需要区分：

-   **Structural
    Identifiability**：在理想无噪声、完整观测条件下，参数是否理论上可唯一识别。
-   **Practical
    Identifiability**：在有限数据和噪声条件下，参数能否被足够精确地估计。
-   **Task-relevant
    Identifiability**：参数不确定性是否会改变目标任务的动力学预测或
    Policy 决策。

可用工具：

-   多起点优化是否收敛到不同参数模式；
-   Profile Likelihood；
-   局部 Jacobian / Fisher Information；
-   参数相关矩阵；
-   Posterior Predictive Distribution；
-   在未见动作下比较不同参数样本的预测差异。

仅仅观察到参数值差异，不足以证明有意义的物理歧义。更重要的证据是：候选模型在已观测视频上拟合相近，但在未观测动作下预测出现可测量的差异。

------------------------------------------------------------------------

## 10. Active Physical Identification：Agent 如何决定下一次探测动作

### 10.1 基本思想

如果候选参数 `θ_A` 和 `θ_B` 都能解释原始视频，Agent
可以寻找一个动作，让它们在该动作下产生不同的预测。

例如 Rope/Cable：

-   不同速度的拉伸；
-   弯曲后释放；
-   扭转一端；
-   在不同接触面上滑动；
-   改变夹持位置。

例如 Sponge：

-   不同压缩深度；
-   快速压缩后释放；
-   缓慢压缩并保持；
-   不同方向的压缩；
-   改变接触面积和加载位置。

### 10.2 Acquisition Function

可以把动作选择写成：

\[ a\^\* =
`\arg`{=tex}`\max`{=tex}*{a`\in`{=tex}`\mathcal `{=tex}A*{safe}}
I((m,`\theta`{=tex});Y`\mid `{=tex}D,a) - `\lambda `{=tex}C(a) \]

其中：

-   `a`：探测动作；
-   `Y`：真实执行动作后获得的新观测；
-   `I`：预期信息增益；
-   `C(a)`：动作时间、能耗、物体损坏和安全成本；
-   `A_safe`：满足安全约束的候选动作集合。

MVP
可以先用候选模型的预测分散程度作为信息增益近似，例如比较候选动作下各模型预测的形变/轨迹方差。后续再做完整
Bayesian Expected Information Gain。

### 10.3 必须区分 Simulation Probe 和 Real Probe

在仿真中运行动作只能告诉我们候选模型彼此如何不同，**不能单独告诉我们哪一个更接近真实世界**。

完成物理辨识需要：

1.  在仿真中预测候选模型对探测动作的响应；
2.  选择安全、信息量高的动作；
3.  在真实物体/真机上执行，或采集独立真实视频；
4.  得到新观测 `Y_real`；
5.  使用新观测更新后验分布。

若暂时没有真机，可以先使用已知材料参数的实验样品、已知载荷和额外真实演示数据验证算法；不能把仿真中的自我验证称为真实物理辨识。

### 10.4 Agent 的动作权限

Experiment Agent
不应直接自由生成关节力矩。推荐它只从安全的高层动作模板中选择，例如：

-   `compress_to_depth(depth, speed)`；
-   `pull_to_length(length, speed)`；
-   `release_and_observe(duration)`；
-   `bend_to_curvature(curvature)`。

实际动作由独立 Motion Controller 执行，并由 Safety Layer
限制速度、力、工作空间和夹持条件。

------------------------------------------------------------------------

## 11. Posterior-guided Simulation Ensemble 和 Robot Training

### 11.1 从后验样本构建多个仿真环境

给定后验：

\[ (m_i,`\theta`{=tex}\_i)`\sim `{=tex}p(m,`\theta`{=tex}`\mid `{=tex}D)
\]

通过 `SceneFactory` 将每个样本转换成一个真实可运行的 RoboSimStudio
Scene：

\[ `\mathcal `{=tex}E =
{Sim(m_1,`\theta`{=tex}\_1),`\ldots`{=tex},Sim(m_N,`\theta`{=tex}\_N)}
\]

每个候选环境都应该：

-   满足参数合法性和数值稳定性；
-   能够解释已观测视频（在容许误差内）；
-   有独立的 held-out action prediction 记录；
-   记录 Solver、Coupler、Material 和版本信息。

### 11.2 训练时的采样规则

建议第一版采用 **Episode-level Parameter Sampling**：

1.  Episode 开始前，从 `p(m, θ | D)` 采样一个模型和参数；
2.  创建/重置对应仿真环境；
3.  在整个 Episode 中保持该物理参数固定；
4.  Episode 结束后再采样下一个模型。

不要每个控制步随意改变 Young's Modulus、Damping 或
Friction，这会造成真实世界中通常不存在的瞬时材料变化。

### 11.3 Robust Objective

基础目标：

\[
`\max`{=tex}*`\pi `{=tex}`\mathbb `{=tex}E*{(m,`\theta`{=tex})`\sim `{=tex}p(m,`\theta`{=tex}`\mid `{=tex}D)}\[J(`\pi`{=tex};m,`\theta`{=tex})\]
\]

风险敏感目标可以考虑：

\[ `\max`{=tex}*`\pi `{=tex}`\left`{=tex}(`\mathbb `{=tex}E\[J\] -
`\lambda`{=tex},`\mathrm{CVaR}`{=tex}*{`\alpha`{=tex}}(-J)`\right`{=tex})
\]

其中 `CVaR` 用来惩罚低分/失败尾部风险。

### 11.4 三种 Policy 方向

-   **Robust
    Policy**：在物理后验分布覆盖的多个动力学环境中学习相对稳定的动作策略。
-   **Adaptive Policy**：根据
    RGB-D、触觉、力反馈等在线观测推断当前物体特性，再调整动作。
-   **Belief-aware Policy**：把物理模型/参数的不确定性估计或 Belief
    State 作为策略输入。

第一版先做 Robust Policy，之后再考虑 Adaptive 和 Belief-aware Policy。

### 11.5 GaP 和 PPO/SAC 的组合建议

  --------------------------------------------------------------------------------
  阶段                    建议 Policy             原因
  ----------------------- ----------------------- --------------------------------
  MVP                     GaP                     RoboSimStudio
                                                  已有完整接口、Skill、工具和
                                                  Trace，复用成本低

  方法验证                PPO/SAC（新增适配）     验证后验随机化对标准 RL
                                                  的影响，不局限于 GaP

  真实部署                GaP 或 RL Policy +      依据任务、实时性和部署条件选择
                          Safety Controller       
  --------------------------------------------------------------------------------

`robosimstudio_bench.Env` 的 `reset/step` 接口可以作为 Gymnasium Adapter
的基础。但要注意，`Scene.build(num_worlds=N)` 或 Benchmark Fleet
的并行世界功能，不自动意味着每个复制世界都能独立使用不同的材料参数。第一版可以使用每个
Worker/Env 对应一个固定后验样本；若要在同一向量化模型内对每个 World
独立随机化，需要专门实现并验证 per-world material parameter storage 和
update。

另一个关键点：`Env.reset()` 会依据 Episode 的 `model_key`
判断是否需要重建模型。若物理参数改变却没有进入 Model
Key，环境可能只重新摆放状态而继续使用旧模型。因此 Posterior Sample
ID/参数必须进入 Model Key，或通过明确的模型重建接口更新。

------------------------------------------------------------------------

## 12. Harness：让 Agent 的每一步都有可验证结果

### 12.1 为什么需要独立 Research Harness

当前 RoboSimStudio 已有三个相关基础：

-   `LiveServer`：管理一个 Live Scene、热重载和 CLI 命令；
-   `robosimstudio_bench`：管理 Task、Episode、Rollout 和结果记录；
-   GaP Runtime：管理 Workflow Graph、工具调用、Trace 和步骤同步。

但它们分别服务于不同场景，还没有统一管理"数据输入 → 后验推断 → 主动实验
→ Ensemble → Policy Training → Sim2Real → Posterior
Update"的研究状态机。

建议新增独立 Harness，不要把长时间推断或训练任务直接塞进 LiveServer
的主线程。

### 12.2 建议状态机

``` mermaid
stateDiagram-v2
    [*] --> DATA_INGESTED
    DATA_INGESTED --> SCENE_BUILT
    SCENE_BUILT --> BASELINE_REPLAYED
    BASELINE_REPLAYED --> POSTERIOR_ESTIMATED
    POSTERIOR_ESTIMATED --> ACTIVE_PROBE_REQUIRED
    ACTIVE_PROBE_REQUIRED --> POSTERIOR_ESTIMATED
    POSTERIOR_ESTIMATED --> ENSEMBLE_VALIDATED
    ENSEMBLE_VALIDATED --> POLICY_TRAINED
    POLICY_TRAINED --> SIM_ROBUSTNESS_PASSED
    SIM_ROBUSTNESS_PASSED --> HUMAN_APPROVED
    HUMAN_APPROVED --> REAL_ROLLOUT
    REAL_ROLLOUT --> FEEDBACK_ANALYZED
    FEEDBACK_ANALYZED --> POSTERIOR_ESTIMATED
    SIM_ROBUSTNESS_PASSED --> POSTERIOR_ESTIMATED
```

### 12.3 Gate 设计

  ------------------------------------------------------------------------------------------------------------
  Gate              输入                   必须验证的内容                                 不通过时
  ----------------- ---------------------- ---------------------------------------------- --------------------
  G1 Data Gate      视频、动作、相机       时间戳、帧率、相机标定、动作信息、观测完整性   请求补充数据

  G2 Scene Gate     `scene.py` / Scene     Scene 构建、对象命名、有限状态、几何位置       修正场景

  G3 Baseline Gate  原始动作重放           视觉、轨迹、接触、形变误差                     修正相机/几何/物理

  G4 Posterior Gate 后验样本               收敛、样本有效性、多峰性、权重和覆盖率         增加采样或数据

  G5 Predictive     held-out 动作          候选模型在未见动作下的预测误差和不确定性校准   增加模型/重新辨识
  Gate                                                                                    

  G6 Ensemble Gate  仿真集合               每个样本稳定、可重建、可追溯                   移除坏样本或修正
                                                                                          Solver

  G7 Policy Gate    训练结果               平均、最差情况、CVaR、OOD 表现                 继续训练或修改分布

  G8 Sim2Real Gate  策略、场景、风险分析   观测权限、力/速度/空间限制、急停、人工审批     禁止部署

  G9 Feedback Gate  真机结果               失败原因、模型偏差、是否需要新探测             更新后验并重新训练
  ------------------------------------------------------------------------------------------------------------

### 12.4 每个实验都要保存的 Artifact

建议每个 Run 都生成：

``` text
runs/<experiment_id>/
├── experiment.yaml
├── repo_provenance.json
├── input/
│   ├── source_video.json
│   ├── timeline.json
│   ├── camera_calibration.json
│   └── action_log.json
├── scene/
│   ├── scene.py
│   ├── scene_hash.json
│   └── physics_manifest.json
├── inference/
│   ├── prior.json
│   ├── candidates.parquet
│   ├── posterior.npz
│   ├── diagnostics.json
│   └── posterior_predictive/
├── probes/
│   ├── planned_actions.json
│   └── real_observations/
├── ensemble/
│   ├── sample_manifest.json
│   └── validation.json
├── training/
│   ├── config.yaml
│   ├── checkpoints/
│   └── metrics.json
├── evaluation/
│   ├── in_distribution.json
│   ├── ood.json
│   └── real_robot.json
└── traces/
    ├── agent_trace.jsonl
    ├── tool_trace.jsonl
    └── harness_state.json
```

每个结果必须能追溯到：使用了哪个视频、哪组相机参数、哪个 Scene
Commit、哪个 Solver/Material/Contact
参数、哪个后验样本、哪个随机种子、哪个 Policy Checkpoint。

### 12.5 Harness 的工具权限建议

-   只读工具：`get_scene_status`、`read_manifest`、`read_metrics`、`get_posterior_summary`。
-   仿真工具：`build_scene`、`run_replay`、`snapshot`、`compare`、`check_physics`。
-   推断工具：`run_multistart_fit`、`estimate_posterior`、`analyze_identifiability`。
-   规划工具：`propose_probe`、`validate_probe_safety`。
-   训练工具：`train_policy`、`evaluate_policy`。
-   真机工具：默认关闭，必须经过人工授权和安全层。

不建议将任意 `ctl eval`、任意 Shell 或直接关节力矩写入作为默认 Agent
Tool。

------------------------------------------------------------------------

## 13. 具体代码改造方案：哪些复用、哪些新增、哪些暂时不改

### 13.1 第一阶段尽量不修改的模块

  --------------------------------------------------------------------------------------
  现有代码                                   使用方式
  ------------------------------------------ -------------------------------------------
  `robosimstudio/sim/scene.py`               构造 Scene、替换 Arrangement、构建 Sim

  `robosimstudio/scene/compiler.py`          复用完整 Scene 编译顺序

  `robosimstudio/specs/arrangement.py`       构造 Backend/Coupler/Collision Hypothesis

  `robosimstudio/scene/physics/compose.py`   复用 Solver Islands、Channels、Manifest

  `robosimstudio_materials/soft.py`          使用真实可运行的 SoftMaterialSpec /
                                             SoftSpec

  `robosimstudio_materials/rod/`             使用 Rod/Cable 参数空间和 Probe

  `robosimstudio_real2sim_agent`             复用 Live
                                             Scene、Snapshot、Compare、Check、Physics
                                             Replay

  `robosimstudio_bench`                      复用
                                             Env、Reward、Runner、Recorder、Evaluation

  `robosimstudio_policy_agent`               复用 GaP Connector、Skill Registry、Graph
                                             Trace
  --------------------------------------------------------------------------------------

### 13.2 第一阶段新增的模块

建议新增两个研究 Package：

``` text
robosimstudio_uncertainty/
    # 推断、诊断、主动辨识、后验样本和仿真集合

robosimstudio_research_harness/
    # 工作流状态机、Gate、Artifact、Orchestrator Tool API
```

如果担心维护多个 Package，也可以先放在 `research/`
子目录中做原型，等接口稳定后再正式纳入项目 Package Discovery。

### 13.3 对现有 Package 的最小扩展

  ---------------------------------------------------------------------------------------------------------------------------
  文件/模块                           建议修改                                       目的                   优先级
  ----------------------------------- ---------------------------------------------- ---------------------- -----------------
  `robosimstudio_materials/soft.py`   第一阶段不改；必要时新增可序列化参数导出       将 Spec 参数转成       P1
                                                                                     Hypothesis             

  `robosimstudio_materials/rod/`      第一阶段不改                                   复用现有 Rod           P1
                                                                                     参数和状态             

  `robosimstudio_bench`               新增 posterior-aware Env Factory / Evaluator   参数样本与 Episode     P1
                                                                                     Model Key 联动         

  `robosimstudio_policy_agent`        新增读取 posterior sample / run metadata       GaP                    P2
                                      的适配                                         在不同物理样本上运行   

  `robosimstudio_real2sim_agent`      后续可增加结构化命令，不直接增加任意执行权限   统一 Agent 操作入口    P2

  `robosimstudio/scene/physics`       只有新 Solver/参数机制确实需要时再改           保持底层框架稳定       P3
  ---------------------------------------------------------------------------------------------------------------------------

### 13.4 建议新增的关键 API

以下是研究层 API 的建议形状，不代表仓库当前已有这些函数：

``` python
class PhysicsHypothesis:
    model_id: str
    arrangement: ArrangementSpec
    entity_specs: dict[str, object]
    nuisance: dict[str, float]

class PosteriorResult:
    hypotheses: list[PhysicsHypothesis]
    weights: list[float]
    diagnostics: dict

class PosteriorEstimator:
    def fit(self, dataset, hypothesis_space) -> PosteriorResult:
        ...

class SceneFactory:
    def build(self, hypothesis: PhysicsHypothesis):
        ...

class ActiveProbePlanner:
    def propose(self, posterior, safe_action_library):
        ...

class PosteriorEnvFactory:
    def make_env(self, task, posterior_sample):
        ...

class RobustPolicyEvaluator:
    def evaluate(self, policy, posterior_samples, ood_conditions):
        ...
```

### 13.5 Posterior Sample 到 Scene 的构建原则

-   `PhysicsHypothesis` 必须保存完整的 Arrangement 和 Entity Material
    Spec，而不是只保存一个 `young` 数值。
-   对不同 Solver，参数要按 Solver/Material Schema 分开存储。
-   使用 frozen dataclass 的 `dataclasses.replace()` 创建新的
    Spec；不要直接篡改旧对象。
-   对 `REBUILD` 参数，创建新的 Scene/Env 或显式触发重建。
-   对 `RECAPTURE` 参数，走 `PhysicsProgram.apply()` / Tunable
    所定义的合法更新路径。
-   每次 Build 后保存 `PhysicsManifest`，避免"以为采样成功，实际 Solver
    仍用旧参数"。
-   `Episode.model_key` 必须包含影响模型结构/材料的参数样本标识。

------------------------------------------------------------------------

## 14. MVP 实验方案：用最少代码验证核心研究假设

### 14.1 MVP 目标

先不做完整 Multi-Agent、不做真机闭环、不做复杂 SBI。第一步只验证：

> 同一组真实观测是否存在多组拟合误差接近、但在未见动作下预测差异明显的
> Deformable Physics Hypotheses？这些候选模型是否会导致不同的 Robot
> Policy 表现？

### 14.2 MVP 实验流程

**Experiment A：物理歧义是否存在**

1.  选择 Rope/Cable 或 Sponge 的真实实验视频。
2.  标定相机，记录物体几何和初始状态。
3.  尽量记录机器人动作、加载位移或外力；若没有力传感器，至少记录可重复的位移控制。
4.  定义待估计参数和先验范围。
5.  多起点优化得到多组候选参数。
6.  检查原始视频拟合误差是否相近。
7.  用没有参与拟合的动作序列进行预测比较。

**Experiment B：参数歧义是否影响 Policy**

构造至少四组训练条件：

  ---------------------------------------------------------------------------------------------
  Baseline                            训练环境
  ----------------------------------- ---------------------------------------------------------
  B1 --- Single MAP                   只使用单一最优参数模型

  B2 --- Uniform DR                   在人工设定的参数范围内均匀随机化

  B3 --- Posterior DR                 从真实观测约束的后验分布中采样

  Ours --- Task-aware Posterior       根据任务敏感性分配后验样本/训练预算，必要时加入主动辨识
  ---------------------------------------------------------------------------------------------

保证 Policy
Architecture、训练步数、奖励函数、初始状态分布和随机种子尽量公平。

**Experiment C：真机泛化**

1.  选定训练后的 Policy。
2.  在真实物体/真机上执行相同任务。
3.  统计任务成功率、失败类型、力/轨迹/形变误差。
4.  将失败观测加入 Dataset，更新 Posterior。
5.  观察 Posterior Update 是否能改善下一轮训练。

### 14.3 指标

  -------------------------------------------------------------------------
  指标                                目的
  ----------------------------------- -------------------------------------
  Fitting Error on Observed Clips     候选参数是否都能解释已观测视频

  Held-out Dynamics Prediction Error  对未见动作的预测能力

  Posterior Coverage / Calibration    后验不确定性是否合理覆盖真实结果

  Parameter Correlation /             参数之间是否存在耦合或不可辨识
  Identifiability                     

  Task Success Rate                   Policy 任务完成能力

  Worst-case Success / CVaR           失败尾部风险

  OOD Success Rate                    未见物理参数、动作和布局下的泛化

  Sim-to-Real Gap                     仿真表现与真实表现差距

  Probe Efficiency                    降低不确定性所需的真实探测次数/成本

  Policy Robustness                   同一策略对不同物理样本的性能方差
  -------------------------------------------------------------------------

### 14.4 数据划分建议

不要简单随机切分视频帧，因为相邻帧高度相关，会造成信息泄漏。更有价值的划分方式：

-   用一种动作类型拟合，另一种动作类型验证；
-   用一组加载速度拟合，另一组速度验证；
-   用一种初始形态拟合，另一种形态验证；
-   用一种物理样品拟合，另一件同类材料测试。

如果有真实材料参数测量，可用它验证 Posterior
Coverage；如果没有，应该谨慎把结果表述为"effective simulator parameter
posterior"，而不是声称恢复了材料的真实本构常数。

------------------------------------------------------------------------

## 15. 分阶段实施计划

### Phase 0 --- 环境与代码复现

目标：真正掌握现有框架，不改核心代码。

-   安装 RoboSimStudio；
-   运行 `examples/00_getting_started`；
-   运行 Cloth、Rope、Soft Body 示例；
-   跑通 `examples/live` 的 `new/up/ref frames/compare/check/physics`；
-   理解 `Scene`、`Sim`、`ArrangementSpec`、`PhysicsManifest`；
-   跑通一个 `robosimstudio_bench.Env` 和 GaP Graph。

交付：环境记录、代码结构笔记、一个可复现 Twin、一个可复现 Policy
Rollout。

### Phase 1 --- 参数歧义的最小验证

目标：先证明研究现象，而不是先开发 Agent。

-   选择 Rope/Cable 或 Sponge；
-   定义参数空间和控制输入；
-   多起点参数拟合；
-   得到候选解集合；
-   设计 held-out action；
-   比较不同候选解的预测差异。

交付：Physical Ambiguity Benchmark 和初步图表。

### Phase 2 --- Posterior Inference

目标：从"多组 MAP 解"升级到"有权重的后验样本"。

-   加入观测噪声模型；
-   实现 ABC/SMC 或其他合适方法；
-   计算参数相关性、Posterior Predictive；
-   与 Ground-truth Material Measurement 或独立验证视频对比。

交付：Posterior Estimator、Diagnostics 和数据格式。

### Phase 3 --- Posterior-guided Robust Policy Learning

目标：验证物理不确定性如何影响 Robot Training。

-   Posterior Sample Scene/Env Factory；
-   Episode-level Parameter Sampling；
-   GaP Baseline；
-   PPO/SAC（若资源允许）作为 RL Baseline；
-   与 Single MAP、Uniform DR 比较。

交付：可复现训练和评估结果。

### Phase 4 --- Agentic Harness 和 Active Identification

目标：让 Agent 自动决定下一步研究动作。

-   Agent Skills；
-   Orchestrator State Machine；
-   Active Probe Planner；
-   Safety Gate；
-   实验追踪和失败恢复。

交付：端到端 Agentic Uncertainty-aware Real2Sim 系统。

### Phase 5 --- Sim2Real Feedback Loop

目标：形成完整 Real2Sim2Real 闭环。

-   真机策略部署；
-   记录视觉、关节、力/触觉反馈；
-   Failure Diagnosis；
-   Posterior Update；
-   Policy Re-training / Fine-tuning；
-   与不使用反馈更新的基线对比。

交付：真实机器人实验和闭环评估。

------------------------------------------------------------------------

## 16. 依赖、运行环境和工程注意事项

根据当前 `pyproject.toml`：

-   Python 要求：`>=3.12`。
-   核心 Newton 依赖：`newton[sim]>=1.7,<1.8`。
-   SuperDex 是可选 extra：`[superdex]`，用于体积 Soft Body/FEM
    场景；可用平台和 Python 版本有约束。
-   GaP Runtime 是可选 extra：`[gap]`，`robosimstudio_policy_agent` 运行
    Graph Policy 时需要。
-   Genesis 是可选 extra：`[genesis]`，依赖较重，建议独立环境验证。
-   cuRobo 是可选 extra：`[curobo]`，用于对应规划能力。
-   `[tool.gap]` 默认 Registry 指向 `../open-robot-skills`；如果外部
    checkout 不存在，需要配置 `GAP_SKILLS_PATH` 或按项目文档准备 Skill
    Registry。

建议先搭建两套可复现环境：

1.  **VBD/Rope 开发环境**：优先用于参数扫掠、后验推断和高频实验。
2.  **SuperDex/Sponge 环境**：用于体积软体验证。

不要一开始就同时安装所有可选引擎。先确保核心 Newton + VBD
路径稳定，再添加 SuperDex 和 GaP。

------------------------------------------------------------------------

## 17. 主要风险与应对

  -----------------------------------------------------------------------------------------------------------------------
  风险                           为什么重要                                   应对
  ------------------------------ -------------------------------------------- -------------------------------------------
  观测不足导致参数不可辨识       可能根本无法区分刚度、阻尼、外力和边界条件   记录动作/载荷，增加受控探测，明确 nuisance
                                                                              variables

  物理模型本身不充分             所有参数都合理也可能无法拟合真实材料         将 model discrepancy
                                                                              单独建模，必要时比较多种模型

  把 UI 参数范围当成 Prior       UI range 不代表概率分布或实验先验            从测量、材料文献和传感器噪声构建 Prior

  候选 Solver 参数不可直接比较   VBD/FEM/MPM 参数语义不同                     分模型估计，通过统一观测预测做 Model
                                                                              Comparison

  `REBUILD` 参数采样成本高       每个参数样本可能要重新编译 Solver            Episode-level sampling、缓存 Scene
                                                                              Build、并行 Worker

  `Env.model_key` 未包含参数样本 环境可能复用旧模型                           将 Sample ID/参数纳入 Model Key 并测试

  仿真参数随机化不等于真实覆盖   真值可能不在后验/模型集合中                  加入真实数据更新、OOD 测试和模型误差项

  GaP 不能代表所有 RL            Graph Policy 与 PPO/SAC 机制不同             先 GaP 验证，再加入标准 RL Baseline

  Privileged Information 泄漏    仿真策略可能依赖真实机器人没有的状态         Actor 输入 Allowlist；部署前跑
                                                                              Non-privileged Test

  LLM Agent 过度权限             `ctl eval` 是进程内 Python 执行入口          结构化 Tools、白名单、沙箱、人工审批

  真机探测风险                   探测动作可能损坏软体或机器人                 Safe Action
                                                                              Library、力/速度/空间约束、急停和人工确认

  多 Agent 复杂度过高            调度、上下文和错误处理成本增加               一个 Orchestrator + Tools/Skills 起步
  -----------------------------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 18. 代码阅读顺序：建议按这个顺序真正读源码

### 第一组：先理解 Scene 和 Physics

1.  [`robosimstudio/sim/scene.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio/sim/scene.py)
    --- Scene、add、build、with_physics。
2.  [`robosimstudio/scene/compiler.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio/scene/compiler.py)
    --- compile_scene 的真实顺序。
3.  [`robosimstudio/specs/arrangement.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio/specs/arrangement.py)
    --- ArrangementSpec / BackendSpec / GENERIC。
4.  [`robosimstudio/scene/physics/compose.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio/scene/physics/compose.py)
    --- Islands / Channels / Coupling / Manifest。
5.  [`robosimstudio/scene/physics/backends.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio/scene/physics/backends.py)
    --- Backend alias 如何解析成 Solver。
6.  [`robosimstudio/core/pipeline.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio/core/pipeline.py)
    --- ScenePipeline 如何 Step 和 Readback。

### 第二组：理解材料参数和物理模型

1.  [`robosimstudio_materials/soft.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_materials/soft.py)
    --- SoftMaterialSpec、SoftSpec、EntitySoft、SuperDex。
2.  [`robosimstudio_materials/rod/spec.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_materials/rod/spec.py)
    --- RodSpec、RodMaterialSpec。
3.  [`robosimstudio_materials/rod/entity.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_materials/rod/entity.py)
    --- Cable 的实际建模方式。
4.  [`robosimstudio/core/tuning.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio/core/tuning.py)
    --- Tunable 和参数写入。
5.  [`robosimstudio/engines/contract.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio/engines/contract.py)
    与
    [`engines/cosim.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio/engines/cosim.py)
    --- 外部 Solver 如何耦合。

### 第三组：理解 Live Real2Sim

1.  [`robosimstudio_real2sim_agent/ctl.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_real2sim_agent/ctl.py)
2.  [`robosimstudio_real2sim_agent/serve.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_real2sim_agent/serve.py)
3.  [`robosimstudio_real2sim_agent/server.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_real2sim_agent/server.py)
4.  [`robosimstudio_real2sim_agent/scenefile.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_real2sim_agent/scenefile.py)
5.  [`examples/live/AGENTS.md`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/examples/live/AGENTS.md)
6.  [`robosimstudio_real2sim_agent/checks.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_real2sim_agent/checks.py)
    和
    [`physics.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_real2sim_agent/physics.py)

### 第四组：理解 Robot Policy 和 Harness

1.  [`robosimstudio_bench/envs/env.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_bench/envs/env.py)
2.  [`robosimstudio_bench/solutions/base.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_bench/solutions/base.py)
3.  [`robosimstudio_bench/run/runner.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_bench/run/runner.py)
4.  [`robosimstudio_policy_agent/graph_solution.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_policy_agent/graph_solution.py)
5.  [`robosimstudio_policy_agent/connector.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_policy_agent/connector.py)
6.  [`robosimstudio_policy_agent/graphs.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_policy_agent/graphs.py)
    和
    [`skills.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_policy_agent/skills.py)
7.  [`robosimstudio_policy_agent/contract.py`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/robosimstudio_policy_agent/contract.py)

------------------------------------------------------------------------

## 19. 参考资料

### RoboSimStudio

-   GitHub Repository：<https://github.com/robosimstudio/robosimstudio>
-   Paper PDF：<https://arxiv.org/pdf/2610.18835>
-   arXiv Abstract：<https://arxiv.org/abs/2610.18835>
-   Live Real2Sim
    Guide：[`examples/live/README.md`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/examples/live/README.md)
-   Live Agent
    Instructions：[`examples/live/AGENTS.md`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/examples/live/AGENTS.md)
-   Project Dependencies and
    Extras：[`pyproject.toml`](https://github.com/robosimstudio/robosimstudio/blob/81f38a35c385bf8dc67485a61f7d1311d434ebe5/pyproject.toml)

### 与本研究方法相关的基础方向

-   Bayesian System Identification：物理参数后验估计和可辨识性。
-   Simulation-based
    Inference（SBI）：从模拟数据学习观测到参数后验的映射。
-   Approximate Bayesian Computation（ABC）：通过模拟输出 Summary
    Statistics 进行近似后验推断。
-   Domain Randomization：在变化的仿真环境中训练策略。
-   Robust Reinforcement
    Learning：关注参数不确定性下的平均性能和风险尾部。
-   Active Learning / Experimental
    Design：主动选择最有信息量的真实探测动作。

这些方法需要在我们具体选定的物体、Solver
和数据条件下进一步筛选，不能仅因为某个算法流行就直接堆叠进系统。

------------------------------------------------------------------------

## 20. 最终建议与近期行动清单

### 20.1 最终研究定位

建议将研究方向暂定为：

**Agentic Uncertainty-aware Real2Sim2Real for Robust Deformable Object
Manipulation**

核心创新不在于自动搭建一个仿真场景，而在于：

1.  Agent 识别 Real2Sim 的物理模型和参数不确定性；
2.  通过统计推断得到观测约束的候选模型/后验分布；
3.  通过主动探测降低任务相关不确定性；
4.  将后验分布传递到下游 Policy Training；
5.  通过真实机器人反馈更新物理后验和策略。

### 20.2 下一步按顺序做

-   [ ] 安装并跑通 RoboSimStudio，固定 commit 和依赖版本。
-   [ ] 跑通一个 Rope/Cable Example 和一个 Sponge Example。
-   [ ] 跑通 `examples/live` 的完整 Live Real2Sim 流程。
-   [ ] 读懂
    `ArrangementSpec → compile_scene → PhysicsProgram → ScenePipeline`。
-   [ ] 读懂 `Env → SolutionBase → RunnerEval → SolutionGraph`。
-   [ ] 选择第一项真实实验对象，采集有动作/载荷信息的可重复数据。
-   [ ] 构造多组拟合同一观测的候选参数解。
-   [ ] 用 held-out 动作验证它们是否产生不同的动力学预测。
-   [ ] 在确认物理歧义后，再实现 Posterior Inference 和 Robust Policy
    Training。

**最重要的研究纪律：先证明"物理歧义存在且会影响任务"，再开发复杂 Agentic
系统。** 否则容易花大量时间搭建 Multi-Agent、Skill Library 和
Harness，却没有验证最核心的科学假设。

------------------------------------------------------------------------

*本文件根据指定 GitHub 仓库在 commit
`81f38a35c385bf8dc67485a61f7d1311d434ebe5`
的公开代码结构和论文内容进行静态审查整理。未在本次审查中安装依赖、运行完整仿真或执行真机实验；涉及运行性能、特定
API 在实际 GPU 环境中的行为，应以本地复现和测试为准。*

------------------------------------------------------------------------

# V2 整合更新：引入 Real2Worlds2Real 的代码经验

> 本部分是对原 RoboSimStudio 方案的增量更新。原文第 1--20
> 节保留其研究问题、RoboSimStudio
> 架构分析、物理不确定性建模、实验假设和代码改造基础；以下章节将
> Real2Worlds2Real 的真实代码结构纳入方案，并修正两个项目的职责分工。
>
> **本版核心决策：RoboSimStudio
> 作为主要的可变形物体仿真与多物理执行底座；Real2Worlds2Real
> 作为物理辨识流程、证据管理、候选搜索、策略训练工作流的参考实现。**
> 不建议把两个仓库直接合并，也不建议将 Real2Worlds2Real 当前的 Physics
> Process 原样搬进 RoboSimStudio。

## 21. V2 结论：两个仓库不是二选一，而是承担不同职责

### 21.1 为什么需要更新原方案

原方案从 RoboSimStudio 出发，已经设计了：

-   `PhysicsHypothesis`：描述物理模型假设；
-   `PosteriorEstimator`：估计参数后验；
-   `SceneFactory`：从参数样本构建仿真场景；
-   `PosteriorEnvFactory`：把后验样本变成训练环境；
-   `ResearchHarness`：管理实验状态、Gate 和 Artifact。

这套研究架构仍然成立，不需要推倒重来。

Real2Worlds2Real
带来的主要价值，是它在"如何把物理辨识变成一个可审查、可复现、可验证的工程流程"方面，已经有一些可以借鉴的实现：

1.  用结构化 Process Plan
    声明输入证据、模型、参数、观测通道、拟合/验证数据划分和计算预算；
2.  在执行前检查输入文件、模型来源、参数范围、目标对象和观测数据是否一致；
3.  用 CMA-ES 等方法执行联合参数搜索，并保存每次候选评估记录；
4.  明确区分 `fit` 与 `prior_only` 参数；
5.  把物理有效性检查、拟合误差、held-out 验证和参数证据分开记录；
6.  在策略开发侧用 Station、任务
    Backend、向量化环境、训练预算、候选冻结和封存评估组织工作流。

这些机制适合融入原方案，尤其适合补强原方案中 Process Schema、Candidate
Search、Evidence、Training Campaign 和 Evaluation 的工程设计。

### 21.2 更精确的代码平台选择

上一轮曾从"Real2Worlds2Real
的端到端流程更完整"出发，建议把它作为主仓库。进一步对照其具体软体代码后，需要把这个判断说得更精确：

**对于当前聚焦的"通用三维软体材料参数歧义 → 多组动力学环境 →
鲁棒策略训练"，我更建议以 RoboSimStudio 作为主要仿真研究平台，而不是把
Real2Worlds2Real 整个仓库替换为唯一底座。**

原因是：

-   RoboSimStudio 已有 `robosimstudio_materials/soft.py`
    的体积软体材料定义，以及 Newton / SuperDex 等物理组合和执行路径；
-   RoboSimStudio 的 Physics Composer、Solver Bridge 和多 World
    结构更适合作为多种软体动力学候选的实际执行层；
-   Real2Worlds2Real 的通用 `physics/process`
    是很好的参数辨识流程参考，但其 Process Plan 当前明确约束
    `engine=isaacsim`、`version=5.1`；
-   Real2Worlds2Real 当前的 `process_scene.py`
    是对已重建场景进行物理过程重放和参数拟合的实现，内置参数集中于质量、接触、摩擦、恢复系数、推力脉冲和显式绑定参数，并不是一个开箱即用的通用三维软体
    Young's modulus / Poisson ratio / damping 反演器；
-   Real2Worlds2Real 的 `beam.py` 是专门的平面梁模型，`strain.py`
    也明确指出仅凭无力观测的视频形变不能识别弹性模量；
-   Real2Worlds2Real 的 Station 提供策略开发和向量化环境接口，但具体
    Task Backend
    和真机链需要任务目录提供，不是安装仓库后就自动得到适用于
    RoboSimStudio Sponge 的训练环境。

因此，更合理的分工是：

  --------------------------------------------------------------------------------------------
  层次                       主体                          借鉴/补充
  -------------------------- ----------------------------- -----------------------------------
  真实视频与观测证据管理     自建 `ObservationDataset` /   借鉴 Real2Worlds2Real
                             Harness                       的输入声明、Hash、Review 和 Process
                                                           Plan

  参数空间与搜索             新增                          借鉴 Real2Worlds2Real 的
                             `robosimstudio_uncertainty`   CMA-ES、候选历史和参数证据记录

  三维软体场景和动力学执行   **RoboSimStudio**             使用 Soft / Rod / Cloth、Physics
                                                           Composer、SuperDex 等

  后验估计                   新增研究模块                  在候选搜索上增加 ABC-SMC / SBI /
                                                           Bayesian 方法

  多参数环境集合             **RoboSimStudio**             借鉴其多 World / SuperDex Scene
                                                           组织方式

  Policy Training            先以 RoboSimStudio Bench      借鉴 Real2Worlds2Real Station 的
                             做任务接口                    Backend、Campaign、Budget、Sealed
                                                           Evaluation；另接 PPO/SAC/TD3

  真机交付与反馈             后续按实际机器人系统接入      借鉴 Real2Worlds2Real 的 Delivery /
                                                           Handoff / Real Worker 边界
  --------------------------------------------------------------------------------------------

如果未来实验对象变成 Real2Worlds2Real `beam.py`
已经覆盖的细长泡沫梁，并且希望使用它的 Isaac Sim 5.1
工作流，那么可以直接以 Real2Worlds2Real
为主做一个专门实验。那是另一个更具体的技术选择，不改变当前通用三维软体研究的主平台建议。

------------------------------------------------------------------------

## 22. Real2Worlds2Real 的代码级能力：哪些值得借鉴

以下判断对应本次审查的仓库快照：

-   RoboSimStudio：`main`，commit
    `c418751a39d524c67cb117af9ba20bb1f27c5efb`；
-   Real2Worlds2Real：`main`，commit
    `789c25a7978f16bcf15826f52f3e142a93f0dabb`。

代码路径和分支会继续变化，正式实验应在自己的工作区固定 commit。

### 22.1 Physics Process：最值得借鉴的是"声明式实验计划"

关键目录：

``` text
real2sim/
└── src/
    └── calibrated_scene_reconstruction/
        ├── physics/
        │   └── process/
        │       ├── plan_schema.py
        │       ├── contract.py
        │       ├── search.py
        │       ├── fit_priority.py
        │       └── ...
        └── apps/
            └── physics/
                ├── process_scene.py
                ├── process_models.py
                └── process_native.py
```

`plan_schema.py` 定义了结构化 Physics Process Plan。它要求计划明确声明：

-   `inputs`：视频、机器人轨迹、相机、观测、几何、模型源、模型审查、材料先验等输入；
-   `model`：刚体/可变形部件、运动类型、材料、交互机制和必须通过的物理检查；
-   `parameters`：初值、边界、单位、作用对象、来源、辨识方式和原因；
-   `channels`：观测量、仿真预测量、单位、权重、容差和误差度量；
-   `comparison`：拟合帧和验证帧的索引；
-   `simulation`：引擎、版本、时间步长、持续时间、运行预算；
-   `search`：种群规模、迭代代数、超时、随机种子和参数尺度。

尤其值得借鉴的是参数声明方式：

``` json
{
  "young_modulus": {
    "initial": 20000,
    "bounds": [5000, 100000],
    "unit": "Pa",
    "targets": ["soft_body"],
    "source": "material_prior",
    "identification": "fit",
    "reason": "Estimate the material stiffness from observed deformation"
  }
}
```

这里表达的不只是"参数的值是多少"，还表达了：

-   参数从哪里来；
-   合理搜索范围是什么；
-   作用于哪个实体；
-   是否允许从观测中拟合；
-   为什么要估计它。

原方案中的 `PhysicsHypothesis` 和 `ParameterDefinition`
应吸收这种设计。尤其不要只保存一个裸的 `theta`
数组，否则后续很难知道参数单位、来源、对象和证据强度。

### 22.2 `contract.py`：把物理辨识变成可审查流程

`physics/process/contract.py` 不只是 JSON 格式检查，它还会验证：

-   输入文件存在并记录 SHA-256；
-   输入类型与声明一致；
-   原始视频和观测文件被明确绑定；
-   不允许把 ground-truth 或开发用真值文件混入校准输入；
-   参数边界、初值、单位、先验来源和目标实体合法；
-   模型源与几何经过明确的 Model Review；
-   观测数据有足够时间戳；
-   fit indices 和 validation indices 不重叠；
-   搜索种群、代数、总试验次数和超时受到预算限制；
-   必需的物理检查和观测通道都有明确声明。

**建议把这一思想直接引入 Research Harness：参数搜索前先过 Data Gate 和
Model Gate，而不是让 Agent 直接开始优化。**

但不要直接复用其 `contract.py` 作为 RoboSimStudio 的运行时
Contract：当前 Process Plan
对仿真引擎和版本有明确约束，且其原生模型执行代码依赖 Isaac Sim / USD /
PhysX。应该复用其字段设计和验证思想，建立 RoboSimStudio 自己的 Backend
Contract。

### 22.3 `search.py`：可以借鉴候选搜索和证据记录，但它不是 Posterior Estimator

`real2sim/src/calibrated_scene_reconstruction/physics/process/search.py`
有几个值得复用的设计：

1.  先运行默认参数的 baseline replay；
2.  从 Plan 中选择 `identification == "fit"` 的活动参数；
3.  使用 `Param` / `Space` 管理参数范围和对数尺度；
4.  用 CMA-ES 执行联合参数搜索；
5.  每次候选都调用 `evaluate(values, index)`；
6.  保存参数、拟合误差、观测通道指标、物理检查和运行 Artifact；
7.  使用拟合数据和物理有效性选择 best candidate；
8.  对 best candidate 做单参数敏感性扫描；
9.  生成 `parameter_evidence`，标记
    `prior_only`、`fitted_not_uniquely_identified`、`unconstrained_on_scan`
    等状态。

其中最值得学习的是 `evaluate()` 作为边界的设计：

``` python
predictions, checks, artifacts = evaluate(parameters, trial_index)
```

搜索器不必知道底层到底是 Isaac Sim、Newton、SuperDex
还是其他求解器。它只要求 Backend 返回统一的预测、检查和 Artifact。

这非常适合移植到 RoboSimStudio：

``` text
CandidateSearch
      |
      | evaluate(theta)
      v
RoboSimStudioBackend
      |
      +-- build / load Scene
      +-- apply MaterialSpec
      +-- replay recorded actions
      +-- collect deformable observations
      +-- run physical checks
      |
      v
predictions + checks + artifacts
```

#### 必须正确理解它目前的能力边界

`search.py` 已经保存多个搜索候选，但最终主要返回 `best`、`history` 和
`parameter_evidence`，并没有输出一个有概率权重的联合后验分布。

它的 `fitted_not_uniquely_identified`
是基于通过物理检查的搜索候选在该参数维度上是否出现变化的证据标记；它不是严格的
Bayesian posterior，也不是完整的联合可辨识性证明。

它的敏感性分析是一次改变一个参数、其他参数固定，代码本身也明确说明这不能证明联合可辨识性。

另外，代码明确规定：

-   候选选择只使用 fit split 和物理有效性；
-   held-out error 不用于选择 best candidate；
-   当前 validation scope 是同一段 recording 中的 held-out
    frames，不等同于独立视频或独立动作的泛化验证。

这些设计原则应保留，但我们的实验需要进一步增加独立动作、独立视频或不同物理样品的验证集。

**最关键的研究边界：CMA-ES
的候选点云不是后验分布。候选出现频率也不能直接解释为概率。**

因此建议把整个推断分成两层：

-   `CandidateSearch`：得到可行参数集合，初步揭示多解和物理歧义；
-   `PosteriorEstimator`：使用明确的 likelihood、prior
    和采样方法，进一步得到带权重的联合参数样本。

### 22.4 `physics/video/beam.py`：可借鉴"从视频中判断什么可辨识、什么不可辨识"

Real2Worlds2Real 的 `beam.py`
针对一端固定、另一端释放的细长软体梁，使用平面 Timoshenko 梁链模型和
Standard Linear Solid 粘弹性模型。

它利用不同阶段的视频信息：

-   静态悬垂形状：估计刚度与密度的比例；
-   释放后的动态摆动：估计动态刚度增量和松弛时间；
-   稳定后的形状：帮助约束静态刚度。

代码中的 `fit_static()` 使用刚度网格搜索，`fit_swing()` 使用
Cross-Entropy Method 搜索动态参数。

这里有一个特别值得借鉴的物理辨识思想：

**视频中可见的形变不一定能单独决定材料模量。**

在只受重力、且没有独立密度信息的情况下，静态形状主要约束的是特定模量（模量/密度），而不是绝对
Young's modulus。动态过程可以增加对粘弹性参数的约束。

但它是针对特定梁结构、特定边界条件和特定观测过程的模型，不是任意 3D
Sponge、Cloth 或软体物体的通用求解器。

`strain.py`
也体现了相同原则：通过表面点跟踪可以测量应变；在适当的拉伸/压缩观测下可以估计
Poisson's
ratio；但没有力或载荷信息时，不能从操作者施加的任意形变中推出材料模量。

建议将这种"Identifiability Report"加入我们的系统：

  --------------------------------------------------------------------------------------------
  参数/变量               当前视频能否约束             还需要什么证据
  ----------------------- ---------------------------- ---------------------------------------
  形变/应变               通常可以                     稳定跟踪、相机和尺度

  Poisson's ratio         某些受控拉伸/压缩下可以      横向和轴向形变

  Young's modulus         仅靠任意操作者形变通常不够   力/载荷、已知密度或可解释的动力学实验

  Density                 需要质量/体积或动力学证据    称重、尺寸、已知载荷

  Damping / relaxation    需要动态释放/恢复过程        足够长且时间分辨率足够的视频

  Friction                需要滑动/接触过程            接触对象、法向载荷或受控滑动
  --------------------------------------------------------------------------------------------

### 22.5 Real2Worlds2Real 的 Policy Development：借鉴 Station，而不是直接照搬训练器

关键目录：

``` text
policy_development/
├── runtime/
│   ├── residual_learner.py
│   ├── residual_policy.py
│   ├── rollout_runner.py
│   ├── rewards.py
│   └── ...
├── station/
│   ├── client/
│   ├── server/
│   └── coordinator/
├── tools/
├── library/
└── configs/
```

值得借鉴的是 Station 的系统结构：

-   任务通过 `task.json` 声明 `policy_io`、Station
    Backend、`num_envs`、资源需求、环境参数和真实机器人约束；
-   Backend 负责提供实际仿真环境；
-   Station 统一策略观察/动作接口、动作限幅、Episode 预算和运行协议；
-   Campaign 管理候选策略、数据、预算和实验记录；
-   开发集与 sealed evaluation partition 分开；
-   候选策略经过冻结和检查后才进入封存评估与 Handoff。

`runtime/residual_learner.py` 实现了 TD3 风格的 Residual RL：在 base
policy 上学习增量动作修正，并使用残差正则，避免策略无必要地偏离 base
policy。它通过 `Station.info()["num_envs"]` 获取并行环境数，通过
`reset_train()` 和 Station 接口收集多环境经验。

但需要注意：

1.  这是围绕特定 Station 接口实现的训练器，不是可以直接接收任意
    RoboSimStudio `Env` 的通用 PPO/SAC 框架；
2.  Station 仓库不包含具体任务所需的完整 Isaac 仿真 Backend
    和真机链，这些需要任务目录提供；
3.  `num_envs`
    说明存在向量化环境，不代表每个环境已经自动绑定一组不同的软体材料参数；
4.  当前 Residual RL 是在已有 base policy
    上学习动作修正，不能直接等同于从零训练任意鲁棒策略。

对我们的启发是：**借鉴 Station 的任务 Backend、统一 Observation/Action
Contract、Campaign Budget、Sealed Evaluation
和候选冻结机制；训练算法本身仍应按我们的仿真后端和研究目标实现。**

------------------------------------------------------------------------

## 23. 哪些 Real2Worlds2Real 思路应该吸收，哪些不能直接搬

  ---------------------------------------------------------------------------------------------
  Real2Worlds2Real        是否吸收                在本研究中的处理方式
  现有设计                                        
  ----------------------- ----------------------- ---------------------------------------------
  Process Plan 声明式结构 强烈建议                作为 `PhysicsProcessPlan` 的设计基础

  输入文件 SHA-256 /      强烈建议                所有视频、相机、轨迹、模型和观测都记录 Hash
  来源追踪                                        

  `fit` / `prior_only`    强烈建议                保留，并增加参数证据等级
  参数语义                                        

  CMA-ES 联合参数搜索     建议                    作为 Candidate Search 的一种优化器

  每次 Trial 的 Candidate 强烈建议                保存参数、loss、物理检查、预测和 Artifact
  History                                         

  Fit / Validation 分离   强烈建议                进一步增加 independent action/video test

  `parameter_evidence`    强烈建议                扩展为 Identifiability
                                                  Report，不把状态标签当成后验

  `beam.py` 梁模型        有条件借鉴              仅适用于细长梁/泡沫梁等匹配的对象和边界条件

  `strain.py`             有条件借鉴              可用于形变观测，不应声称可直接估计绝对模量
  视频应变分析                                    

  Isaac Sim 5.1 Process   不直接搬                需实现 RoboSimStudio / Newton / SuperDex
  Runner                                          Backend

  `process_scene.py`      不直接搬                当前不是通用 3D Soft Material Parameter
  内置参数集合                                    Adapter

  Station 任务协议        强烈建议借鉴            给 RoboSimStudio 的 RL Adapter
                                                  设计统一任务接口

  `residual_learner.py`   可作参考 Baseline       先复用算法思想，后决定是否适配 Station

  Real2Worlds2Real 整个   不直接合并              与 RoboSimStudio 的 Env / Solver /
  Policy Runtime                                  部署栈不同，优先做薄适配层
  ---------------------------------------------------------------------------------------------

### 23.1 不要把两个仓库的物理参数直接混用

同名的 `Young's modulus`、`Poisson's ratio`、`density`、`damping`
在物理量意义上可能相同，但它们进入不同 Solver 后的数值效果可能不同。

例如：

-   FEM 的 Young's modulus 与 VBD 的 edge/strain stiffness
    不应只凭名称或数值直接等同；
-   接触摩擦、阻尼和稳定化参数可能依赖不同的离散化、时间步长和求解器实现；
-   不同引擎的数值误差和接触模型会改变观测预测。

所以，跨项目传递的应该是**物理量定义、单位、先验来源、观测证据和参数映射规则**，不是简单复制一组浮点数。

建议在参数 Schema 中加入：

``` yaml
parameter:
  name: young_modulus
  physical_quantity: elastic_modulus
  unit: Pa
  target: sponge
  source: material_prior
  identification: fit
  backend_mapping:
    robosimstudio_superdex:
      field: tet_materials.youngs_modulus
    real2worlds2real_isaac:
      field: task_backend_specific
```

其中具体字段必须由对应 Backend 的真实实现确认，不应把示意字段当成现成
API。

------------------------------------------------------------------------

## 24. V2 总体架构：RoboSimStudio 执行物理，Real2Worlds2Real 提供流程设计参考

``` mermaid
flowchart TD
    A[Real Video / Robot Trajectory / Camera / Force] --> B[Observation Dataset]
    B --> C[Process Plan + Source Review]
    C --> D[Physics Hypothesis Builder]
    D --> E[Candidate Search: Multi-start / CMA-ES]
    E --> F[Candidate History + Physical Checks]
    F --> G[Identifiability Analysis]
    G --> H[Posterior Estimator: ABC-SMC / SBI / Bayesian]
    H --> I[Posterior Samples + Weights + Diagnostics]
    I --> J[RoboSimStudio Scene / Env Factory]
    J --> K[Posterior Simulation Ensemble]
    K --> L[GaP Baseline / PPO / SAC / TD3]
    L --> M[Robustness / OOD / Held-out Evaluation]
    M --> N{Deployment Gate}
    N -->|Pass + Human Approval| O[Real Robot]
    O --> P[Vision / Force / Tactile Feedback]
    P --> Q[Posterior Update]
    Q --> H
```

### 24.1 每个项目在架构中的位置

**RoboSimStudio：Simulation Runtime**

-   `robosimstudio_materials`：软体、布料、绳索材料模型；
-   `robosimstudio/scene/physics`：Physics Composer、Solver
    Island、Coupler；
-   `robosimstudio/engines`：Newton、SuperDex 等引擎适配；
-   `robosimstudio_bench`：任务、环境、奖励、Episode、Rollout 和评估；
-   `robosimstudio_policy_agent`：GaP 策略执行和工具接口。

**Real2Worlds2Real：Research Workflow Reference**

-   `physics/process/plan_schema.py`：Process Plan 字段设计；
-   `physics/process/contract.py`：输入、参数、模型和数据划分验证；
-   `physics/process/search.py`：候选搜索、Trial History、参数证据；
-   `physics/video/beam.py`、`strain.py`：软体视频中可观测量与可辨识性边界的参考；
-   `policy_development/station_harness.md`：任务
    Backend、Campaign、Budget、Sealed Evaluation 的系统设计参考；
-   `policy_development/runtime/residual_learner.py`：Residual RL
    的一个可参考训练实现。

**新增研究层：Uncertainty-aware Research Layer**

负责将两者连接起来：

-   Process Plan / Observation Dataset；
-   Candidate Search / Posterior Inference；
-   Identifiability Diagnostics；
-   Posterior Simulation Ensemble；
-   Robust Policy Training Adapter；
-   Experiment Harness / Artifact Store。

------------------------------------------------------------------------

## 25. 新增模块与接口：不要让搜索器绑定某一个仿真器

建议仍然保留原文的独立研究 Package：

``` text
robosimstudio_uncertainty/
├── schemas/
│   ├── observation.py
│   ├── process_plan.py
│   ├── parameter.py
│   ├── candidate.py
│   ├── posterior.py
│   └── ensemble.py
│
├── backends/
│   ├── base.py
│   └── robosimstudio_backend.py
│
├── inference/
│   ├── candidate_search.py
│   ├── multistart.py
│   ├── cmaes.py
│   ├── likelihood.py
│   ├── abc_smc.py
│   └── posterior_sampler.py
│
├── diagnostics/
│   ├── identifiability.py
│   ├── parameter_correlation.py
│   ├── sensitivity.py
│   └── posterior_predictive.py
│
├── ensemble/
│   ├── sampler.py
│   ├── scene_factory.py
│   ├── env_factory.py
│   └── manifest.py
│
├── training/
│   ├── gymnasium_adapter.py
│   ├── station_adapter.py
│   ├── robust_objective.py
│   └── evaluator.py
│
└── tests/
    ├── test_plan_contract.py
    ├── test_candidate_history.py
    ├── test_posterior_calibration.py
    ├── test_model_key.py
    └── test_per_env_parameter_binding.py
```

### 25.1 Backend Contract

借鉴 Real2Worlds2Real `search.py` 的 `evaluate()` 边界，定义统一接口：

``` python
class PhysicsBackend:
    def build(self, hypothesis, parameters, seed):
        # Build or load one parameterized simulation model.
        ...

    def replay(self, model, action_sequence, observation_times):
        # Replay recorded robot/object actions and collect predictions.
        ...

    def physical_checks(self, model, trace):
        # Return explicit physical validity checks.
        ...

    def export_artifacts(self, model, trace, output_dir):
        # Save reproducible model/trace artifacts.
        ...
```

搜索器只依赖 Backend：

``` python
class CandidateEvaluator:
    def evaluate(self, parameters, trial_id):
        model = self.backend.build(self.hypothesis, parameters, seed=self.seed)
        trace = self.backend.replay(model, self.actions, self.times)
        checks = self.backend.physical_checks(model, trace)
        metrics = self.likelihood.compare(
            observed=self.observations,
            predicted=trace,
            split=self.split,
        )
        artifacts = self.backend.export_artifacts(model, trace, self.output_dir)
        return metrics, checks, artifacts
```

这样未来可以增加 Isaac Sim、Newton、SuperDex
或其他后端，而不需要重写搜索器和后验推断器。

### 25.2 四类结果对象必须分开

  ----------------------------------------------------------------------------------------------
  对象                     表达什么                                   不能误解成什么
  ------------------------ ------------------------------------------ --------------------------
  `CandidateHistory`       优化器评估过的所有参数试验                 不能当成后验样本

  `FeasibleCandidateSet`   满足拟合容差和物理约束的候选集合           不一定有概率权重

  `PosteriorResult`        由明确概率模型和采样器得到的加权联合样本   不能只由 CMA-ES 频率构造

  `SimulationEnsemble`     根据候选集或后验样本构建的可运行环境集合   不等于参数数组的简单复制
  ----------------------------------------------------------------------------------------------

建议的 `PosteriorResult` 至少保存：

-   `samples`：联合参数样本；
-   `weights`：归一化样本权重；
-   `log_likelihood`、`log_prior`；
-   `parameter_names`、单位和目标实体；
-   参数相关矩阵、边缘分布和多峰诊断；
-   ESS、收敛信息（适用时）；
-   posterior predictive checks；
-   样本对应的 Solver、Material Spec 和 Scene Hash。

### 25.3 参数证据状态

可以吸收 Real2Worlds2Real 的 `fit` / `prior_only`
思路，再扩展为更清晰的研究状态：

-   `prior_only`：当前数据没有对该参数进行拟合；
-   `fit_constrained`：数据对该参数提供了较强约束；
-   `fit_not_uniquely_identified`：多个可行候选仍允许该参数变化；
-   `correlated_with_other_parameters`：参数存在明显联合相关性；
-   `unconstrained_on_scan`：局部扫描范围内观测误差变化很小；
-   `model_discrepancy_suspected`：候选模型均无法解释观测。

这些状态是诊断结果，不是概率。最终仍要看后验分布、预测校准和独立验证。

------------------------------------------------------------------------

## 26. 多环境策略训练：融合 RoboSimStudio 与 Station 的正确方式

### 26.1 第一版不要追求"一个 Vectorized Model 中每个 World 都有不同软体材料"

RoboSimStudio 已有多 World 和 Fleet 能力，但当前 `num_worlds=N`
主要解决多个世界的状态和 Episode 并行问题，不代表每个 World
都能直接绑定独立的 `SoftMaterialSpec`。

软体材料参数中存在需要 REBUILD 的项。即使 SuperDex Bridge 会为多个 World
创建各自的 Scene，也仍需实现并验证每个 World
独立的材料参数写入、模型质量一致性和状态读回。

因此第一版推荐：

``` text
Posterior Sample 1 -> Worker / Env 1 -> Scene(theta_1)
Posterior Sample 2 -> Worker / Env 2 -> Scene(theta_2)
Posterior Sample 3 -> Worker / Env 3 -> Scene(theta_3)
...
Posterior Sample N -> Worker / Env N -> Scene(theta_N)
                    |
                    v
             Shared Policy Trainer
```

也就是先采用 **one worker / environment per posterior
sample**，让每个环境在整个 Episode 中保持固定参数。

等端到端实验跑通后，再把多个样本映射到 RoboSimStudio 的同一 Fleet / 多
World 模型，优化吞吐量。

### 26.2 为什么参数要在 Episode 级别固定

建议采用：

1.  Episode 开始时，从 Posterior 采样一个完整联合参数向量；
2.  使用该参数向量创建或选择对应 Scene；
3.  Episode 内不改变材料参数；
4.  Episode 结束后才重新采样；
5.  记录 `posterior_sample_id`、参数、Scene Hash 和随机种子。

不要每个 control step 随机改变 Young's modulus、density、damping 或
friction。那会产生真实世界中通常不存在的瞬时材料变化，并且让策略面对不合理的非平稳动力学。

### 26.3 借鉴 Station 的任务描述和训练 Campaign

可以为 RoboSimStudio 新增一个 `PosteriorTaskSpec`：

``` yaml
task:
  name: sponge_wiping
  observation_interface: rgbd_proprio
  action_interface: ee_delta_pose
  max_episode_steps: 500

simulation:
  backend: robosimstudio
  solver: superdex
  posterior_manifest: runs/exp_001/posterior/manifest.json
  sampling_unit: episode
  num_parameter_workers: 8

training:
  algorithm: ppo
  total_episodes: 10000
  seed: 0
  evaluation_interval: 200

evaluation:
  heldout_posterior_samples: true
  ood_parameter_sets: true
  sealed_starts: true
```

这是建议新增的配置，不是两个仓库中已有的原生配置。

从 Station 借鉴的不是"必须采用它的 TD3"，而是：

-   Task Spec 声明；
-   Backend Contract；
-   Observation/Action 统一接口；
-   每个候选策略相同的评估起点；
-   Episode 和计算预算；
-   训练集与封存测试集隔离；
-   Candidate Freeze / Evaluation / Handoff；
-   训练和真机执行的安全边界。

### 26.4 Policy 选择

建议按以下顺序：

  ------------------------------------------------------------------------
  版本                    Policy                  目的
  ----------------------- ----------------------- ------------------------
  Baseline 0              固定规则 / GaP          确认任务与仿真接口工作

  Baseline 1              Single-model PPO/SAC    建立单参数组训练基线

  Baseline 2              Uniform Domain          传统 DR 基线
                          Randomization + PPO/SAC 

  Ours                    Posterior-guided        验证核心不确定性传播
                          sampling + PPO/SAC      

  Optional                Base Policy + TD3       借鉴 Real2Worlds2Real 的
                          Residual RL             Residual RL
  ------------------------------------------------------------------------

不要把 GaP、ACT、Residual TD3 和标准 PPO/SAC
混成一个概念。它们是不同的策略学习/执行范式，实验中要明确每种方法的输入、训练方式和公平比较条件。

------------------------------------------------------------------------

## 27. V2 实验设计：先证明物理歧义，再证明策略收益

### 27.1 Experiment 1：同一视频是否存在多组可行物理参数

固定：

-   几何模型；
-   相机标定；
-   初始状态；
-   机器人动作/加载位移；
-   求解器和时间步长。

改变待估计的物理参数。

流程：

1.  建立真实观测和时间轴；
2.  定义参数先验范围及 `fit` / `prior_only`；
3.  多起点或 CMA-ES 联合搜索；
4.  保存完整 Candidate History；
5.  过滤物理无效和观测拟合不合格的候选；
6.  检查剩余候选是否在参数空间中存在多峰、相关或不可辨识方向；
7.  使用未参与拟合的动作序列测试预测差异。

核心证据不是"候选参数不一样"，而是：

\[
L\_{`\mathrm{fit}`{=tex}}(`\theta`{=tex}*i)`\approx `{=tex}L*{`\mathrm{fit}`{=tex}}(`\theta`{=tex}\_j)
\]

同时：

\[ D\_{`\mathrm{heldout}`{=tex}}
`\big`{=tex}(S(`\theta`{=tex}\_i),S(`\theta`{=tex}\_j)`\big`{=tex}) \]

在未见动作下明显大于观测噪声和数值误差。

### 27.2 Experiment 2：候选集能否升级成可信后验

比较：

-   Multi-start / CMA-ES 可行候选集合；
-   ABC-SMC 或其他近似 Bayesian 方法；
-   有真实材料测量时的 Posterior Coverage；
-   无真实参数测量时的 held-out predictive calibration。

特别注意：如果真实世界参数无法直接测量，论文应将结果称为"观测条件下的有效仿真参数后验/模型后验"，不要直接宣称恢复了材料的客观本构常数。

### 27.3 Experiment 3：物理后验是否优于传统 DR

至少比较：

  --------------------------------------------------------------------------
  实验组                              参数分布
  ----------------------------------- --------------------------------------
  A --- Single Best Fit               单一最优拟合参数

  B --- Uniform DR                    人工设定区间内均匀随机

  C --- Feasible Candidate Ensemble   观测误差和物理约束筛选出的候选集

  D --- Posterior DR                  从有权重的联合后验采样

  E --- Task-aware / Risk-aware       根据任务敏感性或风险目标调整训练采样
  Posterior                           
  --------------------------------------------------------------------------

尽量保持策略网络、训练步数、奖励、起点分布、环境数和计算预算公平。

### 27.4 指标

除原文已有的成功率、最差情况、CVaR、OOD 和 Sim-to-Real Gap 外，增加：

-   Candidate Feasibility Rate；
-   Posterior Calibration / Coverage；
-   Effective Sample Size；
-   Parameter Correlation；
-   Held-out Action Predictive Error；
-   每个有效 Posterior Sample 的构建成本；
-   Posterior Sampling 相对 Uniform DR 的无效样本比例；
-   不同样本下策略动作分布和失败类型的变化。

------------------------------------------------------------------------

## 28. 更新后的实施路线：按最小研究风险推进

### Phase 0 --- 固定两个项目的代码基线

-   固定 RoboSimStudio 和 Real2Worlds2Real 的 commit；
-   先跑通 RoboSimStudio 一个 Rope/Cable 或 Sponge 示例；
-   阅读 Real2Worlds2Real `physics/process/`，运行其可用的物理过程示例；
-   读懂 Station 的 Task Spec、Backend、`num_envs` 和 residual learner；
-   暂时不做跨仓库代码合并。

**交付：** 两个项目的可复现环境、代码版本记录、最小仿真和参数搜索日志。

### Phase 1 --- 在 RoboSimStudio 上证明参数歧义

-   选择一个对象；
-   定义可观测状态和真实动作；
-   建立参数化 Scene；
-   借鉴 `ProcessPlan` 定义参数、单位、边界、来源和观测通道；
-   借鉴 `search.py` 的 `evaluate()`、CMA-ES、Trial History 和物理检查；
-   得到 Feasible Candidate Set；
-   使用 held-out action 证明预测差异。

**交付：** Physical Ambiguity Benchmark。

### Phase 2 --- Posterior Inference

-   先建立可校准的观测噪声/似然；
-   从候选搜索升级到 ABC-SMC 或合适的 Bayesian / SBI 方法；
-   估计联合参数相关性、多峰性和不确定区间；
-   做 Posterior Predictive Checks；
-   区分材料参数不确定性、初始条件不确定性、相机/动作误差和模型误差。

**交付：** Posterior Estimator + Posterior Manifest。

### Phase 3 --- Posterior Simulation Ensemble

-   第一版每个 Posterior Sample 使用独立 Worker / Env；
-   Episode 内固定参数；
-   记录 Sample ID、Scene Hash、Solver、Material Spec；
-   确认每个样本都能重建、运行和回放；
-   再优化成 Fleet / per-World 材料参数。

**交付：** Posterior Environment Factory。

### Phase 4 --- Robust Policy Learning

-   先跑固定规则或 GaP，确认任务定义；
-   接 PPO/SAC 或其他标准 RL；
-   实现 Single Best Fit、Uniform DR、Posterior DR；
-   增加最差情况或 CVaR 目标；
-   借鉴 Station 的训练预算、paired evaluation、sealed test 和 candidate
    freeze。

**交付：** 可复现的 Robust Policy Benchmark。

### Phase 5 --- Active Identification 与真实反馈

-   从候选模型的预测差异中选择信息量高的动作；
-   先在仿真中筛选候选探测动作；
-   由安全控制器和人工批准在真实物体上执行；
-   将新观测加入后验更新；
-   重新训练或微调策略。

**交付：** Active Physical Identification + Real Feedback Loop。

### Phase 6 --- Agentic Orchestration

只有在前面模块稳定后，再增加：

-   Orchestrator；
-   Physics / Experiment / Policy Skills；
-   Research Harness；
-   自动失败诊断；
-   自动实验报告和可追溯 Artifact。

Agent 不应替代数值优化器、物理检查或安全控制器。

------------------------------------------------------------------------

## 29. V2 最终决策与近期行动清单

### 29.1 最终架构决策

**主仿真平台：RoboSimStudio。**

原因：当前研究重点是通用三维可变形物体、多物理求解和多参数仿真环境；RoboSimStudio
的软体材料、Solver Composition、SuperDex 和多 World
结构更适合作为执行底座。

**物理辨识流程参考：Real2Worlds2Real。**

优先借鉴：

-   `physics/process/plan_schema.py`；
-   `physics/process/contract.py`；
-   `physics/process/search.py`；
-   `physics/video/beam.py` 对可辨识性边界的处理；
-   `policy_development` 的 Station / Campaign / Sealed Evaluation
    设计。

**不做的事情：**

-   不把两个仓库直接合并；
-   不把 Isaac Sim 5.1 Process Runner 直接当成 RoboSimStudio Backend；
-   不把 CMA-ES 候选点云当成 Bayesian Posterior；
-   不把 `num_worlds=N` 当成每个 World 已支持独立材料参数；
-   不把 Station 的 `num_envs` 当成已支持每个环境独立物理参数；
-   不把 `beam.py` 的特定梁模型当成通用 3D Soft Body 模型；
-   不把 GaP、ACT、Residual TD3 和 PPO/SAC 混为同一种 Policy。

### 29.2 近期最值得做的五件事

-   [ ] 选择第一种物体：如果目标是通用体积软体，优先
    Sponge；如果目标是低成本验证参数辨识方法，可先用 Rope/Cable。
-   [ ]
    为该对象定义真实可控的加载/操作动作，并记录机器人轨迹、相机和必要的力/位移信息。
-   [ ] 在 RoboSimStudio 中实现一个最小参数化模型和可重复 Replay
    Evaluator。
-   [ ] 按 Real2Worlds2Real 的 Process Plan / Candidate History
    结构，完成 Multi-start 或 CMA-ES 参数搜索。
-   [ ] 先证明"多个参数组拟合相同观测、但对未见动作产生不同预测"，再投入
    Posterior 和 RL 的工程开发。

**最重要的顺序仍然是：先证明物理歧义真实存在且会影响任务相关预测，再做后验、多环境训练和
Agent 自动化。**

------------------------------------------------------------------------

## 30. V2 代码参考索引

### RoboSimStudio

-   Repository：<https://github.com/robosimstudio/robosimstudio>
-   Soft Body
    Material：<https://github.com/robosimstudio/robosimstudio/blob/main/robosimstudio_materials/soft.py>
-   Physics
    Composer：<https://github.com/robosimstudio/robosimstudio/blob/main/robosimstudio/scene/physics/compose.py>
-   SuperDex
    Bridge：<https://github.com/robosimstudio/robosimstudio/blob/main/robosimstudio/engines/superdex/bridge.py>
-   Fleet
    Environment：<https://github.com/robosimstudio/robosimstudio/blob/main/robosimstudio_bench/envs/fleet.py>
-   Bench
    Environment：<https://github.com/robosimstudio/robosimstudio/blob/main/robosimstudio_bench/envs/env.py>
-   Graph
    Policy：<https://github.com/robosimstudio/robosimstudio/blob/main/robosimstudio_policy_agent/graph_solution.py>

### Real2Worlds2Real

-   Repository：<https://github.com/real2worlds2real/real2worlds2real>
-   Physics Process
    Schema：<https://github.com/real2worlds2real/real2worlds2real/blob/main/real2sim/src/calibrated_scene_reconstruction/physics/process/plan_schema.py>
-   Physics Process
    Contract：<https://github.com/real2worlds2real/real2worlds2real/blob/main/real2sim/src/calibrated_scene_reconstruction/physics/process/contract.py>
-   Physics Process
    Search：<https://github.com/real2worlds2real/real2worlds2real/blob/main/real2sim/src/calibrated_scene_reconstruction/physics/process/search.py>
-   Deformable Beam Video
    Physics：<https://github.com/real2worlds2real/real2worlds2real/blob/main/real2sim/src/calibrated_scene_reconstruction/physics/video/beam.py>
-   Strain Video
    Physics：<https://github.com/real2worlds2real/real2worlds2real/blob/main/real2sim/src/calibrated_scene_reconstruction/physics/video/strain.py>
-   Process Scene
    Model：<https://github.com/real2worlds2real/real2worlds2real/blob/main/real2sim/src/calibrated_scene_reconstruction/apps/physics/process_scene.py>
-   Station
    Harness：<https://github.com/real2worlds2real/real2worlds2real/blob/main/policy_development/docs/station_harness.md>
-   Residual
    Learner：<https://github.com/real2worlds2real/real2worlds2real/blob/main/policy_development/runtime/residual_learner.py>

------------------------------------------------------------------------

*V2 在原 RoboSimStudio 研究方案基础上补充 Real2Worlds2Real
的实际代码审查结果。代码判断基于上述仓库快照的静态阅读；没有在本次工作中安装两个项目、执行完整
GPU 仿真、训练策略或进行真机验证。具体 API
和运行行为仍需在固定版本的本地环境中测试。*
