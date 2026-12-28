"use strict";

const chinese = {
  "IEEE Robotics and Automation Letters (RA-L)":
    "IEEE Robotics and Automation Letters (RA-L)",
  "Why coordination matters": "研究动机",
  "Balance recovery and goal-directed navigation act through the same wheel torques. A motion that advances toward the goal can make stabilization harder, while recovering balance can interrupt navigation. Their relative priority therefore depends on the robot’s current attitude.":
    "双轮平衡机器人依靠同一组轮端力矩完成平衡控制和目标导航。向目标运动时，机器人可能偏离直立姿态；恢复平衡时，又可能需要暂时放缓前进。因此，如何根据当前姿态协调平衡与导航，是本研究关注的核心问题。",
  "Why fixed weights are limited": "固定权重的局限",
  "A large fixed balance weight can be overly conservative near upright; a small one can provide insufficient stabilization as the robot tilts. The motivation is to adapt the balance–navigation trade-off to the state, rather than use one fixed compromise throughout motion.":
    "固定奖励权重难以兼顾不同姿态下的控制需求。平衡权重过大，机器人即使接近直立也可能过于保守；权重过小，倾斜较大时又可能无法充分关注平衡恢复。因此，我们希望根据机器人状态动态调整两个目标的权重。",
  "Our idea": "核心思路",
  "SDOC uses pitch magnitude to set complementary balance and navigation reward weights during training. Near upright, it gives navigation more relative importance; with greater attitude deviation, it emphasizes balance. These coordinated rewards train one recurrent PPO policy for both objectives.":
    "SDOC 以俯仰角绝对值为依据，在训练过程中动态分配平衡奖励与导航奖励的权重：接近直立时侧重导航，倾斜增大时侧重平衡。通过这一奖励协调机制，训练一个基于循环神经网络的 PPO 策略，同时完成平衡控制与目标导航。",
  "From training to deployment": "从训练到部署",
  "The coordination coefficient shapes the training reward, while the actor learns a direct mapping from onboard observations to wheel torques. Simulation training includes execution delay, noisy and asynchronous observations, and dynamics uncertainty. The trained actor is then transferred directly to BalanceBot without policy adaptation.":
    "SDOC 在训练阶段通过奖励权重协调两个目标，策略网络则学习根据机载观测直接输出轮端力矩。为缩小仿真与实物之间的差异，训练中考虑了执行延迟、观测噪声、传感器异步采样和动力学不确定性。训练完成后，策略直接部署到 BalanceBot，无需在实物上进一步调整。",

  "Skip to content": "跳转到正文",
  Overview: "研究概述",
  Method: "方法",
  Experiments: "实验",
  "Get started": "运行指南",
  Paper: "论文",
  Code: "代码",
  Video: "视频",
  "State-Dependent Objective Coordination for End-to-End": "面向端到端平衡与导航的",
  "Balance and Navigation": "状态依赖目标协调",
  "· Accepted": "· 已接收",
  "A two-wheeled balancing robot must stay upright while moving toward a goal and avoiding obstacles. Balance and navigation share the same wheel-torque inputs, creating competing control demands as the robot’s attitude changes.":
    "双轮平衡机器人需要在朝目标移动和避让障碍物的同时保持直立。平衡与导航共用轮端力矩输入，随着机器人姿态变化，两个目标可能产生相互竞争的控制需求。",
  "State-Dependent Objective Coordination (SDOC)":
    "状态依赖目标协调方法（SDOC）",
  "adjusts the relative importance of these objectives using the robot’s pitch angle. A unified recurrent PPO policy learns both behaviors and maps onboard observations directly to wheel torques at deployment.":
    "根据机器人俯仰角调整两个目标的相对重要性。通过统一的循环 PPO 策略学习这两种行为，部署时根据机载观测直接输出轮端力矩。",
  "Adapt the training reward to the robot’s attitude. Deploy a single policy.":
    "根据姿态协调训练奖励，以统一策略完成平衡与导航。",
  "Training to deployment": "训练与部署",
  "State-dependent reward coordination shapes learning in simulation. The trained actor uses onboard observations to control the physical robot.":
    "仿真训练中，根据机器人状态协调奖励；实物部署时，由训练得到的策略网络根据机载观测输出控制指令。",
  "A pitch-dependent balance weight": "基于俯仰角的平衡权重",
  "For pitch angle θ in radians, the coordination coefficient is":
    "俯仰角 θ 以弧度表示，协调系数定义为",
  "Balance and navigation rewards receive weights":
    "平衡奖励与导航奖励的权重分别为",
  and: "和",
  ", respectively. Safety-related penalties are added separately.":
    "，安全相关惩罚单独加入。",
  "Near upright": "接近直立状态",
  "Navigation receives greater relative weight, encouraging progress toward the goal.":
    "提高导航目标的相对权重，鼓励机器人朝目标前进。",
  "Greater attitude deviation": "姿态偏差增大",
  "Balance receives greater relative weight, prioritizing stabilization.":
    "提高平衡目标的相对权重，优先恢复稳定。",
  "Reward-level coordination": "奖励层面的目标协调",
  "As pitch magnitude increases, the balance weight rises and the navigation weight falls.":
    "俯仰角绝对值增大时，平衡权重上升，导航权重下降。",
  "Robot Platform": "机器人平台",
  "A team-designed two-wheeled balancing robot, studied in simulation and on hardware.":
    "BalanceBot 是团队自主设计的双轮平衡机器人，也是本研究的仿真与实物实验平台。",
  "From simulated layouts to physical environments": "仿真与实物实验",
  "Matched simulation and hardware trials are shown above; unseen layouts, moving obstacles and external disturbances are shown below.":
    "上排展示相同场景布局下的仿真与实物对比，下排展示新场景、移动障碍物及外部扰动下的实验。",
  "The same platform supports balance stabilization, goal-directed navigation and obstacle avoidance. The repository includes the team’s BalanceBot USD model for use in Isaac Sim.":
    "同一平台支持平衡控制、目标导航与障碍物避让。仓库包含团队制作的 BalanceBot USD 模型，可在 Isaac Sim 中使用。",
  "Six maps for training. One map at a time for evaluation. Direct transfer to BalanceBot.":
    "六种地图联合训练，单地图独立评估，直接迁移至 BalanceBot。",
  "Simulation training": "仿真训练",
  "Train a recurrent PPO policy in Isaac Sim 4.2.0 using Isaac Lab 1.2.0.":
    "在 Isaac Sim 4.2.0 与 Isaac Lab 1.2.0 中训练循环 PPO 策略。",
  "Multi-map training": "多地图训练",
  "Six randomized maps participate jointly in training; individual maps are evaluated separately.":
    "六种随机地图共同参与训练，各地图分别独立评估。",
  "Navigation & obstacle avoidance": "导航与避障",
  "Study goal-directed motion and obstacle avoidance alongside balance stabilization.":
    "研究平衡控制与目标导航、障碍物避让的协同。",
  "Hardware experiments": "实物实验",
  "Test the learned policy on the team-designed BalanceBot platform.":
    "在团队自主设计的 BalanceBot 平台上测试训练得到的策略。",
  "Zero-shot sim-to-real transfer": "零样本仿真到现实迁移",
  "Deploy the policy trained in simulation directly on the physical robot.":
    "将仿真训练得到的策略直接部署到真实机器人。",
  "Dynamic obstacles & disturbances": "动态障碍物与扰动",
  "Test unseen layouts, moving obstacles and externally applied disturbances.":
    "测试陌生布局、移动障碍物以及外部施加的扰动。",
  "Watch the experiments": "实验视频",
  "Simulation, hardware and generalization demonstrations.":
    "仿真、实物与泛化实验展示。",
  "Open the simulation and hardware video": "打开仿真与实物实验视频",
  "Simulation & hardware": "仿真与实物对比",
  "Open the generalization video": "打开泛化实验视频",
  "Generalization & dynamic obstacle avoidance": "泛化与动态避障",
  "Experimental protocols and quantitative results are available in the":
    "实验协议和定量结果见",
  paper: "论文",
  ".": "。",
  Installation: "安装",
  "Software environment": "软件环境",
  Component: "组件",
  Version: "版本",
  "Run the project on Linux with the versions used for training and evaluation.":
    "在 Linux 环境下使用以下版本进行训练和评估。",
  "Local RSL-RL": "本地 RSL-RL",
  "2.0.1 · minor modifications": "2.0.1 · 少量修改",
  "Activate a Python 3.10 environment with Isaac Sim 4.2.0 and PyTorch 2.4.0+cu121 installed. See the":
    "激活已安装 Isaac Sim 4.2.0 和 PyTorch 2.4.0+cu121 的 Python 3.10 环境。参考",
  "archived official Isaac Sim installation instructions":
    "归档的 Isaac Sim 官方安装说明",
  "; use the Isaac Sim section and keep this project’s Isaac Lab 1.2.0.":
    "，使用其中的 Isaac Sim 安装部分，本项目保持 Isaac Lab 1.2.0。",
  "Confirm the bundled BalanceBot model is downloaded, then install the local extension and supporting packages from the repository root:":
    "确认仓库中的 BalanceBot 模型已完整下载，然后在项目根目录安装本地扩展及相关依赖：",
  Copy: "复制",
  "Copy BibTeX": "复制 BibTeX",
  Copied: "已复制",
  "Copied to clipboard.": "已复制到剪贴板。",
  "Select the command text to copy it.": "请选择命令文本进行复制。",
  "Select text to copy": "请选择文本复制",
  "Full instructions:": "完整说明：",
  "Training and evaluation": "训练与评估",
  "Train jointly across six maps": "六种地图联合训练",
  "From the repository root, start 256 parallel simulation environments:":
    "在项目根目录启动 256 个并行仿真环境：",
  "Keep the simulation window enabled and omit":
    "为复现实验设置，保持仿真可视化窗口开启，不添加",
  "to reproduce the experimental setup.": "参数。",
  "Evaluate one map at a time": "单地图独立评估",
  "In an evaluation copy of": "在用于评估的",
  ", set": "副本中设置",
  ", keep one active entry in": "，在",
  "and select the map difficulty.":
    "中保留一个启用的地形配置，并选择地图难度。",
  "Provide matching checkpoints in": "在",
  "and training success-rate records in": "中准备模型权重，并在",
  ". From the repository root, run:":
    "中准备同一次训练的成功率记录。在项目根目录执行：",
  "The evaluator selects a checkpoint, restores the recurrent policy and normalization state, and runs 10 evaluation episodes. Results are written to":
    "评估脚本选择模型，恢复循环策略与归一化状态，执行 10 个评估回合，结果写入",
  Citation: "论文引用",
  "IEEE Robotics and Automation Letters · Accepted":
    "IEEE Robotics and Automation Letters · 已接收",
  "Back to top ↑": "返回顶部 ↑",
  "Close ×": "关闭 ×",
  "Main navigation": "主导航",
  "Enlarged research figure": "放大的论文图片",
  "Close enlarged figure": "关闭放大图片",
  "Enlarge the training and deployment framework": "放大训练与部署框架图",
  "Enlarge the objective coordination diagram": "放大目标协调示意图",
  "Enlarge the BalanceBot experiments": "放大 BalanceBot 实验图",
  "SDOC framework connecting simulation, state-dependent reward fusion, recurrent policy training and onboard deployment.":
    "SDOC 框架：仿真环境、状态依赖奖励融合、循环策略训练与机载部署。",
  "Pitch magnitude determines complementary balance and navigation reward weights before the reinforcement learning update.":
    "俯仰角绝对值决定互补的平衡与导航奖励权重，并用于强化学习更新。",
  "BalanceBot trajectories in paired simulation and real-world layouts, followed by trials with unseen layouts, moving obstacles and external disturbances.":
    "BalanceBot 在匹配的仿真与真实布局中的轨迹，以及陌生布局、移动障碍物和外部扰动实验。",
  "Beta of s equals clip of absolute theta divided by pi over two, between zero and one":
    "β(s) 等于俯仰角绝对值除以 π/2，并截断到 0 至 1 之间",
  "Simulation and hardware experiments": "仿真与实物实验",
  "Generalization and dynamic obstacle avoidance": "泛化与动态避障",
};

let language = "en";
const translate = (text) =>
  language === "zh-CN" ? (chinese[text] ?? text) : text;
// Translate text nodes in place: links, formulas and playing videos stay intact.
const textEntries = [];
const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
while (walker.nextNode()) {
  const node = walker.currentNode;
  if (
    node.parentElement.closest(
      "script, svg, code, [translate='no'], [data-copy], #copy-status, .language-switch",
    )
  )
    continue;
  const key = node.textContent.trim().replace(/\s+/g, " ");
  if (Object.hasOwn(chinese, key))
    textEntries.push({ node, original: node.textContent, key });
}
const attributeEntries = [];
for (const element of document.querySelectorAll("[aria-label], img[alt]")) {
  for (const attribute of ["aria-label", "alt"]) {
    const original = element.getAttribute(attribute);
    if (original && Object.hasOwn(chinese, original))
      attributeEntries.push({ element, attribute, original });
  }
}
const copyLabel = (button) =>
  translate(button.dataset.copy === "bibtex" ? "Copy BibTeX" : "Copy");
function setLanguage(next) {
  language = next === "zh-CN" ? next : "en";
  document.documentElement.lang = language;
  document.title =
    language === "zh-CN"
      ? "SDOC · 平衡与导航 · IEEE RA-L"
      : "SDOC · Balance and Navigation · IEEE RA-L";
  for (const { node, original, key } of textEntries)
    node.textContent = language === "en" ? original : ` ${chinese[key]} `;
  for (const { element, attribute, original } of attributeEntries)
    element.setAttribute(attribute, translate(original));
  for (const button of document.querySelectorAll("[data-language]"))
    button.setAttribute(
      "aria-pressed",
      String(button.dataset.language === language),
    );
  for (const button of document.querySelectorAll("[data-copy]"))
    button.textContent = copyLabel(button);
  try {
    localStorage.setItem("sdoc-language", language);
  } catch {
    /* Storage can be disabled. */
  }
}
const languageSwitch = document.querySelector(".language-switch");
languageSwitch.hidden = false;
for (const button of languageSwitch.querySelectorAll("button"))
  button.addEventListener("click", () => setLanguage(button.dataset.language));
let savedLanguage;
try {
  savedLanguage = localStorage.getItem("sdoc-language");
} catch {
  /* Default to English. */
}
setLanguage(savedLanguage);

// Copy commands without requiring a build step or third-party scripts.
const status = document.getElementById("copy-status");
for (const button of document.querySelectorAll("[data-copy]")) {
  if (!navigator.clipboard || !window.isSecureContext) continue;
  button.hidden = false;
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(
        document.getElementById(button.dataset.copy).textContent,
      );
      button.textContent = translate("Copied");
      status.textContent = translate("Copied to clipboard.");
    } catch {
      status.textContent = translate("Select the command text to copy it.");
      button.textContent = translate("Select text to copy");
    }
    window.setTimeout(() => {
      button.textContent = copyLabel(button);
    }, 1800);
  });
}

// Figures remain ordinary image links when JavaScript is unavailable.
const dialog = document.querySelector(".image-dialog");
if (dialog && typeof dialog.showModal === "function") {
  const enlargedImage = dialog.querySelector("img");
  for (const link of document.querySelectorAll(".zoom-image")) {
    link.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey)
        return;
      event.preventDefault();
      enlargedImage.src = link.href;
      enlargedImage.alt = link.querySelector("img").alt;
      dialog.showModal();
    });
  }
  dialog
    .querySelector("button")
    .addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  });
}

// A restrained location indicator in the sticky navigation.
if ("IntersectionObserver" in window) {
  const links = [...document.querySelectorAll(".nav-links a")];
  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        for (const link of links) {
          if (link.hash === `#${entry.target.id}`)
            link.setAttribute("aria-current", "location");
          else link.removeAttribute("aria-current");
        }
      }
    },
    { rootMargin: "-18% 0px -55% 0px", threshold: 0 },
  );
  for (const link of links) observer.observe(document.querySelector(link.hash));
}
