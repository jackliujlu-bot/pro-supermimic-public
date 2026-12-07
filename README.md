# RPO SuperMimic：跳舞 + 摔倒自动起身 + 后空翻 + 走路切换

RoboParty RPO（ROBOTO Origin，23 自由度，固定头 ≤ 5 kg，无灵巧手）上的全身运控：

* **跳舞**：SuperMimic 跟踪策略（一个网络，参考动作作为输入），3 支舞。
* **起身**：开机躺着或跳舞中摔倒 → 等身体静止 → 按 IMU 判断仰卧 / 俯卧 → 慢慢插值到对应起身动作的第一帧 → 跟踪人类起身动作站起来（不翻身）。
* **后空翻**：单独的翻跟头策略 + 站 → 过渡 → 后空翻 → 过渡 → 站 的参考片段。
* **走路 ↔ 跳舞切换**：盲走策略（[rpo-blind-locomotion](https://github.com/jackliujlu-bot/rpo-blind-locomotion) 第 8498 次迭代）与 SuperMimic 之间平滑交接，切换时 PD 增益不变、不泄力。

## 目录

| 路径 | 内容 |
|---|---|
| [`deploy_rpo/`](deploy_rpo/) | **真机部署**：控制循环 + 安全层（`run_rpo.py`）、状态机（`unified.py`、`walk.py`）、策略 ONNX、动作片段、启动脚本、手柄 / 键盘。**上机先读 [deploy_rpo/README.md](deploy_rpo/README.md)** |
| [`REPORT.md`](REPORT.md) | 训练和验收报告（sim2sim 结果、方案取舍、复现命令） |
| `rpolab/` | 训练任务代码（mjlab / MuJoCo-Warp + rsl_rl）：RPO 机器人模型、SuperMimic 跟踪、PPO 起身 |
| `tools/` | 数据（重定向、打包）、训练流水线、导出、验收、渲染脚本 |

不在仓库里（太大，可重新生成）：重定向动作数据集（`data/`，约 31 GB）、训练 checkpoint 和日志（`runs/`）、代码快照。

## 公开版说明

这是**只含代码和说明**的公开版本，以下内容没有放进来：

| 不包含 | 怎么获得 |
|---|---|
| 机器人模型 `rpolab/assets/*.xml` 和 `meshes/` | 从 RoboParty 官方 `rpo_description` 获取，再用 `tools/build_rpo_xml.py <rpo_description>/mjcf/rpo.xml rpolab/assets/rpo_sm.xml` 生成 |
| 参考动作 `deploy_rpo/motions/*.npz` | 来自 BONES-SEED / LAFAN1 等动作数据集，按各自许可自行下载，用 `tools/retarget_g1_to_rpo.py`、`tools/pack_rpo.py`、`tools/clip_from_pack.py` 重定向和截取 |
| 训练好的策略 `deploy_rpo/policies/*.onnx` | 按 [REPORT.md](REPORT.md) 的复现命令训练并导出 |
| 验收结果和视频 `reports/` | 按 REPORT.md 的验收命令重新生成 |

训练脚本里的路径用环境变量配置：`RPO_WS`（本项目工作区，默认 `~/supermimic_rpo`）、`SM_ROOT`（包含 `supermimic/` 及其 `.venv` 的目录）、`SEED_ROOT`（BONES-SEED 数据目录）。

## 手柄（Xbox 布局，RPO 自带手柄或手机 App）

| 键 | 作用 |
|---|---|
| A | 接管 / 起身 |
| Y | 走路 ↔ 站立/跳舞 |
| 右摇杆 | 走路：前后 / 横移 |
| 左摇杆左右 或 LT/RT | 走路：转向 |
| 十字键 上 / 右 / 下 | 跳舞 1 / 2 / 3（走路时按：自动停下再跳） |
| B | 停止跳舞 |
| LB + RB | 后空翻（只在站立模式） |
| **X** | **急停（阻尼）** |

## 状态（2026-12-05）

* 真机：开机仰卧 → 插值 → 起身 → 跳舞（hip-hop）→ 急停，已成功一次（2026-12-04）。
* 走路切换：sim2sim 通过，**真机未测**。
* 2026-12-05 上机时左腿 can0 上 id 3–6 电机掉线，断电重启后仍不响应，需要检查左腿走线；已加关节读数越界时拒绝接管的保护。
