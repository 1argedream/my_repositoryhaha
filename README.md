# 点球仿真包 v1 —— 说哪打哪：定位球机器人

一个可运行的最小验证：**标准球门 + 3×3 九宫格 + 点球点上的足球 + 带三自由度踢腿的机器人**，
程序解算弹道、机器人走过去踢球，球飞向指定格子，过线瞬间判定命中。

对应大创申报书「（5）技术路线」里"给一个坐标 → 解出球参数 → 腿把球打出去"这条最小链路，
是提交材料之外的实物证据，也是后面接强化学习残差的基线。

## 一、怎么跑

三种方式，任选：

**1. 双击 `run_sim.bat`**，按提示选：
- `1` 跑完九宫格，出命中表
- `2` 开 3D 窗口（**推荐**，能看到完整踢球过程）
- `3` 重新录制 mp4
- `4` 导出 xml 给 mujoco.viewer 打开

**2. 命令行**（在 Windows 里任意目录）：

```bat
D:\python\python.exe penalty_kick_sim.py --viewer --grid 9
```

**3. 直接看 `演示_踢9号格.mp4`**，不需要任何环境。

## 二、3D 窗口里的操作

| 按键 | 作用 |
|---|---|
| `1` ~ `9` | 立刻切到该格，机器人重新走位踢球 |
| `空格` | 重踢当前格 |
| `L` | 显示 geom 名字（`grid_1` … `grid_9`），用来核对格子编号 |
| 关窗口 | 退出程序 |

当前目标格会高亮（透明度 0.5），其余八格压到 0.08；左上角文字显示 `TARGET GRID n`。
每轮踢完停 1.2 秒自动重播，不会一闪而过。

## 三、命令行参数

```bat
python penalty_kick_sim.py                       :: 默认：踢 9 号格，打印报告
python penalty_kick_sim.py --grid 3              :: 踢 3 号格
python penalty_kick_sim.py --sweep               :: 1-9 全跑，出命中表
python penalty_kick_sim.py --sweep --noise 0.03  :: 加 3% 击球速度扰动
python penalty_kick_sim.py --viewer              :: 3D 窗口（可按键切格）
python penalty_kick_sim.py --record out.mp4      :: 离屏录视频，不需要显卡窗口
python penalty_kick_sim.py --export-xml f.xml --kick 9   :: 导出 MJCF
```

## 四、结果（实测）

- `--sweep`：**9/9 命中**，过线点与目标点偏差 ≤ 1 cm
- `--sweep --noise 0.03`：**8/9**，第 8 格落到 5 格（z 偏低 0.43 m）
  —— 说明开环解算不够，闭环残差修正是必要的，这正是申报书里强化学习残差要补的部分

## 五、改参数

只改文件顶部「一、可调参数」那一段，下面全是从参数推出来的：

| 参数 | 含义 |
|---|---|
| `GOAL_W` `GOAL_H` `POST_R` | 球门宽、高、门柱半径（默认 7.32 × 2.44 m，柱径 0.12 m） |
| `PENALTY_SPOT_X` | 点球点到门线距离（默认 11 m） |
| `BALL_R` `BALL_M` | 球半径、质量（0.11 m / 0.43 kg） |
| `CELL_W` `CELL_H` | 单格尺寸（2.44 × 0.813 m，由球门均分） |
| `TARGET_GRID` | 默认目标格 |
| `T_FLIGHT` | 规划飞行时间（默认 0.95 s） |
| `AERO_DRAG` `DRAG_K` | 是否加空气阻力、阻力系数 |
| `HIP_*` `KNEE_*` | 后摆／前摆的髋膝角度 |

## 六、这套东西的边界（写清楚，别当成真机精度）

1. **球速是直接写给球的**，不是用脚真的踹出来。真机靠接触把球踢到 14 m/s，接触参数一抖落点就飘几十厘米。
2. **空气阻力是自己加的**（每步 `qfrc_applied`）。MuJoCo 默认没有阻力，不加的话同一条轨迹会高 0.5 m，第 9 格直接砸横梁。
3. **底盘是速度钳制**（运动学），没有轮地摩擦模型；腿是 PD 位置伺服，不是阻抗控制。
4. 所以这套只证明"几何与弹道是对的、机构能落脚到位"，**不能当作真机 0.3 m 精度的证据**。

## 七、目录

```
点球仿真包_v1/
├─ penalty_kick_sim.py      主脚本（单文件，~800 行，无外部依赖除 mujoco/numpy/opencv）
├─ run_sim.bat              双击菜单
├─ penalty_field.xml        MJCF 场景，可用 mujoco.viewer 打开（静态，球不会自己动）
├─ 演示_踢9号格.mp4          8 秒演示，双击即看
├─ 截图/                    三张静帧：踢球瞬间、九宫格正视、球进 9 号格
└─ README.md                本文件
```

## 八、环境

- Python 3.14（`D:\python\python.exe`），`mujoco 3.13.0`、`numpy`、`opencv-python`（仅录制视频时用）
- 只跑仿真不需要显卡；`--viewer` 需要 OpenGL，远程桌面（ToDesk）占用 GL 上下文时可能报 `GLFW error`
