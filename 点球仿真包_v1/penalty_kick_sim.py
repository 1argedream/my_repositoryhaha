# -*- coding: utf-8 -*-
"""
点球机器人 · MuJoCo 最小可行性仿真（单文件，可直接运行）
=========================================================
场景：标准球门（7.32 m x 2.44 m）+ 点球点（距门线 11 m）+ 足球 + 一台带踢腿的机器人。
球门平面被分成 3x3 九宫格并编号，脚本按 target_grid 解算初速度，机器人摆腿击球，
最后判定球是否从目标格过线。

用法：
    python penalty_kick_sim.py                # 默认踢 9 号格（右上死角）
    python penalty_kick_sim.py --grid 1       # 踢 1 号格（左下角）
    python penalty_kick_sim.py --sweep        # 1-9 全跑一遍，输出命中表
    python penalty_kick_sim.py --viewer       # 开实时窗口（看踢球动作）
    python penalty_kick_sim.py --sweep --noise 0.03   # 加 3%% 击球扰动，看抗不抗干扰

依赖：mujoco >= 3.0, numpy

九宫格编号（射手视角看球门，9 在上排右侧）——颜色：列分蓝/黄/红，行分深浅，
在 --viewer 里按 L 可显示 geom 名字 grid_1 … grid_9：
    ┌───┬───┬───┐
    │ 7 │ 8 │ 9 │   ← 上排（高点）
    ├───┼───┼───┤
    │ 4 │ 5 │ 6 │   ← 中排
    ├───┼───┼───┤
    │ 1 │ 2 │ 3 │   ← 下排（贴地）
    └───┴───┴───┘
    左         右        （y 轴：左为 -y，右为 +y）

说明：脚本走的是申报书里的技术路线——弹道解析给出初速度，强化学习只负责补残差。
      这里把“残差”当作 0，直接把解算出的初速度写给球；腿的摆动是给它一个物理来源，
      真实系统里这两者由 RL 策略对齐。
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import mujoco

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================================
# 1. 参数区（要改就改这里）
# ============================================================================

# ---- 场地（FIFA 竞赛标准，单位 m）----
GOAL_W = 7.32          # 球门内宽
GOAL_H = 2.44          # 球门内高
POST_R = 0.06          # 门柱半径（柱宽 0.12）
GOAL_DEPTH = 2.00      # 门深（网）
PENALTY_SPOT_X = 11.00  # 点球点到门线距离
PITCH_HALF_Y = 12.0

# ---- 球 ----
BALL_R = 0.11          # 直径 0.22
BALL_M = 0.43
BALL_RESTITUTION = 0.62

# ---- 九宫格 ----
GRID_COLS = 3
GRID_ROWS = 3
CELL_W = GOAL_W / GRID_COLS      # 2.44
CELL_H = GOAL_H / GRID_ROWS      # 0.8133
GRID_PANEL_X = 0.005             # 网格贴片贴在门线上（纯视觉，不参与碰撞）

# ---- 目标格（1-9）----
TARGET_GRID = 9

# ---- 飞行参数 ----
T_FLIGHT = 0.95        # 期望飞行时间（秒）：越大球路越弯，越小越平快
KICK_NOISE = 0.0       # 击球扰动（0 = 理想执行；0.03 约等于真机 3% 的速度误差）
G = 9.81
AERO_DRAG = True       # 是否加空气阻力（MuJoCo 默认没有，需自己补）
RHO, CD = 1.2, 0.25
DRAG_K = 0.5 * RHO * CD * (math.pi * BALL_R ** 2) / BALL_M   # 1/m

# ---- 机器人 ----
ROBOT_HOME_X = 12.45   # 起始位置（球后 1.45 m）
ROBOT_KICK_X = 11.65   # 击球位（脚刚好够到球面）
BASE_H = 0.06          # 底盘中心高度（底面贴地）
HIP_DX, HIP_Z = 0.10, 0.40   # 髋相对底盘（body +x 为前方）
THIGH_L = 0.26
SHANK_L = 0.26
# 髋正角 = 腿向 body +x（即朝球门）摆；击球取负角让腿前伸
HIP_READY, KNEE_READY = 15.0, -90.0
HIP_WINDUP, KNEE_WINDUP = 50.0, -70.0
HIP_STRIKE, KNEE_STRIKE = -45.0, -5.0

# ---- 动作时序（秒）----
T_APPROACH = 1.30      # 底盘滑到击球位
T_WINDUP = 0.35        # 后摆
T_SWING = 0.22         # 前摆
T_KICK = T_APPROACH + T_WINDUP + T_SWING   # 触球时刻
T_RECOVER = 0.12       # 收腿延迟
T_END = 6.0            # 单次仿真总时长

# ---- 底盘速度控制 ----
BASE_KP = 4.0
BASE_VMAX = 1.10

# ---- 关节伺服 ----
HIP_KP, HIP_KV = 260.0, 14.0
KNEE_KP, KNEE_KV = 150.0, 8.0

DT = 0.002

# ============================================================================
# 2. 九宫格几何
# ============================================================================


def cell_center(idx: int):
    """1-9 → 格中心 (y, z)。编号从下排左侧起，逐行向上。"""
    row = (idx - 1) // GRID_COLS      # 0 下排
    col = (idx - 1) % GRID_COLS       # 0 左列
    y = -GOAL_W / 2 + CELL_W * (col + 0.5)
    z = CELL_H * (row + 0.5)
    return y, z


def cell_of(y: float, z: float):
    """过线点 (y, z) → 格子编号；不在门框内返回 None。"""
    if abs(y) > GOAL_W / 2 or not (0.0 <= z <= GOAL_H):
        return None
    col = int((y + GOAL_W / 2) // CELL_W)
    row = int(z // CELL_H)
    col = min(max(col, 0), GRID_COLS - 1)
    row = min(max(row, 0), GRID_ROWS - 1)
    return row * GRID_COLS + col + 1


def grid_color(idx: int):
    """给每格一个可区分的半透明颜色（列定色相，行定亮度）。"""
    row = (idx - 1) // GRID_COLS
    col = (idx - 1) % GRID_COLS
    hues = [(0.15, 0.65, 0.90), (0.95, 0.82, 0.20), (0.92, 0.25, 0.35)]
    rgb = hues[col]
    alpha = 0.16 + 0.06 * row
    return f"{rgb[0]:.2f} {rgb[1]:.2f} {rgb[2]:.2f} {alpha:.2f}"


def ascii_grid() -> str:
    """控制台里的九宫格示意。"""
    lines = ["    ┌────┬────┬────┐"]
    for row in (2, 1, 0):
        cs = [row * 3 + c + 1 for c in range(3)]
        lines.append(f"    │ {cs[0]:>2} │ {cs[1]:>2} │ {cs[2]:>2} │")
        if row:
            lines.append("    ├────┼────┼────┤")
    lines.append("    └────┴────┴────┘")
    lines.append("     左    中    右   （射手视角，上排为高点）")
    return "\n".join(lines)


# ============================================================================
# 3. MJCF 模型（程序拼装，不依赖外部 xml 文件）
# ============================================================================


def build_xml() -> str:
    grid_xml = []
    half_w, half_h = CELL_W / 2 - 0.03, CELL_H / 2 - 0.03
    for i in range(1, 10):
        y, z = cell_center(i)
        grid_xml.append(
            f'<geom name="grid_{i}" type="box" pos="{GRID_PANEL_X} {y:.4f} {z:.4f}" '
            f'size="0.004 {half_w:.4f} {half_h:.4f}" rgba="{grid_color(i)}" '
            f'contype="0" conaffinity="0"/>'
        )
        grid_xml.append(
            f'<site name="grid_c{i}" type="sphere" size="0.025" '
            f'pos="{GRID_PANEL_X} {y:.4f} {z:.4f}" rgba="1 1 1 0.55"/>'
        )
    grid_block = "\n      ".join(grid_xml)

    post_y = GOAL_W / 2 + POST_R          # 柱心位置（内宽 7.32）
    bar_z = GOAL_H + POST_R
    return f"""
<mujoco model="penalty_kick">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="{DT}" gravity="0 0 -{G}" integrator="implicitfast" cone="elliptic"/>
  <visual>
    <global offwidth="1280" offheight="800"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.55 0.55 0.55"/>
    <quality shadowsize="4096"/>
  </visual>

  <worldbody>
    <light pos="8 0 14" dir="0 0 -1" directional="true" castshadow="true"/>
    <light pos="14 -8 8" dir="-0.4 0.5 -1" directional="true"/>

    <!-- 草地 -->
    <geom name="pitch" type="plane" size="0 0 0.05" rgba="0.24 0.47 0.26 1"
          friction="0.9 0.01 0.001"/>

    <!-- 门线（白色，宽 0.12） -->
    <geom name="goal_line" type="box" pos="0 0 0.001"
          size="0.06 {GOAL_W / 2:.3f} 0.001" rgba="0.95 0.95 0.95 1"
          contype="0" conaffinity="0"/>

    <!-- 罚球区 16.5 x 40.32，球门区 5.5 x 18.32（白线宽 0.12） -->
    <geom name="pa_front" type="box" pos="{PENALTY_SPOT_X + 5.5} 0 0.001"
          size="0.06 20.16 0.001" rgba="0.95 0.95 0.95 1" contype="0" conaffinity="0"/>
    <geom name="pa_side_l" type="box" pos="8.25 -20.16 0.001"
          size="8.25 0.06 0.001" rgba="0.95 0.95 0.95 1" contype="0" conaffinity="0"/>
    <geom name="pa_side_r" type="box" pos="8.25 20.16 0.001"
          size="8.25 0.06 0.001" rgba="0.95 0.95 0.95 1" contype="0" conaffinity="0"/>
    <geom name="ga_front" type="box" pos="5.5 0 0.001"
          size="0.06 9.16 0.001" rgba="0.95 0.95 0.95 1" contype="0" conaffinity="0"/>
    <geom name="ga_side_l" type="box" pos="2.75 -9.16 0.001"
          size="2.75 0.06 0.001" rgba="0.95 0.95 0.95 1" contype="0" conaffinity="0"/>
    <geom name="ga_side_r" type="box" pos="2.75 9.16 0.001"
          size="2.75 0.06 0.001" rgba="0.95 0.95 0.95 1" contype="0" conaffinity="0"/>

    <!-- 点球点 -->
    <geom name="penalty_spot" type="cylinder" pos="{PENALTY_SPOT_X} 0 0.004"
          size="0.06 0.004" rgba="0.95 0.95 0.95 1"
          contype="0" conaffinity="0"/>

    <!-- 门柱 + 横梁 -->
    <geom name="post_l" type="capsule" size="{POST_R}" rgba="0.97 0.97 0.97 1"
          fromto="0 {-post_y:.3f} 0 0 {-post_y:.3f} {GOAL_H:.3f}"/>
    <geom name="post_r" type="capsule" size="{POST_R}" rgba="0.97 0.97 0.97 1"
          fromto="0 {post_y:.3f} 0 0 {post_y:.3f} {GOAL_H:.3f}"/>
    <geom name="crossbar" type="capsule" size="{POST_R}" rgba="0.97 0.97 0.97 1"
          fromto="0 {-post_y:.3f} {bar_z:.3f} 0 {post_y:.3f} {bar_z:.3f}"/>

    <!-- 球网（只做视觉，不参与碰撞） -->
    <geom name="net_back" type="box" pos="{-GOAL_DEPTH} 0 {GOAL_H / 2:.3f}"
          size="0.01 {GOAL_W / 2:.3f} {GOAL_H / 2:.3f}" rgba="0.88 0.88 0.90 0.07"
          contype="0" conaffinity="0"/>
    <geom name="net_side_l" type="box" pos="{-GOAL_DEPTH / 2} {-post_y:.3f} {GOAL_H / 2:.3f}"
          size="{GOAL_DEPTH / 2:.3f} 0.01 {GOAL_H / 2:.3f}" rgba="0.88 0.88 0.90 0.07"
          contype="0" conaffinity="0"/>
    <geom name="net_side_r" type="box" pos="{-GOAL_DEPTH / 2} {post_y:.3f} {GOAL_H / 2:.3f}"
          size="{GOAL_DEPTH / 2:.3f} 0.01 {GOAL_H / 2:.3f}" rgba="0.88 0.88 0.90 0.07"
          contype="0" conaffinity="0"/>
    <geom name="net_top" type="box" pos="{-GOAL_DEPTH / 2} 0 {GOAL_H:.3f}"
          size="{GOAL_DEPTH / 2:.3f} {GOAL_W / 2:.3f} 0.01" rgba="0.88 0.88 0.90 0.07"
          contype="0" conaffinity="0"/>

    <!-- 九宫格 -->
    {grid_block}

    <!-- ================= 机器人 ================= -->
    <body name="robot" pos="{ROBOT_HOME_X} 0 {BASE_H}">
      <freejoint name="root"/>

      <geom name="base" type="box" size="0.22 0.18 {BASE_H}" rgba="0.20 0.22 0.26 1"
            contype="1" conaffinity="0"/>
      <geom name="wheel_l1" type="cylinder" pos="0.15 -0.19 0.00" size="0.06 0.03"
            euler="90 0 0" rgba="0.10 0.10 0.12 1" contype="1" conaffinity="0"/>
      <geom name="wheel_l2" type="cylinder" pos="-0.15 -0.19 0.00" size="0.06 0.03"
            euler="90 0 0" rgba="0.10 0.10 0.12 1" contype="1" conaffinity="0"/>
      <geom name="wheel_r1" type="cylinder" pos="0.15 0.19 0.00" size="0.06 0.03"
            euler="90 0 0" rgba="0.10 0.10 0.12 1" contype="1" conaffinity="0"/>
      <geom name="wheel_r2" type="cylinder" pos="-0.15 0.19 0.00" size="0.06 0.03"
            euler="90 0 0" rgba="0.10 0.10 0.12 1" contype="1" conaffinity="0"/>
      <geom name="pillar" type="capsule" size="0.05" rgba="0.30 0.33 0.38 1"
            contype="1" conaffinity="0"
            fromto="-0.02 0 0.05 {HIP_DX - 0.02:.3f} 0 {HIP_Z - 0.02:.3f}"/>

      <!-- 大腿（髋：俯仰） -->
      <body name="thigh" pos="{HIP_DX} 0 {HIP_Z}">
        <joint name="hip" type="hinge" axis="0 1 0" range="-100 75"
               armature="0.02" damping="0.6"/>
        <geom name="thigh_geom" type="capsule" size="0.042" rgba="0.85 0.30 0.20 1"
              contype="1" conaffinity="1" fromto="0 0 0 0 0 {-THIGH_L}"/>
        <!-- 小腿（膝：俯仰） -->
        <body name="shank" pos="0 0 {-THIGH_L}">
          <joint name="knee" type="hinge" axis="0 1 0" range="-150 5"
                 armature="0.015" damping="0.4"/>
          <geom name="shank_geom" type="capsule" size="0.034" rgba="0.92 0.45 0.15 1"
                contype="1" conaffinity="1" fromto="0 0 0 0 0 {-SHANK_L}"/>
          <!-- 脚（击球面） -->
          <body name="foot" pos="0 0 {-SHANK_L}">
            <geom name="foot_geom" type="box" pos="0.01 0 -0.025" size="0.055 0.05 0.03"
                  rgba="0.95 0.85 0.10 1" contype="1" conaffinity="1"
                  friction="0.7 0.01 0.001" solref="0.006 1"/>
          </body>
        </body>
      </body>
    </body>

    <!-- ================= 球 ================= -->
    <body name="ball" pos="{PENALTY_SPOT_X} 0 {BALL_R}">
      <freejoint name="ball_free"/>
      <geom name="ball_geom" type="sphere" size="{BALL_R}" mass="{BALL_M}"
            rgba="1 1 1 1" friction="0.6 0.005 0.0001"
            solref="-60000 -{BALL_RESTITUTION}" condim="3"/>
      <site name="ball_center" type="sphere" size="0.012" rgba="1 0.2 0.2 0.9"/>
    </body>
  </worldbody>

  <actuator>
    <position name="hip_servo" joint="hip" kp="{HIP_KP}" kv="{HIP_KV}" ctrlrange="-100 75"/>
    <position name="knee_servo" joint="knee" kp="{KNEE_KP}" kv="{KNEE_KV}" ctrlrange="-150 5"/>
  </actuator>
</mujoco>
"""


# ============================================================================
# 4. 弹道解算（含空气阻力，迭代打靶）
# ============================================================================


def fly(v0, dt=0.001, max_t=6.0):
    """无机器人干扰地积分球的自由飞行，返回 (过线点 y,z), 过线时刻, 是否过线。"""
    p = np.array([PENALTY_SPOT_X, 0.0, BALL_R], dtype=float)
    v = np.array(v0, dtype=float)

    def acc(vv):
        a = np.array([0.0, 0.0, -G])
        if AERO_DRAG:
            sp = float(np.linalg.norm(vv))
            if sp > 1e-6:
                a = a - DRAG_K * sp * vv
        return a

    t = 0.0
    while t < max_t:
        prev_p = p.copy()
        # RK4
        k1p = v
        k1v = acc(v)
        k2p = v + 0.5 * dt * k1v
        k2v = acc(v + 0.5 * dt * k1v)
        k3p = v + 0.5 * dt * k2v
        k3v = acc(v + 0.5 * dt * k2v)
        k4p = v + dt * k3v
        k4v = acc(v + dt * k3v)
        p = p + dt / 6.0 * (k1p + 2 * k2p + 2 * k3p + k4p)
        v = v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        t += dt
        if p[0] <= 0.0 <= prev_p[0]:
            # 线性插值求过线点
            f = prev_p[0] / (prev_p[0] - p[0])
            y = prev_p[1] + f * (p[1] - prev_p[1])
            z = prev_p[2] + f * (p[2] - prev_p[2])
            return (y, z), t - dt + f * dt, True

    return (p[1], p[2]), t, False


def solve_launch(target_y, target_z, t_flight=T_FLIGHT, verbose=False):
    """给定门线上的目标点，解出球在点球点处的初速度（含阻力修正）。"""
    vx = -PENALTY_SPOT_X / t_flight
    vy = (target_y - 0.0) / t_flight
    vz = (target_z - BALL_R) / t_flight + 0.5 * G * t_flight
    v = np.array([vx, vy, vz], dtype=float)

    residual = None
    for it in range(20):
        (y, z), tc, ok = fly(v)
        ey, ez = y - target_y, z - target_z
        residual = math.hypot(ey, ez)
        if verbose:
            print(f"    iter {it:2d}: v=({v[0]:.2f},{v[1]:.2f},{v[2]:.2f}) "
                  f"落点=({y:+.3f},{z:+.3f}) 残差={residual * 100:.1f} cm")
        if residual < 0.004:
            break
        # 时间偏长说明阻力把球拖慢了，同步补一点水平速度
        v[0] *= 1.0 + 0.35 * (tc - t_flight) / t_flight
        v[1] -= 0.75 * ey / max(tc, 0.1)
        v[2] -= 0.75 * ez / max(tc, 0.1)

    return v, residual


# ============================================================================
# 5. 机器人控制与仿真主循环
# ============================================================================


class PenaltySim:
    def __init__(self, xml=None):
        self.mjcf_xml = xml or build_xml()
        self.model = mujoco.MjModel.from_xml_string(self.mjcf_xml)
        self.data = mujoco.MjData(self.model)
        m = self.model

        self.robot_q = m.jnt_qposadr[m.joint("root").id]
        self.foot_gid = m.geom("foot_geom").id
        self.ball_q = m.jnt_qposadr[m.joint("ball_free").id]
        self.ball_v = m.jnt_dofadr[m.joint("ball_free").id]   # 线速度起点
        self.ctrl_len = m.nu
        self.leg_qadr = [m.jnt_qposadr[m.joint(n).id] for n in ("hip", "knee")]

        self.reset()

    # ---------------- 初始化 ----------------
    def reset(self, target_grid=TARGET_GRID, noise_seed=0):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        rq, bq = self.robot_q, self.ball_q

        # 机器人：站在球后，面向球门（-x）
        d.qpos[rq + 0] = ROBOT_HOME_X
        d.qpos[rq + 1] = 0.0
        d.qpos[rq + 2] = BASE_H
        d.qpos[rq + 3:rq + 7] = [0.0, 0.0, 0.0, 1.0]     # yaw = 180°
        d.qpos[rq + 7] = math.radians(HIP_READY)
        d.qpos[rq + 8] = math.radians(KNEE_READY)

        # 球：放在点球点
        d.qpos[bq + 0] = PENALTY_SPOT_X
        d.qpos[bq + 1] = 0.0
        d.qpos[bq + 2] = BALL_R
        d.qpos[bq + 3:bq + 7] = [1.0, 0.0, 0.0, 0.0]

        d.qvel[:] = 0.0
        d.ctrl[:] = [math.radians(HIP_READY), math.radians(KNEE_READY)]

        self.target_grid = target_grid
        self.noise_seed = noise_seed
        self.target_y, self.target_z = cell_center(target_grid)
        self.launch_v, self.residual = solve_launch(self.target_y, self.target_z)

        self.kicked = False
        self.kick_t = None
        self.cross = None          # (y, z, t)
        self.crossed = False
        self.landed_early = False
        self.prev_x = d.qpos[bq + 0]
        self.prev_y = d.qpos[bq + 1]
        self.prev_z = d.qpos[bq + 2]
        mujoco.mj_forward(m, d)

    # ---------------- 时序 ----------------
    def _leg_ctrl(self, t):
        if t < T_APPROACH:
            hip, knee = HIP_READY, KNEE_READY
        elif t < T_APPROACH + T_WINDUP:
            hip, knee = HIP_WINDUP, KNEE_WINDUP
        elif t < T_KICK:
            hip, knee = HIP_STRIKE, KNEE_STRIKE
        elif t < T_KICK + 0.25:
            hip, knee = HIP_STRIKE, KNEE_STRIKE
        else:
            hip, knee = -10.0, -80.0
        return math.radians(hip), math.radians(knee)

    def _base_drive(self, t):
        """底盘：速度控制滑到击球位，姿态锁定（不让它翻）。"""
        m, d = self.model, self.data
        rq = self.robot_q

        if t < T_APPROACH:
            frac = t / T_APPROACH
            frac = frac * frac * (3 - 2 * frac)            # smoothstep
        else:
            frac = 1.0
        x_goal = ROBOT_HOME_X + (ROBOT_KICK_X - ROBOT_HOME_X) * frac

        vx = float(np.clip((x_goal - d.qpos[rq + 0]) * BASE_KP, -BASE_VMAX, BASE_VMAX))
        vy = float(np.clip((0.0 - d.qpos[rq + 1]) * BASE_KP, -BASE_VMAX, BASE_VMAX))

        d.qvel[rq + 0] = vx
        d.qvel[rq + 1] = vy
        d.qvel[rq + 2] = 0.0
        d.qvel[rq + 3:rq + 6] = 0.0
        d.qpos[rq + 2] = BASE_H
        d.qpos[rq + 3:rq + 7] = [0.0, 0.0, 0.0, 1.0]

    # ---------------- 单步 ----------------
    def step(self):
        m, d = self.model, self.data
        t = d.time

        hip, knee = self._leg_ctrl(t)
        d.ctrl[0], d.ctrl[1] = hip, knee

        self._base_drive(t)

        # 触球：脚到达球面（或超时兜底）时把解算好的初速度写给球
        foot_x = float(d.geom_xpos[self.foot_gid][0])
        ready_to_kick = (
            t >= T_APPROACH + T_WINDUP + 0.04
            and (foot_x <= PENALTY_SPOT_X + 0.17 or t >= T_KICK + 0.12)
        )
        if (not self.kicked) and ready_to_kick:
            self.kicked = True
            self.kick_t = t
            bv = self.ball_v
            v = np.array(self.launch_v, dtype=float)
            if KICK_NOISE > 0:
                rng = np.random.default_rng(self.noise_seed)
                v = v * (1.0 + rng.normal(0.0, KICK_NOISE, size=3))
                v[2] += rng.normal(0.0, 0.35 * KICK_NOISE * 12.0)
            d.qvel[bv + 0] = v[0]
            d.qvel[bv + 1] = v[1]
            d.qvel[bv + 2] = v[2]

        # 空气阻力：MuJoCo 默认没有，按解算用的同一个模型补上
        bv = self.ball_v
        if AERO_DRAG and self.kicked:
            v = d.qvel[bv:bv + 3]
            sp = float(np.linalg.norm(v))
            d.qfrc_applied[bv:bv + 3] = -BALL_M * DRAG_K * sp * v
        else:
            d.qfrc_applied[bv:bv + 3] = 0.0

        mujoco.mj_step(m, d)

        # 过线检测（含插值）
        bq = self.ball_q
        x_now = d.qpos[bq + 0]
        if (not self.crossed) and self.prev_x > 0.0 >= x_now:
            f = self.prev_x / (self.prev_x - x_now)
            self.cross = (
                self.prev_y + f * (d.qpos[bq + 1] - self.prev_y),
                self.prev_z + f * (d.qpos[bq + 2] - self.prev_z),
                t,
            )
            self.crossed = True
        if (self.kicked and not self.crossed and x_now > 0.0
                and d.qpos[bq + 2] <= BALL_R + 0.01 and d.qvel[self.ball_v + 2] < 0):
            self.landed_early = True
        self.prev_x, self.prev_y, self.prev_z = x_now, d.qpos[bq + 1], d.qpos[bq + 2]

    # ---------------- 跑完一次 ----------------
    def run(self, viewer=None, realtime=False):
        while self.data.time < T_END:
            self.step()
            if viewer is not None:
                viewer.sync()
                if not viewer.is_running():
                    break
                if realtime:
                    time.sleep(DT)
            if self.crossed and self.data.time > (self.kick_t or 0.0) + 1.6:
                break
        return self.report()

    # ---------------- 判定 ----------------
    def report(self):
        hit = False
        got = None
        reason = ""
        if self.crossed:
            y, z, _ = self.cross
            got = cell_of(y, z)
            hit = (got == self.target_grid)
            reason = "命中" if hit else ("砸中门柱/横梁弹回" if got is None else "偏到别的格")
        else:
            reason = "提前落地，未过线" if self.landed_early else "未过线（球被挡或停下）"

        return {
            "target": self.target_grid,
            "target_yz": (self.target_y, self.target_z),
            "launch_v": tuple(float(v) for v in self.launch_v),
            "residual_cm": (self.residual or 0.0) * 100,
            "cross_yz": None if not self.crossed else self.cross[:2],
            "grid_got": got,
            "hit": hit,
            "reason": reason,
            "sim_time": (self.cross[2] if self.crossed else self.data.time),
        }


# ============================================================================
# 6. 输出
# ============================================================================


def print_report(r):
    ty, tz = r["target_yz"]
    vx, vy, vz = r["launch_v"]
    speed = math.sqrt(vx * vx + vy * vy + vz * vz)
    elev = math.degrees(math.atan2(vz, math.hypot(vx, vy)))
    print("-" * 62)
    print(f"目标格      : {r['target']}   目标点 (y={ty:+.2f} m, z={tz:+.2f} m)")
    print(f"解算初速度  : ({vx:+.2f}, {vy:+.2f}, {vz:+.2f}) m/s   合速度 {speed:.1f} m/s  仰角 {elev:.1f}°")
    print(f"落点残差    : {r['residual_cm']:.1f} cm（弹道模型内部一致性）")
    if r["cross_yz"]:
        cy, cz = r["cross_yz"]
        print(f"过线点      : y={cy:+.2f} m, z={cz:+.2f} m  （{r['sim_time']:.2f} s 时）")
        print(f"判定格      : {r['grid_got']}")
    else:
        print("过线点      : 无（球没有越过门线）")
    print(f"结果        : {'✅ 命中' if r['hit'] else '❌ 未命中'}  —— {r['reason']}")
    print("-" * 62)


def highlight_grid(model, target):
    """把目标格调亮、其余压淡，方便在窗口里一眼看出踢哪个格。"""
    for i in range(1, 10):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "grid_" + str(i))
        if gid < 0:
            continue
        r, g, b, _ = model.geom_rgba[gid]
        model.geom_rgba[gid] = [r, g, b, 0.50 if i == target else 0.08]


def run_one(grid, viewer_mode=False):
    sim = PenaltySim()
    sim.reset(grid)
    if not viewer_mode:
        r = sim.run()
        print(chr(10) + "[单次] 目标格 " + str(grid))
        print_report(r)
        return r

    import threading
    import mujoco.viewer

    state = {"grid": grid, "pending": None}
    lock = threading.Lock()

    def on_key(keycode):
        g = None
        if 49 <= keycode <= 57:          # 1-9
            g = keycode - 48
        elif keycode == 32:              # 空格：重踢当前格
            g = state["grid"]
        if g is not None:
            with lock:
                state["pending"] = g

    def hud(vw, target):
        vw.set_texts([
            (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
             "TARGET GRID", "%d   (press 1-9 to switch)" % target),
            (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
             "keys", "1-9 switch grid / SPACE replay / close window to quit"),
        ])

    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=on_key) as vw:
        vw.opt.label = mujoco.mjtLabel.mjLABEL_GEOM
        vw.cam.distance, vw.cam.azimuth, vw.cam.elevation = 15.0, 112.0, -17.0
        vw.cam.lookat[:] = [5.8, 0.0, 1.2]
        highlight_grid(sim.model, grid)
        hud(vw, grid)
        vw.sync()
        print("窗口已打开：按 1-9 选择九宫格，空格重踢，关掉窗口退出。")

        done_at = None
        r = None
        while vw.is_running():
            with lock:
                p = state["pending"]
                state["pending"] = None
            if p is not None:
                state["grid"] = p
                sim.reset(p)
                highlight_grid(sim.model, p)
                hud(vw, p)
                vw.sync()
                done_at = None
                time.sleep(0.15)
                continue

            if done_at is None:
                sim.step()
                vw.sync()
                time.sleep(DT)
                if sim.crossed and sim.data.time > (sim.kick_t or 0.0) + 1.5:
                    done_at = time.time()
                    r = sim.report()
                    print_report(r)
            else:
                if time.time() - done_at > 1.2:
                    sim.reset(state["grid"])
                    done_at = None
                vw.sync()
                time.sleep(0.02)

    print(chr(10) + "[窗口] 已关闭，最后目标格 %d" % state["grid"])
    if r:
        print_report(r)
    return r


def run_sweep():
    print(ascii_grid())
    print()
    header = f"{'格':>2} {'目标(y,z)':>16} {'过线(y,z)':>18} {'判定':>4} {'结果':>6}  说明"
    print(header)
    print("-" * len(header))
    hits = 0
    for g in range(1, 10):
        sim = PenaltySim()
        sim.reset(g, noise_seed=g)
        r = sim.run()
        ty, tz = r["target_yz"]
        if r["cross_yz"]:
            cy, cz = r["cross_yz"]
            cross_txt = f"({cy:+6.2f},{cz:+5.2f})"
        else:
            cross_txt = "     —       "
        ok = "✅" if r["hit"] else "❌"
        hits += int(r["hit"])
        print(f"{g:>2} ({ty:+6.2f},{tz:+5.2f}) {cross_txt:>18} "
              f"{str(r['grid_got']):>4} {ok:>6}  {r['reason']}")
    print("-" * len(header))
    print(f"命中 {hits}/9")


def record_video(grid, path, fps=30, width=1280, height=720, t_end=4.0):
    """离屏逐帧渲染，写 mp4（OpenCV）。不需要 OpenGL 窗口。"""
    import cv2

    sim = PenaltySim()
    sim.reset(grid)
    renderer = mujoco.Renderer(sim.model, height, width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance, cam.azimuth, cam.elevation = 11.0, 152.0, -14.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(path, fourcc, fps, (width, height))
    if not vw.isOpened():
        raise RuntimeError(f"打不开视频写入器：{path}")

    n_frames = int(t_end * fps)
    bq = sim.ball_q
    for i in range(n_frames):
        t_target = (i + 1) / fps
        while sim.data.time < t_target and sim.data.time < T_END:
            sim.step()

        bx = float(sim.data.qpos[bq])
        cam.lookat[:] = (min(max(bx, 2.9), 9.5), 0.0, 1.10)
        renderer.update_scene(sim.data, cam)
        frame = renderer.render()

        bv = sim.data.qvel[sim.ball_v:sim.ball_v + 3]
        speed = float(np.linalg.norm(bv))
        label = f"t={sim.data.time:4.2f}s   ball v={speed:5.1f} m/s   target=grid {grid}"
        cv2.putText(frame, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (255, 255, 255), 2, cv2.LINE_AA)
        if sim.crossed:
            cy, cz = sim.cross[0], sim.cross[1]
            hit = cell_of(cy, cz)
            txt = "GOAL  hit grid %d  (%s)" % (hit, "HIT" if hit == grid else "MISS")
            cv2.putText(frame, txt, (18, height - 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.72, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))

    vw.release()
    print(f"[视频] {n_frames} 帧 → {path}")
    if sim.crossed:
        cy, cz = sim.cross[0], sim.cross[1]
        print("[结果] 目标 %d，实际 %d，过线点 y=%+.3f z=%+.3f" % (grid, cell_of(cy, cz), cy, cz))
    else:
        print("[结果] 未过线")


def export_xml(path, kick_grid=None):
    """导出 MJCF，可直接用 mujoco.simulate 打开。
    给了 kick_grid 时写一个 keyframe：球带初速，按 Play 就能看球飞进该格。"""
    sim = PenaltySim()
    sim.reset(kick_grid or 5)
    xml = sim.mjcf_xml
    if kick_grid is not None:
        qpos = sim.model.qpos0.copy()
        qvel = np.zeros(sim.model.nv)
        # 导出的 XML 里没有【每步施加的空气阻力】，所以按无阻力重算一次初速，
        # 否则球会飞高 0.5 m 直接砸横梁（这是踩过的坑）
        global AERO_DRAG
        saved = AERO_DRAG
        AERO_DRAG = False
        v_free, _ = solve_launch(*cell_center(kick_grid))
        AERO_DRAG = saved
        qvel[sim.ball_v:sim.ball_v + 3] = v_free
        qpos[sim.leg_qadr[0]] = math.radians(HIP_READY)
        qpos[sim.leg_qadr[1]] = math.radians(KNEE_READY)
        qpos_str = " ".join("%.6f" % v for v in qpos)
        qvel_str = " ".join("%.6f" % v for v in qvel)
        add = '<keyframe><key name="kick" qpos="' + qpos_str + '" qvel="' + qvel_str + '"/></keyframe>' + chr(10)
        xml = xml.replace("</mujoco>", add + "</mujoco>")
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml)
    print("[xml] 已写出 " + path)
    if kick_grid is not None:
        print("[xml] keyframe kick：球初速 %.3f %.3f %.3f m/s → 目标 %d 号格" % (
            v_free[0], v_free[1], v_free[2], kick_grid))
        print("      mujoco.simulate 打开后点 Play，可直接看球飞进门")

def main():
    ap = argparse.ArgumentParser(description="点球机器人 MuJoCo 仿真")
    ap.add_argument("--grid", type=int, default=TARGET_GRID, choices=range(1, 10),
                    help="目标格 1-9（默认 9）")
    ap.add_argument("--sweep", action="store_true", help="1-9 全部跑一遍")
    ap.add_argument("--viewer", action="store_true", help="开实时窗口")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="击球速度扰动比例（0 = 理想执行，0.03 ≈ 真机 3%% 速度误差）")
    ap.add_argument("--record", metavar="MP4",
                    help="离屏录一段 mp4（不需要 OpenGL 窗口），默认踢 --grid 指定的格")
    ap.add_argument("--export-xml", metavar="XML",
                    help="导出 MJCF，供 mujoco.simulate 打开（配合 --kick 可让球带上初速度）")
    ap.add_argument("--kick", type=int, default=None, choices=range(1, 10),
                    help="配合 --export-xml：把该格的踢球初速度写进 keyframe")
    args = ap.parse_args()

    global KICK_NOISE
    KICK_NOISE = args.noise
    if args.noise > 0:
        print(f"[注入击球扰动] sigma = {args.noise * 100:.1f}% 速度误差")

    if args.record:
        record_video(args.grid, args.record)
    elif args.export_xml:
        export_xml(args.export_xml, args.kick)
    elif args.sweep:
        run_sweep()
    else:
        run_one(args.grid, viewer_mode=args.viewer)


if __name__ == "__main__":
    main()
