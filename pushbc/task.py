"""物理任务和唯一的闭环运行器。策略只能看观测、返回两个速度指令。"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "scene/table.xml"
PHYSICS_DT = .002
SUBSTEPS = 10
DT = PHYSICS_DT * SUBSTEPS
LIMIT = .16
TOL_M = .010
REST_MPS = .012
HOLD_S = .50
TIMEOUT_S = 6.
SCENARIOS = ("front", "side", "reverse")
SCENE_NAMES = dict(front="正面接近", side="侧向接近", reverse="反侧绕行")
FEATURES = ("tip_minus_block_x_m", "tip_y_m", "goal_minus_block_x_m",
            "tip_vx_mps", "tip_vy_mps", "block_vx_mps")


def expert(obs):
    dx, y, remaining, *_ = obs
    # 在滑块的右面或侧面，先建立侧向净空，再沿旁路移向左后方。
    if dx > -.053 and (dx > -.029 or abs(y) > .018):
        side_y = np.copysign(.062, y)
        vx = 0. if abs(y) < .048 and dx > -.029 else 5. * (-.074 - dx)
        return np.clip([vx, 6. * (side_y - y)], -LIMIT, LIMIT)
    # 已在左侧：先收拢横向偏差。中心距 37 mm 时推头接触滑块。
    alignment = np.clip((.027 - abs(y)) / .015, 0., 1.)
    approach = 5. * (-.064 - dx)
    push = 3.8 * (remaining - dx - .037)
    vx = (1. - alignment) * approach + alignment * push
    return np.clip([vx, -6. * y], -LIMIT, LIMIT)


class Desk:
    def __init__(self):
        import mujoco

        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.data = mujoco.MjData(self.model)
        assert self.model.nq == 3 and self.model.nu == 2
        assert np.isclose(self.model.opt.timestep, PHYSICS_DT)

    def reset(self, seed):
        import mujoco

        rng = np.random.default_rng(seed)
        block = rng.uniform(-.105, -.04)
        self.scenario = SCENARIOS[seed % 3]
        dx_range, y_range = {
            "front": ((-.145, -.070), (.004, .040)),
            "side": ((-.025, .024), (.050, .106)),
            "reverse": ((.052, .134), (.002, .085)),
        }[self.scenario]
        tip = block + rng.uniform(*dx_range)
        y = rng.choice([-1., 1.]) * rng.uniform(*y_range)
        self.goal = block + rng.uniform(.085, .200)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = [tip, y, block]
        self.data.mocap_pos[0, 0] = self.goal
        mujoco.mj_forward(self.model, self.data)
        assert self.data.ncon == 0

    def observe(self):
        tip, y, block = self.data.qpos
        return np.array([tip - block, y, self.goal - block, *self.data.qvel])

    def rollout(self, policy, seed, sample=None, frame=None):
        import mujoco

        self.reset(seed)
        tip, y, start = self.data.qpos.copy()
        valid_ticks = 0
        required_ticks = round(HOLD_S / PHYSICS_DT) + 1
        done = False
        peak_normal = 0.
        wrench = np.zeros(6)
        first_contact = None
        left_contact = None
        early_motion = 0.
        if frame:
            frame(self, 0)
        for step in range(1, round(TIMEOUT_S / DT) + 1):
            obs = self.observe()
            action = np.asarray(policy(obs), dtype=float)
            if action.shape != (2,) or not np.isfinite(action).all():
                raise ValueError("策略必须返回两个有限速度")
            self.data.ctrl[:] = np.clip(action, -LIMIT, LIMIT)
            if sample:
                sample(obs, self.data.ctrl.copy())
            for _ in range(SUBSTEPS):
                mujoco.mj_step(self.model, self.data)
                # 碰撞掩码仅允许 tip/block 接触。读解算器给出的法向力。
                if self.data.ncon:
                    mujoco.mj_contactForce(self.model, self.data, 0, wrench)
                    peak_normal = max(peak_normal, wrench[0])
                    if first_contact is None and wrench[0] > 0:
                        first_contact = self.data.time
                    if left_contact is None and wrench[0] > 0:
                        contact_x = self.data.contact[0].pos[0]
                        if contact_x <= self.data.qpos[2] - .020:
                            left_contact = self.data.time
                if left_contact is None:
                    early_motion = max(early_motion, abs(self.data.qpos[2] - start))
                inside = abs(self.goal - self.data.qpos[2]) <= TOL_M
                slow = abs(self.data.qvel[2]) <= REST_MPS
                valid_ticks = valid_ticks + 1 if inside and slow else 0
                if valid_ticks >= required_ticks:
                    done = True
                    break
            if frame:
                frame(self, step)
            if done:
                break
        end = self.data.qpos[2]
        return dict(seed=int(seed), scenario=self.scenario, tip_start_x_m=tip, tip_start_y_m=y,
                    block_start_m=start, goal_m=self.goal, block_end_m=end,
                    final_speed_mps=abs(self.data.qvel[2]), steps=step,
                    elapsed_s=self.data.time, success=int(done),
                    final_abs_error_mm=1000 * abs(self.goal - end),
                    first_contact_s=first_contact, first_left_contact_s=left_contact,
                    pre_left_motion_mm=1000 * early_motion, misplaced=int(early_motion > .001),
                    peak_normal_N=peak_normal)
