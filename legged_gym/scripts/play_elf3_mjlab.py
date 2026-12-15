"""在 mjlab 的平地场景中验证 Isaac Gym 训练的 ELF3 直走和走停策略。"""

import argparse
import json
import math
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = ROOT / 'experts/elf3_walk_v1/model_5000.pt'
DEFAULT_XML = (
    Path.home() / 'elf3-107_bxi_rl_controller_ros2_example_20261014_135421'
    / 'src/bxi_example_py_elf3/data/mujoco_simulation/elf3.xml'
)
# 顺序取自 Isaac Gym 的 gym.get_asset_dof_names，和 MJCF 的索引顺序不同。
POLICY_JOINTS = (
    'head_z_joint', 'head_y_joint',
    'l_shoulder_y_joint', 'l_shoulder_x_joint', 'l_shoulder_z_joint', 'l_elbow_y_joint',
    'l_wrist_x_joint', 'l_wrist_y_joint', 'l_wrist_z_joint',
    'r_shoulder_y_joint', 'r_shoulder_x_joint', 'r_shoulder_z_joint', 'r_elbow_y_joint',
    'r_wrist_x_joint', 'r_wrist_y_joint', 'r_wrist_z_joint',
    'waist_y_joint', 'waist_x_joint', 'waist_z_joint',
    'l_hip_y_joint', 'l_hip_x_joint', 'l_hip_z_joint', 'l_knee_y_joint',
    'l_ankle_y_joint', 'l_ankle_x_joint',
    'r_hip_y_joint', 'r_hip_x_joint', 'r_hip_z_joint', 'r_knee_y_joint',
    'r_ankle_y_joint', 'r_ankle_x_joint',
)
# 训练快照没有保存默认关节角或观测缩放，取值来自对应的 ELF3WalkCfg。
DEFAULT_ANGLES = (0, 0, .2, .2, 0, .6, 0, 0, 0, .2, -.2, 0, .6, 0, 0, 0,
                  0, 0, 0, -.3, 0, 0, .6, -.3, 0, -.3, 0, 0, .6, -.3, 0)
LEG_LINK_PARTS = ('hip_y', 'hip_x', 'hip_z', 'knee_y', 'ankle_y', 'ankle_x')
GROUND_BIT, LEFT_LEG_BIT, RIGHT_LEG_BIT = 1, 2, 4


def set_robot_collision_masks(spec, root_body, leg_self_collision):
    # 显式接触对会绕过掩码，不能把输入场景的额外碰撞对带进平地对照。
    for pair in list(spec.pairs):
        spec.delete(pair)
    left_links = {f'l_{part}_link' for part in LEG_LINK_PARTS}
    right_links = {f'r_{part}_link' for part in LEG_LINK_PARTS}
    enabled_sides = set()
    bodies = [root_body]
    while bodies:
        body = bodies.pop()
        bodies.extend(body.bodies)
        for geom in body.geoms:
            if not (geom.contype or geom.conaffinity):
                continue  # 视觉网格不参与碰撞。
            geom.contype = 0
            geom.conaffinity = GROUND_BIT
            # 两腿分别发出对方可接收的位；不接收同侧、躯干或手臂的位。
            if leg_self_collision and body.name in left_links:
                geom.contype = LEFT_LEG_BIT
                geom.conaffinity |= RIGHT_LEG_BIT
                enabled_sides.add(LEFT_LEG_BIT)
            elif leg_self_collision and body.name in right_links:
                geom.contype = RIGHT_LEG_BIT
                geom.conaffinity |= LEFT_LEG_BIT
                enabled_sides.add(RIGHT_LEG_BIT)
    if leg_self_collision and enabled_sides != {LEFT_LEG_BIT, RIGHT_LEG_BIT}:
        raise ValueError('MJCF 左右腿各需要至少一个碰撞几何体。')


def load_actor(checkpoint, metadata):
    import torch
    from torch import nn

    policy = metadata['training']['policy']
    if metadata['task'] not in ('elf3_walk', 'elf3_stop', 'elf3_stop_gait') or policy['activation'] != 'elu':
        raise ValueError('需要 ELF3 直走或走停任务的 ELU Actor 检查点。')
    input_size = 110 if metadata['task'] == 'elf3_stop_gait' else 107
    sizes = [input_size, *policy['actor_hidden_dims'], len(POLICY_JOINTS)]
    layers = []
    for input_size, output_size in zip(sizes, sizes[1:]):
        layers.extend((nn.Linear(input_size, output_size), nn.ELU()))
    actor = nn.Sequential(*layers[:-1])
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)['model_state_dict']
    actor.load_state_dict({key[6:]: value for key, value in state.items() if key.startswith('actor.')})
    return actor.eval()


def make_model(xml, metadata, *, leg_self_collision=False):
    import mujoco
    import numpy as np

    spec = mujoco.MjSpec.from_file(str(xml))
    # 原场景包含障碍物。构建平地场景时保留同一个机器人及其网格。
    for body in list(spec.worldbody.bodies):
        if body.name != 'torso_link':
            spec.delete(body)
    for geom in list(spec.worldbody.geoms):
        spec.delete(geom)
    # 编译前设置掩码，使派生的刚体过滤数据与几何体掩码一致。
    set_robot_collision_masks(spec, spec.body('torso_link'), leg_self_collision)
    spec.worldbody.add_geom(
        name='ground', type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(0, 0, 0.05), rgba=(0.45, 0.48, 0.51, 1),
        friction=(metadata['terrain']['static_friction'], 0.005, 0.0001),
        contype=GROUND_BIT, conaffinity=0,
    )
    model = spec.compile()
    root = model.joint('world_joint').id
    if model.jnt_type[root] != mujoco.mjtJoint.mjJNT_FREE or model.njnt != 32:
        raise ValueError('需要具有浮动基座的 31 关节 ELF3 模型。')
    joints = np.array([model.joint(name).id for name in POLICY_JOINTS])
    actuators = np.array([model.actuator(name).id for name in POLICY_JOINTS])
    if (model.nu != len(actuators)
            or not np.all(model.jnt_type[joints] == mujoco.mjtJoint.mjJNT_HINGE)
            or not np.all(model.actuator_trntype[actuators] == mujoco.mjtTrn.mjTRN_JOINT)
            or not np.array_equal(model.actuator_trnid[actuators, 0], joints)
            or not np.allclose(model.actuator_gear[actuators, 0], 1)
            or not np.all(model.actuator_biastype[actuators] == mujoco.mjtBias.mjBIAS_NONE)
            or not np.allclose(model.actuator_gainprm[actuators, 0], 1)):
        raise ValueError('MJCF 必须为每个策略关节提供对应的单位增益力矩电机。')

    urdf = ET.parse(metadata['robot_asset']).getroot()
    urdf_joints = {joint.attrib['name']: joint for joint in urdf.findall('joint')}
    limits = []
    for joint_id, name in zip(joints, POLICY_JOINTS):
        joint = urdf_joints[name]
        if not np.allclose(model.jnt_axis[joint_id], np.fromstring(joint.find('axis').get('xyz'), sep=' ')):
            raise ValueError(f'关节 {name} 的旋转轴与训练资产不一致。')
        limits.append(float(joint.find('limit').get('effort')))
    model.actuator_ctrlrange[actuators] = np.column_stack((-np.array(limits), limits))
    model.jnt_actfrcrange[joints] = np.column_stack((-np.array(limits), limits))
    collision = (model.geom_bodyid != 0) & ((model.geom_conaffinity & GROUND_BIT) != 0)
    model.geom_friction[collision, 0] = metadata['terrain']['static_friction']
    return model, root, joints, actuators, limits


class WalkPlayback:
    def __init__(self, checkpoint, xml, speed, device, *, leg_self_collision=False):
        import mujoco
        import numpy as np
        import torch
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

        with checkpoint.with_name('run_metadata.json').open(encoding='utf-8') as file:
            metadata = json.load(file)
        self.metadata = metadata
        self.actor = load_actor(checkpoint, metadata)
        torch.set_num_threads(1)
        model, root, joints, actuators, limits = make_model(xml, metadata, leg_self_collision=leg_self_collision)
        self.dt = metadata['control_dt_s']
        self.decimation = metadata['control']['decimation']
        # 足底的多组胶囊会同时接触地面，需为摩擦约束留出空间。
        sim_cfg = SimulationCfg(
            nconmax=128, njmax=256,
            mujoco=MujocoCfg(timestep=metadata['physics_dt_s']),
        )
        self.sim = Simulation(1, sim_cfg, model=model, device=device)
        self.model = model
        self.draw_data = mujoco.MjData(model)
        self.leg_self_collision = leg_self_collision
        self.leg_contact_steps = 0
        self.qpos = self.sim.data.qpos[0]
        self.qvel = self.sim.data.qvel[0]
        self.ctrl = self.sim.data.ctrl[0]
        self.qpos_ids = model.jnt_qposadr[joints].tolist()
        self.qvel_ids = model.jnt_dofadr[joints].tolist()
        self.actuator_ids = actuators.tolist()
        self.root_pos = int(model.jnt_qposadr[root])
        self.root_vel = int(model.jnt_dofadr[root])
        self.default = torch.tensor(DEFAULT_ANGLES, device=device)
        self.limits = torch.tensor(limits, device=device)
        control = metadata['control']
        self.action_scale = control['action_scale']
        self.kp, self.kd = (
            torch.tensor([next(value for key, value in control[field].items() if key in name)
                          for name in POLICY_JOINTS], device=device)
            for field in ('stiffness', 'damping')
        )
        self.cycle_time = metadata['gait']['cycle_time']
        self.heading_gain = metadata['commands']['heading_hold_gain']
        self.yaw_limit = metadata['commands']['heading_hold_max_yaw_rate']
        self.min_height = metadata['termination_parameters']['min_base_height']
        self.max_tilt_cos = math.cos(math.radians(metadata['termination_parameters']['max_base_tilt_deg']))
        self.speed = speed
        self.gait_conditioned = metadata['task'] == 'elf3_stop_gait'
        self.action = np.zeros(len(POLICY_JOINTS), dtype=np.float32)
        self.rotation = np.zeros((3, 3))
        self.steps = 0
        self.qpos[self.root_pos:self.root_pos + 7] = self.qpos.new_tensor([0, 0, 1.04, 1, 0, 0, 0])
        self.qpos[self.qpos_ids] = self.default
        self.qvel.zero_()
        self.sim.forward()

    def _command_and_phase(self, heading):
        yaw_rate = max(-self.yaw_limit, min(self.yaw_limit, -self.heading_gain * heading))
        phase = (self.steps * self.dt / self.cycle_time) % 1
        return self.speed, yaw_rate, phase

    def _stage_observation(self):
        if not self.gait_conditioned:
            return ()
        return (1.0, 0.0, 0.0)

    def step(self):
        import mujoco
        import numpy as np
        import torch

        position = self.qpos.cpu().numpy()
        velocity = self.qvel.cpu().numpy()
        # MuJoCo 自由关节按 wxyz 存四元数，线速度在世界系，角速度已在机体系。
        mujoco.mju_quat2Mat(self.rotation.reshape(-1), position[self.root_pos + 3:self.root_pos + 7].astype(float))
        base_velocity = self.rotation.T @ velocity[self.root_vel:self.root_vel + 3]
        base_omega = velocity[self.root_vel + 3:self.root_vel + 6]
        heading = math.atan2(self.rotation[1, 0], self.rotation[0, 0])
        speed, yaw_rate, phase = self._command_and_phase(heading)
        phase *= 2 * math.pi
        observation = np.concatenate((
            base_velocity * 2.0, base_omega * 0.25, -self.rotation[2, :],
            [speed * 2.0, 0.0, yaw_rate * 0.25],
            position[self.qpos_ids] - DEFAULT_ANGLES,
            velocity[self.qvel_ids] * 0.05, self.action,
            [math.sin(phase), math.cos(phase)],
            self._stage_observation(),
        )).astype(np.float32)
        if not np.isfinite(observation).all():
            raise RuntimeError('仿真状态出现非有限值。')
        obs = torch.from_numpy(observation).clamp_(-100, 100)
        with torch.inference_mode():
            self.action = self.actor(obs).clamp_(-100, 100).numpy()
        target = self.default + self.action_scale * torch.from_numpy(self.action).to(self.qpos.device)
        for _ in range(self.decimation):
            torque = self.kp * (target - self.qpos[self.qpos_ids]) - self.kd * self.qvel[self.qvel_ids]
            self.ctrl[self.actuator_ids] = torch.clamp(torque, -self.limits, self.limits)
            self.sim.step()
        self.steps += 1
        if self.leg_self_collision and self._has_leg_contact():
            self.leg_contact_steps += 1
        root_pose = self.qpos[self.root_pos + 2:self.root_pos + 7].cpu().numpy()
        height, _, qx, qy, _ = root_pose
        upright = 1 - 2 * (qx**2 + qy**2)
        return height < self.min_height or upright < self.max_tilt_cos

    def _has_leg_contact(self):
        data = self.sim.wp_data
        contact_count = min(int(data.nacon.numpy()[0]), len(data.contact.geom))
        if not contact_count:
            return False
        pairs = data.contact.geom.numpy()[:contact_count]
        active = data.contact.efc_address.numpy()[:contact_count, 0] >= 0
        pairs = pairs[active & (pairs >= 0).all(axis=1)]
        a, b = self.model.geom_contype[pairs].T
        return bool((((a == LEFT_LEG_BIT) & (b == RIGHT_LEG_BIT))
                     | ((a == RIGHT_LEG_BIT) & (b == LEFT_LEG_BIT))).any())

    def sync_view(self):
        import mujoco

        self.draw_data.qpos[:] = self.qpos.cpu().numpy()
        self.draw_data.qvel[:] = self.qvel.cpu().numpy()
        self.draw_data.ctrl[:] = self.ctrl.cpu().numpy()
        self.draw_data.time = self.steps * self.dt
        mujoco.mj_forward(self.model, self.draw_data)

    def report(self, fallen):
        position = self.qpos.cpu().numpy()[self.root_pos:self.root_pos + 3]
        print(f'仿真 {self.steps * self.dt:.2f} s，前向位移 {position[0]:.3f} m，'
              f'横向位移 {position[1]:.3f} m，机身高度 {position[2]:.3f} m。', flush=True)
        if fallen:
            print('触发机身高度或倾斜终止阈值。', flush=True)
        if self.leg_self_collision:
            print(f'检测到左右腿接触的控制步：{self.leg_contact_steps}/{self.steps}。', flush=True)


class StopPlayback(WalkPlayback):
    """复现走停观测，并记录站稳和侧向扰动恢复用时。"""

    def __init__(self, checkpoint, xml, speed, device, stop_at, push_at=None, push_dv=0.15,
                 *, leg_self_collision=False):
        import numpy as np

        super().__init__(checkpoint, xml, speed, device, leg_self_collision=leg_self_collision)
        if self.metadata['task'] != 'elf3_stop':
            raise ValueError('走停回放需要 elf3_stop 检查点。')
        stop = self.metadata['stop']
        gait = self.metadata['gait']
        self.stop_step = round(stop_at / self.dt)
        self.push_step = None if push_at is None else round(push_at / self.dt)
        if self.push_step is not None and self.push_step <= self.stop_step:
            raise ValueError('推扰必须安排在停步指令之后。')
        self.push_dv = push_dv
        self.stance_ratio = gait['stance_ratio']
        self.contact_threshold = gait['contact_force_threshold']
        self.speed_limit = stop['stand_speed_limit_m_s']
        self.hold_steps = math.ceil(stop['stand_hold_s'] / self.dt)
        self.floor_geom = self.model.geom('ground').id
        self.feet = {self.model.body(f'{side}_ankle_x_link').id: i for i, side in enumerate(('l', 'r'))}
        self.wrench = np.zeros(6)
        self.phase_steps = self.stable_steps = 0
        self.settled_step = self.applied_push_step = self.recovered_step = None

    def _command_and_phase(self, heading):
        if self.steps < self.stop_step:
            return super()._command_and_phase(heading)
        return 0.0, 0.0, self._phase()

    def _stage_observation(self):
        if not self.gait_conditioned:
            return ()
        if self.settled_step is not None:
            return (0.0, 0.0, 1.0)
        return (0.0, 1.0, 0.0) if self.steps >= self.stop_step else (1.0, 0.0, 0.0)

    def _phase(self):
        return (self.phase_steps * self.dt / self.cycle_time) % 1

    def _foot_loads(self):
        import mujoco

        # 从同一仿真状态重算足底地面接触力，只用于评估，不输入 Actor。
        self.sync_view()
        loads = [0.0, 0.0]
        for i, contact in enumerate(self.draw_data.contact):
            geom_a, geom_b = contact.geom
            if self.floor_geom == geom_a:
                foot_geom, sign = geom_b, 1
            elif self.floor_geom == geom_b:
                foot_geom, sign = geom_a, -1
            else:
                continue
            foot = self.feet.get(self.model.geom_bodyid[foot_geom])
            if foot is not None:
                mujoco.mj_contactForce(self.model, self.draw_data, i, self.wrench)
                loads[foot] += sign * (self.wrench[:3] @ contact.frame.reshape(3, 3)[:, 2])
        return loads

    def _push(self):
        _, _, _, qw, qx, qy, qz = self.qpos[self.root_pos:self.root_pos + 7].tolist()
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
        velocity = self.qvel[self.root_vel:self.root_vel + 2]
        velocity += self.push_dv * velocity.new_tensor([-math.sin(yaw), math.cos(yaw)])
        self.applied_push_step = self.steps
        self.stable_steps = 0

    def step(self):
        stopping = self.steps >= self.stop_step
        phase = self._phase()
        double_support = phase < self.stance_ratio and (phase + 0.5) % 1 < self.stance_ratio
        if self.steps == self.push_step and self.stable_steps >= self.hold_steps:
            self._push()

        fallen = super().step()
        # 与训练一致：发零指令后，已开始的摆动走完，双脚支撑时冻结相位。
        if not stopping or not double_support:
            self.phase_steps += 1
        speed = math.hypot(*self.qvel[self.root_vel:self.root_vel + 2].tolist()) if stopping else math.inf
        stable = (not fallen and stopping and double_support and speed < self.speed_limit
                  and all(load > self.contact_threshold for load in self._foot_loads()))
        self.stable_steps = self.stable_steps + 1 if stable else 0
        if self.stable_steps >= self.hold_steps:
            if self.settled_step is None:
                self.settled_step = self.steps
            if self.applied_push_step is not None and self.recovered_step is None:
                self.recovered_step = self.steps
        return fallen

    def report(self, fallen):
        super().report(fallen)
        if self.settled_step is None:
            print('未达到站稳判据。', flush=True)
        else:
            print(f'停步指令到站稳 {(self.settled_step - self.stop_step) * self.dt:.2f} s。', flush=True)
        if self.push_step is not None:
            if self.applied_push_step is None:
                print('未施加推扰：到达指定时刻前未站稳，或仿真已结束。', flush=True)
            elif self.recovered_step is None:
                print('施加侧向推扰后未达到站稳判据。', flush=True)
            else:
                elapsed = (self.recovered_step - self.applied_push_step) * self.dt
                print(f'{self.push_dv:+.3f} m/s 侧向推扰后重新站稳：{elapsed:.2f} s。', flush=True)
        held = not fallen and self.stable_steps >= self.hold_steps
        print(f'结束时连续站稳：{"是" if held else "否"}。', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--xml', type=Path, default=DEFAULT_XML, help='31 关节 ELF3 的 MuJoCo XML')
    parser.add_argument('--speed', type=float, default=0.375, help='前向速度指令，单位 m/s')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--headless', action='store_true', help='无窗口运行')
    parser.add_argument('--leg-self-collision', action='store_true', help='仅启用左腿与右腿之间的自碰撞')
    parser.add_argument('--seconds', type=float, help='仿真时长，无窗口模式默认 12 秒')
    parser.add_argument('--stop-at', type=float, help='走停策略切换为零速度指令的仿真时刻，默认 5 秒')
    parser.add_argument('--push-at', type=float, help='走停策略已站稳时施加一次侧向推扰的仿真时刻')
    parser.add_argument('--push-dv', type=float, default=0.15, help='带方向的侧向速度增量，单位 m/s')
    args = parser.parse_args()
    if not math.isfinite(args.speed) or not 0.25 <= args.speed <= 0.5:
        parser.error('--speed 应在训练范围 [0.25, 0.5] m/s 内')
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error('--seconds 必须大于 0')
    for path in (args.checkpoint, args.checkpoint.with_name('run_metadata.json'), args.xml):
        if not path.is_file():
            parser.error(f'找不到 {path}')
    duration = args.seconds or (12 if args.headless else math.inf)
    metadata = json.loads(args.checkpoint.with_name('run_metadata.json').read_text(encoding='utf-8'))
    if metadata['task'] in ('elf3_stop', 'elf3_stop_gait'):
        stop_at = 5.0 if args.stop_at is None else args.stop_at
        if not math.isfinite(stop_at) or not 0 < stop_at < duration:
            parser.error('--stop-at 必须大于 0 且小于仿真时长')
        if args.push_at is not None:
            if not math.isfinite(args.push_at) or not stop_at < args.push_at < duration:
                parser.error('--push-at 必须在停步时刻与仿真结束之间')
            if not math.isfinite(args.push_dv) or args.push_dv == 0:
                parser.error('--push-dv 必须为非零有限值')
        playback = StopPlayback(args.checkpoint, args.xml, args.speed, args.device,
                                stop_at, args.push_at, args.push_dv,
                                leg_self_collision=args.leg_self_collision)
    else:
        if args.stop_at is not None or args.push_at is not None:
            parser.error('--stop-at 和 --push-at 需要走停策略检查点')
        playback = WalkPlayback(args.checkpoint, args.xml, args.speed, args.device,
                                leg_self_collision=args.leg_self_collision)
    step_limit = max(1, round(duration / playback.dt)) if math.isfinite(duration) else math.inf
    print(f'加载 {args.checkpoint.name}，速度指令 {args.speed:.3f} m/s，'
          f'策略频率 {1 / playback.dt:g} Hz。', flush=True)
    fallen = False
    if args.headless:
        for _ in range(step_limit):
            fallen = playback.step()
            if fallen:
                break
    else:
        import mujoco
        import mujoco.viewer

        playback.sync_view()
        existing_threads = set(threading.enumerate())
        with mujoco.viewer.launch_passive(playback.model, playback.draw_data) as viewer:
            viewer_threads = [thread for thread in threading.enumerate()
                              if thread not in existing_threads and thread.daemon]
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = playback.model.body('torso_link').id
                viewer.cam.distance = 3.2
                viewer.cam.azimuth = 125
                viewer.cam.elevation = -14
                viewer.opt.geomgroup[3] = 0
            while viewer.is_running() and playback.steps < step_limit:
                start = time.monotonic()
                if not fallen:
                    fallen = playback.step()
                    with viewer.lock():
                        playback.sync_view()
                    if fallen:
                        if math.isfinite(duration):
                            break
                        playback.report(fallen)
                viewer.sync()
                time.sleep(max(0, playback.dt - (time.monotonic() - start)))
        # 等待渲染线程释放 GLFW 资源，避免它与 Python 的退出清理同时运行。
        for thread in viewer_threads:
            thread.join(timeout=2)
    playback.report(fallen)


if __name__ == '__main__':
    main()
