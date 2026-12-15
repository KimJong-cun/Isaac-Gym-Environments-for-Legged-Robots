import math

from isaacgym import gymtorch
from isaacgym.torch_utils import quat_apply, quat_conjugate, quat_rotate_inverse, torch_rand_float
import torch

from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi

from .elf3 import ELF3


class ELF3Walk(ELF3):
    """通过周期相位和分脚奖励引导 ELF3 在平地交替迈步。"""

    def _create_envs(self):
        super()._create_envs()
        if self.cfg.asset.self_collisions != 0:
            return

        env, actor = self.envs[0], self.actor_handles[0]
        body_names = self.gym.get_actor_rigid_body_names(env, actor)
        shape_ranges = self.gym.get_actor_rigid_body_shape_indices(env, actor)
        torso_links = {'torso_link', 'waist_y_link', 'waist_x_link', 'waist_z_link'}
        wrist_links = {f'{side}_wrist_{axis}_link' for side in ('l', 'r') for axis in 'xyz'}
        leg_parts = ('hip_y', 'hip_x', 'hip_z', 'knee_y', 'ankle_y', 'ankle_x')
        # 两个形状的掩码没有共同位时才接触。按位组合只放开腕部与腰身、左腿与右腿。
        torso_mask, wrist_mask = 0b0011, 0b1100
        left_leg_mask, right_leg_mask = 0b0101, 0b1010
        body_masks = {name: torso_mask for name in torso_links}
        body_masks.update({name: wrist_mask for name in wrist_links})
        for side, mask in (('l', left_leg_mask), ('r', right_leg_mask)):
            body_masks.update({f'{side}_{part}_link': mask for part in leg_parts})
        shape_masks = {}
        for name, shapes in zip(body_names, shape_ranges):
            mask = body_masks.get(name, 0b1111)
            for index in range(shapes.start, shapes.start + shapes.count):
                shape_masks[index] = mask
        for env, actor in zip(self.envs, self.actor_handles):
            props = self.gym.get_actor_rigid_shape_properties(env, actor)
            for index, mask in shape_masks.items():
                props[index].filter = mask
            self.gym.set_actor_rigid_shape_properties(env, actor, props)

    def _init_buffers(self):
        super()._init_buffers()
        if self.cfg.domain_rand.randomize_pd_gains:
            self.nominal_p_gains = self.p_gains
            self.nominal_d_gains = self.d_gains
            self.p_gains = self.nominal_p_gains.repeat(self.num_envs, 1)
            self.d_gains = self.nominal_d_gains.repeat(self.num_envs, 1)
        raw_body_states = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.rigid_body_states = gymtorch.wrap_tensor(raw_body_states).view(self.num_envs, self.num_bodies, 13)
        foot_handles = [
            self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], f'{side}_ankle_x_link')
            for side in ('l', 'r')
        ]
        if min(foot_handles) < 0:
            raise ValueError('ELF3 walking requires l_ankle_x_link and r_ankle_x_link')
        self.walk_foot_indices = torch.tensor(foot_handles, device=self.device)
        self.walk_knee_indices = [self.dof_names.index(f'{side}_knee_y_joint') for side in ('l', 'r')]
        self.walk_hip_roll_indices = [self.dof_names.index(f'{side}_hip_x_joint') for side in ('l', 'r')]
        self.walk_hip_roll_deadband = math.radians(self.cfg.gait.hip_roll_deadband_deg)
        self.walk_shoulder_roll_indices = [
            self.dof_names.index(f'{side}_shoulder_x_joint') for side in ('l', 'r')
        ]
        self.walk_shoulder_pitch_indices = [
            self.dof_names.index(f'{side}_shoulder_y_joint') for side in ('l', 'r')
        ]
        self.walk_shoulder_yaw_indices = [
            self.dof_names.index(f'{side}_shoulder_z_joint') for side in ('l', 'r')
        ]
        self.walk_shoulder_roll_deadband = math.radians(self.cfg.gait.shoulder_roll_deadband_deg)
        self.walk_shoulder_pitch_deadband = math.radians(self.cfg.gait.shoulder_pitch_deadband_deg)
        self.walk_shoulder_yaw_deadband = math.radians(self.cfg.gait.shoulder_yaw_deadband_deg)
        self.walk_elbow_indices = [self.dof_names.index(f'{side}_elbow_y_joint') for side in ('l', 'r')]
        self.walk_wrist_indices = [
            self.dof_names.index(f'{side}_wrist_{axis}_joint')
            for side in ('l', 'r') for axis in ('x', 'y', 'z')
        ]
        self.walk_elbow_deadband = math.radians(self.cfg.gait.elbow_deadband_deg)
        self.walk_wrist_deadband = math.radians(self.cfg.gait.wrist_deadband_deg)
        self.walk_waist_yaw_index = self.dof_names.index('waist_z_joint')
        self.walk_waist_yaw_deadband = math.radians(self.cfg.gait.waist_yaw_deadband_deg)
        # 取脚底碰撞网格的近似四角，用足部姿态估算踩地一侧的净空。
        self.sole_corners = self.root_states.new_tensor([
            [x, y, -0.041] for x in (-0.09, 0.15) for y in (-0.04, 0.04)
        ])
        self.walk_phase = torch.zeros(self.num_envs, device=self.device)
        self.foot_phase_offsets = self.walk_phase.new_tensor([0.0, 0.5])
        if self.cfg.rewards.scales.walk_arm_torso_clearance:
            self._init_arm_torso_clearance()

    def _init_arm_torso_clearance(self):
        # 在各连杆的局部坐标系拟合可视网格。腕 X 包含整段前臂，因此沿 X 轴分布采样球。
        arm_spheres = (
            ('wrist_x', (-0.17, 0., 0.), 0.045),
            ('wrist_x', (-0.12, 0., 0.), 0.045),
            ('wrist_x', (-0.07, 0., 0.), 0.047),
            ('wrist_x', (-0.02, 0., 0.), 0.045),
            ('wrist_y', (0., 0., -0.005), 0.043),
            ('wrist_z', (0.02, 0., 0.003), 0.042),
        )
        # 分段包围盒随各自连杆旋转，窄腰不会被上胸宽度误判。
        torso_boxes = (
            ('torso_link', (-0.009, 0., -0.195), (0.098, 0.103, 0.045)),
            ('torso_link', (0.004, 0., -0.095), (0.085, 0.113, 0.055)),
            ('torso_link', (0., 0., 0.065), (0.107, 0.134, 0.105)),
            ('waist_x_link', (-0.005, 0., -0.012), (0.041, 0.059, 0.026)),
            ('waist_z_link', (0., 0., -0.119), (0.065, 0.082, 0.088)),
        )
        env, actor = self.envs[0], self.actor_handles[0]
        arm_names = [f'{side}_{link}_link' for side in ('l', 'r') for link, _, _ in arm_spheres]
        box_names = [link for link, _, _ in torso_boxes]
        handles = [self.gym.find_actor_rigid_body_handle(env, actor, name) for name in arm_names + box_names]
        missing = [name for name, index in zip(arm_names + box_names, handles) if index < 0]
        if missing:
            raise ValueError(f'ELF3 arm clearance requires these rigid bodies: {missing}')
        self.clearance_arm_indices = torch.tensor(handles[:len(arm_names)], device=self.device).view(2, -1)
        self.clearance_box_indices = torch.tensor(handles[len(arm_names):], device=self.device)
        self.clearance_sphere_centers = self.root_states.new_tensor([center for _, center, _ in arm_spheres])
        self.clearance_sphere_radii = self.root_states.new_tensor([radius for _, _, radius in arm_spheres])
        self.clearance_box_centers = self.root_states.new_tensor([center for _, center, _ in torso_boxes])
        self.clearance_box_half_sizes = self.root_states.new_tensor([size for _, _, size in torso_boxes])

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        super().reset_idx(env_ids)
        if self.cfg.domain_rand.randomize_pd_gains:
            # 每个回合按环境和关节独立采样，基类的力矩计算会直接使用这些增益。
            shape = (len(env_ids), self.num_actions)
            rand = self.cfg.domain_rand
            self.p_gains[env_ids] = self.nominal_p_gains * torch_rand_float(*rand.kp_scale_range, shape, self.device)
            self.d_gains[env_ids] = self.nominal_d_gains * torch_rand_float(*rand.kd_scale_range, shape, self.device)
        # 即使 PPO 随机化回合计数，机器人也从双脚支撑相位起步。
        self.walk_phase[env_ids] = 0.0
        if self.cfg.commands.hold_start_heading:
            forward = quat_apply(self.root_states[env_ids, 3:7], self.forward_vec[env_ids])
            self.commands[env_ids, 3] = torch.atan2(forward[:, 1], forward[:, 0])
            self.commands[env_ids, 2] = 0.0

    def _push_robots(self):
        # 按机身的水平朝向施加侧向速度增量，保留原本的前向和竖直速度。
        max_delta = self.cfg.domain_rand.max_push_vel_xy
        delta_local = torch.zeros_like(self.base_lin_vel)
        delta_local[:, 1:2] = torch_rand_float(-max_delta, max_delta, (self.num_envs, 1), self.device)
        delta_world = quat_apply_yaw(self.base_quat, delta_local)
        self.root_states[:, 7:9] += delta_world[:, :2]
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])

    def _get_noise_scale_vec(self, cfg):
        noise_vec = super()._get_noise_scale_vec(cfg)
        joint_pos_end = 12 + self.num_actions
        joint_vel_end = joint_pos_end + self.num_actions
        noise = cfg.noise
        noise_vec[12:joint_pos_end] = noise.noise_scales.dof_pos * noise.noise_level * self.obs_scales.dof_pos
        noise_vec[joint_pos_end:joint_vel_end] = noise.noise_scales.dof_vel * noise.noise_level * self.obs_scales.dof_vel
        noise_vec[joint_vel_end:] = 0.0
        # 基类先对原观测加噪声，步态时钟随后拼接。
        return noise_vec[:-2]

    def compute_observations(self):
        """生成机器人的观测，并附加当前步态相位。"""
        super().compute_observations()
        phase_angle = self.walk_phase * (2 * math.pi)
        phase_obs = torch.stack((torch.sin(phase_angle), torch.cos(phase_angle)), dim=1)
        self.obs_buf = torch.cat((self.obs_buf, phase_obs), dim=1)

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        commands_cfg = self.cfg.commands
        if commands_cfg.hold_start_heading:
            forward = quat_apply(self.base_quat, self.forward_vec)
            heading = torch.atan2(forward[:, 1], forward[:, 0])
            # 朝向在回合重置时记录，速度指令重采样时仍沿原方向走。
            heading_error = wrap_to_pi(self.commands[:, 3] - heading)
            yaw_rate = commands_cfg.heading_hold_gain * heading_error
            yaw_rate_limit = commands_cfg.heading_hold_max_yaw_rate
            self.commands[:, 2] = yaw_rate.clamp(-yaw_rate_limit, yaw_rate_limit)

        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.walk_foot_states = self.rigid_body_states[:, self.walk_foot_indices]
        vertical_forces = self.contact_forces[:, self.walk_foot_indices, 2]
        self.walk_foot_contact = vertical_forces > self.cfg.gait.contact_force_threshold

        # 奖励使用 Actor 产生当前动作时看到的相位，观测使用更新后的相位。
        foot_phase = (self.walk_phase[:, None] + self.foot_phase_offsets).remainder(1.0)
        self.walk_stance = foot_phase < self.cfg.gait.stance_ratio
        swing_progress = (foot_phase - self.cfg.gait.stance_ratio) / (1.0 - self.cfg.gait.stance_ratio)
        self.walk_clearance_target = self.cfg.gait.swing_clearance * torch.sin(math.pi * swing_progress.clamp(0, 1))
        self._advance_walk_phase()

    def _advance_walk_phase(self):
        self.walk_phase.add_(self.dt / self.cfg.gait.cycle_time).remainder_(1.0)

    def _reward_walk_contact(self):
        return (self.walk_foot_contact == self.walk_stance).float().mean(dim=1)

    def _reward_walk_swing_clearance(self):
        foot_quat = self.walk_foot_states[:, :, None, 3:7].expand(-1, -1, len(self.sole_corners), -1)
        corners = self.sole_corners.expand(self.num_envs, 2, -1, -1)
        sole_height = self.walk_foot_states[:, :, 2] + quat_apply(foot_quat, corners)[..., 2].amin(dim=-1)
        clearance_deficit = (self.walk_clearance_target - sole_height).clamp(min=0)
        return (clearance_deficit.square() * ~self.walk_stance).sum(dim=1)

    def _reward_walk_straight_knee(self):
        knee_error = self.dof_pos[:, self.walk_knee_indices] - self.cfg.gait.stance_knee_target
        knee_reward = torch.exp(-((knee_error / self.cfg.gait.stance_knee_width).square()))
        support = self.walk_stance & self.walk_foot_contact
        return (knee_reward * support).mean(dim=1)

    def _reward_walk_foot_drag(self):
        foot_speed_squared = self.walk_foot_states[:, :, 7:9].square().sum(dim=-1)
        return (foot_speed_squared * self.walk_foot_contact).sum(dim=1)

    def _reward_walk_waist_yaw(self):
        index = self.walk_waist_yaw_index
        waist_yaw_offset = self.dof_pos[:, index] - self.default_dof_pos[0, index]
        excess = (waist_yaw_offset.abs() - self.walk_waist_yaw_deadband).clamp(min=0)
        return excess.square()

    def _joint_angle_excess_cost(self, indices, deadband):
        offsets = self.dof_pos[:, indices] - self.default_dof_pos[:, indices]
        excess = (offsets.abs() - deadband).clamp(min=0)
        return excess.square().sum(dim=1)

    def _reward_walk_hip_roll_limit(self):
        return self._joint_angle_excess_cost(self.walk_hip_roll_indices, self.walk_hip_roll_deadband)

    def _reward_walk_shoulder_roll_limit(self):
        return self._joint_angle_excess_cost(self.walk_shoulder_roll_indices, self.walk_shoulder_roll_deadband)

    def _reward_walk_shoulder_pitch_limit(self):
        return self._joint_angle_excess_cost(self.walk_shoulder_pitch_indices, self.walk_shoulder_pitch_deadband)

    def _reward_walk_shoulder_yaw_limit(self):
        return self._joint_angle_excess_cost(self.walk_shoulder_yaw_indices, self.walk_shoulder_yaw_deadband)

    def _reward_walk_elbow_limit(self):
        return self._joint_angle_excess_cost(self.walk_elbow_indices, self.walk_elbow_deadband)

    def _reward_walk_wrist_limit(self):
        return self._joint_angle_excess_cost(self.walk_wrist_indices, self.walk_wrist_deadband)

    def _reward_walk_arm_torso_clearance(self):
        arms = self.rigid_body_states[:, self.clearance_arm_indices]
        spheres_world = arms[..., :3] + quat_apply(arms[..., 3:7], self.clearance_sphere_centers.expand_as(arms[..., :3]))
        boxes = self.rigid_body_states[:, self.clearance_box_indices]
        relative = spheres_world[:, :, :, None, :] - boxes[:, None, None, :, :3]
        inverse_box_quat = quat_conjugate(boxes[..., 3:7])[:, None, None, :, :]
        spheres_local = quat_apply(inverse_box_quat.expand(*relative.shape[:-1], 4), relative)
        box_offset = (spheres_local - self.clearance_box_centers).abs() - self.clearance_box_half_sizes
        outside = box_offset.clamp(min=0).norm(dim=-1)
        inside = box_offset.amax(dim=-1).clamp(max=0)
        gap = outside + inside - self.clearance_sphere_radii[:, None]
        # 每侧只取最小净空，防止多个包围盒或检测球对同一处接触重复扣分。
        deficit = (self.cfg.rewards.arm_torso_clearance_m - gap.amin(dim=(2, 3))).clamp(min=0)
        return (deficit / self.cfg.rewards.arm_torso_deficit_scale_m).square().sum(dim=1)
