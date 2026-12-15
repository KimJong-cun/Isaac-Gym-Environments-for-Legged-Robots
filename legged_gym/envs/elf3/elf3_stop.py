import math

from isaacgym.torch_utils import quat_apply
import torch

from .elf3_walk import ELF3Walk


class ELF3Stop(ELF3Walk):
    """保留直走观测接口，按走路、减速落脚和静止站立切换奖励。"""

    WALK, WALK_TO_STAND, STAND = range(3)

    def _init_buffers(self):
        super()._init_buffers()
        self.stop_stage = torch.zeros_like(self.episode_length_buf)
        self.stop_request_step = torch.zeros_like(self.episode_length_buf)
        self.stop_stable_steps = torch.zeros_like(self.episode_length_buf)
        self.stop_settled_step = torch.zeros_like(self.episode_length_buf)
        self.stop_start_velocity = torch.zeros_like(self.root_states[:, 7:9])
        self.stop_hold_steps = math.ceil(self.cfg.stop.stand_hold_s / self.dt)
        self.foot_up = self.root_states.new_tensor([0.0, 0.0, 1.0]).expand(self.num_envs, 2, 3)

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        # 必须在父类重置并清零回合计数前读取结束状态。
        requested = self.stop_stage[env_ids] != self.WALK
        settled = self.stop_settled_step[env_ids] > 0
        held = self.time_out_buf[env_ids] & (self.stop_stable_steps[env_ids] >= self.stop_hold_steps)
        settle_time = (self.stop_settled_step[env_ids] - self.stop_request_step[env_ids]).float() * self.dt
        self.stop_stage[env_ids] = self.WALK
        self.stop_stable_steps[env_ids] = 0
        self.stop_settled_step[env_ids] = 0
        self.stop_start_velocity[env_ids] = 0.0
        super().reset_idx(env_ids)

        start, end = self.cfg.stop.walk_time_range_s
        walk_time = start + (end - start) * torch.rand(len(env_ids), device=self.device)
        walk_only = torch.rand(len(env_ids), device=self.device) < self.cfg.stop.walk_only_probability
        self.stop_request_step[env_ids] = torch.where(
            walk_only, int(self.max_episode_length) + 1, (walk_time / self.dt).ceil().long()
        )
        self.extras['episode'].update(
            stop_command_issued=requested.float(),
            stop_settled=settled[requested].float(),
            stop_held_to_timeout=held[requested].float(),
            stop_settle_time_s=settle_time[settled],
        )

    def _advance_walk_phase(self):
        # 停车时完成当前摆动相位，进入下一次双脚支撑后冻结时钟。
        freeze = (self.stop_stage != self.WALK) & self.walk_stance.all(dim=1)
        next_phase = (self.walk_phase + self.dt / self.cfg.gait.cycle_time).remainder(1.0)
        self.walk_phase.copy_(torch.where(freeze, self.walk_phase, next_phase))

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        stopping = self.stop_stage != self.WALK
        # 父类的周期性重采样及朝向修正不能覆盖停车指令。
        self.commands[:, :3].masked_fill_(stopping[:, None], 0.0)
        speed_squared = self.root_states[:, 7:9].square().sum(dim=1)
        stable = (
            stopping & self.walk_stance.all(dim=1) & self.walk_foot_contact.all(dim=1)
            & (speed_squared < self.cfg.stop.stand_speed_limit_m_s ** 2)
        )
        self.stop_stable_steps = torch.where(stable, (self.stop_stable_steps + 1).clamp_max(self.stop_hold_steps), 0)

    def compute_reward(self):
        super().compute_reward()
        # 当前动作按它看到的模式计奖，再切换下一次观测的指令。
        enter_stop = (
            (self.stop_stage == self.WALK)
            & (self.episode_length_buf >= self.stop_request_step)
            & ~self.reset_buf
        )
        enter_stand = (
            (self.stop_stage == self.WALK_TO_STAND)
            & (self.stop_stable_steps >= self.stop_hold_steps)
            & ~self.reset_buf
        )
        self.stop_start_velocity.copy_(torch.where(enter_stop[:, None], self.root_states[:, 7:9], self.stop_start_velocity))
        self.stop_settled_step.copy_(torch.where(enter_stand, self.episode_length_buf, self.stop_settled_step))
        self.stop_stage.masked_fill_(enter_stop, self.WALK_TO_STAND)
        self.stop_stage.masked_fill_(enter_stand, self.STAND)
        self.commands[:, :3].masked_fill_(enter_stop[:, None], 0.0)

    def _reward_walk_contact(self):
        return super()._reward_walk_contact() * (self.stop_stage == self.WALK)

    def _reward_walk_swing_clearance(self):
        return super()._reward_walk_swing_clearance() * (self.stop_stage == self.WALK)

    def _reward_walk_straight_knee(self):
        return super()._reward_walk_straight_knee() * (self.stop_stage == self.WALK)

    def _reward_walk_foot_drag(self):
        return super()._reward_walk_foot_drag() * (self.stop_stage == self.WALK)

    def _reward_stop_contact(self):
        return super()._reward_walk_contact() * (self.stop_stage == self.WALK_TO_STAND)

    def _reward_stop_swing_clearance(self):
        return super()._reward_walk_swing_clearance() * (self.stop_stage == self.WALK_TO_STAND)

    def _reward_stop_foot_drag(self):
        return super()._reward_walk_foot_drag() * (self.stop_stage == self.WALK_TO_STAND)

    def _reward_stop_slowdown(self):
        elapsed = (self.episode_length_buf - self.stop_request_step) * self.dt
        remaining = (1.0 - elapsed / self.cfg.stop.slowdown_time_s).clamp(0.0, 1.0)
        target_velocity = self.stop_start_velocity * remaining[:, None]
        error = (self.root_states[:, 7:9] - target_velocity) / self.cfg.stop.slowdown_sigma_m_s
        return torch.exp(-error.square().sum(dim=1)) * (self.stop_stage == self.WALK_TO_STAND)

    def _reward_stop_stand_contact(self):
        return self.walk_foot_contact.all(dim=1).float() * (self.stop_stage == self.STAND)

    def _reward_stop_stand_base_motion(self):
        translation = self.base_lin_vel / self.cfg.stop.stand_speed_limit_m_s
        rotation = self.base_ang_vel / self.cfg.stop.stand_base_spin_sigma_rad_s
        return torch.exp(-(translation.square() + rotation.square()).sum(dim=1)) * (self.stop_stage == self.STAND)

    def _reward_stop_stand_feet_flat(self):
        sole_normal_z = quat_apply(self.walk_foot_states[:, :, 3:7], self.foot_up)[..., 2]
        flatness = sole_normal_z.clamp(min=0.0) * self.walk_foot_contact
        return flatness.mean(dim=1) * (self.stop_stage == self.STAND)

    def _reward_stop_stand_stillness(self):
        joint_speed = self.dof_vel / self.cfg.stop.stand_joint_speed_sigma_rad_s
        return torch.exp(-joint_speed.square().mean(dim=1)) * (self.stop_stage == self.STAND)

    def _reward_stop_stand_foot_drag(self):
        return super()._reward_walk_foot_drag() * (self.stop_stage == self.STAND)


class ELF3StopGait(ELF3Stop):
    """带显式 WALK/W2S/STAND 阶段输入的走停任务。"""

    def _get_noise_scale_vec(self, cfg):
        # ELF3Walk 已去掉 sin/cos 相位的 2 维噪声；本任务还要去掉 3 维阶段 ID。
        return super()._get_noise_scale_vec(cfg)[:-3]

    def compute_observations(self):
        """在基础走停观测后追加当前阶段的 one-hot 编码。"""
        super().compute_observations()
        stage_id = self.stop_stage.clamp_max(self.STAND).long()
        stage_one_hot = torch.nn.functional.one_hot(stage_id, num_classes=3).to(self.obs_buf.dtype)
        self.obs_buf = torch.cat((self.obs_buf, stage_one_hot), dim=1)
