"""Go2 DC-motor actuator with a per-joint torque effectiveness (the fault model).

tau_applied = alpha * tau_motor, where tau_motor is the base task's PACE DC-motor output AFTER its
PD law, torque-speed saturation and actuation delay. Scaling the final torque models a weakened
motor: its torque limit shrinks with it. (the base task instead zeroes the PD gains at reset,
which only covers alpha = 0; the MuJoCo pilot scaled before the torque limit, so a saturated
command hid a partial fault.)
"""
from __future__ import annotations

import torch
from .base.pace_actuator import PaceDCMotor
from .base.pace_actuator_cfg import PaceDCMotorCfg
from .base.go2_asset import (
    GO2_CALF_ACTUATOR_CFG, GO2_CFG, GO2_HIP_ACTUATOR_CFG, GO2_THIGH_ACTUATOR_CFG,
)


class FaultyPaceDCMotor(PaceDCMotor):
    """PaceDCMotor whose output torque is multiplied by `effectiveness` (num_envs, num_joints).

    The environment writes `effectiveness` every control step; 1 = healthy, 0 = dead motor.
    """

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        # Every joint starts healthy; the environment overwrites this at each control step.
        self.effectiveness = torch.ones(self._num_envs, self.num_joints, device=self._device)

    def compute(self, control_action, joint_pos, joint_vel):
        # Torque from the base motor model: PD law on the position target, torque-speed limit, delay.
        control_action = super().compute(control_action, joint_pos, joint_vel)
        # The fault: multiply the final torque by alpha, per joint. effectiveness has shape (num_envs,
        # num_joints), the same as the efforts.
        control_action.joint_efforts = control_action.joint_efforts * self.effectiveness
        # keep the logged torque consistent with what is applied (the torque/energy penalties read it)
        self.applied_effort = self.applied_effort * self.effectiveness
        return control_action


def _faulty(cfg: PaceDCMotorCfg) -> PaceDCMotorCfg:
    """Copy of a base-task actuator config that builds a FaultyPaceDCMotor (Isaac Lab instantiates cfg.class_type)."""
    return cfg.replace(class_type=FaultyPaceDCMotor)


# Same robot, gains, friction, armature and delays as in the base task; only the actuator class differs.
GO2_FAULTY_CFG = GO2_CFG.replace(actuators={
    "hip": _faulty(GO2_HIP_ACTUATOR_CFG),
    "thigh": _faulty(GO2_THIGH_ACTUATOR_CFG),
    "calf": _faulty(GO2_CALF_ACTUATOR_CFG),
})
