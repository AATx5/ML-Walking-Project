import os

import numpy as np

from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
from sympy import Quaternion

# the project folder (one level above envs/), used to find the xml no matter where the notebook runs from
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRAB_XML = os.path.join(PROJECT_ROOT, "models", "spider_hexapod.xml")

DEFAULT_CAMERA_CONFIG = {"trackbodyid": 1, "distance": 4.0}


class SpiderEnv(MujocoEnv, utils.EzPickle):
   
    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array"],
    }

    def __init__(self,
        xml_file: str = CRAB_XML,
        frame_skip: int = 5,
        default_camera_config: dict[str, float | int] = DEFAULT_CAMERA_CONFIG,
        render_mode=None,
        velocity_reward_weight: float = 2.0,   # max reward for matching the target velocity
        velocity_sigma: float = 0.25,          # how forgiving the match is (bigger = more forgiving)
        min_target_speed: float = 0.2,         # m/s, slowest random target
        max_target_speed: float = 0.8,         # m/s, fastest random target
        target_velocity: list[float] | None = None,   # [vx, vy] m/s every episode; None = random each episode
        joint_vel_weight: float = 1e-4,        # penalty per (rad/s)^2 of joint speed, summed over all joints
        healthy_reward: float = 1.0,
        height_penalty_weight: float = 1.5,
        roll_penalty_weight: float = 2,
        main_body: int | str = 1,
        reset_noise_scale: float = 0.1,
        min_z_threshold: float = 0.22,
        max_z_threshold: float = 0.22,
        ctrl_cost_weight: float = 0.1,
        fall_cost: float = 20.0,

        **kwargs,
        ):
        # a relative path (like "models/spider_hexapod.xml" from the yaml) is taken relative to the project folder.
        # Without this, MujocoEnv looks for it inside gymnasium's own assets folder and fails.
        if not os.path.isabs(xml_file):
            xml_file = os.path.join(PROJECT_ROOT, xml_file)

#------------------------------------- king idk what this do, somthing about init 
        utils.EzPickle.__init__(
            self,
            xml_file=xml_file,
            frame_skip=frame_skip,
            default_camera_config=default_camera_config,
            render_mode=render_mode,
            velocity_reward_weight=velocity_reward_weight,
            velocity_sigma=velocity_sigma,
            min_target_speed=min_target_speed,
            max_target_speed=max_target_speed,
            target_velocity=target_velocity,
            joint_vel_weight=joint_vel_weight,
            healthy_reward=healthy_reward,
            height_penalty_weight=height_penalty_weight,
            roll_penalty_weight=roll_penalty_weight,
            main_body=main_body,
            reset_noise_scale=reset_noise_scale,
            min_z_threshold=min_z_threshold,
            max_z_threshold=max_z_threshold,
            ctrl_cost_weight=ctrl_cost_weight,
            fall_cost=fall_cost,
            **kwargs,
        )

        self._reset_noise_scale = reset_noise_scale
        self.velocity_reward_weight = velocity_reward_weight
        self.velocity_sigma = velocity_sigma
        self.min_target_speed = min_target_speed
        self.max_target_speed = max_target_speed
        # the yaml's [vx, vy] (never changes), or None to pick a random target every episode
        self.fixed_target_velocity = None if target_velocity is None else np.asarray(target_velocity, dtype=np.float64)
        self.target_velocity = np.zeros(2)   # this episode's [vx, vy] in m/s, set for real every episode in reset_model
        self.joint_vel_weight = joint_vel_weight
        self.healthy_reward = healthy_reward
        self.height_penalty_weight = height_penalty_weight
        self.roll_penalty_weight = roll_penalty_weight
        self.main_body = main_body
        self.min_z_threshold = min_z_threshold
        self.max_z_threshold = max_z_threshold
        self.render_mode = render_mode 
        self.ctrl_cost_weight = ctrl_cost_weight
        self.fall_cost = fall_cost
        MujocoEnv.__init__(
            self,
            xml_file,
            frame_skip,
            observation_space=None,  # needs to be defined after
            default_camera_config=default_camera_config,
            render_mode=render_mode,
            **kwargs,
        )

        # +2 because the target velocity [vx, vy] is part of the observation 
        obs_size = self.data.qpos.size + self.data.qvel.size + 2

        self.observation_space = Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float64
        )

    def step(self, action):
            #simulate the environment for a number of frames defined by frame_skip
            self.do_simulation(action, self.frame_skip)

            #observe the enviroment of this time step
            observation = self._get_obs()

            # you can call and find the velocity of any joint in the model using self.data.joint("joint_name").qvel[0]
            # for exapmle: x_velocity = self.data.joint("front_left_hip_joint").qvel[0]
            x_velocity = self.data.joint("root").qvel[0]
            y_velocity = self.data.joint("root").qvel[1]
            z_position = self.data.joint("root").qpos[2]
            joint_vels = self.data.qvel[6:]   # every leg joint's velocity (the first 6 slots are the body's)

            reward = self.get_reward(
                x_velocity,
                y_velocity,
                z_position,
                joint_vels,
                action=action,
            )

            # Set terminated to if the robots height is less than 0.1
            if (self.data.qpos[2] < 0.07):
                terminated = True
            else:
                terminated = False

            if terminated == True:
                  reward += -self.fall_cost

            info = {
            "x_position": self.data.qpos[0],
            "y_position": self.data.qpos[1],
            "distance_from_origin": np.linalg.norm(self.data.qpos[0:2], ord=2),
            "x_velocity": x_velocity,
            "y_velocity": y_velocity,
            "target_x_velocity": self.target_velocity[0],
            "target_y_velocity": self.target_velocity[1],
            "velocity_error": np.linalg.norm(self.target_velocity - np.array([x_velocity, y_velocity])),
        }

            if self.render_mode == "human":
                self.render()

            return observation, reward, terminated, False, info

    def get_reward(self, x_velocity: float, y_velocity: float, z_position: float, joint_vels: np.ndarray, action):

            # velocity_reward = how well the real x-y velocity matches the target x-y velocity.
            # velocity_error is the length of the difference vector: 0 = perfect match,
            # and it grows if the robot is too slow, too fast, OR heading the wrong way.
            # exp(-error^2 / sigma) turns that into a smooth reward: max at error 0, fading to 0 as the error grows.
            actual_velocity = np.array([x_velocity, y_velocity])
            velocity_error = np.linalg.norm(self.target_velocity - actual_velocity)
            velocity_reward = self.velocity_reward_weight * np.exp(-velocity_error**2 / self.velocity_sigma)

            # joint_vel_penalty = penalty for moving the joints fast (target speed 0 for every joint).
            # Discourages jittery, wasteful motion without dictating how the legs should move.
            joint_vel_penalty = self.joint_vel_weight * np.sum(np.square(joint_vels))

            # survival_time_reward = reward for staying alive
            survival_time_reward = self.healthy_reward

            # action_penalty = penalty for using too much control
            action_penalty = self.ctrl_cost_weight * np.sum(np.square(action))

            # roll_penalty = penalty for rolling over
            roll, pitch, yaw = self.Quaternion2angle(
                self.data.qpos[3],
                self.data.qpos[4],
                self.data.qpos[5],
                self.data.qpos[6]
            )

            roll_penalty = abs(roll) * self.roll_penalty_weight

            #Height penalty bunishes based of of how high or low the robot is, the penality is greater the further away from the threshold the robot is
            if z_position < self.min_z_threshold:
                height_penalty = (self.min_z_threshold - z_position) * self.height_penalty_weight

            elif z_position > self.max_z_threshold:
                height_penalty = (z_position - self.max_z_threshold) * self.height_penalty_weight
            else:
                height_penalty = 0

            # total reward = velocity_reward + survival_time_reward - height_penalty - roll_penalty - action_penalty - joint_vel_penalty
            reward = velocity_reward + survival_time_reward - height_penalty - roll_penalty - action_penalty - joint_vel_penalty

            return reward
    
    def Quaternion2angle(self, w, x, y, z):
            w, x, y, z = self.data.qpos[3:7]

            # roll  = spin around the nose axis (0 = wings level)
            # pitch = angle of the nose above the x-y plane (0 = level, positive = nose up)
            # yaw   = angle of the nose in the x-y plane (0 = along +x, positive turns toward +y)
            roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
            pitch = np.arcsin(np.clip(2.0 * (z * x - w * y), -1.0, 1.0))
            yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            return roll, pitch, yaw

    def _get_obs(self):
            position = self.data.qpos.flatten()
            velocity = self.data.qvel.flatten()

            return np.concatenate((position, velocity, self.target_velocity))
        
    def reset_model(self):
            noise_low = -self._reset_noise_scale
            noise_high = self._reset_noise_scale

            qpos = self.init_qpos + self.np_random.uniform(
            low=noise_low, high=noise_high, size=self.model.nq
            )

            qvel = (
            self.init_qvel
            + self._reset_noise_scale * self.np_random.standard_normal(self.model.nv)
            )
            
            self.set_state(qpos, qvel)

            if self.fixed_target_velocity is not None:
                # fixed target from the yaml: the same [vx, vy] every episode
                self.target_velocity = self.fixed_target_velocity.copy()
            else:
                # new random target velocity on the x-y plane: a random direction and a random speed
                angle = self.np_random.uniform(0.0, 2.0 * np.pi)
                speed = self.np_random.uniform(self.min_target_speed, self.max_target_speed)
                self.target_velocity = speed * np.array([np.cos(angle), np.sin(angle)])

            observation = self._get_obs()

            return observation

    def _get_reset_info(self):
            return {
            "x_position": self.data.qpos[0],
            "y_position": self.data.qpos[1],
            "distance_from_origin": np.linalg.norm(self.data.qpos[0:2], ord=2),
            "target_x_velocity": self.target_velocity[0],
            "target_y_velocity": self.target_velocity[1],
        }