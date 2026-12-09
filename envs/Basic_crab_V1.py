import os

import numpy as np
import mujoco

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
        velocity_reward_weight: float = 4.0,   # max reward for matching the target velocity
        velocity_sigma: float = 0.15,          # how forgiving the match is (bigger = more forgiving)
        relative_velocity_sigma: float = 0.5,
        min_target_speed: float = 0.6,         # m/s, slowest random target
        max_target_speed: float = 1.2,         # m/s, fastest random target
        target_velocity=None,                  # [vx, vy] in m/s from the yaml; None = random target every episode
        joint_vel_weight: float = 1e-4,        # penalty weight on squared joint speeds
        healthy_reward: float = 5.0,
        height_penalty_weight: float = 1.5,
        roll_penalty_weight: float = 2,
        main_body: int | str = 1,
        reset_noise_scale: float = 0.1,
        min_z_threshold: float = 0.26,
        max_z_threshold: float = 0.26,
        ctrl_cost_weight: float = 0.1,
        fall_cost: float = 200.0,
        contacts_weight: float = 1.0,
        min_feet_down: int = 3,                # contacts penalty when fewer feet than this touch the ground (2 allows a trot)
        action_rate_weight: float = 0.1,
        joint_acc_weight: float = 1e-8,        # penalty weight on joint acceleration (jerky joints). 1e-6 cost ~49 per step for a random start, 1e-8 costs ~0.5
        feet_air_time_weight: float = 0.0,     # reward per foot landing for (air time - target_air_time); 0 = off
        target_air_time: float = 0.2,          # seconds; swings shorter than this are penalized, longer rewarded
        max_air_time: float = 0.6,             # seconds; a foot held in the air longer than this is punished every step
        stuck_air_weight: float = 0.0,         # penalty per second over max_air_time, per foot, every step; 0 = off
        feet_ground_time_weight: float = 0.0,  # reward per foot lift-off for (ground time - target_ground_time); 0 = off
        target_ground_time: float = 0.2,       # seconds; stances shorter than this are penalized, longer rewarded (same as target_air_time = even gait)
        max_ground_time: float = 0.6,          # seconds; a foot kept on the ground longer than this is punished every step (stops dragging)
        stuck_ground_weight: float = 0.0,      # penalty per second over max_ground_time, per foot, every step; 0 = off
        num_feet: int = 4,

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
            relative_velocity_sigma=relative_velocity_sigma,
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
            contacts_weight=contacts_weight,
            min_feet_down=min_feet_down,
            action_rate_weight=action_rate_weight,
            joint_acc_weight=joint_acc_weight,
            feet_air_time_weight=feet_air_time_weight,
            target_air_time=target_air_time,
            max_air_time=max_air_time,
            stuck_air_weight=stuck_air_weight,
            feet_ground_time_weight=feet_ground_time_weight,
            target_ground_time=target_ground_time,
            max_ground_time=max_ground_time,
            stuck_ground_weight=stuck_ground_weight,
            num_feet=num_feet,
            **kwargs,
        )

        self._reset_noise_scale = reset_noise_scale
        self.velocity_reward_weight = velocity_reward_weight
        self.velocity_sigma = velocity_sigma
        self.relative_velocity_sigma = relative_velocity_sigma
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
        self.contacts_weight = contacts_weight
        self.min_feet_down = min_feet_down
        self.action_rate_weight = action_rate_weight
        self.joint_acc_weight = joint_acc_weight
        self.feet_air_time_weight = feet_air_time_weight
        self.target_air_time = target_air_time
        self.max_air_time = max_air_time
        self.stuck_air_weight = stuck_air_weight
        self.feet_ground_time_weight = feet_ground_time_weight
        self.target_ground_time = target_ground_time
        self.max_ground_time = max_ground_time
        self.stuck_ground_weight = stuck_ground_weight
        self.num_feet = num_feet
        MujocoEnv.__init__(
            self,
            xml_file,
            frame_skip,
            observation_space=None,  # needs to be defined after
            default_camera_config=default_camera_config,
            render_mode=render_mode,
            **kwargs,
        )

        # the ids of the foot geoms (every geom whose name ends in "_foot") and of the main body geom
        self.foot_ids = []
        for i in range(self.model.ngeom):
            if self.model.geom(i).name.endswith("_foot"):
                self.foot_ids.append(i)
        self.num_feet = len(self.foot_ids)
        self.body_id = self.model.geom("base_link_collision").id
        # the floor's geom id, so _illegal_contact can tell which contacts are with the ground
        self.ground_id = self.model.geom("ground_plane").id

        # the last action (it is part of the observation, so the policy knows what the smoothing penalty compares to)
        self.prev_action = np.zeros(self.model.nu)
        self.smooth_target = np.zeros(self.model.nu)
        # the joint speeds from the last step, used for the joint acceleration penalty
        self.prev_joint_vel = np.zeros(self.model.nu)
        # seconds each foot has been in the air, and which feet touched the ground last step
        self.feet_air_time = np.zeros(self.num_feet)
        self.feet_ground_time = np.zeros(self.num_feet)
        self.last_contacts = np.zeros(self.num_feet, dtype=bool)

        # build one observation and measure it, so this size always matches _get_obs
        obs_size = self._get_obs(self.get_foot_contacts()).size

        self.observation_space = Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float64
        )

    def step(self, action):
            self.smooth_target = 0.3 * (0.6 * action) + 0.7 * self.smooth_target
            
            #simulate the environment for a number of frames defined by frame_skip
            self.do_simulation(self.smooth_target, self.frame_skip)

            contacts = self.get_foot_contacts()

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
                contacts=contacts
            )

            # remember this action only AFTER the reward used the previous one
            self.prev_action = np.array(action)

            observation = self._get_obs(contacts)

            # end the episode if the body drops below 0.10 m OR any part other than a foot touches the ground
            fell = self.data.qpos[2] < 0.10
            terminated = bool(fell )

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

    def get_reward(self, x_velocity: float, y_velocity: float, z_position: float, joint_vels, action, contacts):

            # velocity_reward = how well the real x-y velocity matches the target x-y velocity.
            # velocity_error is the length of the difference vector: 0 = perfect match,
            # and it grows if the robot is too slow, too fast, OR heading the wrong way.
            # exp(-error^2 / sigma) turns that into a smooth reward: max at error 0, fading to 0 as the error grows.
            actual_velocity = np.array([x_velocity, y_velocity])
            velocity_error = np.linalg.norm(self.target_velocity - actual_velocity)
            sigma = self.relative_velocity_sigma * max(np.linalg.norm(self.target_velocity), 0.3) ** 2
            velocity_reward = self.velocity_reward_weight * np.exp(-velocity_error**2 / sigma)

            # joint_acc_penalty = penalty for jerky joints: how fast each joint's speed changes between steps.
            # acceleration = (this step's joint speed - last step's joint speed) / dt, and self.dt comes from MujocoEnv.
            # Discourages jittery, wasteful motion without dictating how the legs should move.
            # (the last line of this block saves the speeds for the next step)
            joint_vel = self.data.qvel[6:]
            joint_acc = (joint_vel - self.prev_joint_vel) / self.dt
            joint_acc_penalty = self.joint_acc_weight * np.sum(np.square(joint_acc))
            self.prev_joint_vel = joint_vel.copy()


            # survival_time_reward = reward for staying alive
            survival_time_reward = self.healthy_reward

            # action_penalty = penalty for using too much control
            action_penalty = self.ctrl_cost_weight * np.sum(np.square(action))

            # action_rate_penalty = penalty for changing the action quickly
            action_rate_penalty = self.action_rate_weight * np.sum(np.square(action - self.prev_action))

            # roll_penalty = penalty for rolling over
            roll, pitch, yaw = self.Quaternion2angle(
                self.data.qpos[3],
                self.data.qpos[4],
                self.data.qpos[5],
                self.data.qpos[6]
            )

            roll_penalty = abs(roll) * self.roll_penalty_weight
            # contacts_penalty = penalty for each foot short of min_feet_down (2 allows a trot: diagonal pairs swap)
            fade = np.clip((1.5 - np.linalg.norm(self.target_velocity)) / 0.5, 0.0, 1.0)   # full at ≤1.0 m/s, off at ≥1.5 m/s
            contacts_penalty = fade * self.contacts_weight * (self.min_feet_down - np.sum(contacts))
            if np.sum(contacts) < self.min_feet_down:
                  contacts_penalty = self.contacts_weight * (self.min_feet_down - np.sum(contacts))
            else:
                  contacts_penalty = 0

            # air_time_reward = reward real steps, penalize foot taps (see _feet_air_time_reward)
            air_time_reward = self._feet_air_time_reward(contacts)

            # stuck_air_penalty = penalty for a foot that stays in the air longer than max_air_time.
            # It is charged every step and grows the longer the foot stays up, so a raised leg gets expensive fast.
            # (feet_air_time was just updated by the line above: it is 0 for feet on the ground)
            stuck_air_penalty = self.stuck_air_weight * np.sum(np.minimum(np.maximum(self.feet_air_time - self.max_air_time, 0.0), 1.0))

            # ground_time_reward = the mirror of air_time_reward: how long each foot stays DOWN before it lifts off.
            # Using the same target time as the air time makes the gait even (time up = time down), with no dragging
            ground_time_reward = self._feet_ground_time_reward(contacts)

            # stuck_ground_penalty = the mirror of stuck_air_penalty: a foot that stays on the ground longer than
            # max_ground_time is punished every step (this is what a dragging or planted foot looks like).
            # The time over the limit is capped at 1 s, so a robot that is standing still costs a few points per
            # step at most (without the cap the penalty keeps growing and the robot is pushed to end the episode).
            # Nothing is punished when the command is "stand still".
            if np.linalg.norm(self.target_velocity) < 0.1:
                  stuck_ground_penalty = 0.0
            else:
                  time_over = np.minimum(np.maximum(self.feet_ground_time - self.max_ground_time, 0.0), 1.0)
                  stuck_ground_penalty = self.stuck_ground_weight * np.sum(time_over)

            # both functions needed last step's contacts, so only now is it safe to save this step's contacts
            self.last_contacts = np.asarray(contacts) > 0

            #Height penalty bunishes based of of how high or low the robot is, the penality is greater the further away from the threshold the robot is
            if z_position < self.min_z_threshold:
                height_penalty = (self.min_z_threshold - z_position) * self.height_penalty_weight

            elif z_position > self.max_z_threshold:
                height_penalty = (z_position - self.max_z_threshold) * self.height_penalty_weight
            else:
                height_penalty = 0

            # total reward = velocity_reward + survival_time_reward - every penalty
            reward = (velocity_reward + survival_time_reward + air_time_reward + ground_time_reward - height_penalty
                      - roll_penalty - action_penalty - action_rate_penalty
                      - contacts_penalty - joint_acc_penalty - stuck_air_penalty - stuck_ground_penalty)
            # im saveing this action for the movement smoothment
            self.prev_action = action

            return reward

    def _feet_air_time_reward(self, contacts):
            # Each time a foot lands, it earns (seconds it was in the air - target_air_time) * weight.
            # A 0.02 s tap scores about -0.18 * weight, a 0.3 s step +0.1 * weight. Standing still scores 0.
            # The air time is capped at 2 * target_air_time so holding a foot up forever cannot farm reward.
            contact = np.asarray(contacts) > 0
            # MuJoCo contacts flicker for a step, so count a foot as down if it was down this step OR last step
            contact_filt = contact | self.last_contacts
            first_contact = (self.feet_air_time > 0) & contact_filt
            self.feet_air_time += self.dt
            air = np.minimum(self.feet_air_time, 2 * self.target_air_time)
            reward = self.feet_air_time_weight * np.sum((air - self.target_air_time) * first_contact)
            self.feet_air_time *= ~contact_filt   # back to 0 for every foot on the ground
            # stepping only makes sense when the robot is told to move
            if np.linalg.norm(self.target_velocity) < 0.1:
                  reward = 0.0
            return reward

    def _feet_ground_time_reward(self, contacts):
            # The mirror of _feet_air_time_reward. Each time a foot lifts off, it earns
            # (seconds it was on the ground - target_ground_time) * weight.
            # A 0.02 s touch scores about -0.18 * weight, a 0.3 s stance +0.1 * weight (with a 0.2 s target).
            # The ground time is capped at 2 * target_ground_time so standing on a foot forever cannot farm reward.
            contact = np.asarray(contacts) > 0
            # same flicker filter as the air time: a foot counts as down if it was down this step OR last step
            contact_filt = contact | self.last_contacts
            lift_off = (self.feet_ground_time > 0) & ~contact_filt
            self.feet_ground_time += self.dt
            ground = np.minimum(self.feet_ground_time, 2 * self.target_ground_time)
            reward = self.feet_ground_time_weight * np.sum((ground - self.target_ground_time) * lift_off)
            self.feet_ground_time *= contact_filt   # back to 0 for every foot in the air
            # stepping only makes sense when the robot is told to move
            if np.linalg.norm(self.target_velocity) < 0.1:
                  reward = 0.0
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

    def _get_obs(self, contacts):
            # R turns a body-frame vector into a world-frame vector, and R.T turns world into body.
            # It is built from the body quaternion qpos[3:7], which is always current
            # (data.xmat lags one physics step behind after mj_step).
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, self.data.qpos[3:7])
            R = R.reshape(3, 3)

            position = self.data.qpos[7:]                      # 16 joint angles
            velocity = self.data.qvel[6:]                      # 16 joint speeds
            body_spin = self.data.qvel[3:6]                    # body angular velocity, already in the body frame
            gravity = R.T @ np.array([0.0, 0.0, -1.0])         # which way is down, as the robot feels it (its tilt)
            body_velocity = R.T @ self.data.qvel[0:3]          # body velocity in the robot's frame: [forward, left, up]

            # the world-frame target turned into the robot's heading: [forward, left] in m/s.
            # yaw = which way the robot's nose points on the floor (0 = facing +x)
            yaw = np.arctan2(R[1, 0], R[0, 0])
            c, s = np.cos(yaw), np.sin(yaw)
            vx, vy = self.target_velocity
            command = np.array([c * vx + s * vy, -s * vx + c * vy])

            # the action the policy just took: without it the policy cannot know what the
            # smoothing penalty (action - prev_action) will compare its next action to
            last_action = self.prev_action
            smooth_target = self.smooth_target
            return np.concatenate((position, velocity, body_spin, gravity, body_velocity, command, contacts, last_action, smooth_target))

    def _foot_contacts(self):
          names = ["front_left", "front_right", "rear_left", "rear_right"]
          return np.array([self.data.sensor(f"{n}_foot_touch").data[0] > 1e-3 for n in names])

    def _illegal_contact(self):
          for c in self.data.contact[:self.data.ncon]:
              if c.geom1 == self.ground_id:
                  other = c.geom2
              elif c.geom2 == self.ground_id:
                  other = c.geom1
              else:
                  continue
              if other not in self.foot_ids:
                  return True
          return False
        
    def reset_model(self):

            n = self._reset_noise_scale

            # body (first 7 numbers: x, y, z, orientation) stays exactly at its start pose
            qpos = self.init_qpos.copy()
            # only the 12 joint angles get random noise
            qpos[7:] += self.np_random.uniform(low=-n, high=n, size=self.model.nq - 7)

            # body velocity starts at zero; only joint velocities get noise
            qvel = self.init_qvel.copy()
            qvel[6:] += n * self.np_random.standard_normal(self.model.nv - 6)
            
            self.set_state(qpos, qvel)

            if self.fixed_target_velocity is not None:
                # fixed target from the yaml: the same [vx, vy] every episode
                self.target_velocity = self.fixed_target_velocity.copy()
            else:
                # new random target velocity on the x-y plane: a random direction and a random speed
                angle = self.np_random.uniform(0.0, 2.0 * np.pi)
                speed = self.np_random.uniform(self.min_target_speed, self.max_target_speed)
                self.target_velocity = speed * np.array([np.cos(angle), np.sin(angle)])

            self.prev_action = np.zeros(self.model.nu)
            self.smooth_target = np.zeros(self.model.nu)
            self.prev_joint_vel = self.data.qvel[6:].copy()
            self.feet_air_time = np.zeros(self.num_feet)
            self.feet_ground_time = np.zeros(self.num_feet)
            self.last_contacts = np.zeros(self.num_feet, dtype=bool)
            observation = self._get_obs(contacts=self.get_foot_contacts())

            return observation

    def _get_reset_info(self):
            return {
            "x_position": self.data.qpos[0],
            "y_position": self.data.qpos[1],
            "distance_from_origin": np.linalg.norm(self.data.qpos[0:2], ord=2),
            "target_x_velocity": self.target_velocity[0],
            "target_y_velocity": self.target_velocity[1],
        }
    
    def get_foot_contacts(self):
            # 1 for every foot that touches the ground right now, 0 for every foot in the air
            contacts = np.zeros(self.num_feet)
            for i in range(self.data.ncon):
                contact = self.data.contact[i]
                for j in range(self.num_feet):
                    if contact.geom1 == self.foot_ids[j] or contact.geom2 == self.foot_ids[j]:
                        contacts[j] = 1.0
            return contacts