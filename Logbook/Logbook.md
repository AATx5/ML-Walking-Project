Overall project goals:
1. mMakethe robot stand
2. make the robot walk in a desired direction
3. make a working interactive demo using Gradio and hHugging Faceslides

Experiments to try:
1. Compare PPO vs TD3
2. Try subProcEnv
3. cuda vs cpu


## Log 1 andrew
The first experiment that I tried, the legs were really stif,f and it really just stayed as it spawned in andidn'tnt move

**Takeaways:**
- loosen up the kp value in the xml file for more fluid movements

## Log 2 andrew
**setup:Second experimentant was with a lot more flex to the joints, so they weren't as stiff.

**observations:** The robot flailed around and twitched wildly.It also got stuck on its back a lot and wasn't learning that being on its back was a bad thing.

**Takeaways:** add a factor that punishes lots of movements. Make the scale factor small, so it only impacts when there is a lot of movement. Also input a better termanation condition with a reward penalty.

## Log 3 andrew
**setup:** after a series of long tests with a reward function that encourtaged it moveing in a goal direction the reward started almost going positive.

**observation:** the robot learned two things if it touched the ground in gets punished and that it needed to just move the main body in a given direction to get points with no punishment for staying still position-wise. This resulted in it just rocking back an forth racking up points.

## Log 4 andrew
**setup** first set of consecutive long tests with the check point system.

**observation** the checkpoint system works very well. The biggest issue with it seems to be that if the robot picks up a bad habit it really likes to stick with that. for example this training cycle it aslways stuck its back right foot ontop of its head for some reason and tried to cralw around on three. this might have a causes that i dont see but right now it seems unique. this training run the robot was sitting too low so i tweaked some settings and it actually learned to stand taller which is cool.

**Takeaways:** checkpoints are great and can be used to tweak settings while keeping you from starting from scratch. it is also important to not try and keep a bad stubborn model.

## Log 5 andrew
**Things we should try and implement next are:**
1. action smoothing with a motion filter that reduces the size of an action the more it goes above a certain point. (think low-pass filter)
2. Add a penalty that punishes a foot being in the air for too long.
3. Add a reward that encourages steps to be a certain length
4. Change termination to be hitting the ground
5. Take a better look at the velocity reward; it is being rewarded too much for not being close or standing still
6. Add a penalty if more than 3 feet are down
7. Simplify the observation space; it doesn't need global x/y. We can switch it to gravity direction, body-frame velocity, joint angles and speeds, the previous action, foot contacts, and the command in the robot's heading frame. 

## Log 6 andrew
**action smoothing code explanation/thought process:** 
1. Limit total movement per action with limited_action = action * (max_movement_value) it is normally a [-1,1] limit and this makes it [-limit,limit]
2. An action smoothing penalty can be implemented a few ways, but one way that I like is self.action_rate_weight * np.sum(np.square(action - self.prev_action)) this one is good because it is based off all of the movements because it sums, it makes the values absolute, and it exponentially punishes large differences because of the square, encouraging it to make each movement incrementally in small steps.

## Log 7 andrew
**setup** first run of the movement smoother program, with the penaltys for collision under movement_smoother_V1 

**observation** it cratered the reward and the epsoid runtime, the punishment for not haveing 3 feet down was too much and it relized it woould get rewarded more if it termianated

**Takeaways:** drop the value of the contacts penalty and raise survival time bonus

## Log 8 andrew
**setup** added feet contact and body twist to the oberservation space, and tweaked the foot contact weight to 1.5

**observation** after 2,000,000 steps he just rotates, more time for sure. he is still stutter stepping though. he is very stable and makes it to the end most times.

**Takeaways:** maybe add more motion smoothing weight. add a step lenght reward so it takes more deliberate steps


## Log 9 sean

**setup:** Started on the Log 5 items. First added shared helpers: a prev_action variable (reset every episode, updated after the reward is computed) and _foot_contact(), which reads the four foot touch sensors. Fixed an ordering bug in step() where the reward was computed before the velocities existed. Then fixed the reset and the termination condition (items 4 and part of 7). Config values for this run come from configs/6_leg_walk.yaml, which override the defaults in the env file (healthy_reward 1.0, fall_cost 50, ctrl_cost_weight 0.05).

**what was found:** The reset was adding random noise of +-0.1 to every position value, including the body's starting height (0.222 m) and orientation. The termination cutoff was a hardcoded height of 0.22 m, so many spawns started at or under it. Test: 50 resets with zero actions, count how many ended on step 1. Result: **23 of 50** ended on step 1 before the fix.

**changes:**
1. Reset noise is now only applied to the 12 joint angles and joint velocities. The body starts at its exact start pose with zero velocity. Retest: **0 of 50** ended on step 1.
2. Termination is now ground contact: the episode ends when any part except a foot touches the floor (_illegal_contact(), using the ground_plane geom and every geom named *_foot). The hardcoded 0.22 m height cutoff is removed. Test: a robot flipped upside down on the floor terminates (True), and 0 of 50 normal resets terminate on step 1.

**observation:** First short Unity test (4 envs, about 750 fps) was at the very start of training: ep_len_mean about 20 steps (0.2 s), ep_rew_mean about -10, policy std about 0.97. That is expected for a near-random policy. Full job (16 cores, 1M steps, 5 hr limit) submitted as job 2796055 and was waiting in the queue.

**Takeaways:**
- Check what ends episodes before tuning the reward. Almost half of the episodes were ending on step 1, which wastes training and adds a big fall penalty for nothing.
- Ground-contact termination removes the sensitive height number, but the robot can now crouch without being terminated, so watch for the "sitting too low" behavior. If it shows up, raise the height penalty.
- Observation size and action space did not change, so old checkpoints still load.

**Next (from Log 5):** item 5 (velocity reward: standing still currently earns about 85% of the maximum at sigma 0.25, so try a smaller sigma), then item 1 (action smoothing), then items 2, 3 and 6 (foot air time, step length, no more than 3 feet down), and finally the simplified observation (7).


## Log 10 will

**changes:**
1. Fixed a crash from merge f4e1968 (commit 14f8c6d). The merge removed `target_velocity` and `joint_vel_weight` from `__init__` and `joint_vels` from `get_reward()`, so building the env raised `NameError`. Restored all three, made the joint velocity penalty count in the total (it was computed but never subtracted), and put `target_velocity: [0.2, 0.0]` and `joint_vel_weight: 0.0001` back in the yaml.
2. Ground-contact termination (Sean's Log 7) was lost in the PR #8 merge (8b7d499): `_illegal_contact()` was still in the file, but `ground_id` was gone and `step()` only checked height < 0.10. Fix: look up `ground_plane`, use `self.foot_ids`, and end the episode on `height < 0.10 or _illegal_contact()`. Commit f6348f4 had this message but only contained the notebooks and the .pyc, so the env change went in a separate commit.
3. Unity workflow: `git pull` → `module load conda/latest` → `conda activate walker` → `mkdir -p logs` → `sbatch slurm/train.sbatch`.

**observations:**
- Git merged f4e1968 with no conflicts, but the env could not be built.
- 100-step smoke test after the fix: no crash or NaN, target fixed at [0.2, 0.0] every episode. Zero action earns +8.76/step, random actions −0.63/step.
- Reward balance per step: standing still earns +8.83 (alive +5.00, velocity +3.83), 88% of the +10 max. Moving 0.2 m/s the wrong way still earns +1.72 velocity reward. Random actions net −1.03 (action change −3.56, feet down −2.64, action size −0.88).
- Termination test: 0/50 resets end on step 1, and zero action survives 1000 steps on 10/10 seeds. A flipped robot ends at step 23 (height), and the contact rule alone catches it at step 26 when the body hits the floor. Random actions end after 29 steps on average (5 to 64), and all 20 of 20 ended because a shin (tibia) touched the ground.

**takeaways:**
- A clean merge is not working code. Run a 100-step smoke test after every merge and before every Unity job.
- Check `git show --stat` before pushing, so the files match the commit message.
- The contact rule mostly catches shins, not the body (the body only reaches the floor below 0.10 m, where the height check already ends it). If training gets stuck on very short episodes, try only ending on body contact.
- Standing still pays almost as much as walking, so the current run will probably learn to stand. Use it as the baseline, then lower `healthy_reward` (5 → ~1) and `velocity_sigma` (0.15 → ~0.02) for Log 5 item 5.

## Log 11 will

**setup:** Trial run_2835335 on branch rotation-experimentation (commit 2c88816). The observation now includes tilt (gravity in the robot's frame), body velocity and the target in the robot's heading (47 values). Ground-contact termination, fixed target [0.2, 0.0], contacts_weight 1.5, PPO defaults, 16 envs, 1M steps on Unity.

**observations:**
- Training: ep_rew_mean −428 → −396 and ep_len_mean 30 → 71 steps (0.3 → 0.7 s), so almost every episode ended with the −400 fall cost. The baseline run_2831460 (before ground-contact termination) reached 1680 steps and +763.
- The short episodes came from exploration noise, not the policy. The deterministic policy survives 2000 of 2000 steps, but the policy std only dropped from 1.0 to 0.85. Noise alone around the standing pose survives 53 steps at std 1.0, 232 at std 0.37, and all 1000 at std 0.2. Every sampled episode ended with a shin touching the ground.
- Vibration, measured on the deterministic policy: actions reverse direction on 67% of steps (the same as random noise), only 1.71 of 4 feet are down on average, and swings last 0.02 s (taps). It moves backward at −0.32 m/s instead of +0.2.
- Vibration was almost free. Action change cost −0.20/step against the +5.00 alive bonus. The biggest penalty was feet down (−1.96/step), which rewards keeping feet on the ground instead of stepping.
- PPO updates were large: clip_fraction rose to 0.35 and approx_kl to 0.035, and explained_variance was only 0.22.

**changes for the next trial:**
1. A random target direction every episode at 0.2 m/s (`target_velocity` is commented out in the yaml).
2. The previous action is now part of the observation (47 → 63), so the policy can see what the action-change penalty compares against.
3. Feet air-time reward (weight 5, target 0.2 s, capped at 0.4 s): a 0.02 s tap costs −0.9, a 0.3 s step earns +0.5, and standing earns 0.
4. The feet-down penalty now starts below 2 feet instead of 3 (`min_feet_down`), so a trot is allowed.
5. `healthy_reward` 5 → 1 and `velocity_sigma` 0.15 → 0.02 (Log 5 item 5). Per step, standing now earns +1.67 and walking on target up to +6.00.
6. `train.py`: new models start with exploration std 0.37 (`--log-std-init -1.0`) instead of 1.0. In a 4k-step test, episodes lasted 212 steps instead of 30.

**takeaways:**
- An ep_rew_mean close to −fall_cost means episodes are dying early. Check ep_len_mean before judging the policy.
- Watch the deterministic and sampled policies separately. Here the training noise and the learned behavior caused different problems.
- If a behavior is cheap in the reward (vibration cost 4% of the alive bonus), the policy has no reason to stop it.
- Six changes went in at once. If the next run fails, undo them one at a time to find which one matters.

**Next:** if it still vibrates, try `frame_skip` 5 → 10 (50 Hz control) and a larger PPO `batch_size` for smaller, steadier updates.

## Log 12 Andrew (in progress)

**setup** The robot is being punished for having less than three feet down. While this is good at keeping it stable it is bad at encourageing it to move, and it discourages the two-by-two gait that we want
**changes** change the punishment condition to trigger after more than 2 feet off the ground but raise the punishment. We are first going to try 2 scale factor up from 1.5. We continued the training from the model that was just standing still.
**observation** it walks in a back-and-forth kind of motion like a strange gallop. this is an evloution from the roking it was doing from standing and because it was resumed it kept the rocking behavior
**Takeaways:** it is really good at moveing in the one direction


## Log 13 will

**changes:**
1. PR #10 (the anti-jitter joint acceleration penalty) crashed every training run on its first step with `AttributeError: 'SpiderEnv' object has no attribute 'prev_joint_vel'`. Two more crashes were queued behind it: `joint_acc_weight` was never defined, and `joint_vel_penalty` was deleted but still subtracted in the total. The acceleration code was also pasted twice. Andrew fixed all of it in PR #11 (538c44b). After the fix the env runs, and a 4,096-step `train.py` run finishes and saves.
2. Added `relative_velocity_sigma` (commits e317e62 and 1f891fd). When it is set, sigma = `relative_velocity_sigma` × target speed², with the target speed floored at 0.1 m/s, so the velocity reward has the same shape at any target speed. When it is left out of the yaml, the fixed `velocity_sigma` is used as before.

**observations:**
- With `target_velocity: [0.8, 0.0]` and `velocity_sigma: 0.02`, the velocity reward is 0.0000 at 0–0.2 m/s, 0.0017 at 0.4 m/s and 0.68 at 0.6 m/s, so nothing rewards the robot for starting to move. Standing earns +0.99/step (the alive bonus only) and early-training noise −1.78/step. A short test run lasted the full 2,000 steps with ep_rew_mean −3,570.
- With `relative_velocity_sigma: 0.5` and a 0.8 m/s target, the velocity reward is 0.68 when standing, 3.03 at 0.4 m/s and 5.00 at 0.8 m/s. Standing always earns 14% and half speed 61%, whatever the target speed.
- The first version fell back to `sigma = self.relative_velocity_sigma`, so any yaml without the new line divided by None (a TypeError on step 1). Testing both cases, with and without the setting, caught it before it was pushed.
- The joint acceleration penalty (weight 1e-8) is small: 0 when standing, 0.09/step with noise std 0.37 and 0.34/step with std 1.0.
- Since PR #10, only the height check ends an episode (ground-contact termination is off), and `joint_vel_weight` no longer affects the reward.

**takeaways:**
- Anything read from `self.` has to be set in `__init__` first, and reset in `reset_model` if it carries over between steps. Today's first two crashes were values read before anything set them.
- Give every new parameter a default that keeps the old behavior, and test with and without it in the yaml.
- When the target speed changes, sigma has to change with it (with the speed squared). A sigma tuned for 0.2 m/s gives no signal at 0.8 m/s.

**Next:** add `relative_velocity_sigma: 0.5` to `6_leg_walk.yaml`. It is not in the yaml yet, so training still uses the fixed 0.02.

## Log 14 will (in progress)
**setup** added a direction control to play.py

## Log 14 Andrew (in progress)
**setup** wants to add to the air time penalty that punishes it for having its foot down for too long. The hope is to have its foot down for the same amount it has its foot up for, giving it a symmetric stride

