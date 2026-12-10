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
- loosen up the kp value in the xml file for more fluid movements it is currently at 40 with a joint dampining(kv) of 1 and a force range of 20
- if you lower the kp it will make the legs looser, but it is smart to increase the kv value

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
**changes** change the punishment condition to trigger after more than 2 feet off the ground but raise the punishment. We are first going to try 3 scale factor up from 1.5
**observation** (none yet)
**Takeaways:** (none yet)


## Log 13 will

**changes:**
1. Added relative_velocity_sigma. When it is set, sigma = relative_velocity_sigma x target speed^2, so the std distribution scales with the velocity speed.

**observations:**
- With target_velocity at 0.8 and velocity_sigma at 0.02, the velocity reward is 0 at 0–0.2 m/s, 0.0017 at 0.4 m/s and 0.68 at 0.6 m/s, nothing rewards the robot for starting to move. Standing earns +0.99/step due to the "being alive" reward. Early training showed −1.78/step, so it punished the robot for moving. The entire 1M timesteps ended with -3750 reward.
- The joint acceleration penalty (weight 1e-8) is small: 0 when standing, 0.09/step with noise std 0.37 and 0.34/step with std 1.0.

**takeaways:**
- When the target velocity changes, sigma has to change with it (with the speed squared). A sigma tuned for 0.2 m/s gives no signal at 0.8 m/s.

## Log 14 Will

**changes:**
1. Added argument "--target" to play.py that allows us to command velocity, rebuilding the observation every time the environment is reset and the env can see the new command
2. After the step loop, added a code block that records seconds during sim and the final coordinates of the robot at the end of the run, prints avg velocity

**observations:**
1. When commanded for 0.8m/s north, the robot travels exactly 0.8m/s. This is what it was trained on initially. The robot travels worse going east and west, and especially bad south.
2. The reported velocities look correct from a visual perspective.

**takeaways:**
1. This will be useful for a demonstration in gradio, where the slider input the target velocities insteadof from the terminal.

## Log 15 Will

**changes:**
1. Trained a new model from scratch with 6_leg_walk_1.yaml: a random direction every episode, a random speed between 0.4 and 1.0 m/s, and velocity_sigma 0.25. The minimum speed went from 0.2 to 0.4 because at 0.2 m/s, standing still earns 85% of the velocity reward and walking backward still earns 53%.
2. Doubled target_air_time and target_ground_time from 0.2 to 0.4 s.

**observations:**
1. The reward went from -4550 to -1840 per episode and was still climbing fast at the end. The exploration noise (std) only dropped from 0.37 to 0.35, so 1M steps is early.
2. The robot moves for about a second, then freezes on the front-right and rear-left feet with the front-left foot held up for 10+ seconds. Speed: 0.08 m/s against a 0.65 m/s target.
5. The frozen foot never happens during training, because the noise always knocks a raised foot back down. The policy has never felt the stuck_air penalty.
6. stuck_air has no cap (stuck_ground is capped at 1 s over the limit). With a foot up for 10 s it costs -18.6 per step, almost 4x the full velocity reward (5).
7. The previous run (0.2 m/s, 0.2 s timing targets) had the same bouncing gait and the same frozen foot. Its +2390 reward came from 0.2 m/s being so forgiving.

**takeaways:**
1. A foot can only sweep about 0.2 m under the body, so at 1 m/s a stance can last about 0.2 s. A 0.4 s stance target is impossible at fast commands (faster walking needs shorter stances), so go back to 0.2 s.
2. A penalty that keeps growing needs a cap. Once a foot has been up about 2.6 s, collapsing on purpose (-400 fall cost) is cheaper than 100 steps of stuck_air: the learn-to-die trap again.
3. Next run: timing targets back to 0.2 s, cap stuck_air, train from scratch for 5M steps.

## Log 16 Will

**changes:**
1. New run trained from scratch for 5M steps with configs/6_leg_walk_2.yaml (timing targets at 0.2 s, stuck_air capped), batch_size is now 1024.
2. Added a smoothing filter to reduce PPO noise: smooth_target = 0.3 x (new target) + 0.7 x (prev smooth_target). The servos get smooth_target instead of the raw action, it resets to zeros every episode, and it is added to the observation space (now 79 values).
3. Second new run trained from scratch for 5M steps with the smoothing filter, same yaml.

**observations:**
1. First run: Barely moved in play.py, commanded 1.0 m/s and it went 0.06 m/s. With the training noise on (--sample) it went 0.91 m/s. Its speed grew with the amount of noise, mening the noise ws the motor in each leg.
2. With noise on, vibrating earned 95% of the velocity reward (+4.77 of 5) and lost only ~1.9 per step in penalties, so PPO had no reason to drop the noise (std only fell from 0.37 to 0.20 in 5M steps).
3. Second run: the reward went from -270 to 10,600 (first run ended at 7,330). std fell from 0.37 to 0.15, explained variance stayed at 0.99, and it never fell.
4. approx_kl climbed to 0.033 and clip_fraction to 0.375 by 5M steps, above the usual ~0.02 and ~0.3.

**takeaways:**
1. Fast servos plus brand-new random noise every step make vibrating an easy local optimum. Smoothing the targets removes it physically, which works better than trying to penalize it.
2. Anything hidden that changes what an action does (like smooth_target) has to be in the observation space

## Log 17 Will

**changes:**
1. New branch "high-speed-range" and a new config, 6_leg_walk_3.yaml: random speeds from 0.2 to 2.0 m/s (was 0.4 to 1.0), to see whether the robot learns to gallop at high speed.
2. Added relative_velocity_sigma (0.5 in the yaml) back to the env: sigma = relative_velocity_sigma * max(target speed, 0.3)^2, so sigma grows with the commanded speed.
3. Added a fade to the contacts penalty: the full penalty at commands of 1.0 m/s or less, fading to 0 at 1.5 m/s or more, so a gallop can have one foot or no feet on the ground.

**observations (checked before training):**
1. With the old fixed sigma (0.25), standing still at a 0.2 m/s command earned 85% of the velocity reward, and moving at 1.0 m/s with a 2.0 m/s command earned 1.8%, so there was no signal to speed up.
2. With relative_velocity_sigma 0.5, standing still earns 14% and half speed earns 61% at both 0.7 and 2.0 m/s. At 0.2 m/s the 0.3 floor makes it 41% for standing and 80% for half speed.

**takeaways:**
1. Anything a gallop needs (flight time, standing on one foot) has to stop being punished at high speeds.

## Log 18 Will

**changes:**
1. run_2943332: trained from scratch for 5M steps with configs/6_leg_walk_3.yaml (0.2 to 2.0 m/s, relative_velocity_sigma 0.5, contacts fade)

**observations:**
1. The reward went from 327 to 9,780, std fell from 0.37 to 0.17, explained variance stayed around 0.99 and it never fell. approx_kl ended at 0.031 and clip_fraction at 0.35.
2. Commanded speeds match almost perfectly when moving north and east, and are a little bit off when moving south and west (often 1.87m/s when commanded 2.0m/s).
3. The gait changes with speed on its own.
4. The step rate stays around 4.2-4.8 strides per second at every speed. The robot goes faster with longer strides and flight phases, not faster steps, so the smoothing filter (about 6 Hz) did not limit the top speed.

**takeaways:**
1. Scaling sigma with speed and fading the contacts penalty were enough for the robot to reach 2 m/s in every direction and switch to a gallop by itself.
2. At slow speeds, the robot still drags two of its feet while the other two do the walking. We cold potentially only reset the ground timer after a foot has been up for a certain time, so taps no longer count as lifting the foot.

## Log 19 andrew
**setup** Tried to make the robot move at 3m/s with a new running style as the old style is a bit restrictive

**observation** after 4M timesteps it was only able to achive .78 m/s at a target of 3 so this is a pretty poor attempt

**Takeaways:** if the training is seeiming to drop off at a certin point it is important to train it to behave a different way to get a more desired outcome. for example it needs a different reward structure to learn how to move like a gazelle

## Log 20 andrew
**setup** i made the robot exploration std init 1 up from -1 and it moves around alot and terminates a lot more but it looks very promising

**observation** after 4M timesteps it still has a very bad reward but it is climbing steadly. it also dosent survive every run unlike the last best model but the gait is more inspired and fluid

**Takeaways:** keep training and watch to see if it is behaving as expected

## Log 21 andrew
**setup** ran it for a few runs. 7M was the best. It is currently at 9M

**observation** at 9M it is is still running well most of the time but it has more trouble turning than the 7m model and it termanated a bit more

**Takeaways:** keep training and watch to see if it is behaving as expected, it might be best to roll it back lets see

