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


