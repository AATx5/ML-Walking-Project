Over all project goals:
1. make the robot stand
2. make the robot walk in a desired direction
3. make a working interactive demo useing gradio and hugging face slides

Experiments to try:
1. Compare PPO vs TD3
2. Try subProcEnv

## Log 1 andrew
the first experiment that I tried the legs were really stiff and it really just stayed as it spawned in and didnt move

**Takeaways:**
- loosen up the kp value in the xml file for more fluid movements

## Log 2 andrew
**setup:** second experimant was with a lot more flex to the joints so they werent as stiff.

**observations:** The robot flailed around and twitched wildly. it also got stuck on its back alot and wasnt learning that being on its back was a bad thing.

**Takeaways:** add a factor that punishes lots of movements. make the scale factor small so it only impacts when there is a lot of movement. Also input a better termanation condition with a reward penalty.

## Log 3 andrew
**setup:** after a series of long tests with a reward function that encourtaged it moveing in a goal direction the reward started almost going positive.

**observation:** the robot learned two things if it touched the ground in gets punished and that it needed to just move the main body in a given direction to get points with no punishment for staying still postion wise. this resulted in it just rocking back an forth racking up points.

## Log 4 andrew
**setup** first set of consecutive long tests with the check point system.

**observation** the checkpoint system works very well. The biggest issue with it seems to be that if the robot picks up a bad habit it really likes to stick with that. for example this training cycle it aslways stuck its back right foot ontop of its head for some reason and tried to cralw around on three. this might have a causes that i dont see but right now it seems unique. this training run the robot was sitting too low so i tweaked some settings and it actually learned to stand taller which is cool.

**Takeaways:** checkpoints are great and can be used to tweak setting while keeping you from starting from scratch. it is also important to not try and keep a bad stubborn model.




