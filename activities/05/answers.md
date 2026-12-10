# Ask, Verify, Teach: Deep RL
Pair number:   Partner 1: (Sam Alexis G. Huertas, 2023-0282, Claude) ·  Partner 2: (Keane Pharelle B. Ledesma, 2023-0079, Gemini) 

## Warm-up (each partner, before comparing)
Partner 1:  
W1. Instead of an answer, a reinforced learning agent gets a reward signal  
W2. Around 0.83  
W3. I would take the longer path through the middle rather than risking slipping next to a cliff  

Partner 2:   
W1. A reinforced learning agent would get a reward that they canuse to improve on their decision-making  
W2. Around 0.82  
W3. I would take the longer path through the middle since it seems much safer.

## Station A (Partner 1)
Explore:  
A1. It reached the trophy at episode 34. It reached the trophy in 10 of the last 10 at episode 36. Its final route took 16 steps.  
A2. Trajectory: (S₀,A₀,R₁,S₁,A₁,R₂,S₂,A₂,R₃,S₃,A₃,R₄,S₄,A₄,R₅,S₅). Total reward: 16   
A3. y = 0.83 switches feast later to snack now. At y=0.8, G(snack)=2.00 and G(feast)=1.34. At y=0.9, G(snack)=2.00 and G(feast)=3.87.  
 
Verify: (each checkable AI answer, ✅/❌ and why)  
- Markov property and γ analogy: ✅. It clealrly defines that the future depends only on the current state and action with a clear example. The AI and the slide also mentioned γ near 1 is far-sighted, near 0 is short-sighted.
- G₀ Calculation: ✅. G₀ = 0 + 0.9(1) + 0.81(5) + 0.729(0) + 0.6561(10) = 11.511. The ai was the same: G₀ = 0 + 0.9 + 4.05 + 0 + 6.561 = 11.511
- Own prompt (Rₜ₊₁ vs Rₜ):✅. It was explicitly told in the slide that the reward comes after the action. Similarly, the AI provides the same clear definition, the reward arrives after the action, not at the moment of choosing it.
- Robot's behaviour vs the AI's trial-and-error explanation: ✅. I observed that the robot keeps making mistake, receiving negative rewards, and improve on the reward to better its decision making, similarly to how the AI defines trial-and-error technique.

Summary (3 bullets):
- An RL agent learns by trial and error: it acts, gets a reward, and adjusts. Nobody gives it the right answer.
- The Markov property says the next state depends only on the current state and action, and the goal is to maximize the return Gₜ.
- The discount factor y sets how much future rewards count. Near 1 the agent is far-sighted, and near 0 it is short-sighted.

Quiz question for Partner 2 (answer at the bottom of this file):
- With y = 0.9, what is the discounted value of a +10 reward received three steps from now?


## Station B (Partner 2)
Explore:  
B1. Sampling 100 actions with deterministic policy resulted in 100 'right' actions. Sampling 100 twice on stochastic policy resulted in first: 65 'right' actions and 35 'up' actions; second: 71 'right' actions and 29 'up' actions.  
B2. Upon setting π(Right∣s₅) to 0.5, the arrows on the grid look the same with both showing 0.5. When moving the slider to 1.0, the right arrow gets larger and the number goes to 1, while the up arrow slowly disappears.  
B3. Value of the cell next to trophy: -1. Value of cell agent starts: -7. A value of -8 means the agent needs 8 steps to reach the trophy from that cell.  
 
Verify: (each checkable AI answer, ✅/❌ and why)  
- V vs Q explanation: ✅. It matches the slide: Vπ(s) = Eπ[Gt | St = s] is the return from a state, and Qπ(s, a) = Eπ[Gt | St = s, At = a] is the return after taking action a first.  
- "How many will be Right?": ✅. Since it is a probability, its around 70, and my counts were 65 and 71, so the count varies around the expected 100 × 0.7 = 70. The AI specifically said about 70. About 70 is correct since we are talking about a probability so the counts could take up any value around 70.
- model-based or model-free for the maze robot: ✅. Because the AI said model-free and that matches the slide 13 definitions. The robot learns only from (s, a, r, s′) experience through trial and error, while model-based would need P(s′|s, a) and a reward model to plan ahead.

Summary (3 bullets):
- A policy maps states to actions. A deterministic policy always picks the same action, and a stochastic policy picks actions by probability, so counts are only about the expected value.
- V(s) scores a state, and Q(s, a) scores a state plus the first action. With Q the agent can just pick the best action, and with only V it needs the transition probabilities.
- Model-free agents learn from (s, a, r, s′) experience, as the maze robot does, and model-based agents use a model of P(s′|s, a) and rewards to plan ahead.

Quiz question for Partner 1 (answer at the bottom of this file):
- In the policy demo with π(Right|s₅) = 0.4, about how many Right actions should 100 samples give, and why isn't it always exactly that number?


## Station C (Partner 1)
Explore:   
C1. When on s₈ and trying right 100 times, 93 went as intended. When on s₃ and trying right 100 times, the average reward is -0.91, this is negative since at s₃, you can no longer go right and the only direction to go is left and down.  
C2. The 4 action values at s₈ is: Right is 9.00, Up is 0.50, Left is 0.5, Down -0.57.  
C3. When Run to convergence with γ = 0.9, slip 10%, V(s₁) = 6.96, V(s₅) = 8.68, V(s₈) = 9.78. After ticking s₆ is a cliff, V(s₃) = 4.67 and the arrow is pointing to the left.  
 
Verify: (each checkable AI answer, ✅/❌ and why)  
- Q(s₈, a) calculation: ✅. because my hand calculation gave Right = 9.0, Up = 0.5, Left = 0.5, Down = −0.567, which matches my C2 readings (9.00, 0.50, 0.50, −0.57). The AI's value are the same.
- Cliff explanation: ✅, because it matches C3: with the cliff on, Down enters s₆ with probability 0.9 for −10, and the arrow in s₃ points Left.
- Q(s₃, Down): ✅, because the demo shows Q(s₃, Down) = -9, strongly negative as the AI predicted (about −9). Down enters the cliff with probability 0.9, and the small gap from −9 comes from the 10% slip to s₂.

Summary (3 bullets):
- The slip makes moves stochastic: 90% intended, and the other 10% is shared among the other neighbouring squares. So each action's Q value is an expected value over the possible outcomes.
- The Bellman equation says value = expected reward + γ × value of the next state. Value iteration repeats it sweep after sweep until the values stop changing, and the greedy arrows give the optimal policy π*.
- A cliff makes the shortest path risky, so the agent takes a longer, safer route. In s₃ the best action changes from Down to Left.

Quiz question for Partner 1 (answer at the bottom of this file):
- With the cliff on, which action does the arrow in s₃ point to, and what is Q(s₃, Down) on slide 19?

## Station D (Partner 2)
Explore:  
D1. Greedy action per state from s₁ to s₄ is: left (0.5), right (0.8), tie (0.0), left (1.0) in this order. Greedy policy is s₁ → Left · s₂ → Right · s₃ → tie (either) · s₄ → Left  
D2. The slider only offers 99, not 100. 39,204 Q-values. Screen of 84x84 grey pixel results ≈ 10^16,992 possible states.  
D3. A policy network outputs a probability for each action while the value network outputs one number.  
D4. PPO, DDPG, and SAC  


Verify: (each checkable AI answer, ✅/❌ and why)  
- Power of 10 for 84×84 images: ✅, because 256^7056 = 10^(7056 × 2.40824) ≈ 10^16992.5 ≈ 3.5 × 10^16992 by my calculation, and slide 23 shows 10^16,992. The AI said about 10^16,992 (≈ 3.5 × 10^16,992), with the steps 84 × 84 = 7,056 pixels and 256^7056.  
- AI's algorithm explanations vs Key Advantage / Key Disadvantage (slide 26): ✅ for DQN and REINFORCE. The AI said DQN scores every action and takes the max, so actions must be discrete, which matches the Key Disadvantage "restricted to discrete action spaces". It said REINFORCE uses noisy full-episode returns with no critic, which matches "very high variance in gradient estimates, leading to unstable training".
- Robot-arm recommendation vs Use Case (slide 27): ✅, because the AI chose SAC for continuous actions, with the reasoning that SAC is off-policy, sample-efficient, and its entropy bonus helps exploration. The Use Case column lists SAC for continuous robotics and locomotion tasks, so the choice fits. The slide's explicit robotic-arm example is DDPG, so DDPG would also have matched, and the AI's choice is consistent but not the slide's named example.

Summary (3 bullets):
- A Q-table needs one entry for every state-action pair, so it explodes for big problems. An 84 × 84 grayscale screen has about 10^16992 possible states, so the table can't be stored.
- Deep RL replaces the table with neural networks: the actor (policy network) outputs action probabilities and the critic (value network) outputs a single number.
- Value-based methods like DQN need discrete actions, REINFORCE has high variance, and actor-critic methods (PPO, DDPG, SAC) handle continuous actions with steadier learning.

Quiz question for Partner 1 (answer at the bottom of this file):
- On the algorithm examples table, which algorithm's use case is Atari games from raw pixel inputs?

## Teach-backs
For each station: the claim the listener checked, slide, ✅/❌, listener's initials; the quiz answer and whether it was right.

Station A (Partner 1 taught, Partner 2 listened):
- Claim checked: "The reward for action A₀ arrives as R₁, together with the next state S₁", slide 6 (agent–environment loop), ✅, initials: P2
- Quiz answer: Q: "With γ = 0.9, what is +10 received three steps from now worth?" Partner 2 answered "7.29", right ✅

Station B (Partner 2 taught, Partner 1 listened):
- Claim checked: "On the maze picture the start cell has value −7, so the agent needs 7 steps to reach the trophy", slide 12 (value function maze), ✅, initials: P1
- Quiz answer: "About how many Right should 100 samples give with π(Right|s₅) = 0.4, and why isn't it always exactly that?" Partner 1 answered " Around 40, since its a probability so it varies every sample", right ✅

Station C (Partner 1 taught, Partner 2 listened):
- Claim checked: "From s₈, Q(Right) = 0.9 × 10 = 9.0, because the 10% slip adds nothing", slide 18 (worked Bellman example), ✅, initials: P2
- Quiz answer: Q: "On slide 19 with the defaults, what is V(s₈) and which way does its arrow point?" Partner 2 answered "0.78 and point to the right", right ✅

Station D (Partner 2 taught, Partner 1 listened):
- Claim checked: "In the actor-critic step-through, the critic outputs a single number and the actor outputs a probability for each action", slide 24 (actor-critic network), ✅, initials: P1
- Quiz answer: Q: "On the algorithm examples table, which algorithm's use case is Atari games from raw pixel inputs?" Correct answer: DQN. Partner 1 answered "DQN", right ✅

## Catch the AI

| Prompt: | What the AI said: | Why it's wrong (slide and numbers) |
|---|---|---|
| In a 3×3 Grid World with slip, γ = 0.9, goal s₉ (+10) and s₆ a cliff (−10, episode ends), after value iteration converges what is V(s₃) and which action is best in s₃? (the slip rule was left out on purpose) | It assumed an 80% intended move with 10% to each perpendicular side and a step reward of 0. It gave V(s₃) ≈ 3.26, best action Left, and Q(s₃): Left 3.26, Up 3.14, Right 1.64, Down −7.21. | The slide 19 demo (γ = 0.9, slip 10%, s₆ cliff on) uses 90% intended with the other 10% shared equally among the other neighbouring squares. It shows V(s₃) = 4.67 and Q(s₃): Left 4.666, Up 2.694, Right 2.694, Down −8.370. So the AI's V(s₃) is wrong (3.26 vs 4.67), and so are its Q-values. It also separated Up (3.14) from Right (1.64), but the demo shows them tied at 2.694. Only the best action, Left, matches. |

## Exit ticket (each partner alone, no AI)
Partner 1:   
E1. The loop consists of the state, the action, the reward and the next state. The reward is the agent's only learning signal.  
E2. Discounting gives 10 × 0.9³ = 10 × 0.729 = 7.29. Since 7.29 < 8, the delayed +10 is worth less than +8 now.  
E3. In s₃ the shortest route to the goal runs down past the cliff in s₆, but with 10% slip each step beside it risks a −10 that ends the episode, so value iteration picks the safer Left route (V(s₃) = 4.67) even though it takes more steps.   
E4 Pixel inputs create an astronomically large number of possible states, so a table with one entry per state-action pair cannot be stored or visited enough. A neural network (as in DQN) replaces it, approximating Q(s,a) and generalizing across similar frames.


Partner 2:  
E1. The environment shows the agent a state, the agent picks an action, and the environment hands back a reward and a new state. Only the reward tells the agent how it's doing.  
E2. Waiting three steps shrinks the +10 to 10 × 0.729 = 7.29, so grab the +8 now.  
E3. Heading down from s₃ is the shortcut, but one slip into s₆ costs −10 and ends everything, so the agent happily takes the longer detour to the left.  
E4. There are far too many possible screens to give each its own table row, and the agent would never see most of them. A neural network takes its place, estimating Q-values from the pixels and generalizing to screens it hasn't seen.  

## Quiz answers
- Station A: 0.9³ × 10 = 0.729 × 10 = 7.29.
- Station B: About 40, because 100 × 0.4 = 40 is only the expected value. Each sample is random, so the real count varies from run to run.
- Station C: V(s₈) ≈ 9.78, and the arrow points Right, toward the goal s₉.
- Station D: DQN.