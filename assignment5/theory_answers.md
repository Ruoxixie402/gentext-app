# Assignment 5 — Theory: Reinforcement Learning

## Question 1 — Uniform random word generation

**Given.** Vocabulary: {I, like, pizza}. An episode contains exactly three words; each action selects one of three words uniformly. The discount factor is gamma = 1. Only the sequence **I like pizza** receives the terminal reward +10; every other terminal sequence receives zero.

**Step 1: Enumerate the nonterminal states.** After one selection there are exactly three possible one-word states:

- [I]
- [like]
- [pizza]

After two selections there are exactly nine possible two-word states:

- [I, I], [I, like], [I, pizza]
- [like, I], [like, like], [like, pizza]
- [pizza, I], [pizza, like], [pizza, pizza]

**Step 2: Count the terminal sentences.** Every one of the three positions has three independently available choices. Hence

\[
N_{\mathrm{terminal}}=3^3=\boxed{27}.
\]

Of these 27 sentences, **exactly one** yields nonzero reward.

**Step 3: Compute the value function.** With gamma = 1 and reward arriving only at episode end, the expected return is

\[
V(s)=E[R\mid s]=10\cdot P(\text{finish with I like pizza}\mid s).
\]

(a) From the empty initial state, the random policy must choose I, then like, then pizza. Thus

\[
V([])=10(1/3)^3=\boxed{10/27\approx0.37037}.
\]

(b) From [I], the next two choices must be like and pizza. Thus

\[
V([\mathrm{I}])=10(1/3)^2=\boxed{10/9\approx1.11111}.
\]

(c) From [I, like], only the final pizza remains. Thus

\[
V([\mathrm{I},\mathrm{like}])=10(1/3)=\boxed{10/3\approx3.33333}.
\]

(d) From [I, pizza], the second word is already incorrect and cannot be changed. Thus

\[
V([\mathrm{I},\mathrm{pizza}])=\boxed{0}.
\]

**Final answers:** Three one-word states, nine two-word states, 27 terminal states, one rewarding terminal state. The four values are 10/27, 10/9, 10/3 and 0.

## Question 2 — One-step Q-learning update

**Step 1: Write the update.** For state s, action a, subsequent state s', learning rate alpha and discount gamma, Q-learning applies

\[
Q_{\mathrm{new}}(s,a)=Q_{\mathrm{old}}(s,a)+\alpha\left[r+\gamma\max_{a'}Q(s',a')-Q_{\mathrm{old}}(s,a)\right].
\]

**Step 2: Identify the values.** The current state is s = [I], and action a = like leads to s' = [I, like]. Since this is only the second of three required actions, the immediate reward is r = 0. We are given alpha = 0.5, gamma = 1, and Q_old([I], like) = 1.0.

At s' the Q-values for next actions I, like and pizza are 1.0, 0.5 and 2.0, respectively. Therefore

\[
\max_{a'}Q([\mathrm{I},\mathrm{like}],a')=\max(1.0,0.5,2.0)=2.0.
\]

**Step 3: Substitute and compute.**

\[
\begin{aligned}
Q_{\mathrm{new}}([\mathrm{I}],\mathrm{like})
&=1.0+0.5\left[0+1(2.0)-1.0\right]\\
&=1.0+0.5(1.0)\\
&=\boxed{1.5}.
\end{aligned}
\]

This concludes both theoretical questions.
