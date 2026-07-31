# import tensorflow as tf
import tensorflow._api.v2.compat.v1 as tf
tf.disable_eager_execution()

# tf.disable_v2_behavior()
import numpy as np
import gymnasium as gym
from RL_brain import Actor, Critic

np.random.seed(2)
tf.random.set_random_seed(2)                  # 指定随机种子,方便结果复现
# 超参数
OUTPUT_GRAPH = True                   # 输出 Graph
MAX_EPISODE = 3000                    # 最大片段
DISPLAY_REWARD_THRESHOLD = 200        # 如果时间段的回报大于此阈值,渲染环境
MAX_EP_STEPS = 1000                   # 在一个时间段内最大的时间步
RENDER = True                         # 渲染
GAMMA = 0.9                           # 折扣因子
LR_A = 0.001                          # 行动者网络的学习率
LR_C = 0.01                           # 评论家网络的学习率

env = gym.make('CartPole-v1', render_mode="human" if RENDER else None)
env = env.unwrapped                   # 取消限制

N_F = env.observation_space.shape[0]  # 4
N_A = env.action_space.n              # 2

sess = tf.Session()

actor = Actor(sess, n_features=N_F, n_actions=N_A, lr=LR_A)
critic = Critic(sess, n_features=N_F, lr=LR_C)
                                      # 我们需要一个好评论家,所以评论家应该比行动者学得快
sess.run(tf.global_variables_initializer())

if OUTPUT_GRAPH:
    tf.compat.v1.summary.FileWriter("AC/logs/", sess.graph)


for i_episode in range(MAX_EPISODE):
    s, _ = env.reset()
    t = 0
    track_r = []
    while True:
        if RENDER: env.render()

        a = actor.choose_action(s)

        s_, r, terminated, truncated, info = env.step(a)
        done = terminated or truncated
        if done: r = -20

        track_r.append(r)

        td_error = critic.learn(s, r, s_)  # gradient = grad[r + gamma * V(s_) - V(s)]
        actor.learn(s, a, td_error)     # true_gradient = grad[logPi(s,a) * td_error]

        s = s_
        t += 1

        if done or t >= MAX_EP_STEPS:
            ep_rs_sum = sum(track_r)

            if 'running_reward' not in globals():
                running_reward = ep_rs_sum
            else:
                running_reward = running_reward * 0.95 + ep_rs_sum * 0.05
            if running_reward > DISPLAY_REWARD_THRESHOLD: RENDER = True     # rendering
            print("episode:", i_episode, "reward:", int(running_reward))
            break