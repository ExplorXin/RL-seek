# import tensorflow as tf
import tensorflow._api.v2.compat.v1 as tf
tf.disable_eager_execution()
# tf.disable_v2_behavior()
import numpy as np
import random


class PolicyGradient:
    def __init__(
            self,
            n_actions,                  # 动作空间
            n_features,                 # 状态空间
            learning_rate = 0.01,       # 学习率
            reward_decay  = 0.95,        # 回报衰减率
            output_graph  = False,       # 是否输出 graph
            ):
        
        self.n_actions = n_actions
        self.n_features = n_features
        self.lr = learning_rate
        self.gamma = reward_decay
        # 记录每回合的状态、动作和回报
        self.ep_obs, self.ep_as, self.ep_rs = [], [], []

        self._build_net()
        self.sess = tf.Session()
        if output_graph:
            tf.summary.FileWriter("logs/", self.sess.graph)
        self.sess.run(tf.global_variables_initializer())

    def _build_net(self):
        with tf.name_scope('inputs'):
            self.tf_obs = tf.placeholder(tf.float32, [None, self.n_features], name = "observations")
            self.tf_acts = tf.placeholder(tf.int32, [None, ], name = "actions_num")
            self.tf_vt = tf.placeholder(tf.float32, [None, ], name = "actions_value")
        # 全连接层 1
        layer = tf.keras.layers.Dense(     
            units = 10,                        # 神经元数量
            activation = tf.nn.tanh,           # 激活函数
            kernel_initializer = tf.random_normal_initializer(mean = 0, stddev = 0.3),
            bias_initializer = tf.constant_initializer(0.1), # 初始化偏置量
            name = 'fc1'                       # 该层的名称
        )(self.tf_obs)  # 该层的输入
        # 全连接层 2
        all_act = tf.keras.layers.Dense(
            units = self.n_actions,
            activation = None,
            kernel_initializer = tf.random_normal_initializer(mean = 0, stddev = 0.3),
            bias_initializer = tf.constant_initializer(0.1),
            name = 'fc2'
        )(layer)
        self.all_act_prob = tf.nn.softmax(all_act, name = 'act_prob')  # 使用 softmax 输出各动作的概率

        # 定义损失函数
        with tf.name_scope('loss'):
            # 因为 TensorFlow 优化器只有取最小的方法,所以为求得回报最大,现在将回报(log_p * R)变成负数(-log_p * R)传入优化器中,求取负回报最小值
            neg_log_prob = tf.nn.sparse_softmax_cross_entropy_with_logits(
                logits = all_act,
                labels = self.tf_acts
            )
            loss = tf.reduce_mean(neg_log_prob * self.tf_vt)
        with tf.name_scope('train'):
            # 根据损失进行优化操作
            self.train_op = tf.train.AdamOptimizer(self.lr).minimize(loss)
                                            # 更新公式 θ <-- θ + α ∇_θ logπ_θ(s_t,a_t)v_t

    def choose_action(self, observation):
        prob_weights = self.sess.run(self.all_act_prob, feed_dict = {self.tf_obs: observation[np.newaxis, :]})
                                            # np.newaxis 在使用和功能上等价于 None
        action = np.random.choice(range(prob_weights.shape[1]), p = prob_weights.ravel())
                                            # 以指定概率随机选择动作
        return action

    def store_transition(self, s, a, r):
        self.ep_obs.append(s)
        self.ep_as.append(a)
        self.ep_rs.append(r)

    def learn(self):
        # 规范化每一个回合中的回报
        discounted_ep_rs_norm = self._discount_and_norm_rewards()
        self.sess.run(self.train_op, feed_dict = {
            self.tf_obs: np.vstack(self.ep_obs),    # shape = [None, n_obs]
            self.tf_acts: np.array(self.ep_as),     # shape = [None, ]
            self.tf_vt: discounted_ep_rs_norm,      # shape = [None, ]
        })
        # 清空回合数据
        self.ep_obs, self.ep_as, self.ep_rs = [], [], []
        return discounted_ep_rs_norm

    # 对回报的特殊处理(因为环境返回的回报都为1.0)
    def _discount_and_norm_rewards(self):
        discounted_ep_rs = np.zeros_like(self.ep_rs)
        running_add = 0
        # 反序遍历
        for t in reversed(range(0, len(self.ep_rs))):
            running_add = running_add * self.gamma + self.ep_rs[t]
            discounted_ep_rs[t] = running_add
        # 规范化回报值
        discounted_ep_rs -= np.mean(discounted_ep_rs)    # 各参数减去均值
        discounted_ep_rs /= np.std(discounted_ep_rs)     # 矩阵各参数除以标准差
        return discounted_ep_rs