# import tensorflow as tf
import tensorflow._api.v2.compat.v1 as tf
tf.disable_eager_execution()
# tf.disable_v2_behavior()
import numpy as np

GAMMA = 0.9                                   # 折扣因子

# 行动者网络
class Actor(object):
    def __init__(self, sess, n_features, n_actions, lr=0.001):
        self.sess = sess
        self.s = tf.placeholder(tf.float32, [1, n_features], "state")
        self.a = tf.placeholder(tf.int32, None, "act")
        self.td_error = tf.placeholder(tf.float32, None, "td_error")  # 误差值

        with tf.variable_scope('Actor'):
            # 全连接层1
            l1 = tf.keras.layers.Dense(
                units=20,                               # 神经元数量
                activation=tf.nn.relu,                  # 激活函数
                kernel_initializer=tf.random_normal_initializer(0., .1),  # 权值初始化方法
                bias_initializer=tf.constant_initializer(0.1),  # 偏置量初始化方法
                name='l1'                               # 全连接层名称
            )(self.s)                          # 输入状态
            
            # 全连接层2
            self.acts_prob = tf.keras.layers.Dense(
                units=n_actions,                        # 输出的数量
                activation=tf.nn.softmax,               # 获取每个行为的概率
                kernel_initializer=tf.random_normal_initializer(0., .1),
                bias_initializer=tf.constant_initializer(0.1),
                name='acts_prob'
            )(l1)

        # 预测的V值
        with tf.variable_scope('exp_v'):
            log_prob = tf.math.log(self.acts_prob[0, self.a])
            self.exp_v = tf.reduce_mean(log_prob * self.td_error)

        with tf.variable_scope('train'):
            self.train_op = tf.train.AdamOptimizer(lr).minimize(-self.exp_v)

    # 使用误差值作为损失进行优化
    def learn(self, s, a, td):
        s = s[np.newaxis, :]
        feed_dict = {self.s: s, self.a: a, self.td_error: td}
        _, exp_v = self.sess.run([self.train_op, self.exp_v], feed_dict)
        return exp_v
    def choose_action(self, s):
        s = s[np.newaxis, :]
        probs = self.sess.run(self.acts_prob, {self.s: s})   # 获取各个行为的可能性
        return np.random.choice(np.arange(probs.shape[1]), p=probs.ravel())
                                                # 以各个行为的概率进行随机选择行为

# 评论家网络
class Critic(object):
    def __init__(self, sess, n_features, lr=0.01):
        self.sess = sess
        self.s = tf.placeholder(tf.float32, [1, n_features], "state")
        self.v_ = tf.placeholder(tf.float32, [1, 1], "v_next")
        self.r = tf.placeholder(tf.float32, None, 'r')

        with tf.variable_scope('Critic'):
            # 全连接层1
            l1 = tf.keras.layers.Dense(
                units=20,
                activation=tf.nn.relu,
                kernel_initializer=tf.random_normal_initializer(0., .1),
                bias_initializer=tf.constant_initializer(0.1),
                name='l1'
            )(self.s)

            # 全连接层2,输出V
            self.v = tf.keras.layers.Dense(
                units=1,
                activation=None,
                kernel_initializer=tf.random_normal_initializer(0., .1),
                bias_initializer=tf.constant_initializer(0.1),
                name='V'
            )(l1)

        with tf.variable_scope('squared_TD_error'):
            # TD_error = (r+gamma*V_next) - V_eval
            self.td_error = self.r + GAMMA * self.v_ - self.v
            self.loss = tf.square(self.td_error)     # 平方计算

        with tf.variable_scope('train'):
            self.train_op = tf.train.AdamOptimizer(lr).minimize(self.loss)

    def learn(self, s, r, s_):
        s, s_ = s[np.newaxis, :], s_[np.newaxis, :]

        v_ = self.sess.run(self.v, {self.s: s_})
        td_error, _ = self.sess.run([self.td_error, self.train_op],
                                    {self.s: s, self.v_: v_, self.r: r})
        return td_error