# import tensorflow as tf
import tensorflow._api.v2.compat.v1 as tf
tf.disable_eager_execution()
import tensorflow_probability as tfp
import numpy as np
import gymnasium as gym
import multiprocessing
import threading


GAME = 'Pendulum-v1'                    # 环境名称
GLOBAL_NET_SCOPE = 'Global_Net'         # 全局网络的范围名称
RENDER = True                           # 是否渲染训练画面

MAX_EP_STEP = 200                       # 每回合最大步数
MAX_GLOBAL_EP = 2000                    # 最大回合数

UPDATE_GLOBAL_ITER = 10                 # 全局网络更新频率
GAMMA = 0.9                             # 回报的衰减值
ENTROPY_BETA = 0.01                     # 熵值

GLOBAL_RUNNING_R = []                   # 全局运行时的回报
GLOBAL_EP = 0                           # 全局的回合次数
GLOBAL_LOCK = threading.Lock()          # 保护全局共享变量的线程锁

OUTPUT_GRAPH = True                     # 是否输出 graph

LOG_DIR = './log'                       # log 文件夹路径

LR_A = 0.0001                           # 行动者网络的学习率
LR_C = 0.001                            # 评论家网络的学习率
N_WORKERS = multiprocessing.cpu_count() # 根据 CPU 核数指定 worker


env = gym.make(GAME)

N_S = env.observation_space.shape[0]
N_A = env.action_space.shape[0]
A_BOUND = [env.action_space.low, env.action_space.high]


class ACNet(object):
    def __init__(self, scope, sess, n_s, n_a, a_bound, OPT_A=None, OPT_C=None, globalAC=None):

        self.sess = sess
        self.n_s = n_s
        self.n_a = n_a
        self.a_bound = a_bound

        if scope == GLOBAL_NET_SCOPE:
            # 全局网络(使用worker运行的网络)
            with tf.variable_scope(scope):
                self.s = tf.placeholder(tf.float32, [None, N_S], 'S')  # 状态的占位符
                self.a_params, self.c_params = self._build_net(scope)[-2:]
                # 创建AC网络并得到Actor网络的参数和Critic网络的参数

        else:
            # 本地网络,根据全局网络的反馈计算损失
            with tf.variable_scope(scope):
                self.s = tf.placeholder(tf.float32, [None, N_S], 'S')  # 状态占位符
                self.a_his = tf.placeholder(tf.float32, [None, N_A], 'A')  # 动作占位符
                self.v_target = tf.placeholder(tf.float32, [None, 1], 'Vtarget')
                # 目标状态值的占位符

                '''
                scope为None时创建本地网络,返回
                mu:使用tanh激活函数算出的行为
                sigma:使用softplus激活函数算出的行为
                v:评论家网络输出的状态值函数
                a_params:行动者网络的参数
                c_params:评论家网络的参数
                '''
                mu, sigma, self.v, self.a_params, self.c_params = self._build_net(scope)

                # 使用目标状态值和网络输出的状态值求出TD_error
                td = tf.subtract(self.v_target, self.v, name='TD_error')
                with tf.name_scope('c_loss'):
                    # 计算评论家网络的损失
                    self.c_loss = tf.reduce_mean(tf.square(td))

                # 针对行动者网络计算出的行为进行格式化,激活函数输出为-1,1
                with tf.name_scope('wrap_a_out'):
                    mu, sigma = mu * A_BOUND[1], sigma + 1e-4
                # 将计算出的行为值进行格式化后放入分发模块中
                normal_dist = tfp.distributions.Normal(mu, sigma)

                with tf.name_scope('a_loss'):
                    # 使用函数计算log_prob使用更新公式θ<--θ+α∇_θlogπ_θ(s_t,a_t)v_t
                    log_prob = normal_dist.log_prob(self.a_his)
                    exp_v = log_prob * td
                    entropy = normal_dist.entropy()  
                    # 熵 = 噪声!鼓励探索行为(这个函数的意思是将确定性行为变得随机,以便得到更好的结果)
                    self.exp_v = ENTROPY_BETA * entropy + exp_v
                    # 计算行动者网络的损失
                    self.a_loss = tf.reduce_mean(-self.exp_v)

                with tf.name_scope('choose_a'):
                    # 使用本地的参数选择行为
                    self.A = tf.clip_by_value(tf.squeeze(normal_dist.sample(1), axis=0),
                                              A_BOUND[0], A_BOUND[1])
                with tf.name_scope('local_grad'):
                    # 根据行动者网络的损失计算梯度
                    self.a_grads = tf.gradients(self.a_loss, self.a_params)
                    # 根据评论家网络的损失计算梯度
                    self.c_grads = tf.gradients(self.c_loss, self.c_params)

            with tf.name_scope('sync'):
                # 全局更新到本地
                with tf.name_scope('pull'):
                    self.pull_a_params_op = [l_p.assign(g_p) for l_p, g_p 
                                             in zip(self.a_params, globalAC.a_params)]
                    self.pull_c_params_op = [l_p.assign(g_p) for l_p, g_p 
                                             in zip(self.c_params, globalAC.c_params)]

                # 本地更新到全局
                with tf.name_scope('push'):
                    self.update_a_op = OPT_A.apply_gradients(zip(self.a_grads, globalAC.a_params))
                    self.update_c_op = OPT_C.apply_gradients(zip(self.c_grads, globalAC.c_params))


    def _build_net(self, scope):
        w_init = tf.random_normal_initializer(0., .1)
        with tf.variable_scope('actor'):
            l_a = tf.keras.layers.Dense(200, tf.nn.relu6, 
                                  kernel_initializer=w_init, name='la')(self.s)
            mu = tf.keras.layers.Dense(N_A, tf.nn.tanh, 
                                 kernel_initializer=w_init, name='mu')(l_a)
            sigma = tf.keras.layers.Dense(N_A, tf.nn.softplus, 
                                    kernel_initializer=w_init,
                                    name='sigma')(l_a)
            
        with tf.variable_scope('critic'):
            l_c = tf.keras.layers.Dense(100, tf.nn.relu6, kernel_initializer=w_init, name='lc')(self.s)
            # 状态值
            v = tf.keras.layers.Dense(1, kernel_initializer=w_init, name='v')(l_c)

        a_params = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, 
                                     scope=scope + '/actor')
        c_params = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, 
                                     scope=scope + '/critic')
        return mu, sigma, v, a_params, c_params

    def update_global(self, feed_dict):
        # 本地网络运行
        SESS.run([self.update_a_op, self.update_c_op], feed_dict)  # 将梯度应用到全局网络上

    def pull_global(self):
        # 本地网络运行
        SESS.run([self.pull_a_params_op, self.pull_c_params_op])  # 从本地网络获取更新后的
                                                                  # AC网络参数

    def choose_action(self, s):
        # 本地网络运行
        s = s[np.newaxis, :]
        return SESS.run(self.A, {self.s: s})[0]


# ==========================================

class Worker(object):
    def __init__(self, name, globalAC):
        self.name = name
        self.AC = ACNet(name, SESS, N_S, N_A, A_BOUND, OPT_A, OPT_C, globalAC=globalAC)
        if RENDER and name == 'W_0':
            self.env = gym.make('Pendulum-v1', render_mode="human")
        else:
            self.env = gym.make('Pendulum-v1')

    def work(self):
        # 声明使用全局变量
        global GLOBAL_RUNNING_R, GLOBAL_EP, GLOBAL_LOCK
        total_step = 1
        buffer_s, buffer_a, buffer_r = [], [], []        # 定义三个缓存数组: 状态、行为、回报

        while not COORD.should_stop() and GLOBAL_EP < MAX_GLOBAL_EP:
            s, _ = self.env.reset()
            ep_r = 0
            for ep_t in range(MAX_EP_STEP):
                if RENDER and self.name == 'W_0':
                    self.env.render()

                a = self.AC.choose_action(s)
                s_, r, terminated, truncated, info = self.env.step(a)
                # 当达到回合最大步数时强制终止
                done = terminated or truncated or ep_t==MAX_EP_STEP-1

                ep_r += r
                buffer_s.append(s)
                buffer_a.append(a)
                buffer_r.append((r + 8) / 8)              # 因为返回的回报都一样,现在进行标准化

                if total_step % UPDATE_GLOBAL_ITER == 0 or done:  # 更新全局并分配给本地网络
                    if done:
                        v_s_ = 0                         # 终止状态
                    else:
                        v_s_ = SESS.run(self.AC.v, {self.AC.s: s_[np.newaxis, :]})[0, 0]
                        
                    buffer_v_target = []
                    for r in buffer_r[::-1]:             # 反向遍历缓存r
                        v_s_ = r + GAMMA * v_s_
                        buffer_v_target.append(v_s_)
                    buffer_v_target.reverse()

                    buffer_s, buffer_a, buffer_v_target = np.vstack(buffer_s), np.vstack(buffer_a), np.vstack(
                        buffer_v_target)
                    feed_dict = {
                        self.AC.s: buffer_s,
                        self.AC.a_his: buffer_a,
                        self.AC.v_target: buffer_v_target,
                    }
                    self.AC.update_global(feed_dict)
                    buffer_s, buffer_a, buffer_r = [], [], []
                    self.AC.pull_global()

                s = s_
                total_step += 1
                if done:
                    with GLOBAL_LOCK:
                        if len(GLOBAL_RUNNING_R) == 0:       # 记录运行中的回合回报
                            GLOBAL_RUNNING_R.append(ep_r)
                        else:
                            # 对回报做一些特殊处理
                            GLOBAL_RUNNING_R.append(0.9 * GLOBAL_RUNNING_R[-1] + 0.1 * ep_r)
                        print(
                            f'{self.name:<5}  Ep: {GLOBAL_EP:<4}'
                            f'  | Ep_r: {GLOBAL_RUNNING_R[-1]:<10.2f}'
                        )
                        GLOBAL_EP += 1
                    break

# ==========================================


if __name__ == "__main__":
    SESS = tf.Session()

    with tf.device("/cpu:0"):
        OPT_A = tf.keras.optimizers.legacy.RMSprop(LR_A, name='RMSPropA')
        OPT_C = tf.keras.optimizers.legacy.RMSprop(LR_C, name='RMSPropC')
        GLOBAL_AC = ACNet(GLOBAL_NET_SCOPE, SESS, N_S, N_A, A_BOUND, OPT_A, OPT_C)
        workers = []
        # 创建 Worker
        for i in range(N_WORKERS):
            i_name = 'W_%i' % i                    # Worker命名
            workers.append(Worker(i_name, GLOBAL_AC))

    # 创建一个协调器来管理线程,保证所有线程都运行结束后再执行下面的操作
    COORD = tf.train.Coordinator()
    SESS.run(tf.global_variables_initializer())

    worker_threads = []
    for worker in workers:
        t = threading.Thread(target=worker.work)
        t.start()
        worker_threads.append(t)
    try:
        # 所有线程运行完毕之后再进行下面的操作,使用协调器进行线程管理
        COORD.join(worker_threads)
    except Exception:
        COORD.request_stop()
        raise
    finally:
        for t in worker_threads:
            t.join()
