# import tensorflow as tf
import tensorflow._api.v2.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
import random
from collections import deque

# 全局变量
GAME = 'bird'
ACTIONS = 2            # number of valid actions  动作空间（上，下）
GAMMA = 0.99           # decay rate of past observations

OBSERVE = 100.         # 正式训练之前需要观察的时间步
EXPLORE = 200000.
FINAL_EPSILON = 0.001  # epsilon的最终值 0.001
INITIAL_EPSILON = 0.01 # epsilon起始值 0.01

REPLAY_MEMORY = 50000  # 记忆库大小
BATCH = 32             # minibatch的大小
FRAME_PER_ACTION = 1   # 套减率
lr = 1e-3

UPDATE_TIME = 100

try:
    tf.mul
except:
    # TensorFlow 新版本中使用 tf.multiply 替代 tf.mul
    tf.mul = tf.multiply

class BrainDQN:
    def __init__(self):
        self.sess = tf.InteractiveSession()
        # 初始化 D 的内存
        self.replayMemory = deque()

        # 初始化参数
        self.timeStep = 0
        self.epsilon  = INITIAL_EPSILON
        self.saved    = 0
        self.actions  = ACTIONS

        # 初始化 Q 网络
        (self.stateInput, self.QValue, 
         self.W_conv1, self.b_conv1, 
         self.W_conv2, self.b_conv2, 
         self.W_conv3, self.b_conv3, 
         self.W_fc1, self.b_fc1, 
         self.W_fc2, self.b_fc2) = self.createNetwork()

        self.createTrainingMethod()
        
        # 初始化目标 Q 网络
        # (self.stateInputT, self.QValueT, 
        #  self.W_conv1T, self.b_conv1T, 
        #  self.W_conv2T, self.b_conv2T, 
        #  self.W_conv3T, self.b_conv3T, 
        #  self.W_fc1T, self.b_fc1T, 
        #  self.W_fc2T, self.b_fc2T) = self.createTargetNetwork()

         
        # self.createTargetNetworkOperation = [
        #     self.W_conv1T.assign(self.W_conv1), 
        #     self.b_conv1T.assign(self.b_conv1),
        #     self.W_conv2T.assign(self.W_conv2), 
        #     self.b_conv2T.assign(self.b_conv2), 
        #     self.W_conv3T.assign(self.W_conv3), 
        #     self.b_conv3T.assign(self.b_conv3),
        #     self.W_fc1T.assign(self.W_fc1), 
        #     self.b_fc1T.assign(self.b_fc1),
        #     self.W_fc2T.assign(self.W_fc2), 
        #     self.b_fc2T.assign(self.b_fc2)]
        

        # 存储或加载训练权重文件
        self.saver = tf.train.Saver()
        self.sess.run(tf.initialize_all_variables())
        
        checkpoint = tf.train.get_checkpoint_state("saved_networks")
        if checkpoint and checkpoint.model_checkpoint_path:
            checkpoint_path = checkpoint.model_checkpoint_path
            self.saver.restore(self.sess, checkpoint_path)
            print("Successfully loaded:", checkpoint_path)
            self.saved = int(checkpoint_path.split('-')[-1])
        else:
            print("Could not find old network weights")


    def weight_variable(self, shape):
        initial = tf.truncated_normal(shape, stddev = 0.01)
        return tf.Variable(initial)

    def bias_variable(self, shape):
        initial = tf.constant(0.01, shape = shape)
        return tf.Variable(initial)

    def conv2d(self, x, W, stride):
        return tf.nn.conv2d(x, W, strides = [1, stride, stride, 1], padding = "SAME")

    def max_pool_2x2(self, x):
        return tf.nn.max_pool(x, ksize = [1, 2, 2, 1], strides = [1, 2, 2, 1], padding = "SAME")
    
    def createNetwork(self):
        # 网络权重
        W_conv1 = self.weight_variable([8, 8, 4, 32])
        b_conv1 = self.bias_variable([32])

        W_conv2 = self.weight_variable([4, 4, 32, 64])
        b_conv2 = self.bias_variable([64])

        W_conv3 = self.weight_variable([3, 3, 64, 64])
        b_conv3 = self.bias_variable([64])

        W_fc1 = self.weight_variable([1600, 512])
        b_fc1 = self.bias_variable([512])

        W_fc2 = self.weight_variable([512, self.actions])
        b_fc2 = self.bias_variable([self.actions])

        # 输入层
        stateInput = tf.placeholder("float", [None, 80, 80, 4])

        # 隐藏层
        h_conv1 = tf.nn.relu(self.conv2d(stateInput, W_conv1, 4) + b_conv1)
        h_pool1 = self.max_pool_2x2(h_conv1)

        h_conv2 = tf.nn.relu(self.conv2d(h_pool1, W_conv2, 2) + b_conv2)
        # h_pool2 = self.max_pool_2x2(h_conv2)

        h_conv3 = tf.nn.relu(self.conv2d(h_conv2, W_conv3, 1) + b_conv3)
        # h_pool3 = self.max_pool_2x2(h_conv3)

        # h_pool3_flat = tf.reshape(h_pool3, [-1, 256])
        h_conv3_flat = tf.reshape(h_conv3, [-1, 1600])

        h_fc1 = tf.nn.relu(tf.matmul(h_conv3_flat, W_fc1) + b_fc1)
        
        # 求出Q值
        QValue = tf.matmul(h_fc1, W_fc2) + b_fc2
        return (stateInput, QValue, 
                W_conv1, b_conv1, 
                W_conv2, b_conv2, 
                W_conv3, b_conv3, 
                W_fc1, b_fc1, 
                W_fc2, b_fc2)


    # def createTargetNetwork(self):
    #     self.sess.run(self.createTargetNetworkOperation)

    def createTrainingMethod(self):
        # define the cose function
        self.actionInput = tf.placeholder("float", [None, self.actions])
        self.yInput = tf.placeholder("float", [None])
        # 计算行为值函数Q
        Q_Action = tf.reduce_sum(tf.mul(self.QValue, self.actionInput), 
                                        reduction_indices = 1)
        # 定义损失函数 cost
        self.cost = tf.reduce_mean(tf.square(self.yInput - Q_Action))
        #定义优化函数
        self.trainStep = tf.train.AdamOptimizer(lr).minimize(self.cost)


    def setInitState(self, observation):
        self.currentState = np.stack((observation, observation, observation, observation), axis = 2)


    def getAction(self):
        # choose an action epsilon greedily
        QValue = self.QValue.eval(feed_dict = 
                                  {self.stateInput: [self.currentState]})[0]
        action = np.zeros(self.actions)
        action_index = 0
        if self.timeStep % FRAME_PER_ACTION == 0:
            if random.random() <= self.epsilon:
                print("==========Random Action==========")
                action_index = random.randrange(self.actions)
                # action[action_index] = 1
                action[random.randrange(ACTIONS)] = 1
            else:
                action_index = np.argmax(QValue)
                action[action_index] = 1
        else:
            action[0] = 1

        # 改变 epsilon
        if self.epsilon > FINAL_EPSILON and self.timeStep > OBSERVE:
            self.epsilon -= (INITIAL_EPSILON - FINAL_EPSILON) / EXPLORE
        return action, action_index, QValue


    def setPerception(self, nextObservation, action, reward, terminal, action_index, QValue):
        # newState = np.append(nextObservation, self.currentState[:, :, 1:], axis=2)
        newState = np.append(nextObservation, self.currentState[:, :, :3], axis=2)

        self.replayMemory.append((self.currentState, action, reward, newState, terminal))
        if len(self.replayMemory) > REPLAY_MEMORY:
            self.replayMemory.popleft()

        if self.timeStep > OBSERVE:
            # 训练网络
            self.trainQNetwork()

        self.currentState = newState
        self.timeStep += 1

        state = ""
        if self.timeStep <= OBSERVE:
            state = "observe"
        elif self.timeStep > OBSERVE and self.timeStep <= OBSERVE + EXPLORE:
            state = "explore"
        else:
            state = "train"


        print(f'{"TIMESTEP":<9} {self.timeStep:<15}'
              f'{"/ STATE:":>10}{state:<9}'
              f'{"/ EPSILON:":>14} {self.epsilon:<12.7e}'
              f'{"/ ACTION:":>12} {action_index:<2}'
              f'{"/ REWARD:":>12} {reward:<5}'
              f'{"/ Q_MAX:":>12} {np.max(QValue):<12.7e}')



    def trainQNetwork(self):
        # 第1步:从记忆库中获取随机 minibatch
        minibatch = random.sample(self.replayMemory, BATCH)

        state_batch  = [data[0] for data in minibatch]
        action_batch = [data[1] for data in minibatch]
        reward_batch = [data[2] for data in minibatch]
        nextState_batch = [data[3] for data in minibatch]

        # 第2步:计算 y
        # y_batch = []
        # QValue_batch = self.QValueT.eval(feed_dict = {self.stateInputT: nextState_batch})
        # for i in range(0, BATCH):
        #     terminal = minibatch[i][4]
        #     if terminal:
        #         y_batch.append(reward_batch[i])
        #     else:
        #         y_batch.append(reward_batch[i] + GAMMA * np.max(QValue_batch[i]))

        y_batch = []
        QValue_batch = self.QValue.eval(feed_dict = 
                                         {self.stateInput: nextState_batch})
        
        for i in range(0, BATCH):
            terminal = minibatch[i][4]
            # if terminal, only equals reward
            if terminal:
                y_batch.append(reward_batch[i])
            else:
                y_batch.append(reward_batch[i] + GAMMA * np.max(QValue_batch[i]))

        # 执行优化函数
        self.trainStep.run(feed_dict = {
            self.yInput: y_batch,
            self.actionInput: action_batch,
            self.stateInput: state_batch
        })

        # 每 10000 次迭代保存当前训练节点
        if (self.timeStep + self.saved) % 10000 == 0:
            self.saver.save(self.sess, 'saved_networks/' + GAME + '-dqn', global_step = (self.saved + self.timeStep))
        
        # if self.timeStep % UPDATE_TIME == 0:
        #     self.createTargetNetwork()




