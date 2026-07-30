import game.wrapped_flappy_bird as game
from BrainDQN_Nature import BrainDQN

import numpy as np
import cv2

def preprocess(observation):
    # 灰度化
    observation = cv2.cvtColor(cv2.resize(observation, (80,80)), 
                               cv2.COLOR_BGR2GRAY)
    # 二值化
    ret, observation = cv2.threshold(observation, 
                                     1, 255, cv2.THRESH_BINARY)
    return np.reshape(observation ,(80,80,1))

def playFlappyBird():
    # step 1:初始化 BrainDQN
    brain = BrainDQN()
    
    # step 2: 初始化游戏状态
    flappyBird = game.GameState()

    # step 3: 开始游戏
    # 获取初始化状态
    action0 = np.array([1,0])
    observation0, reward0, terminal = flappyBird.frame_step(action0)

    observation0 = cv2.cvtColor(cv2.resize(observation0, (80,80)), 
                                           cv2.COLOR_BGR2GRAY)
    ret, observation0 =cv2.threshold(observation0, 1, 255, cv2.THRESH_BINARY)
    brain.setInitState(observation0)

    # 运行游戏
    while 1!=0:
        action, action_index, QValue = brain.getAction()

        nextObservation, reward, terminal = flappyBird.frame_step(action)
        nextObservation = preprocess(nextObservation)
        
        brain.setPerception(nextObservation, action, reward, terminal, action_index, QValue)

def main():
    playFlappyBird()
if __name__ == '__main__':
    main()