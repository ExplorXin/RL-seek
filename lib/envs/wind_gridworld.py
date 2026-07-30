
import numpy as np
import time
import tkinter as tk

unit = 40
rows = 6
cols = 6

class MazeEnv(tk.Tk, object):
    def __init__(self):
        super(MazeEnv, self).__init__()
        self.action_space = [0,1,2,3]
        self.n_actions = len(self.action_space)
        self.title("风格子世界")

        self.geometry('{0}x{1}'.format(cols * unit, rows * unit))
        self.level = 1 #风力等级
        self._build_maze()

    def _build_maze(self):
        # 创建一个画布
        self.canvas = tk.Canvas(self, bg='white',
                                height=rows * unit,
                                width=cols * unit)
        
        # 在画布上画出列
        for c in range(0, cols * unit, unit):
            x0, y0, x1, y1 = c, 0, c, rows * unit
            self.canvas.create_line(x0, y0, x1, y1)

        # 在画布上画出行
        for r in range(0, rows * unit, unit):
            x0, y0, x1, y1 = 0, r, cols * unit, r
            self.canvas.create_line(x0, y0, x1, y1)

        # 创建探险者起始位置(默认为左下角)
        origin = np.array([20, 220])

        # 陷阱 1
        hell1_center = origin + np.array([1 * unit, -3 * unit])
        self.hell1 = self.canvas.create_rectangle(
            hell1_center[0] - 15, hell1_center[1] - 15,
            hell1_center[0] + 15, hell1_center[1] + 15,
            fill='black')
        # 陷阱 2
        hell2_center = origin + np.array([3 * unit, -3 * unit])
        self.hell2 = self.canvas.create_rectangle(
            hell2_center[0] - 15, hell2_center[1] - 15,
            hell2_center[0] + 15, hell2_center[1] + 15,
            fill='black')
        # 陷阱 3
        hell3_center = origin + np.array([0 * unit, -4 * unit])
        self.hell3 = self.canvas.create_rectangle(
            hell3_center[0] - 15, hell3_center[1] - 15,
            hell3_center[0] + 15, hell3_center[1] + 15,
            fill='black')
        # 陷阱 4
        hell4_center = origin + np.array([3 * unit, -4 * unit])
        self.hell4 = self.canvas.create_rectangle(
            hell4_center[0] - 15, hell4_center[1] - 15,
            hell4_center[0] + 15, hell4_center[1] + 15,
            fill='black')
        
        # 宝藏位置
        oval_center = origin + np.array([5 * unit, -4 * unit])
        self.oval = self.canvas.create_oval(
            oval_center[0] - 15, oval_center[1] - 15,
            oval_center[0] + 15, oval_center[1] + 15,
            fill='yellow')


        # 将探险者用矩形表示
        self.rect = self.canvas.create_rectangle(
            origin[0] - 15, origin[1] - 15,
            origin[0] + 15, origin[1] + 15,
            fill='red')

        # 将 2 级风道各块进行标记(灰色)
        num = 6
        for pint in range(num):
            if pint == 3 or pint == 4:
                continue
            wind = origin + np.array([3 * unit, -pint * unit])
            self.canvas.create_rectangle(
                wind[0] - 20, wind[1] - 20,
                wind[0] + 20, wind[1] + 20,
                fill='Gainsboro')
        # 画布展示
        self.canvas.pack()


    def get_terminal_coords(self):
        return [
            self.canvas.coords(self.oval),
            self.canvas.coords(self.hell1),
            self.canvas.coords(self.hell2),
            self.canvas.coords(self.hell3),
            self.canvas.coords(self.hell4),
        ]

    def is_terminal(self, s):
        targets = self.get_terminal_coords()
        return True if s in targets else False
    
    # 判断当前状态是否在风道
    def judge_wind(self, observation):
        # 求出中心点坐标
        x = (observation[0] + observation[2]) / 2
        # 当横坐标为 140 时为风道
        return True if x==140 else False
    
    def render(self):
        time.sleep(0.1)
        self.update()

    # 根据当前的状态重置画布(为了展示动态效果)
    def reset(self, render=True):
        self.update()

        # 是否渲染过程(延时)
        if render == True:
            time.sleep(0.5)

        self.canvas.delete(self.rect)
        origin = np.array([20, 220])
        self.rect = self.canvas.create_rectangle(
            origin[0] - 15, origin[1] - 15,
            origin[0] + 15, origin[1] + 15,
            fill='red')
        return self.canvas.coords(self.rect)

# 根据当前行为,确认下一步的位置
    def step(self, action):
        s = self.canvas.coords(self.rect)
        # 基础行动
        base_action = np.array([0, 0])
        if action == 0 and s[1]>unit:                  # 上
            base_action[1] -= unit
        elif action == 1 and s[1] < (rows - 1) * unit: # 下
            base_action[1] += unit
        elif action == 2 and s[0] > unit:              # 左
            base_action[0] -= unit
        elif action == 3 and s[0] < (cols - 1) * unit: # 右
            base_action[0] += unit

        # 在画布上将探险者移动到下一位置
        self.canvas.move(self.rect, base_action[0], base_action[1])
        # 重新渲染整个界面
        s_ = self.canvas.coords(self.rect)

        def results(s_):
            oval_flag = False
            # 根据当前位置来获得回报值及是否终止
            if s_ == self.canvas.coords(self.oval):
                reward = 10
                done = True
                oval_flag = True
            elif s_ in [self.canvas.coords(self.hell1), 
                        self.canvas.coords(self.hell2),
                        self.canvas.coords(self.hell3), 
                        self.canvas.coords(self.hell4)]:
                reward = -10
                done = True
            else:
                reward = -1
                done = False
            return reward, done, oval_flag
        reward, done, oval_flag = results(s_)
        
        # 考虑风道情况
        if self.judge_wind(s):
            if action==0 and s_[1]>unit and (not done):
                self.canvas.move(self.rect, base_action[0], -unit)
                s_ = self.canvas.coords(self.rect)

                reward_2, done_2, oval_flag_2 = results(s_)

                reward = reward_2 if done_2 else reward
                done = done_2
                oval_flag = oval_flag_2
            # 风道风向向上,智能体在风道向下走时会进行惩罚(回报会在原基础上减少 0.1)
            if action==1:
                reward -= 0.1


        return s_, reward, done, oval_flag


    # 根据传入策略进行界面的渲染
    def render_by_policy(self, policy_grid):
        self.canvas.delete("policy_arrow")

        pixels = 40
        origin = 20
        arrow_len = 12

        for i in range(policy_grid.shape[0]):
            for j in range(policy_grid.shape[1]):
                action = policy_grid[i, j]
                cx = j * pixels + origin
                cy = i * pixels + origin

                if action == -1:
                    continue

                for a in action:
                    if a == 0:    # 上
                        dx, dy = 0, -arrow_len
                    elif a == 1:  # 下
                        dx, dy = 0, arrow_len
                    elif a == 2:  # 左
                        dx, dy = -arrow_len, 0
                    elif a == 3:  # 右
                        dx, dy = arrow_len, 0
                    else:
                        continue

                    self.canvas.create_line(
                        cx, cy, cx + dx, cy + dy,
                        arrow='last', arrowshape=(8, 10, 4),
                        fill='blue', tags='policy_arrow', width=2)

        self.render()

