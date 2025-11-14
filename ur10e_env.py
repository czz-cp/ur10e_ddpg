"""
UR10e强化学习环境设置
"""
import numpy as np

class envCube:
    dt = 0.03        #转动的参考时间 六个转轴最大转速为正负180°/s,0.03s可以转动正负5.4度，也就是正负0.094弧度

#action_bound0-action_bound5对应theta1-theta6的action的每帧动作范围
#UR10e由于质量更大，适当调整动作范围
    action_bound0 = [-0.015, 0.015]  # 转动角每step的转动范围
    action_bound1 = [-0.015, 0.015]
    action_bound2 = [-0.015, 0.015]
    action_bound3 = [-0.015, 0.015]
    action_bound4 = [-0.015, 0.015]
    action_bound5 = [-0.015, 0.015]

#arminfo_bound0-arminfo_bound5对应theta1-theta6的角度可取值范围，调整为UR10e规格
    arminfo_bound0 = [-2 * np.pi, 2 * np.pi]       # shoulder_pan_joint (基座旋转)
    arminfo_bound1 = [-np.pi, np.pi]               # shoulder_lift_joint (大臂抬升，UR10e范围更大)
    arminfo_bound2 = [-np.pi/2, np.pi/2]           # elbow_joint (肘部旋转)
    arminfo_bound3 = [-2 * np.pi, 2 * np.pi]       # wrist_1_joint
    arminfo_bound4 = [-2 * np.pi, 2 * np.pi]       # wrist_2_joint
    arminfo_bound5 = [-2 * np.pi, 2 * np.pi]       # wrist_3_joint

    state_dim = 13               #DDPG算法的状态空间，6个theta，1个目标位置x，y，z，1个末端点到目标的x,y,z，1个是否触碰到目标，6+3+3+1
    action_dim = 6
    # UR10e有更大的工作空间，调整目标位置以匹配XML设置
    GOAL = {'x': 0.8, 'y': 0.6, 'z': 0.7}
    POINT0 = {'x': 1.5, 'y': 0., 'z': 1.2}
    POINT1 = {'x': 2.5, 'y': 0., 'z': 1.2}
    POINT2 = {'x': 3.5, 'y': 0., 'z': 1.2}
    END_POINT = {'x': 0.8, 'y': 0.6, 'z': 0.7}

    def __init__(self):
        """
        初始化6个旋转角度为0,目标点位置为0
        """
        self.arm_info = np.zeros(6, dtype=[('theta', np.float32)])
        self.target_info = np.zeros(3, dtype=[('target_loc', np.float32)])
        self.on_goal = False
        self.on_goal_count = 0

    def reset(self):
        self.episode_step = 0

        # 初始化每回合开始的目标位置，随机生成在机械臂工作范围内
        # 机械臂基座半径范围1米，z范围0-1.0米
        radius = np.random.uniform(0.3, 1.0)  # 半径范围：0.3-1.0米（避免太近或太远）
        angle = np.random.uniform(0, 2 * np.pi)  # 随机角度
        height = np.random.uniform(0.1, 1.0)   # z范围：0.1-1.0米（避免地面和过高）

        self.target_info['target_loc'][0] = radius * np.cos(angle)  # x坐标
        self.target_info['target_loc'][1] = radius * np.sin(angle)  # y坐标
        self.target_info['target_loc'][2] = height                 # z坐标

        # 初始化每回合开始各个关节的位置，固定位置
        self.arm_info['theta'][0] = 0
        self.arm_info['theta'][1] = 0
        self.arm_info['theta'][2] = 0
        self.arm_info['theta'][3] = 0
        self.arm_info['theta'][4] = 0
        self.arm_info['theta'][5] = 0
        # 初始化每回合开始各个关节的位置，随机位置
        # self.arm_info['theta'][0] = 2 * np.pi * np.random.rand(1)
        # self.arm_info['theta'][1] = np.pi * np.random.rand(1)
        # self.arm_info['theta'][2] = np.pi * np.random.rand(1)
        # self.arm_info['theta'][3] = np.pi * np.random.rand(1)
        # self.arm_info['theta'][4] = np.pi * np.random.rand(1)
        # self.arm_info['theta'][5] = np.pi * np.random.rand(1)

        reset_state = np.concatenate((self.arm_info['theta'], self.target_info['target_loc']))
        return reset_state

    def step(self, action, target_position, goal=False,  end_point=False, point0=False, point1 = False, point2 = False):
        """
        输入动作，目标位置，末端点位置
        输出下一个状态，该动作奖励值，是否完成动作
        :param action:[theta1, theta2, theta3, theta4, theta5,theta6]
        :param goal: {'x':目标x坐标, 'y':目标y坐标, 'z':目标z坐标}
        :param obj: {'x':末端点x坐标, 'y':末端点y坐标, 'z':末端点z坐标}
        :return:[状态[theta1, theta2, theta3], 碰到目标的奖励reward, 是否已经完成done]
        """
        self.episode_step += 1

        done = False
        r = 0
        #上一个状态值（角度）加上动作值乘以时间，得出下一个角度的状态值
        self.arm_info['theta'] += action
        self.arm_info['theta'][0] = np.clip(self.arm_info['theta'][0], *self.arminfo_bound0)
        self.arm_info['theta'][1] = np.clip(self.arm_info['theta'][1], *self.arminfo_bound1)
        self.arm_info['theta'][2] = np.clip(self.arm_info['theta'][2], *self.arminfo_bound2)
        self.arm_info['theta'][3] = np.clip(self.arm_info['theta'][3], *self.arminfo_bound3)
        self.arm_info['theta'][4] = np.clip(self.arm_info['theta'][4], *self.arminfo_bound4)
        self.arm_info['theta'][5] = np.clip(self.arm_info['theta'][5], *self.arminfo_bound5)

        s = np.concatenate((self.arm_info['theta'], target_position))

        # 参数初始化，在本例程中point0，point1，point2均使用不上

        if not goal:
            self.goal = self.GOAL
        else:
            self.goal = goal
        if not end_point:
            self.end_point = self.END_POINT
        else:
            self.end_point = end_point
        if not point0:
            self.point0 = self.POINT0
        else:
            self.point0 = point0
        if not point1:
            self.point1 = self.POINT1
        else:
            self.point1 = point1
        if not point2:
            self.point2 = self.POINT2
        else:
            self.point2 = point2

        #feature enginering
        # dist1 = np.array([self.goal['x'] - self.point0['x'], self.goal['y'] - self.point0['y'], self.goal['z'] - self.point0['z']])
        # dist2 = np.array([self.goal['x'] - self.point1['x'], self.goal['y'] - self.point1['y'], self.goal['z'] - self.point1['z']])
        # dist3 = np.array([self.goal['x'] - self.point2['x'], self.goal['y'] - self.point2['y'], self.goal['z'] - self.point2['z']])
        dist4 = np.array([self.goal['x'] - self.end_point['x'], self.goal['y'] - self.end_point['y'], self.goal['z'] - self.end_point['z']])

        dist5 = [(self.goal['x'] - self.end_point['x']), (self.goal['y'] - self.end_point['y']), (self.goal['z'] - self.end_point['z'])]
        r = -np.sqrt(dist5[0] ** 2 + dist5[1] ** 2 + dist5[2] ** 2)

        if abs(self.goal['x'] - self.end_point['x']) <= 0.02:
            if abs(self.goal['y'] - self.end_point['y']) <= 0.02:
                if abs(self.goal['z'] - self.end_point['z']) <= 0.02:
                    r += 10
                    self.on_goal = True
                    self.on_goal_count += 1
                    if self.on_goal_count>100:                                #将on_goal设置过短会导致一次成功的触碰之后，reward为0异常
                        self.on_goal_count = 0
                        done = True

        if self.episode_step >= 1000:
            done = True

        # s = np.concatenate((s, dist1, dist2, dist3, dist4, [1. if self.on_goal else 0.]))
        s = np.concatenate((s, dist4, [1. if self.on_goal else 0.]))
        self.on_goal = False
        return s, r, done

    def sample_action(self):
        """
        进行一个随机操作，随机
        :return:
        """
        return np.random.rand(5) - 0.5

if __name__ == '__main__':

    env = envCube()
    env.reset()
    print(env.target_info['target_loc'])





