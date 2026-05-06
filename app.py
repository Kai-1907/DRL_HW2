import numpy as np
import matplotlib.pyplot as plt

# 環境參數設定
GRID_HEIGHT = 4
GRID_WIDTH = 12
START = (3, 0)
GOAL = (3, 11)
CLIFF = [(3, i) for i in range(1, 11)]

# 強化學習參數
EPSILON = 0.1
ALPHA = 0.1
GAMMA = 0.9
EPISODES = 500
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 上, 下, 左, 右

class CliffWalking:
    def __init__(self, algorithm='q-learning'):
        self.q_table = np.zeros((GRID_HEIGHT, GRID_WIDTH, len(ACTIONS)))
        self.algorithm = algorithm

    def choose_action(self, state):
        if np.random.rand() < EPSILON:
            return np.random.choice(len(ACTIONS))
        else:
            return np.argmax(self.q_table[state])

    def step(self, state, action):
        next_state = (state[0] + ACTIONS[action][0], state[1] + ACTIONS[action][1])
        next_state = (max(0, min(GRID_HEIGHT - 1, next_state[0])),
                      max(0, min(GRID_WIDTH - 1, next_state[1])))
        
        if next_state in CLIFF:
            return START, -100, False
        if next_state == GOAL:
            return next_state, -1, True
        return next_state, -1, False

    def train(self):
        episode_rewards = []
        for _ in range(EPISODES):
            state = START
            total_reward = 0
            action = self.choose_action(state)
            
            while state != GOAL:
                next_state, reward, done = self.step(state, action)
                next_action = self.choose_action(next_state)
                
                # 更新邏輯差異
                if self.algorithm == 'q-learning':
                    best_next_action = np.argmax(self.q_table[next_state])
                    td_target = reward + GAMMA * self.q_table[next_state][best_next_action]
                else: # sarsa
                    td_target = reward + GAMMA * self.q_table[next_state][next_action]
                
                self.q_table[state][action] += ALPHA * (td_target - self.q_table[state][action])
                
                state = next_state
                action = next_action
                total_reward += reward
                if done: break
            episode_rewards.append(total_reward)
        return episode_rewards

def smooth_data(data, window_size=10):
    """計算移動平均以平滑數據[cite: 1]"""
    if len(data) < window_size:
        return data
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

# 執行實驗
q_learning_agent = CliffWalking(algorithm='q-learning')
sarsa_agent = CliffWalking(algorithm='sarsa')

q_rewards = q_learning_agent.train()
sarsa_rewards = sarsa_agent.train()

# 執行平滑處理 (設定視窗大小為 10)[cite: 1]
q_rewards_smoothed = smooth_data(q_rewards, window_size=10)
sarsa_rewards_smoothed = smooth_data(sarsa_rewards, window_size=10)

# 繪製結果比較圖[cite: 1]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))

# 上圖：原始數據 (呈現訓練中的風險與震盪)[cite: 1]
ax1.plot(q_rewards, label='Q-Learning (Original)', color='red', alpha=0.5)
ax1.plot(sarsa_rewards, label='SARSA (Original)', color='teal', alpha=0.5)
ax1.set_xlabel('Episodes')
ax1.set_ylabel('Total Reward')
ax1.set_title('Original Training Performance (High Variance)')
ax1.legend()
ax1.set_ylim(-100, 0)

# 下圖：平滑數據 (呈現長期收斂趨勢)[cite: 1]
ax2.plot(q_rewards_smoothed, label='Q-Learning (Smoothed)', color='red', linewidth=2)
ax2.plot(sarsa_rewards_smoothed, label='SARSA (Smoothed)', color='teal', linewidth=2)
ax2.set_xlabel('Episodes')
ax2.set_ylabel('Total Reward')
ax2.set_title('Smoothed Performance (10-Episode Moving Average)')
ax2.legend()
ax2.set_ylim(-100, 0)

plt.tight_layout()
plt.show()