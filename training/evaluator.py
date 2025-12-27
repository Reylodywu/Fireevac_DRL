import time
import numpy as np
import torch
import os
from MASAC_PER import MASAC
from MADDPG_PER import MADDPG
from envs.fire_evac_env import FireEvacuationParallelEnv


class MATester:
    def __init__(self, args):
        self.args = args
        self.device = args.device
        self.env = FireEvacuationParallelEnv(
            n_agents=args.n_agents,
            grid_size_x=args.grid_size_x,
            grid_size_y=args.grid_size_y,
            action_bound=args.action_bound,
            render_mode="human"  # 强制 human 模式用于观看
        )

    def test(self):
        # 1. 准备环境参数
        self.env.reset()
        state_dims = []
        action_dims = []
        for agent in self.env.agents:
            state_dims.append(self.env.observation_space(agent).shape[0])
            action_dims.append(self.env.action_space(agent).shape[0])

        critic_input_dim = sum(state_dims) + sum(action_dims)

        # 2. 根据算法类型实例化 Agent (仅用于加载参数)
        # 注意：测试阶段 learning rate 可以设为 0
        agent = None
        if self.args.algo == 'masac':
            print("🚀 Initializing MASAC Agent for Testing...")
            agent = MASAC(
                env=self.env,
                device=self.device,
                actor_lr=0, critic_lr=0,  # 测试不需要 LR
                hidden_dim=self.args.hidden_dim,
                state_dims=state_dims,
                action_dims=action_dims,
                critic_input_dim=critic_input_dim,
                gamma=self.args.gamma,
                tau=self.args.tau,
                action_bound=self.args.action_bound,
                num_ensembles=self.args.num_ensembles,
                alpha_lr=0
            )
        elif self.args.algo == 'maddpg':
            print("🚀 Initializing MADDPG Agent for Testing...")
            agent = MADDPG(
                env=self.env,
                device=self.device,
                actor_lr=0, critic_lr=0,
                hidden_dim=self.args.hidden_dim,
                state_dims=state_dims,
                action_dims=action_dims,
                critic_input_dim=critic_input_dim,
                gamma=self.args.gamma,
                tau=self.args.tau,
                action_bound=self.args.action_bound,
                num_ensembles=self.args.num_ensembles,
                exploration_noise=0.0  # 测试不需要噪声
            )
        else:
            raise ValueError(f"Unknown algorithm: {self.args.algo}")

        # 3. 加载 Checkpoint
        path = self.args.load_path
        if not os.path.exists(path):
            print(f"❌ Checkpoint not found: {path}")
            return

        print(f"Loading model from: {path}")
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        agent.load_state_dict(checkpoint['model_state_dict'])

        # 4. 开始测试循环
        print(f"Starting evaluation for {self.args.eval_episodes} episodes...")
        success_count = 0

        for ep in range(self.args.eval_episodes):
            obs, _ = self.env.reset()
            ep_reward = 0
            steps = 0

            # 渲染初始状态
            self.env.render()
            time.sleep(0.5)  # 稍微停顿一下以便看清开始位置

            for _ in range(self.args.episode_length):
                # 两个算法的 take_action 接口已统一
                actions = agent.take_action(obs, explore=False)

                obs, reward, term, trunc, info = self.env.step(actions)

                rewards_sum = sum(reward.values())
                ep_reward += rewards_sum
                steps += 1

                self.env.render()
                time.sleep(0.05)  # 控制播放速度

                if all(term.values()):
                    print(f"Episode {ep + 1}: Success! Steps: {steps}, Reward: {ep_reward:.2f}")
                    success_count += 1
                    break
                if all(trunc.values()):
                    print(f"Episode {ep + 1}: Timeout. Reward: {ep_reward:.2f}")
                    break

            # 如果没 break 也是一种结束
            if not (all(term.values()) or all(trunc.values())):
                print(f"Episode {ep + 1}: Finished (Max Steps). Reward: {ep_reward:.2f}")

            # 回合结束稍微停顿
            time.sleep(0.5)

        print(f"Success Rate: {success_count}/{self.args.eval_episodes}")
        self.env.close()