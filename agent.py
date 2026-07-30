import flappy_bird_gymnasium
import gymnasium as gym
import torch
from dqn import DQN
from experience_replay import ReplayMemory    # we will use it at training time
import itertools
import yaml
import torch.nn as nn
import torch.optim as optim
import random
import os
import argparse


# Device setup
if torch.backends.mps.is_available():     # check for GPU in mac
    device='mps'
elif torch.cuda.is_available():
    device="cuda"
else:
    device="cpu"

# if its training take so much time in VS code then switch to google colab and choose runtime as T4 (GPU)

# make a directory to store q values for best model during training
RUNS_DIR= "runs"
os.makedirs(RUNS_DIR, exist_ok=True)   # creating a directory



class Agent:
    def __init__(self, param_set):
        self.param_set=param_set
        with open("parameters.yaml", "r") as f:
            all_param_set= yaml.safe_load(f)   # extract all parameters
            params= all_param_set[param_set]    # storing our required parameters

        # to save these parameters for Agent class so agent can access it 
        self.alpha=params["alpha"]
        self.env_id=params["env_id"]
        self.epsilon_min=params["epsilon_min"]
        self.epsilon_init=params["epsilon_init"]
        self.epsilon_decay=params["epsilon_decay"]
        self.replay_memory_size=params["replay_memory_size"]
        self.mini_batch_size=params["mini_batch_size"]
        self.network_sync_rate=params["network_sync_rate"]
        self.gamma=params["gamma"]
        self.reward_threshold=params["reward_threshold"]

        # we will use these 2 in Neural netwroks later 
        self.loss=nn.SmoothL1Loss()    # previous: MSELoss()- overreacted
        self.optimizer= None    # later we wil update with Adam

        # record the logs
        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")  # stores logs 
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.pt")  # stores model


    # for training or testing we will use run() function
    def run(self, is_training=True, render=False):
        # setup environment
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None)  #use_lidar=True: laser light

        # define policy
        num_states=env.observation_space.shape[0]   # input dim for NN .shape[0] -> 12 numbers in state
        num_actions= env.action_space.n             # output dim for NN .n -> No. of actions

        policy_dqn=DQN(num_states, num_actions).to(device) # to(device) will pick GPU if available

        

        if is_training:
            memory=ReplayMemory(self.replay_memory_size)    # later we will make it dynamic
            epsilon =  self.epsilon_init

            # target network 
            target_dqn=DQN(num_states, num_actions).to(device)
            # we have to load the parameters (wt & bias) from policy_dqn
            # creating a copy of policy network 
            target_dqn.load_state_dict(policy_dqn.state_dict())
            # we need to do this step after every network_sync_rate steps

            steps=0
            self.optimizer= optim.Adam(policy_dqn.parameters(), lr=self.alpha)

            # track best rewards to for logs and model saving 
            best_reward= float("-inf")    # initializing with - infinity

        else: 
            # testing mode
            # will load best model here-- load best policy 
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
            policy_dqn.eval()


        for episode in range(50_000):  # it was itertool.count()

            state, _ = env.reset()

            # converting state, action, next_state, reward to tensore -- to feed NN
            state = torch.tensor(state, dtype=torch.float, device=device)


            episode_reward=0
            done = False

            # this whole while block is for 1 episode    
            while (not done and episode_reward < self.reward_threshold):

                # defining the greedy policy 
                if is_training and random.random() < epsilon: 
                    action = env.action_space.sample()     # taking the action --exploration
                    action = torch.tensor(action, dtype=torch.long, device=device)
                    
                else: 
                    with torch.no_grad(): # bcz no training will happen so save time n memory
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()          # taking action -- exploitation
                        # bcz action is 1D to pass it to dqn we need 2D : used unsqueezed then to again get it as action we need 1D so squeezed it again

                

                next_state, reward, terminated, truncated, _ = env.step(action.item())
                done = terminated or truncated
                # executing the action -- .item() is required bcz extracting from tensors
                # we will only use terminated as=> done here -- no truncated

                episode_reward += reward

                # creating tensors
                # reward shaping
                if reward > 0:
                    reward = 10.0     # passing a pipe
                else:
                    reward = -1.0     # small penalty per frame

                reward = torch.tensor(reward, dtype=torch.float, device=device)
                next_state = torch.tensor(next_state, dtype=torch.float, device=device)


                # during training we need to add more samples
                if is_training:
                        memory.append((state, action, next_state, reward, done))  # mam wrote new_state # stpring no of experiences in the memory

                        steps += 1

                        # train after EVERY step (not once per episode)
                        if len(memory) > self.mini_batch_size:
                            mini_batch = memory.sample(self.mini_batch_size)
                            self.optimize(mini_batch, policy_dqn, target_dqn)

                            # sync the target network
                            if steps > self.network_sync_rate:
                                target_dqn.load_state_dict(policy_dqn.state_dict())
                                steps = 0   # reseting so again it can start the count

                state= next_state
                

            
            print(f" Episode: {episode +1 } with Total Reward: {episode_reward} and Epsilon: {epsilon} ")
            if is_training:
                if episode % 50 == 0:
                    with open(self.LOG_FILE, 'a') as f:
                        f.write(f"Episode {episode+1}, Reward: {episode_reward}\n")

           
                # we want the epsilon decay after every episode. if we do after every step then it will decay very fast.
                epsilon= max(epsilon * self.epsilon_decay , self.epsilon_min)

                if episode_reward > best_reward:
                    log_msg= f"Best Reward: {episode_reward} for Episode: {episode +1}"

                    # saving the logs
                    with open(self.LOG_FILE, 'a') as f:
                        f.write(log_msg + '\n')

                    # Save the model
                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)

                    # update the best reward
                    best_reward = episode_reward

            # env.close()     # manually stop

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # get experiences batch wise 
        states, actions, next_states, rewards, terminations = zip(*mini_batch)

        states= torch.stack(states)
        actions= torch.stack(actions)
        next_states= torch.stack(next_states)
        rewards= torch.stack(rewards)
        terminations= torch.tensor(terminations, dtype=torch.float, device=device) # terminations is a boolian so had to convert to float tensors explicitly

        # calculate y_true -- target (Q value)  if terminations=true => zero
        # Double DQN: policy_dqn picks the best action, target_dqn judges its value
        with torch.no_grad():
            best_actions = policy_dqn(next_states).argmax(dim=1)
            target_q = rewards + (1-terminations) * self.gamma * target_dqn(next_states).gather(1, best_actions.unsqueeze(1)).squeeze()


        # calculate y_pred (Q value) from current policy
        current_q= policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()

        # Compute Loss
        loss = self.loss(current_q, target_q)


        # optimize model
        self.optimizer.zero_grad()     # reset gradients
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_dqn.parameters(), max_norm=1.0)   # NEW: cap update size
        self.optimizer.step()    # update wt and bias



# below code is to train for every sample and it will take very long. thats why we used above code to train in batches to make traing fast
    # def optimize(self, mini_batch, policy_dqn, target_dqn):
    #         # get experiences
    #         for state, action, next_state, reward, terminated in mini_batch:
    #             if terminated:
    #                 target=reward
    #             else:
    #                 with torch.no_grad(): 
    #                     target_q= reward + self.gamma * target_dqn(next_state).max()  # y_true
    
    #             current_q= policy_dqn(state)   # y_pred
    
    #             # compute loss
    #             loss = self.loss_fn(current_q, target_q)
    
    #             # reset gradients
    #             self.optimizer.zero_grad()
    #             loss.backward()
    #             self.optimizer.step()    # update wt and bias

if __name__== "__main__":
    # Parse command line inputs
    parser= argparse.ArgumentParser(description="Train or test model.")
    parser.add_argument("hyperparameters", help='')
    parser.add_argument('--train', help='Training mode', action='store_true')
    args= parser.parse_args()

    dql= Agent(param_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else: 
        dql.run(is_training=False, render=True)