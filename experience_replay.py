from collections import deque
import random

class ReplayMemory():
    # create replay memory -- FIFO queue
    def __init__(self, maxlen, seed=None):
        self.memory= deque([], maxlen=maxlen)
        # so far we have created ecperience replay but there must be 3 methods in it

    # method to add the experience
    def append(self, new_exp):
        self.memory.append(new_exp)


    # method to extract random samples
    def sample(self, sample_size):      
        return random.sample(self.memory, sample_size)    #get sample from experience replay

    # methid to check maximum length -- private function
    # current buffer size
    def __len__(self):
        return len(self.memory)
