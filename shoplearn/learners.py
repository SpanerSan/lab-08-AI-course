"""The three learning functions from Lab 07."""
import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    return reward + gamma * (p_next @ v).T


def epsilon_greedy(q, state, epsilon, mask, rng):
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    target = reward + gamma * np.max(q[next_state, mask[next_state]])
    q[state, action] += alpha * (target - q[state, action])
