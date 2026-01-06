import torch
import torch.nn as nn

def ppo_loss(old_log_probs, new_log_probs, advantages, epsilon=0.2):
    """
    The Core PPO Objective Function.
    
    Args:
        old_log_probs: Probability of action under old policy
        new_log_probs: Probability of action under current policy
        advantages: How much better this action was than expected
        epsilon: Clipping parameter (usually 0.1 or 0.2)
    """
    
    # 1. Calculate Ratio (pi_new / pi_old)
    # We use log probabilities for numerical stability, so ratio = exp(new - old)
    ratio = torch.exp(new_log_probs - old_log_probs)
    
    # 2. Surrogate Objective 1: Unclipped
    surr1 = ratio * advantages
    
    # 3. Surrogate Objective 2: Clipped
    # If ratio is too far from 1.0 (policy changed too much), clip it.
    surr2 = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon) * advantages
    
    # 4. Final Loss: Maximize the minimum of the two (Standard PPO uses min)
    # We return negative because optimizers minimize loss
    loss = -torch.min(surr1, surr2).mean()
    
    return loss

# Test
old_log = torch.tensor([-1.2, -0.5])
new_log = torch.tensor([-1.1, -0.6]) # Slight change
adv = torch.tensor([1.5, 0.5])       # Positive advantage

loss = ppo_loss(old_log, new_log, adv)
print(f"PPO Loss: {loss.item()}")