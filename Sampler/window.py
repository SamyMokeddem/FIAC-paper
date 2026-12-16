import torch
import torch.nn.functional as F


def build_trajectory_window(states_roll, actions_roll, rewards_roll, next_dones_roll,
                             k_state, k_action, k_reward):
    """
    Build per-component windows of consecutive future state/action/reward values starting at
    each rollout timestep t (slot j holds step t+j), independently sized per component so e.g.
    the critic can look further ahead in reward than in state. Callers slice two overlapping
    views out of each component's window: w_t = slots [0:k_x+1] and w_{t+1} = slots [1:k_x+2].

    slot_valid is computed once at the max requested width (k_max+2 slots) and shared across
    components -- validity only depends on rollout position/done boundary, not on which
    component, so callers slice it down to each component's own width themselves.

    Returns (window_states, window_actions, window_rewards, slot_valid), shaped
    (B, L, k_state+2, *dim) / (B, L, k_action+2, *dim) / (B, L, k_reward+2) /
    (B, L, k_max+2). slot_valid is 0 past the rollout's end or past a done boundary, 1
    otherwise.
    """
    B, L = rewards_roll.shape[0], rewards_roll.shape[1]
    k_max = max(k_state, k_action, k_reward)

    def unfold_steps(x, window):
        pad = (0, 0) * (x.dim() - 2) + (0, window - 1)
        return F.pad(x, pad).unfold(1, window, 1).movedim(-1, 2)

    window_states = unfold_steps(states_roll, k_state + 2)
    window_actions = unfold_steps(actions_roll, k_action + 2)
    window_rewards = unfold_steps(rewards_roll, k_reward + 2)

    window = k_max + 2
    # done_so_far[:, t] is True once step t is at or past a real done boundary; padded with
    # True beyond the rollout so tail slots are marked invalid too.
    done_so_far = next_dones_roll.cumsum(dim=1) > 0
    done_so_far_padded = F.pad(done_so_far.float(), (0, window - 1), value=1.0)
    slot_done = done_so_far_padded.unfold(1, window, 1)

    # slot 0 (current step) is always valid; future slot j>=1 is valid iff in-bounds and the
    # step right before it wasn't already past termination.
    in_bounds = torch.arange(window, device=rewards_roll.device).view(1, 1, window) + \
        torch.arange(L, device=rewards_roll.device).view(1, L, 1) < L
    prev_done = F.pad(slot_done[:, :, :-1], (1, 0), value=0.0)
    slot_valid = (in_bounds & (prev_done == 0)).float()

    return window_states, window_actions, window_rewards, slot_valid


def future_slots(x, k):
    """
    Future-slot windows of a per-step (B, L) tensor at the L+1 positions 0..L: the L rollout
    steps, then the last step's bootstrap. Returns (B, L+1, k), where slot j = 1..k of position
    t holds x[:, t+j], or 0 past the rollout's end. Position L's slots all fall past the end.
    For t < L this is build_trajectory_window's window[:, t, 1:k+1]; for t = L, its bootstrap
    view window[:, L-1, 2:k+2].
    """
    B, L = x.shape
    if k == 0:
        return x.new_zeros(B, L + 1, 0)
    padded = F.pad(x, (0, k + 1))         # (B, L+k+1): steps L.. are 0
    return padded[:, 1:].unfold(1, k, 1)  # (B, L+1, k): position t's slots start at step t+1


def alive_mask(next_dones_roll):
    """
    (B, L+1): 1 at position t iff no done strictly before t (position 0 is always alive), with
    build_trajectory_window's rule that every step after the first done is past termination.
    """
    done_so_far = next_dones_roll.cumsum(dim=1) > 0
    return F.pad((~done_so_far).to(next_dones_roll.dtype), (1, 0), value=1.0)


def future_slot_valid(next_dones_roll, k):
    """
    (B, L+1, k) valid flags of future_slots' slots: 1 iff step t+j is inside the rollout and no
    done happened before it, i.e. alive_mask at step t+j (and 0 past the rollout's end). Equals
    build_trajectory_window's slot_valid at the same slots.
    """
    return future_slots(alive_mask(next_dones_roll)[:, :-1], k)
