"""Budget aggregated across Accelerate data-parallel workers."""
import time

import torch


class BudgetTracker:
    def __init__(self, accelerator):
        self.accelerator = accelerator
        self.samples = self.generated = self.optimized = self.steps = 0
        self.reward_groups = self.same_reward_groups = self.rollouts = self.truncated_rollouts = 0
        self.device = accelerator.device
        self.cuda = self.device.type == 'cuda'
        if self.cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self.started = time.perf_counter()

    def record(self, generated, optimized, same_reward_group=None, truncated=0, rollouts=0):
        self.samples += 1
        self.generated += generated
        self.optimized += optimized
        if same_reward_group is not None:
            self.reward_groups += 1
            self.same_reward_groups += int(same_reward_group)
            self.rollouts += rollouts
            self.truncated_rollouts += truncated

    def export(self):
        a = self.accelerator
        counts = [self.samples, self.generated, self.optimized, self.reward_groups,
                  self.same_reward_groups, self.rollouts, self.truncated_rollouts]
        samples, generated, optimized, groups, same, rollouts, truncated = a.reduce(
            torch.tensor(counts, device=self.device), reduction='sum').tolist()
        wall, peak = None, None
        if self.cuda:
            torch.cuda.synchronize(self.device)
            values = torch.tensor([time.perf_counter() - self.started,
                                   torch.cuda.max_memory_allocated(self.device) / 1024**3],
                                  dtype=torch.float64, device=self.device)
            wall, peak = a.gather(values[None, :]).amax(dim=0).tolist()
        return dict(num_train_samples=samples, generated_tokens=generated, optimized_tokens=optimized,
                    optimizer_steps=self.steps, gpu_wall_time_sec=wall, peak_vram_gb=peak,
                    same_reward_groups=same, same_reward_group_ratio=same / groups if groups else None,
                    truncated_rollouts=truncated, rollout_truncation_rate=truncated / rollouts if rollouts else None)
