"""Budget aggregated across Accelerate data-parallel workers."""
import time

import torch


class BudgetTracker:
    def __init__(self, accelerator):
        self.accelerator = accelerator
        self.samples = self.generated = self.optimized = self.steps = 0
        self.device = accelerator.device
        self.cuda = self.device.type == 'cuda'
        if self.cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self.started = time.perf_counter()

    def record(self, generated, optimized):
        self.samples += 1
        self.generated += generated
        self.optimized += optimized

    def export(self):
        a = self.accelerator
        samples, generated, optimized = a.reduce(
            torch.tensor([self.samples, self.generated, self.optimized], device=self.device),
            reduction='sum').tolist()
        wall, peak = None, None
        if self.cuda:
            torch.cuda.synchronize(self.device)
            values = torch.tensor([time.perf_counter() - self.started,
                                   torch.cuda.max_memory_allocated(self.device) / 1024**3],
                                  dtype=torch.float64, device=self.device)
            wall, peak = a.gather(values[None, :]).amax(dim=0).tolist()
        return dict(num_train_samples=samples, generated_tokens=generated, optimized_tokens=optimized,
                    optimizer_steps=self.steps, gpu_wall_time_sec=wall, peak_vram_gb=peak)
