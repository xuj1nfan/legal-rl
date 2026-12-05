from types import SimpleNamespace

from scripts import run_slja_qwen as launcher


def test_wait_for_sft_and_checkpoint_evaluation_then_idle_gpus(tmp_path, monkeypatch):
    status = tmp_path / 'pipeline.json'
    messages = iter(['{"stage":"sft"}', '{"stage":"checkpoint_evaluation"}', '{"stage":"complete"}',
                     '{"stage":"complete"}'])
    usage = iter([['3 (10 MiB, 0%)'], []])
    gpu_checks = []
    sleep_checks = []

    def poll(seconds):
        sleep_checks.append(seconds)
        status.write_text(next(messages))

    def gpu_usage(gpus):
        gpu_checks.append(gpus)
        assert status.read_text() == '{"stage":"complete"}'
        return next(usage)

    gpus = ('0', '1', '2', '3')
    monkeypatch.setattr(launcher.time, 'sleep', poll)
    monkeypatch.setattr(launcher, 'gpu_usage', gpu_usage)
    launcher.wait_for_pipeline(status, gpus)
    assert sleep_checks == [30] * 4
    assert gpu_checks == [gpus, gpus]


def test_gpu_usage_checks_selected_cards_and_hidden_compute_processes(monkeypatch):
    gpu_rows = '0, GPU-a, 4, 0\n1, GPU-b, 3, 40\n2, GPU-c, 3, 0\n3, GPU-d, 3, 0\n4, GPU-e, 900, 90\n'

    def nvidia_smi(command, **kwargs):
        output = 'GPU-c, 400\nGPU-e, 500\n' if command[1].startswith('--query-compute-apps') else gpu_rows
        return SimpleNamespace(stdout=output)

    monkeypatch.setattr(launcher.subprocess, 'run', nvidia_smi)
    gpus = ('0', '1', 'GPU-c', '3')
    busy = ['0 (4 MiB, 0%)', '1 (3 MiB, 40%)', 'GPU-c (3 MiB, 0%)']
    assert launcher.gpu_usage(gpus) == [*busy, '3 (3 MiB, 0%)']
    assert launcher.gpu_usage(gpus, idle_memory_mib=3) == busy
