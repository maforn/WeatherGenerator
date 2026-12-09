"""`loader_worker_num_threads`: a loader worker runs torch ops on that many threads, 0 keeps
PyTorch's one thread per worker, and the main process is never changed."""

import torch

from weathergen.datasets.multi_stream_data_sampler import set_loader_worker_threads


class _Threads(torch.utils.data.IterableDataset):
    def __init__(self, num_threads):
        self.num_threads = num_threads

    def __iter__(self):
        set_loader_worker_threads(self.num_threads)
        yield torch.get_num_threads()


def _threads_seen(num_threads, num_workers):
    loader = torch.utils.data.DataLoader(
        _Threads(num_threads), batch_size=None, num_workers=num_workers
    )
    return list(loader)


def test_worker_threads():
    main_threads = torch.get_num_threads()
    assert _threads_seen(3, num_workers=1) == [3]
    assert _threads_seen(0, num_workers=1) == [1]
    assert _threads_seen(3, num_workers=0) == [main_threads]
    assert torch.get_num_threads() == main_threads
