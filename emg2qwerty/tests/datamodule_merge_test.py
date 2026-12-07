"""Exercise the combined optional context and concatenation settings."""

import pytest

import emg2qwerty.lightning as lightning


@pytest.mark.parametrize('extra,probability', [(0, 0.0), (1024, 0.0), (0, 0.5), (1024, 0.5)])
def test_context_and_concatenation_are_independent(monkeypatch, extra, probability):
    class FakeWindow:
        def __init__(self, path, **kwargs):
            self.path, self.kwargs = path, kwargs

        def __len__(self):
            return 2

    class FakeConcatenation:
        def __init__(self, dataset, probability):
            self.dataset, self.probability = dataset, probability

        def __len__(self):
            return len(self.dataset)

    monkeypatch.setattr(lightning, 'WindowedEMGDataset', FakeWindow)
    monkeypatch.setattr(lightning, 'RandomSequenceConcatDataset', FakeConcatenation)
    module = lightning.WindowedEMGDataModule(
        window_length=8000, padding=(1800, 200), batch_size=2, num_workers=0,
        train_sessions=['train'], val_sessions=['val'], test_sessions=['test'],
        train_transform=None, val_transform=None, test_transform=None,
        extra_left_context=extra, concat_probability=probability,
    )
    module.setup()
    train = module.train_dataset.datasets[0]
    if probability:
        assert isinstance(train, FakeConcatenation)
        assert train.probability == probability
        train = train.dataset
    else:
        assert isinstance(train, FakeWindow)
    assert train.kwargs['extra_left_context'] == extra
    assert train.kwargs['jitter'] is True
    for dataset in (module.val_dataset, module.test_dataset):
        assert isinstance(dataset.datasets[0], FakeWindow)
        assert dataset.datasets[0].kwargs['extra_left_context'] == extra
        assert dataset.datasets[0].kwargs['jitter'] is False
