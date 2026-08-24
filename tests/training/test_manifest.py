"""Behavioral tests for hardware provenance in training manifests."""

from __future__ import annotations

from types import SimpleNamespace

from chatseu.training.manifest import torch_gpu_information


class FakeCuda:
    @staticmethod
    def is_available() -> bool:
        return True

    @staticmethod
    def device_count() -> int:
        return 1

    @staticmethod
    def get_device_properties(index: int) -> SimpleNamespace:
        assert index == 0
        return SimpleNamespace(
            name="NVIDIA RTX A6000",
            total_memory=48 * 1024 * 1024 * 1024,
            major=8,
            minor=6,
        )


class FakeTorch:
    cuda = FakeCuda()


def test_torch_gpu_information_records_visible_physical_device() -> None:
    """Only logging logical GPU 0 would hide that physical GPU 3 was used."""

    records = torch_gpu_information(FakeTorch(), visible_devices="3")

    assert records == [
        {
            "logical_index": "0",
            "physical_index": "3",
            "name": "NVIDIA RTX A6000",
            "memory_mib": "49152",
            "compute_capability": "8.6",
        }
    ]
