"""Определение и разрешение вычислительного устройства (CPU/CUDA).

``torch`` импортируется лениво внутри функций, чтобы команды CLI,
не требующие фактических вычислений (например, ``--help``), запускались
быстро и не зависели от наличия PyTorch на этапе импорта пакета.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache

from audio_transcriber.domain.enums import Device
from audio_transcriber.utils.exceptions import ConfigurationError, DeviceNotAvailableError

logger = logging.getLogger(__name__)

_DEVICE_SPEC_RE = re.compile(r"^(auto|cpu|cuda)(?::(\d+))?$")


def parse_device_value(raw: str) -> tuple[Device, int | None]:
    """Разбирает ``DEVICE``/``--device``: ``auto``/``cpu``/``cuda`` или ``cuda:N``.

    Возвращает базовое устройство и индекс GPU (``None``, если не задан).
    :raises ConfigurationError: на неизвестное значение или индекс у не-CUDA.
    """
    value = (raw or "").strip().casefold()
    match = _DEVICE_SPEC_RE.fullmatch(value)
    if match is None:
        raise ConfigurationError(
            f"Неизвестное устройство: {raw!r} (допустимо: auto, cpu, cuda, cuda:N)"
        )
    device = Device(match.group(1))
    index_raw = match.group(2)
    if index_raw is None:
        return device, None
    if device is not Device.CUDA:
        raise ConfigurationError(f"Индекс GPU допустим только для cuda:N: {raw!r}")
    return device, int(index_raw)


@lru_cache(maxsize=1)
def is_cuda_available() -> bool:
    """Проверяет доступность CUDA через PyTorch (результат кэшируется).

    Инициализация CUDA в PyTorch дорогая, а устройство в рамках процесса не
    меняется, поэтому результат вычисляется один раз.
    """

    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def resolve_device(requested: Device) -> Device:
    """Приводит запрошенное устройство к фактически используемому.

    При ``Device.AUTO`` выбирает CUDA, если она доступна, иначе — CPU.
    При явном запросе CUDA без доступного GPU выбрасывает исключение.
    """

    if requested is Device.CUDA:
        if not is_cuda_available():
            raise DeviceNotAvailableError(
                "Запрошено устройство CUDA, но совместимый GPU/драйверы CUDA "
                "не найдены. Укажите --device cpu или --device auto."
            )
        return Device.CUDA

    if requested is Device.CPU:
        return Device.CPU

    resolved = Device.CUDA if is_cuda_available() else Device.CPU
    logger.debug("Автоматически выбрано устройство: %s", resolved.value)
    return resolved
