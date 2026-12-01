"""The fields of an EmbracePlus Avro record that the index and the decode both read.

``_scan.read_file_segments`` (the segment index) and ``fetch.read_file`` (what
``adapt`` reads) open the same files, and each derived header field is spelled
here once, so the index's ``fw_version``/``scale_per_count`` and the sidecar's
``FirmwareVersion``/``ScalePerCount`` for one file are one computation (and the
accelerometer's count range, :func:`imu_count_range`, is read here too). Pure:
standard library only.
"""


def version_string(record: dict | None) -> str | None:
    """A vendor version record as ``"major.minor.patch"``.

    Parameters
    ----------
    record : dict or None
        One of the record's version fields (``fwVersion``, ``schemaVersion``,
        ``hwVersion``, ``algoVersion``).

    Returns
    -------
    str or None
        ``None`` when the file carries no such record, never an invented version.
    """
    if not record:
        return None
    return f"{record.get('major')}.{record.get('minor')}.{record.get('patch')}"


def imu_scale(imu_params: dict | None) -> float | None:
    """Physical units per ADC count of an IMU stream, ``physicalMax / digitalMax``.

    Parameters
    ----------
    imu_params : dict or None
        The stream block's ``imuParams``.

    Returns
    -------
    float or None
        ``None`` when the block declares no ``digitalMax`` (or zero): an
        undeclared scale stays absent rather than reading as a scale of zero.
    """
    imu = imu_params or {}
    digital_max = imu.get("digitalMax") or 0
    if not digital_max:
        return None
    return float(imu.get("physicalMax", 0)) / float(digital_max)


def imu_count_range(imu_params: dict | None) -> list[int] | None:
    """The lowest and highest count an IMU stream declares, ``[digitalMin, digitalMax]``.

    With :func:`imu_scale`, what the adapter works out the accelerometer's
    rails from (``adapt.accel_rails_of``).

    Parameters
    ----------
    imu_params : dict or None
        The stream block's ``imuParams``.

    Returns
    -------
    list of int or None
        ``None`` when the block declares either bound not at all: an undeclared
        count range stays absent rather than reading as one.
    """
    imu = imu_params or {}
    low, high = imu.get("digitalMin"), imu.get("digitalMax")
    if low is None or high is None:
        return None
    return [int(low), int(high)]


__all__ = ["imu_count_range", "imu_scale", "version_string"]
