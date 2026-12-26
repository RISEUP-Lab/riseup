"""Tests for riseup.preprocessing.sensors.accelerometer.cwa_reader.

Every file read here is written by the test, block by block, from the CWA
specification (Open Movement's ``cwa.h``), with the small writer below; no
recording is involved. Each rule of the reader (its module docstring) is
pinned on a file whose answer is worked out in the test. The last test reads
the same kinds of file with ``actipy.read_device`` when actipy and the Java
runtime it needs are installed, and skips otherwise.
"""

import struct

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors.accelerometer import cwa_reader, readers

#: The first block's clock in every file below.
T0 = pd.Timestamp("2026-03-05 10:00:00")
T0_MS = T0.value // 1_000_000

#: Rate codes (``3200 / 2 ** (15 - (code & 15))`` Hz) used below.
HZ_12_5, HZ_100, HZ_3200 = 0x47, 0x4A, 0x4F
#: ``numAxesBPS`` of each sample format, and how many samples a block of it holds.
PACKED, UNPACKED_3, UNPACKED_6, UNPACKED_9 = 0x30, 0x32, 0x62, 0x92
CAPACITY = {PACKED: 120, UNPACKED_3: 80, UNPACKED_6: 40, UNPACKED_9: 26}


# --- a tiny CWA writer --------------------------------------------------------


def packed_time(when: pd.Timestamp) -> int:
    """A timestamp in CWA's packed form, ``YYYYYYMM MMDDDDDh hhhhmmmm mmssssss``."""
    return ((when.year - 2000) << 26 | when.month << 22 | when.day << 17
            | when.hour << 12 | when.minute << 6 | when.second)


def header(*, device_id: int = 1234, upper_id: int = 0xFFFF, rate_code: int = HZ_100) -> bytes:
    """The 1,024-byte ``"MD"`` header block."""
    out = bytearray(b"\xff" * 1024)
    struct.pack_into("<HHBHIH", out, 0, 0x444D, 1020, 0x17, device_id, 7, upper_id)
    out[36] = rate_code
    return bytes(out)


def block(*, clock, offset: int = 0, fraction: int | None = 0, rate_code: int = HZ_100,
          fmt: int = PACKED, count: int | None = None, samples: bytes = b"", scale: int = 0,
          temperature: int = 300, corrupt: bool = False, magic: int = 0x5841) -> bytes:
    """One 512-byte data block.

    ``clock`` is a timestamp or an already packed value; ``fraction`` is the
    15-bit fraction of a second (``None``: the old meaning of the field, a
    device id); ``scale`` goes in the top three bits of the light field;
    ``corrupt`` leaves the checksum wrong.
    """
    out = bytearray(512)
    packed = clock if isinstance(clock, int) else packed_time(clock)
    struct.pack_into(
        "<HHHIIIHHBBBBhH", out, 0, magic, 508, 1234 if fraction is None else 0x8000 | fraction, 7, 0,
        packed, scale << 13 | 5, temperature, 0, 200, rate_code, fmt,
        offset, CAPACITY[fmt] if count is None else count)
    out[30:30 + len(samples)] = samples
    total = int(np.frombuffer(bytes(out[:510]), dtype="<u2").sum()) & 0xFFFF
    struct.pack_into("<H", out, 510, (-total - corrupt) & 0xFFFF)
    return bytes(out)


def packed_samples(xyz, exponent) -> bytes:
    """Samples in the packed format: three signed 10-bit values and a 2-bit exponent per 32-bit word."""
    xyz = np.asarray(xyz, dtype=np.int64)
    words = ((xyz[:, 0] & 0x3FF) | (xyz[:, 1] & 0x3FF) << 10 | (xyz[:, 2] & 0x3FF) << 20
             | np.asarray(exponent, dtype=np.int64) << 30)
    return words.astype("<u4").tobytes()


def unpacked_samples(rows) -> bytes:
    """Samples in the unpacked format: one signed 16-bit value per axis."""
    return np.asarray(rows, dtype="<i2").tobytes()


def write(tmp_path, blocks, name: str = "recording.cwa", tail: bytes = b"", **header_fields):
    path = tmp_path / name
    path.write_bytes(header(**header_fields) + b"".join(blocks) + tail)
    return path


def read(tmp_path, blocks, **kwargs):
    result = cwa_reader.read_cwa(write(tmp_path, blocks, **kwargs))
    return result["data"], result["info"]


def ms(data) -> np.ndarray:
    """A frame's times in whole milliseconds after :data:`T0`."""
    return data.index.asi8 // 1_000_000 - T0_MS


def at(seconds: float, **fields) -> bytes:
    """A 100 Hz block whose own start is ``seconds`` (a whole number of hundredths) after :data:`T0`."""
    whole = int(np.ceil(seconds - 1e-9))
    return block(clock=T0 + pd.Timedelta(whole, unit="s"), offset=round((whole - seconds) * 100), **fields)


def recording(path, *, start: pd.Timestamp = T0, minutes: float, rate_code: int = HZ_12_5,
              per_block: int = 50, seed: int = 0):
    """Write a whole recording: unpacked three-axis samples in units of 1/4096 g, ``minutes`` long.

    Each block holds ``per_block`` samples and starts on a whole second of its own clock (so
    ``per_block`` samples must last whole seconds at the rate), every block with the same rate
    code; the range in ``rate_code`` (``16 >> (code >> 6)`` g) is the file's. The signal is a
    device at rest, gravity on z, with noise drawn from ``seed``.
    """
    rate = float(cwa_reader.rate_hz(rate_code))
    seconds_per_block = per_block / rate
    assert seconds_per_block == int(seconds_per_block), "a block must last whole seconds"
    n_blocks = int(round(minutes * 60 / seconds_per_block))
    noise = np.random.default_rng(seed).normal(0.0, 0.03, size=(n_blocks, per_block, 3))
    values = np.round((noise + [0.0, 0.0, 1.0]) * 4096).astype("<i2")
    blocks = [block(clock=start + pd.Timedelta(i * seconds_per_block, unit="s"), rate_code=rate_code,
                    fmt=UNPACKED_3, count=per_block, samples=values[i].tobytes(), scale=4)
              for i in range(n_blocks)]
    path.write_bytes(header(rate_code=rate_code) + b"".join(blocks))
    return path


# --- the frame ----------------------------------------------------------------


def test_the_frame_is_float32_on_a_naive_millisecond_index_named_time(tmp_path):
    data, info = read(tmp_path, [at(0.0), at(1.2)])

    assert list(data.columns) == ["x", "y", "z", "temperature"]
    assert (data.dtypes == np.float32).all()
    assert isinstance(data.index, pd.DatetimeIndex) and data.index.name == "time"
    assert data.index.tz is None
    assert (data.index.asi8 % 1_000_000 == 0).all()
    assert data.index[0] == T0
    assert set(info) == {"Filename", "DeviceID", "SampleRate", "ReadErrors", "TemperatureConversion",
                         "AccelRange", "AccelUnit", "AccelPacking"}
    assert info["TemperatureConversion"] == readers.CWA_TEMPERATURE_CONVERSION
    assert info["ReadErrors"] == 0


def test_the_device_id_and_the_rate_come_from_the_file(tmp_path):
    blocks = [block(clock=T0, rate_code=HZ_12_5, fmt=UNPACKED_3)]
    _, info = read(tmp_path, blocks, device_id=43210, upper_id=92, rate_code=HZ_12_5)

    assert info["DeviceID"] == 43210 and isinstance(info["DeviceID"], int)
    assert info["SampleRate"] == 12.5 and isinstance(info["SampleRate"], float)


def test_a_file_with_no_data_block_gives_an_empty_frame_at_the_headers_rate(tmp_path):
    data, info = read(tmp_path, [], rate_code=HZ_12_5)

    assert len(data) == 0 and list(data.columns) == ["x", "y", "z", "temperature"]
    assert info["SampleRate"] == 12.5 and info["ReadErrors"] == 0


def test_a_file_that_is_not_cwa_is_refused(tmp_path):
    not_cwa = tmp_path / "notes.cwa"
    not_cwa.write_bytes(b"AX" + bytes(2000))
    with pytest.raises(ValueError, match="not a CWA file"):
        cwa_reader.read_cwa(not_cwa)
    (tmp_path / "short.cwa").write_bytes(b"MD")
    with pytest.raises(ValueError, match="not a CWA file"):
        cwa_reader.read_cwa(tmp_path / "short.cwa")


# --- samples ------------------------------------------------------------------


def test_packed_samples_are_signed_10_bit_values_shifted_by_the_exponent(tmp_path):
    samples = packed_samples([[1, -2, 511], [-512, 3, 4], [256, -256, 0]], exponent=[0, 3, 1])
    data, _ = read(tmp_path, [block(clock=T0, samples=samples, count=3)])

    # One unit is 1/256 g; the exponent shifts all three values left.
    assert data[["x", "y", "z"]].to_numpy().tolist() == [
        [1 / 256, -2 / 256, 511 / 256],
        [-512 * 8 / 256, 3 * 8 / 256, 4 * 8 / 256],
        [2.0, -2.0, 0.0],
    ]


@pytest.mark.parametrize("scale", [0, 3, 4, 6])
def test_unpacked_samples_are_16_bit_values_in_the_blocks_own_unit(tmp_path, scale):
    samples = unpacked_samples([[100, -200, 32767], [-32768, 5, 6]])
    data, _ = read(tmp_path, [block(clock=T0, fmt=UNPACKED_3, samples=samples, count=2, scale=scale)])

    unit = 1 / 2 ** (8 + scale)  # +-16 g at scale 3, +-8 g at 4, +-2 g at 6
    assert data[["x", "y", "z"]].to_numpy().tolist() == [
        [100 * unit, -200 * unit, 32767 * unit], [-32768 * unit, 5 * unit, 6 * unit]]


def test_the_scale_applies_to_packed_samples_too(tmp_path):
    samples = packed_samples([[64, -64, 2]], exponent=[0])
    data, _ = read(tmp_path, [block(clock=T0, samples=samples, count=1, scale=4)])

    assert data[["x", "y", "z"]].to_numpy().tolist() == [[64 / 4096, -64 / 4096, 2 / 4096]]


@pytest.mark.parametrize("fmt, row", [
    (UNPACKED_6, [11, 12, 13, 100, -200, 300]),                # gyroscope, acceleration
    (UNPACKED_9, [11, 12, 13, 100, -200, 300, 21, 22, 23]),   # gyroscope, acceleration, magnetometer
])
def test_an_ax6_sample_holds_the_gyroscope_first_and_only_acceleration_is_returned(tmp_path, fmt, row):
    data, _ = read(tmp_path, [block(clock=T0, fmt=fmt, samples=unpacked_samples([row, row]), count=2, scale=3)])

    assert list(data.columns) == ["x", "y", "z", "temperature"]
    assert data[["x", "y", "z"]].to_numpy().tolist() == [[100 / 2048, -200 / 2048, 300 / 2048]] * 2


def test_the_temperature_is_the_blocks_reading_by_axivitys_conversion(tmp_path):
    # Only the low 10 bits are the reading; each sample carries its block's value.
    data, _ = read(tmp_path, [at(0.0, temperature=300), at(1.2, temperature=0xFC00 | 260, count=2)])

    assert (data["temperature"].to_numpy()[:120] == np.float32(300 * 75 / 256 - 50)).all()
    assert (data["temperature"].to_numpy()[120:] == np.float32(260 * 75 / 256 - 50)).all()


def test_blocks_of_different_formats_and_lengths_are_read_in_file_order(tmp_path):
    blocks = [
        at(0.0, samples=packed_samples([[1, 2, 3]] * 120, [0] * 120)),
        at(1.2, fmt=UNPACKED_3, samples=unpacked_samples([[256, 512, 768]] * 80), count=5),
        at(1.25, fmt=PACKED, count=0),
        at(1.25, samples=packed_samples([[-1, -2, -3]] * 120, [0] * 120), count=7),
    ]
    data, info = read(tmp_path, blocks)

    assert len(data) == 120 + 5 + 7 and info["ReadErrors"] == 0
    assert data["x"].to_numpy().tolist() == [1 / 256] * 120 + [1.0] * 5 + [-1 / 256] * 7
    assert ms(data)[120:].tolist() == [1200, 1210, 1220, 1230, 1240, 1250, 1260, 1270, 1280, 1290, 1300, 1310]


# --- what the accelerometer's rails are worked out from ----------------------


@pytest.mark.parametrize("range_bits, span", [(0, 16.0), (1, 8.0), (2, 4.0), (3, 2.0)])
def test_the_range_is_the_rate_codes_top_two_bits(tmp_path, range_bits, span):
    # cwa.h: "range (+/-g) (16 >> (rate >> 6))".
    code = range_bits << 6 | (HZ_100 & 0x0F)
    _, info = read(tmp_path, [block(clock=T0, rate_code=code)], rate_code=code)
    assert info["AccelRange"] == span


def test_the_unit_and_the_packing_come_from_the_blocks(tmp_path):
    _, packed = read(tmp_path, [block(clock=T0)], name="packed.cwa")
    _, ax6 = read(tmp_path, [block(clock=T0, fmt=UNPACKED_3, scale=4)], name="ax6.cwa")

    assert (packed["AccelUnit"], packed["AccelPacking"]) == (1 / 256, "packed")
    assert (ax6["AccelUnit"], ax6["AccelPacking"]) == (1 / 4096, "unpacked")


@pytest.mark.parametrize("second", [
    {"rate_code": 0x0A},                # another range (16 g)
    {"scale": 3},                       # another unit
    {"fmt": UNPACKED_3},                # another packing
])
def test_blocks_that_disagree_leave_the_field_unknown(tmp_path, second):
    _, info = read(tmp_path, [at(0.0), at(1.2, **second)])
    key = {"rate_code": "AccelRange", "scale": "AccelUnit", "fmt": "AccelPacking"}[next(iter(second))]
    assert info[key] is None


def test_the_old_format_records_no_range(tmp_path):
    _, info = read(tmp_path, [block(clock=T0, rate_code=0, offset=50, fraction=None, count=4)])
    assert info["AccelRange"] is None


def test_a_file_with_no_data_block_reports_no_storage(tmp_path):
    _, info = read(tmp_path, [])
    assert (info["AccelRange"], info["AccelUnit"], info["AccelPacking"]) == (None, None, None)


def _at_rail(data, info):
    """Which samples the Axivity adapter's rails, from this read, call saturated."""
    from riseup.preprocessing import qc
    from riseup.preprocessing.datasets.axivity import adapt

    rails = adapt.accel_rails_of(info)
    accel = data[["x", "y", "z"]].to_numpy(dtype=float)
    return qc.flag_at_rails(accel, rails["accel_rails_g"], rails["accel_lsb_g"]).any(axis=1).tolist()


def test_an_ax6_sample_stuck_at_either_rail_reads_as_saturated(tmp_path):
    # +/-8 g at 1/4096 g: the rails are -32768 and +32767 counts; the count
    # next to each is not saturated.
    rows = [[0, 0, 32767], [-32768, 0, 4096], [0, 32766, 4096], [-32767, 0, 4096]]
    data, info = read(tmp_path, [block(clock=T0, fmt=UNPACKED_3, scale=4,
                                       samples=unpacked_samples(rows), count=4)])

    assert _at_rail(data, info) == [True, True, False, False]


def test_a_packed_ax3_sample_stuck_at_either_rail_reads_as_saturated(tmp_path):
    # +/-8 g in the 10-bit mode: 511 and -512 counts of 1/64 g, stored with
    # exponent 2; +511 is +7.984 g, which a test at +/-8 g never sees.
    samples = packed_samples([[0, 0, 511], [-512, 0, 64], [0, 510, 64], [-511, 0, 64]], exponent=[2] * 4)
    data, info = read(tmp_path, [block(clock=T0, samples=samples, count=4)])

    assert data["z"].iloc[0] == np.float32(511 * 4 / 256)
    assert _at_rail(data, info) == [True, True, False, False]


# --- time ---------------------------------------------------------------------


def test_a_block_starts_offset_samples_before_its_clock_and_runs_at_its_rate(tmp_path):
    # The clock reads 10:00:02 at sample 37, so sample 0 is 0.37 s earlier.
    data, _ = read(tmp_path, [block(clock=T0 + pd.Timedelta(2, unit="s"), offset=37)])

    assert ms(data).tolist() == [1630 + 10 * k for k in range(120)]


def test_a_negative_offset_puts_the_block_after_its_clock(tmp_path):
    data, _ = read(tmp_path, [block(clock=T0, offset=-5, rate_code=HZ_12_5, fmt=UNPACKED_3)])

    assert ms(data).tolist() == [400 + 80 * k for k in range(80)]


def test_the_fraction_of_a_second_does_not_move_a_block(tmp_path):
    """A non-integer sample index: the clock's fraction and the offset's adjustment cancel."""
    blocks = [block(clock=T0 + pd.Timedelta(2, unit="s"), offset=37, fraction=fraction)
              for fraction in (None, 0, 0x2A3D, 0x7FFF)]
    frames = [read(tmp_path, [b], name=f"f{i}.cwa")[0] for i, b in enumerate(blocks)]

    for frame in frames[1:]:
        assert frame.index.equals(frames[0].index)


def test_the_old_format_keeps_the_rate_where_the_offset_is(tmp_path):
    data, info = read(tmp_path, [block(clock=T0, rate_code=0, offset=50, fraction=None, count=4)])

    assert info["SampleRate"] == 50.0
    assert ms(data).tolist() == [0, 20, 40, 60]


def test_a_block_starts_where_the_one_before_ended_and_its_samples_are_spread_evenly(tmp_path):
    # The second block's own clock says 1.21 s; the first ended at 1.20 s. It
    # starts at 1.20 s and still ends at its own end, 2.41 s: 120 samples over
    # 1.21 s, each cut down to a whole millisecond.
    data, _ = read(tmp_path, [at(0.0), at(1.21)])

    exact = [1200 + k * 1210 / 120 for k in range(120)]
    got = ms(data)[120:]
    assert got[0] == 1200 and got[-1] == 2399
    assert all(e - 1 <= g <= e for g, e in zip(got, exact))
    assert (np.diff(ms(data)) > 0).all()


@pytest.mark.parametrize("gap, first", [
    (-0.50, 1200),  # an overlap: continues
    (0.00, 1200),
    (0.99, 1200),   # under a second ahead: continues, stretched
    (1.00, 2200),   # a second ahead or more: its own clock, and the frame shows the gap
    (7.00, 8200),
])
def test_a_block_keeps_its_own_start_only_a_second_or_more_after_the_last_end(tmp_path, gap, first):
    data, info = read(tmp_path, [at(0.0), at(1.2 + gap)])

    assert len(data) == 240 and info["ReadErrors"] == 0
    assert ms(data)[120] == first
    assert ms(data)[-1] == pytest.approx(1200 + gap * 1000 + 1190, abs=11)


def test_single_precision_decides_a_sample_on_a_millisecond_boundary(tmp_path):
    """The offset and the block length are single precision, as in the reference converter.

    A block 1.32 s before its clock, 1.2 s long, ends 0.12 s before the clock
    in exact arithmetic. In the converter's it ends a hair earlier, so the
    next block's first sample is cut to the millisecond before.
    """
    clock = T0 + pd.Timedelta(2, unit="s")
    data, _ = read(tmp_path, [block(clock=clock, offset=132), at(1.89)])

    f32 = np.float32
    behind = -(f32(132) / f32(100))
    whole = np.floor(behind)
    own = (np.float64(clock.value // 10**9) + np.float64(whole)) + np.float64(behind - whole)
    end = own + np.float64(f32(120) / f32(100))
    assert int(np.floor(end * 1e3)) - T0_MS == 1879  # not 1880
    assert ms(data)[120] == 1879


# --- blocks that cannot be read -----------------------------------------------


def test_a_corrupt_block_is_dropped_and_counted(tmp_path):
    marked = [at(1.2 * i, samples=packed_samples([[i, 0, 0]] * 120, [0] * 120), corrupt=i in (1, 4))
              for i in range(6)]
    data, info = read(tmp_path, marked)

    assert info["ReadErrors"] == 2
    assert len(data) == 4 * 120
    assert sorted(set((data["x"].to_numpy() * 256).astype(int).tolist())) == [0, 2, 3, 5]
    # Each dropped block leaves a gap of its own length (1.2 s here, so the
    # next block is not pulled back to the last end).
    assert ms(data)[[0, 120, 240, 360]].tolist() == [0, 2400, 3600, 6000]


def test_a_corrupt_first_block_is_dropped_too(tmp_path):
    data, info = read(tmp_path, [at(0.0, corrupt=True), at(1.2)])

    assert info["ReadErrors"] == 1 and len(data) == 120 and ms(data)[0] == 1200


def test_a_dropped_block_under_a_second_long_leaves_no_gap(tmp_path):
    # AX6 blocks of 40 samples last 0.4 s: after one is dropped the next block
    # is within a second of the last end, so it continues from that end.
    blocks = [at(0.4 * i, fmt=UNPACKED_6, corrupt=i == 1) for i in range(3)]
    data, info = read(tmp_path, blocks)

    assert info["ReadErrors"] == 1 and len(data) == 80
    assert ms(data)[40] == 400 and ms(data)[-1] == 1180


@pytest.mark.parametrize("bad", [
    dict(clock=packed_time(T0) & ~(0xF << 22)),                          # month 0
    dict(clock=(26 << 26) | (2 << 22) | (30 << 17)),                     # 30 February
    dict(clock=packed_time(T0) | (31 << 12)),                            # hour 31
    dict(clock=T0, fmt=0x31),                                            # no such packing
    dict(clock=T0, fmt=0x60),                                            # packed, but six axes
    dict(clock=T0, count=121),                                           # more than a block holds
    dict(clock=T0, rate_code=0, offset=0, fraction=None),                # old format, no rate
])
def test_a_block_that_cannot_be_read_is_dropped_and_counted(tmp_path, bad):
    fmt = bad.pop("fmt", PACKED)
    out = bytearray(block(**{"count": 120, **bad}))
    out[25] = fmt
    total = int(np.frombuffer(bytes(out[:510]), dtype="<u2").sum()) & 0xFFFF
    struct.pack_into("<H", out, 510, (-total) & 0xFFFF)
    data, info = read(tmp_path, [at(0.0), bytes(out), at(60.0)])

    assert info["ReadErrors"] == 1
    assert len(data) == 240 and ms(data)[[0, 120]].tolist() == [0, 60000]


def test_a_block_that_is_not_data_is_skipped_and_not_counted(tmp_path):
    others = [bytes(512), b"\xff" * 512, block(clock=T0, magic=0x4955)]
    data, info = read(tmp_path, [at(0.0), *others, at(1.2)])

    assert info["ReadErrors"] == 0 and len(data) == 240


def test_a_file_cut_inside_a_data_block_counts_that_block(tmp_path):
    whole = [at(0.0), at(1.2)]
    data, info = read(tmp_path, whole, tail=at(2.4)[:200])
    assert info["ReadErrors"] == 1 and len(data) == 240

    _, info = read(tmp_path, whole, tail=bytes(200))
    assert info["ReadErrors"] == 0


# --- times that do not move forward -------------------------------------------


def test_samples_sharing_a_millisecond_are_left_out_and_counted(tmp_path):
    # 120 samples at 3,200 Hz span 37.5 ms: 38 distinct milliseconds, 82 samples dropped.
    data, info = read(tmp_path, [block(clock=T0, rate_code=HZ_3200)], rate_code=HZ_3200)

    assert ms(data).tolist() == list(range(38))
    assert info["ReadErrors"] == 1  # 82 samples at 3,200 Hz, rounded up


def test_a_block_running_backwards_keeps_only_what_moves_time_forward(tmp_path):
    # The second block's clock is 3 s behind the first block's end, so it runs
    # from 1.2 s back to -0.6 s: only its first sample is later than the first block.
    back = at(-1.8, samples=packed_samples([[7, 0, 0]] * 120, [0] * 120))
    data, info = read(tmp_path, [at(0.0), back, at(60.0)])

    assert (np.diff(ms(data)) > 0).all()
    assert len(data) == 120 + 1 + 120 and ms(data)[120] == 1200
    assert data["x"].to_numpy()[120] == np.float32(7 / 256)
    assert info["ReadErrors"] == 2  # 119 samples at 100 Hz, rounded up


def test_the_count_is_of_times_not_above_the_one_just_before_them(tmp_path):
    # The second block runs backwards (119 steps down); the third and fourth
    # run forward below the first block's end, so they are left out as well,
    # yet only the third's first sample is a step that fails to go up.
    data, info = read(tmp_path, [at(0.0), at(-3.8), at(-2.3), at(-1.1), at(0.1), at(1.3)])

    assert (np.diff(ms(data)) > 0).all()
    assert len(data) == 120 + 1 + 9 + 120
    assert info["ReadErrors"] == 2  # ceil(120 / 100)


# --- the span, from two blocks -------------------------------------------------


def test_the_span_is_the_first_blocks_start_and_the_last_blocks_end(tmp_path):
    path = write(tmp_path, [at(0.0), at(1.2), at(2.4)])  # 120 samples at 100 Hz each
    data = cwa_reader.read_cwa(path)["data"]

    start, end = cwa_reader.read_span(path)

    assert start == data.index[0] == T0
    assert end == T0 + pd.Timedelta(3.6, unit="s")
    assert data.index[-1] < end <= data.index[-1] + pd.Timedelta(1, unit="s")


def test_the_span_passes_over_blocks_that_cannot_be_read_at_either_end(tmp_path):
    path = write(tmp_path, [at(0.0, corrupt=True), at(1.2), at(2.4), at(3.6, count=200)])

    assert cwa_reader.read_span(path) == (T0 + pd.Timedelta(1.2, unit="s"), T0 + pd.Timedelta(3.6, unit="s"))


def test_the_span_reads_the_ends_whatever_lies_between(tmp_path, monkeypatch):
    path = recording(tmp_path / "long.cwa", minutes=30, rate_code=HZ_12_5, per_block=50)
    data = cwa_reader.read_cwa(path)["data"]
    monkeypatch.setattr(cwa_reader, "_SPAN_CHUNK_BLOCKS", 3)

    start, end = cwa_reader.read_span(path)

    assert start == data.index[0] == T0
    assert end == T0 + pd.Timedelta(30, unit="min")


def test_a_file_with_no_readable_block_has_no_span_and_one_that_is_not_cwa_is_refused(tmp_path):
    assert cwa_reader.read_span(write(tmp_path, [at(0.0, corrupt=True)])) is None
    assert cwa_reader.read_span(write(tmp_path, [], name="empty.cwa")) is None
    not_cwa = tmp_path / "notes.cwa"
    not_cwa.write_bytes(b"AX" + bytes(2000))
    with pytest.raises(ValueError, match="not a CWA file"):
        cwa_reader.read_span(not_cwa)


# --- cost ---------------------------------------------------------------------


def test_the_result_does_not_depend_on_how_many_blocks_are_handled_at_a_time(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    blocks = []
    for i in range(23):
        fmt = [PACKED, UNPACKED_3][i % 2]
        count = CAPACITY[fmt] if i % 5 else int(rng.integers(0, CAPACITY[fmt]))
        raw = rng.integers(0, 256, 480, dtype=np.uint8).tobytes()
        blocks.append(at(round(1.1 * i - 0.9 * (i == 11), 2), fmt=fmt, count=count, samples=raw,
                         scale=int(rng.integers(0, 8)), corrupt=i == 6))
    path = write(tmp_path, blocks)
    whole = cwa_reader.read_cwa(path)

    monkeypatch.setattr(cwa_reader, "_CHUNK_BLOCKS", 4)
    chunked = cwa_reader.read_cwa(path)

    pd.testing.assert_frame_equal(chunked["data"], whole["data"])
    assert chunked["info"] == whole["info"]


# --- the same files through actipy ---------------------------------------------


def _axivity_temperature_from_actipy(temperature) -> np.ndarray:
    """actipy's ``.cwa`` temperature re-expressed by Axivity's own conversion.

    actipy reports a block's temperature as ``0.15 * raw - 20.5`` degC. Its inverse recovers ``raw``, which must
    land on a whole number from 0 to 1023 (a 10-bit reading); ``readers.axivity_temperature_c`` then converts it.
    ``NaN`` stays ``NaN``.
    """
    raw = (np.asarray(temperature, dtype=np.float64) + 20.5) / 0.15
    measured = ~np.isnan(raw)
    whole = np.rint(raw[measured])
    assert np.all(np.abs(raw[measured] - whole) <= 1e-3), "not actipy's 0.15 * raw - 20.5 of a whole reading"
    assert np.all((whole >= 0) & (whole <= 1023)), "not a 10-bit reading"
    out = np.full(raw.shape, np.nan, dtype=np.float32)
    out[measured] = readers.axivity_temperature_c(whole)
    return out


def test_actipy_reads_the_same_files_the_same_way(tmp_path):
    """Samples, times, temperatures and read errors equal ``actipy.read_device``'s, over every sample.

    actipy is optional and needs a Java runtime; without either the test skips.
    """
    actipy = pytest.importorskip("actipy")
    rng = np.random.default_rng(5)
    files = {
        "ax3_packed": [at(1.21 * i, samples=rng.integers(0, 256, 480, dtype=np.uint8).tobytes(),
                          fraction=int(rng.integers(0, 0x8000)), corrupt=i == 3) for i in range(8)],
        "ax3_unpacked": [block(clock=T0 + pd.Timedelta(6 * i, unit="s"), offset=int(rng.integers(-40, 81)),
                               rate_code=HZ_12_5, fmt=UNPACKED_3, scale=4, count=80 - 7 * (i == 2),
                               samples=rng.integers(0, 256, 480, dtype=np.uint8).tobytes()) for i in range(6)],
        "ax6": [at(0.41 * i, fmt=UNPACKED_6, scale=3, corrupt=i in (2, 3),
                   samples=rng.integers(0, 256, 480, dtype=np.uint8).tobytes()) for i in range(9)],
        "backwards": [at(0.0), at(-3.8), at(-2.3), at(60.0)],
    }
    for name, blocks in files.items():
        path = write(tmp_path, blocks, name=f"{name}.cwa", rate_code=blocks[0][24])
        try:
            theirs, their_info = actipy.read_device(
                str(path), lowpass_hz=None, calibrate_gravity=False, detect_nonwear=False,
                resample_hz=None, verbose=False)
        except Exception as exc:  # no Java runtime
            pytest.skip(f"actipy cannot read here: {type(exc).__name__}")
        ours = cwa_reader.read_cwa(path)

        assert ours["data"].index.equals(theirs.index), name
        for axis in ("x", "y", "z"):
            assert np.array_equal(ours["data"][axis].to_numpy().view(np.uint32),
                                  theirs[axis].to_numpy().view(np.uint32)), (name, axis)
        assert np.array_equal(ours["data"]["temperature"].to_numpy(),
                              _axivity_temperature_from_actipy(theirs["temperature"].to_numpy())), name
        assert ours["info"]["ReadErrors"] == their_info["ReadErrors"], name
        assert ours["info"]["SampleRate"] == their_info["SampleRate"], name
        assert ours["info"]["DeviceID"] == their_info["DeviceID"], name
