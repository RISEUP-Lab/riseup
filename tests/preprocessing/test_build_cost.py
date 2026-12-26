"""``preprocessing.build_cost``: the one rule for starting a participant beside others, read by the build's engine
and by the page's time estimate."""

import pytest

from riseup.preprocessing import build_cost


def test_a_participant_starts_only_while_it_fits_beside_those_running():
    assert build_cost.admits([], 10.0, budget_bytes=4.0, workers=2)  # nobody running: always, however large
    assert build_cost.admits([3.0], 1.0, budget_bytes=4.0, workers=2)
    assert not build_cost.admits([3.0], 2.0, budget_bytes=4.0, workers=2)
    assert not build_cost.admits([1.0, 1.0], 1.0, budget_bytes=4.0, workers=2)  # the level's count reached


def test_the_replay_waits_in_order_as_the_build_does():
    # 3 and 3 cannot run together; the second 3 and a 1 can; the last 1 waits for both.
    assert build_cost.scheduled_seconds([10, 10, 10, 10], [3, 3, 1, 1], workers=2, budget_bytes=4) == 30
    assert build_cost.scheduled_seconds([10, 10, 10, 10], [1, 1, 1, 1], workers=2, budget_bytes=4) == 20
    assert build_cost.scheduled_seconds([10, 10, 10, 10], [3, 3, 3, 3], workers=2, budget_bytes=None) == 20
    assert build_cost.scheduled_seconds([10, 10], [9, 9], workers=4, budget_bytes=4) == 20  # each alone


def test_an_e4_vendor_export_is_sized_per_participant_as_its_participants_file_maps_it(tmp_path):
    """The engine looks each participant's memory up by participant, so a vendor export's recordings, keyed by export
    code, are summed under the participant the participants file names, as the runner reads them; a recording no row
    names is not processed by the runner and counts as one of its own."""
    from tests.preprocessing.datasets.e4 import _fixtures as e4fx

    root = e4fx.write_root(tmp_path / "vendor", hours=0.05, sessions=[
        {"session_id": "1000001", "participant_id": "ZZZ_001"},
        {"session_id": "1000002", "participant_id": "ZZZ_001"},
        {"session_id": "1000003", "participant_id": "ZZZ_002"},
    ])
    e4fx.write_recording(root, "ZZZ_009", "1000009", hours=0.05)  # a folder no participants row names
    sizes = build_cost.recording_sizes(root, "e4")
    owners = dict(zip(sizes["recording"], sizes["participant_id"], strict=True))
    assert owners == {"1000001": "ZZZ_001", "1000002": "ZZZ_001", "1000003": "ZZZ_002", "1000009": None}

    values = {"sensors": ["accelerometer"]}
    memory = build_cost.memory_by_participant(sizes, "e4", values)
    assert set(memory.index) == {"ZZZ_001", "ZZZ_002", "1000009"}
    rates = build_cost.MEMORY_RATES["e4"][build_cost.MEMORY_MOVEMENT]
    mine = sizes.loc[sizes["participant_id"] == "ZZZ_001", build_cost.COMPONENT_MOVEMENT]
    assert memory["ZZZ_001"] == pytest.approx(
        rates.base_bytes + rates.per_unit_all * mine.sum() + rates.per_unit_largest_visit * mine.max())
    assert build_cost.memory_for_build(root, "e4", values).keys() == {"ZZZ_001", "ZZZ_002", "1000009"}


def test_every_raw_sensor_format_s_memory_is_measured_for_what_it_builds():
    """Each pathway the build sizes has rates for movement and, where it builds more than movement, for every signal;
    each says where and on whom, and its base holds at least the coordinating process's interpreter."""
    assert set(build_cost.MEMORY_RATES) == set(build_cost.UNITS)
    for pathway, units in build_cost.UNITS.items():
        rates = build_cost.MEMORY_RATES[pathway]
        wanted = {build_cost.MEMORY_MOVEMENT} | ({build_cost.MEMORY_EVERY} if len(units) > 1 else set())
        assert set(rates) == wanted, pathway
        for measured in rates.values():
            assert measured.base_bytes >= build_cost.COORDINATOR_BYTES
            assert measured.per_unit_all >= 0 and measured.per_unit_largest_visit >= 0
            assert measured.per_unit_all + measured.per_unit_largest_visit > 0
            assert measured.measured
