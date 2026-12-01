"""``preprocessing.build_cost``: the one rule for starting a participant beside others, read by the build's engine
and by the page's time estimate."""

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
