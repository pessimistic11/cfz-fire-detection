from scripts.school_selection.temporal_alarm import TemporalAlarm


def feed(labels):
    machine = TemporalAlarm()
    return machine, [machine.update(label, frame_index=index, timestamp_seconds=index / 10) for index, label in enumerate(labels)]


def test_three_of_five_enters_alarm():
    machine, events = feed([1, 0, 1, 0, 1])
    assert [event["state"] for event in events] == ["PREALARM", "PREALARM", "PREALARM", "PREALARM", "ALARM"]
    assert events[-1]["transition"] == "PREALARM->ALARM"
    assert machine.summary()["alarm_delay_seconds"] == 0.4


def test_alarm_requires_five_consecutive_negatives_to_clear():
    _, events = feed([1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    assert events[2]["state"] == "ALARM"
    assert all(event["state"] == "ALARM" for event in events[3:10])
    assert events[10]["state"] == "CLEAR"
    assert events[10]["transition"] == "ALARM->CLEAR"


def test_prealarm_returns_to_clear_without_three_votes():
    _, events = feed([1, 0, 0, 0, 0, 0])
    assert events[0]["state"] == "PREALARM"
    assert events[-1]["state"] == "CLEAR"


def test_invalid_label_is_rejected():
    machine = TemporalAlarm()
    try:
        machine.update(2, frame_index=0, timestamp_seconds=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid label must fail")
