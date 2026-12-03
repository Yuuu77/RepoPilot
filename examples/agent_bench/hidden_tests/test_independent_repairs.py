from parcelops.labels import unique_labels
from parcelops.totals import merge_scan_counts


def test_labels_are_trimmed_before_deduplication():
    labels = [" n-3  ", None, "N-3", "\t", " sea ", "SEA", "", "aa 4"]
    original = labels.copy()
    assert unique_labels(labels) == ["N-3", "SEA", "AA 4"]
    assert labels == original
    assert unique_labels([None, "", "  "]) == []


def test_signed_deltas_accumulate_and_keep_first_depot_order():
    rows = [("N", 0), ("W", 5), ("N", 2), ("W", -5), ("E", -1),
            ("W", 3), ("E", 1), ("S", -4)]
    original = rows.copy()
    assert list(merge_scan_counts(rows).items()) == [("N", 2), ("W", 3), ("S", -4)]
    assert rows == original


def test_only_final_zero_is_omitted():
    assert merge_scan_counts([("W", 4), ("W", -4)]) == {}
    assert merge_scan_counts([]) == {}
