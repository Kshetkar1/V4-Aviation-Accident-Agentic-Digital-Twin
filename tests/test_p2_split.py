"""Verify event-level temporal partitioning with invented event IDs and dates."""

from datetime import date
import unittest

from aviation_twin.p2_split import EligibleEvent, split_chronologically


class ChronologicalSplitTests(unittest.TestCase):
    """Check ordering, the boundary, and invalid cohorts."""

    def test_uses_one_ordered_70_30_partition(self) -> None:
        """Return the earliest seven and latest three regardless of input order."""
        events = tuple(EligibleEvent(str(day), date(2020, 1, day)) for day in range(1, 11))
        split = split_chronologically(reversed(events))
        self.assertEqual(split.earlier, events[:7])
        self.assertEqual(split.later, events[7:])
        self.assertEqual(split.cutoff, date(2020, 1, 8))

    def test_same_day_events_stay_on_the_later_side_at_the_boundary(self) -> None:
        """Move the split earlier when its target falls within one occurrence date."""
        events = [
            EligibleEvent(str(index), date(2020, 1, min(index, 7)))
            for index in range(1, 11)
        ]
        split = split_chronologically(events)
        self.assertEqual(len(split.earlier), 6)
        self.assertEqual(len(split.later), 4)
        self.assertEqual(split.cutoff, date(2020, 1, 7))

    def test_rejects_duplicate_ids(self) -> None:
        """Reject multiple input records for one event rather than counting both."""
        with self.assertRaisesRegex(ValueError, "one eligible record per event ID"):
            split_chronologically([
                EligibleEvent("same-event", date(2020, 1, 1)),
                EligibleEvent("same-event", date(2020, 1, 2)),
            ])

    def test_rejects_empty_or_single_date_cohorts(self) -> None:
        """Reject a cohort that cannot form two nonempty chronological groups."""
        same_day = date(2020, 1, 1)
        for events in ([], [EligibleEvent("a", same_day), EligibleEvent("b", same_day)]):
            with self.subTest(events=events), self.assertRaisesRegex(ValueError, "distinct dates"):
                split_chronologically(events)
