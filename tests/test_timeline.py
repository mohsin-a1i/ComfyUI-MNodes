"""Chunk coverage and final-chunk sizing."""

from support import MediaTestCase
from mnodes_test.minimax.timeline import Timeline, chunks


class TimelineTests(MediaTestCase):
    def test_twelve_seconds(self):
        self.assertEqual([(c.start, c.end, c.emit_start, c.emit_end) for c in chunks(Timeline(288))],
                         [(0, 124, 0, 124), (102, 226, 124, 226), (204, 294, 226, 288)])

    def test_exact_coverage_and_short_final_chunk(self):
        for total in (1, 5, 24, 123, 124, 125, 226, 288, 500):
            plan = chunks(Timeline(total))
            emitted = [frame for c in plan for frame in range(c.emit_start, c.emit_end)]
            self.assertEqual(emitted, list(range(total)))
            self.assertTrue(all((c.end - c.start) % 17 == 5 for c in plan))
            self.assertLess(plan[-1].end - total, 17)
        for arguments in ((0, 124, 22), (288, 125, 22), (288, 124, 23)):
            with self.assertRaises(ValueError):
                Timeline(*arguments)
