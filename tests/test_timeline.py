"""Chunk coverage and final-chunk sizing."""

from support import MediaTestCase
from mnodes_test.minimax.timeline import Timeline, chunk_window


class TimelineTests(MediaTestCase):
    def test_explicit_window_position(self):
        timeline = Timeline(288)
        chunk = chunk_window(timeline, 1, 102, 124)
        self.assertEqual((chunk.start, chunk.end, chunk.emit_start, chunk.emit_end), (102, 226, 124, 226))

    def test_exact_coverage_and_short_final_chunk(self):
        for total in (1, 5, 24, 123, 124, 125, 226, 288, 500):
            timeline = Timeline(total)
            for start in range(0, total, timeline.chunk_frames):
                chunk = chunk_window(timeline, 0, start, start)
                self.assertEqual(chunk.start, chunk.emit_start)
                self.assertEqual(chunk.emit_end, min(total, start + timeline.chunk_frames))
                self.assertEqual((chunk.end - chunk.start) % 17, 5)
                self.assertLess(chunk.end - chunk.emit_end, 17)
        for arguments in ((0, 124), (288, 125)):
            with self.assertRaises(ValueError):
                Timeline(*arguments)
        with self.assertRaises(ValueError):
            chunk_window(Timeline(24), 1, 24, 12)
