import unittest

from auto_motion_sensitivity import AutoMotionSensitivity


class AutoMotionSensitivityTests(unittest.TestCase):
    def test_frequent_motion_lowers_one_step_each_window_with_a_limit(self):
        tuning = AutoMotionSensitivity(5)
        levels = {}
        for second in range(901):
            levels[second] = tuning.observe(second, second % 8 < 3)

        self.assertEqual([levels[second] for second in (299, 300, 600, 900)], [5, 4, 3, 3])
        self.assertEqual(tuning.reason, 'Reduced after frequent motion')

    def test_quiet_hour_raises_sensitivity_but_recording_activity_delays_it(self):
        tuning = AutoMotionSensitivity(5)
        for second in range(4201):
            if second in (100, 400):
                tuning.note_recording()
            level = tuning.observe(second, False)
            if second == 3600:
                self.assertEqual(level, 5)
        self.assertEqual(level, 6)
        self.assertEqual(tuning.reason, 'Raised after a quiet hour')

    def test_disconnected_time_does_not_count_as_quiet(self):
        tuning = AutoMotionSensitivity(5)
        for second in range(3001):
            tuning.observe(second, False)
        for second in range(7200, 7901):
            level = tuning.observe(second, False)
        self.assertEqual(level, 5)
