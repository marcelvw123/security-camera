"""Adjust one camera's sensitivity using observed motion and recording activity."""


class AutoMotionSensitivity:
    WINDOW_SECONDS = 300
    QUIET_SECONDS = 3600
    MAX_SAMPLE_GAP_SECONDS = 30
    MIN_SAMPLES_PER_WINDOW = 30
    NEW_EPISODE_SECONDS = 5

    def __init__(self, level):
        self.minimum = max(1, level - 2)
        self.maximum = min(10, level + 2)
        self.level = level
        self.reason = None
        self.last_sample = None
        self._reset_activity(None)

    def _reset_activity(self, now):
        self.window_start = now
        self.samples = self.motion_samples = self.episodes = self.recordings = 0
        self.last_motion = None
        self.quiet_seconds = self.quiet_recordings = 0

    def note_recording(self):
        self.recordings += 1

    def observe(self, now, motion):
        if self.last_sample is None or now - self.last_sample > self.MAX_SAMPLE_GAP_SECONDS:
            self._reset_activity(now)
        self.last_sample = now
        self.samples += 1
        if motion:
            self.motion_samples += 1
            if self.last_motion is None or now - self.last_motion >= self.NEW_EPISODE_SECONDS:
                self.episodes += 1
            self.last_motion = now

        elapsed = now - self.window_start
        if elapsed < self.WINDOW_SECONDS:
            return self.level

        enough_samples = self.samples >= self.MIN_SAMPLES_PER_WINDOW
        motion_ratio = self.motion_samples / self.samples
        if enough_samples and (motion_ratio >= .25 or self.episodes >= 12):
            if self.level > self.minimum:
                self.level -= 1
                self.reason = 'Reduced after frequent motion'
            self.quiet_seconds = self.quiet_recordings = 0
        elif enough_samples and motion_ratio <= .02 and self.quiet_recordings + self.recordings <= 1:
            self.quiet_seconds += elapsed
            self.quiet_recordings += self.recordings
            if self.quiet_seconds >= self.QUIET_SECONDS:
                if self.level < self.maximum:
                    self.level += 1
                    self.reason = 'Raised after a quiet hour'
                self.quiet_seconds = self.quiet_recordings = 0
        else:
            self.quiet_seconds = self.quiet_recordings = 0

        self.window_start = now
        self.samples = self.motion_samples = self.episodes = self.recordings = 0
        return self.level
