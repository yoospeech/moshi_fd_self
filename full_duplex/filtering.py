"""Dataset-independent assistant transcript/alignment acceptance rules."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class AlignmentFilter:
    min_duration: float = 5.0
    max_duration: float = 200.0
    min_words: int = 5
    min_words_per_second: float = .5
    max_words_per_second: float = 2.5
    min_speech_coverage: float = .05
    max_speech_coverage: float = .8

    def __post_init__(self):
        for lower, upper in [(self.min_duration,self.max_duration),
                             (self.min_words_per_second,self.max_words_per_second),
                             (self.min_speech_coverage,self.max_speech_coverage)]:
            if not (math.isfinite(lower) and math.isfinite(upper) and 0 <= lower <= upper):
                raise ValueError('invalid alignment filter bounds')
        if self.max_duration <= 0 or self.min_words < 0 or self.max_speech_coverage > 1:
            raise ValueError('invalid alignment filter settings')

    def duration_reason(self, duration):
        if not math.isfinite(duration) or not self.min_duration <= duration <= self.max_duration or duration <= 0:
            return 'duration'
        return None

    def rejection_reason(self, alignments, duration):
        """Return a stable reason or None; never repair invalid timestamps."""
        reason = self.duration_reason(duration)
        if reason:
            return reason
        intervals = []
        for item in alignments:
            try:
                word, timestamps, _speaker = item
                start, end = map(float, timestamps)
                if not isinstance(word,str) or not word.strip():
                    return 'alignment'
                if not (math.isfinite(start) and math.isfinite(end)
                        and 0 <= start <= end <= duration + .25):
                    return 'alignment'
            except (ValueError, TypeError):
                return 'alignment'
            intervals.append((max(0.,start),min(duration,end)))
        if len(alignments) < self.min_words:
            return 'words'
        if not self.min_words_per_second <= len(alignments)/duration <= self.max_words_per_second:
            return 'words_per_second'
        merged = []
        for start,end in sorted(intervals):
            if not merged or start > merged[-1][1]:
                merged.append([start,end])
            else:
                merged[-1][1] = max(merged[-1][1],end)
        coverage = sum(end-start for start,end in merged)/duration
        if not self.min_speech_coverage <= coverage <= self.max_speech_coverage:
            return 'speech_coverage'
        return None
