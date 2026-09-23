#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
from typing import Optional

class Singleton:
    _instance = None

    @classmethod
    def instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def reset(self):
        self.value = 0.0

class Cost(Singleton):
    def __init__(self):
        self.value = 0.0

class PromptTokens(Singleton):
    def __init__(self):
        self.value = 0.0

class CompletionTokens(Singleton):
    def __init__(self):
        self.value = 0.0

class Nedges(Singleton):
    def __init__(self):
        self.value = []
    def calculate_average(self):
        if self.value:
            return sum(self.value) / len(self.value)
        else:
            return 0.0

class Nagents(Singleton):
    def __init__(self):
        self.value = []
    def calculate_average(self):
        if self.value:
            return sum(self.value) / len(self.value)
        else:
            return 0.0

class Execution_Time(Singleton):
    def __init__(self):
        self.value = []  # in async environment, record each (start_time, end_time)

    def calculate_time(self):
        intervals = self.value
        if not intervals:
            return 0.0
        sorted_intervals = sorted(intervals, key=lambda x: x[0])
        merged = [sorted_intervals[0]]
        for s, e in sorted_intervals[1:]:
            last_s, last_e = merged[-1]
            if s <= last_e:
                new_e = max(last_e, e)
                merged[-1] = (last_s, new_e)
            else:
                merged.append((s, e))
        union_total = sum(e - s for s, e in merged)
        return union_total

class Encoding_Time(Singleton):
    def __init__(self):
        self.value = []  # in async environment, record each (start_time, end_time)

    def calculate_time(self):
        intervals = self.value
        if not intervals:
            return 0.0
        sorted_intervals = sorted(intervals, key=lambda x: x[0])
        merged = [sorted_intervals[0]]
        for s, e in sorted_intervals[1:]:
            last_s, last_e = merged[-1]
            if s <= last_e:
                new_e = max(last_e, e)
                merged[-1] = (last_s, new_e)
            else:
                merged.append((s, e))
        union_total = sum(e - s for s, e in merged)
        return union_total

class Ageneration_Time(Singleton):
    def __init__(self):
        self.value = []  # in async environment, record each (start_time, end_time)

    def calculate_time(self):
        intervals = self.value
        if not intervals:
            return 0.0
        sorted_intervals = sorted(intervals, key=lambda x: x[0])
        merged = [sorted_intervals[0]]
        for s, e in sorted_intervals[1:]:
            last_s, last_e = merged[-1]
            if s <= last_e:
                new_e = max(last_e, e)
                merged[-1] = (last_s, new_e)
            else:
                merged.append((s, e))
        union_total = sum(e - s for s, e in merged)
        return union_total

class Lgeneration_Time(Singleton):
    def __init__(self):
        self.value = []  # in async environment, record each (start_time, end_time)

    def calculate_time(self):
        intervals = self.value
        if not intervals:
            return 0.0
        sorted_intervals = sorted(intervals, key=lambda x: x[0])
        merged = [sorted_intervals[0]]
        for s, e in sorted_intervals[1:]:
            last_s, last_e = merged[-1]
            if s <= last_e:
                new_e = max(last_e, e)
                merged[-1] = (last_s, new_e)
            else:
                merged.append((s, e))
        union_total = sum(e - s for s, e in merged)
        return union_total

class Encoding_Memory(Singleton):
    def __init__(self):
        self.value = []
    def calculate_peak_memory(self):
        if self.value:
            return max(self.value)
        else:
            return 0.0

class Ageneration_Memory(Singleton):
    def __init__(self):
        self.value = []
    def calculate_peak_memory(self):
        if self.value:
            return max(self.value)
        else:
            return 0.0

class Lgeneration_Memory(Singleton):
    def __init__(self):
        self.value = []
    def calculate_peak_memory(self):
        if self.value:
            return max(self.value)
        else:
            return 0.0

class Mode(Singleton):
    def __init__(self):
        self.value = ""
