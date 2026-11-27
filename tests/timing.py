"""How long a test waits for something that is expected to happen."""

# A net for a hang, not a measure of speed: a passing test never waits this long.
# A daemon start is 6 to 9 s on a quiet machine, but with an antivirus scanning every
# file read it took 55 s alone and over 120 s beside four test workers.
HANG_TIMEOUT_S = 300.0

# How long the fake llama-server serves before it crashes, from its first healthy
# answer. The caller still checks that the launched process owns the port before
# it counts the server ready: 47 to 78 ms of CPU, 25 to 116 ms wall at 58 % load
# on Windows. At 0.2 s the crash landed first under a full test run.
CRASH_AFTER_SERVING_S = "2.0"
