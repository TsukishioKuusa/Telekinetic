# Local data

Keep local sessions, calibration outputs, and logs out of version control.
Replay CSVs use microvolts and the exact channel order `TP9,AF7,AF8,TP10`.
The required columns are `elapsed_s,TP9,AF7,AF8,TP10`; `elapsed_s` is a
monotonic timestamp in seconds from the beginning of the session. Preserve
timestamps rather than resampling away gaps. Store session metadata locally
with sample rate, channel order, units, labels, and acquisition/session timing.
The checked-in synthetic fixture is for tests and demos only.
