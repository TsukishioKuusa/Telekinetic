# Calibration and evaluation

`muse-mycobot calibrate` records eyes open and eyes closed (30 s each by
default), then cues three jaw clenches. It suggests the 95th percentile of the
eyes-open scores as the alpha threshold and reports how many cued clenches the
detector caught and how many it found without a cue. Its rates come from the
same recording, so confirm them in a separate session.

Comparing eyes-open and eyes-closed alpha power is an offline signal-quality
check, not a movement trigger or proof of intent decoding.

For any eventual live trigger, collect labeled eyes-open trials with explicit
idle periods, tune thresholds per wearer, and validate on a separate session.
Keep calibration data local and record the acquisition settings and labels.
Track unintended pose requests per idle minute, missed triggers, and
end-to-end latency. Do not enable movement based only on the synthetic demo or
the eyes-open/eyes-closed contrast.
