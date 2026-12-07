# Calibration and evaluation

Comparing eyes-open and eyes-closed alpha power is an offline signal-quality
check, not a movement trigger or proof of intent decoding.

For any eventual live trigger, collect labeled eyes-open trials with explicit
idle periods, tune thresholds per wearer, and validate on a separate session.
Keep calibration data local and record the acquisition settings and labels.
Track unintended pose requests per idle minute, missed triggers, and
end-to-end latency. Do not enable movement based only on the synthetic demo or
the eyes-open/eyes-closed contrast.
