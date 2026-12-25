# Hardware integration and safety

Both hardware integrations are pending hardware verification. The laptop
package needs `pylsl` only for live sessions (`pip install -e ".[lsl]"`); only
the Pi needs `pymycobot`.

## Muse 2

The headband connects to the laptop through `../muse-eeg`, which publishes the
EEG over LSL. Check signal quality in its window before every session. The
Muse 2 product specifications are available from
[Muse](https://choosemuse.com/products/muse-2).

## myCobot 280 Pi

The documented Python class is `pymycobot.MyCobot280`. Elephant Robotics'
example uses `/dev/ttyAMA0` at `1000000` baud, the defaults in
`pi/arm_config.json`; verify both on your robot. `pi/arm_server.py` drives the
arm and remains pending hardware verification.

First perform headband capture separately, without a robot attached. Then
conduct supervised, manual arm bring-up without EEG control. For any eventual
movement, secure the base, clear the full travel area, use prevalidated paths,
bound speeds and joint limits, and provide an independent operator stopping
method. Follow the
[manufacturer safety instructions](https://docs.elephantrobotics.com/docs/mycobot_280_pi_en/2-BasicSettings/3.UserNotice/3-UserInstructions.html)
and [Python API documentation](https://docs.elephantrobotics.com/docs/mycobot_280_pi_en/3-FunctionsAndApplications/6.developmentGuide/python/2_API.html).
