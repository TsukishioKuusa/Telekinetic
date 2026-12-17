# Hardware integration and safety

Both hardware integrations are pending hardware verification. The default
package does not install BrainFlow or pymycobot. The Muse 2 adapter
deliberately raises a clear error if called. The myCobot adapter loads
pymycobot only when `--robot mycobot` is given (install with
`pip install -e ".[robot]"`) and has not yet been run on a robot.

## Muse 2

BrainFlow identifies the board as `BoardIds.MUSE_2_BOARD`. Query board
metadata for EEG channel indices and sampling rate; do not assume channel
indices or a sampling rate across devices and SDK versions. Install and verify
the operating-system-specific Bluetooth prerequisites before attempting live
capture. See [BrainFlow supported boards](https://brainflow.readthedocs.io/en/stable/SupportedBoards.html#muse-2)
and the [Python API](https://brainflow.readthedocs.io/en/stable/UserAPI.html).
The Muse 2 product specifications are available from
[Muse](https://choosemuse.com/products/muse-2).

## myCobot 280 Pi

The documented Python class is `pymycobot.MyCobot280`. Elephant Robotics'
example uses `/dev/ttyAMA0` at `1000000` baud; treat both as model-specific
settings to verify locally against the installed robot, OS, and vendor
documentation. The integration remains pending hardware verification.

First perform headband capture separately, without a robot attached. Then
conduct supervised, manual arm bring-up without EEG control. For any eventual
movement, secure the base, clear the full travel area, use prevalidated paths,
bound speeds and joint limits, and provide an independent operator stopping
method. Follow the
[manufacturer safety instructions](https://docs.elephantrobotics.com/docs/mycobot_280_pi_en/2-BasicSettings/3.UserNotice/3-UserInstructions.html)
and [Python API documentation](https://docs.elephantrobotics.com/docs/mycobot_280_pi_en/3-FunctionsAndApplications/6.developmentGuide/python/2_API.html).
