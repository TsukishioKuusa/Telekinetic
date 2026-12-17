import threading

from muse_mycobot.control.sequence import Pose, PoseVerifier, SequenceRunner

LIMITS = dict(joint_min_deg=[-90] * 6, joint_max_deg=[90] * 6, max_speed=30, max_step_deg=60)
POSES = {
    "home": Pose("home", (0,) * 6),
    "ready": Pose("ready", (0, -20, -30, 45, 0, 0)),
    "far": Pose("far", (85, 0, 0, 0, 0, 0)),
    "outside": Pose("outside", (120, 0, 0, 0, 0, 0)),
}


class FakeArm:
    def __init__(self, block=False):
        self.angles = (0.0,) * 6
        self.sent = []
        self.stopped = False
        self.block = block
        self.moving = threading.Event()

    def current_angles(self):
        return self.angles

    def move_to(self, angles, speed):
        self.sent.append(tuple(angles))
        self.angles = tuple(angles)

    def wait_until_reached(self, angles, timeout_s, abort):
        self.moving.set()
        return not abort.wait(timeout_s) if self.block else True

    def stop(self):
        self.stopped = True


def runner(arm, speed=20):
    return SequenceRunner(arm, PoseVerifier(**LIMITS), POSES, speed=speed, log=lambda _: None)


def test_chain_runs_every_step_in_order():
    arm = FakeArm()
    assert runner(arm).run(["ready", "home"]) == "completed"
    assert arm.sent == [POSES["ready"].angles_deg, POSES["home"].angles_deg]


def test_verifier_rejects_and_nothing_further_moves():
    for name, reason in (("outside", "joint1_out_of_limits"), ("far", "step_too_large")):
        arm = FakeArm()
        assert runner(arm).run([name, "home"]) == f"rejected:{reason}"
        assert arm.sent == []
    assert runner(FakeArm(), speed=50).run(["ready"]) == "rejected:speed_above_limit"


def test_abort_stops_a_running_chain():
    arm = FakeArm(block=True)
    chain = runner(arm)
    assert chain.start(["ready", "home"])
    arm.moving.wait(1)
    assert not chain.start(["home"])  # busy
    chain.abort()
    chain.join(1)
    assert chain.last_outcome == "aborted"
    assert arm.stopped
    assert arm.sent == [POSES["ready"].angles_deg]
