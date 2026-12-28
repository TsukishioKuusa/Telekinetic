import threading
import time

import pytest

from muse_mycobot.control.arm_api_link import ArmApiLink, check_sequences


class FakeApi:
    """Mimics arm_api.py: POST /cmd starts one command, GET /state reports it."""

    def __init__(self, outcome="moved", busy_polls=1, refuse_step=None):
        self.posts: list[dict] = []
        self.state = {"busy": False, "msg": "ready"}
        self.outcome = outcome
        self.busy_polls = busy_polls
        self.refuse_step = refuse_step
        self._left = 0
        self.lock = threading.Lock()

    def __call__(self, method, url, body, timeout_s):
        with self.lock:
            if method == "GET" and url.endswith("/state"):
                if self.state["busy"]:
                    self._left -= 1
                    if self._left <= 0:
                        step = len([p for p in self.posts if p["op"] != "stop"])
                        msg = "refused: desk" if step == self.refuse_step else self.outcome
                        self.state = {"busy": False, "msg": msg}
                return 200, dict(self.state)
            if method == "POST" and url.endswith("/cmd"):
                self.posts.append(body)
                if body["op"] == "stop":
                    self.state = {"busy": False, "msg": "stopped"}
                    return 200, {"ok": True}
                if self.state["busy"]:
                    return 409, {"ok": False, "msg": "busy"}
                self.state = {"busy": True, "msg": f"running {body['op']}"}
                self._left = self.busy_polls
                return 202, {"ok": True}
        return 404, {}


SEQ = {"demo": [{"op": "jog", "dz": 20}, {"op": "jog", "dz": -20}]}


def wait_replies(link, timeout_s=2.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        replies = link.replies()
        if replies:
            return replies
        time.sleep(0.01)
    return []


def make(api, **kw):
    return ArmApiLink("http://pi:8081/api/", SEQ, http=api, poll_s=0.01, **kw)


def test_runs_every_step_in_order_then_reports_done():
    api = FakeApi()
    link = make(api)
    assert link.send("demo")
    assert wait_replies(link) == [{"seq": 1, "status": "done", "reason": "2 steps"}]
    assert api.posts == SEQ["demo"]


def test_a_second_send_is_refused_while_a_sequence_runs():
    api = FakeApi(busy_polls=50)
    link = make(api)
    assert link.send("demo")
    assert not link.send("demo")
    link.stop()


def test_a_refusal_from_the_api_ends_the_sequence():
    api = FakeApi(refuse_step=1)
    link = make(api)
    link.send("demo")
    [reply] = wait_replies(link)
    assert reply["status"] == "rejected" and "refused: desk" in reply["reason"]
    assert api.posts == [SEQ["demo"][0]]  # the second step was never sent


def test_stop_cancels_the_sequence_and_sends_stop():
    api = FakeApi(busy_polls=10**6)
    link = make(api)
    link.send("demo")
    time.sleep(0.05)
    link.stop()
    [reply] = wait_replies(link)
    assert reply["status"] == "stopped"
    assert {"op": "stop"} in api.posts
    assert len([p for p in api.posts if p["op"] == "jog"]) == 1


def test_unknown_sequence_is_rejected_without_touching_the_arm():
    api = FakeApi()
    link = make(api)
    link.send("dance")
    [reply] = wait_replies(link)
    assert reply["status"] == "rejected"
    assert api.posts == []


def test_unreachable_api_fails_at_connect():
    def down(*args):
        raise OSError("refused")
    with pytest.raises(ConnectionError):
        ArmApiLink("http://pi:8081/api", SEQ, http=down)


def test_losing_the_api_mid_sequence_stops_and_marks_the_link_dead():
    api = FakeApi(busy_polls=10**6)
    link = make(api)
    link.send("demo")
    time.sleep(0.05)

    def down(*args):
        raise OSError("gone")
    link._http = down
    [reply] = wait_replies(link)
    assert reply["status"] == "stopped"
    assert not link.alive


@pytest.mark.parametrize("bad", [{"demo": []}, {"demo": [{"op": "stop"}]},
                                 {"demo": [{"op": "fly"}]}, {"demo": "jog"}])
def test_sequences_only_use_known_motion_ops(bad):
    with pytest.raises(ValueError):
        check_sequences(bad)


def test_a_steering_step_is_sent_once_and_angles_are_read():
    api = FakeApi(busy_polls=10)
    api.state["angles"] = [1, 2, 3, 4, 5, 6]
    link = make(api)
    assert link.angles() == [1, 2, 3, 4, 5, 6]
    assert link.move_joint(1, -3.5)
    assert not link.move_joint(1, -3.5)
    assert wait_replies(link)[0]["status"] == "done"
    assert api.posts == [{"op": "joint", "j": 1, "delta": -3.5}]


def test_a_stop_that_races_the_step_is_sent_again():
    api = FakeApi(busy_polls=1000)

    def http(method, url, body, timeout_s):
        if body and body["op"] == "joint":
            link._cancel.set()  # stop() was called just before the API accepted the step
        return api(method, url, body, timeout_s)
    link = make(http)
    link.move_joint(1, 3.0)
    assert wait_replies(link)[0]["status"] == "stopped"
    assert api.posts[-1] == {"op": "stop"}


def test_a_finished_step_reports_the_measured_angles():
    api = FakeApi()
    link = make(lambda m, u, b, t: (lambda r: (r[0], r[1] | {"angles": [0, 7, 0, 0, 0, 0]}))(
        api(m, u, b, t)))
    link.move_joint(2, 3.0)
    assert wait_replies(link)[0]["angles"] == [0, 7, 0, 0, 0, 0]
