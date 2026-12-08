from muse_mycobot.control.gate import GateResult
from muse_mycobot.types import DecoderResult


class DryRunLogger:
    def __init__(self, demo_pose: str = "DEMO_POSE"):
        self.demo_pose = demo_pose

    def log(self, decoded: DecoderResult, gate_result: GateResult) -> str:
        pose = f" pose={self.demo_pose}" if gate_result.decision.value == "ACCEPTED" else ""
        return (
            f"intent={decoded.intent.value} score={decoded.score:.3f} "
            f"decision={gate_result.decision.value} reason={gate_result.reason}{pose}"
        )
