#!/usr/bin/env python3
"""Read the real arm, publish its state, and apply ROS 2 joint targets."""

import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import signal
import tempfile
import time
from typing import Dict, List, Optional

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool, Trigger

from .diagnostics import DriverDiagnostics
from .hardware_interface import FeetechBus, JointConfig, parse_joint_config


JOINT_STATE_TOPIC = "/real/joint_states"
JOINT_TARGET_TOPIC = "/joint_targets"
TORQUE_SERVICE = "/robot/set_torque"
WRITE_SPEED = 3000
WRITE_ACCELERATION = 30
MAX_SAMPLE_AGE_S = 0.25


class ArmIoNode(Node):
    """Own one servo bus and expose it through simple ROS 2 interfaces."""

    def __init__(self, bus: FeetechBus, config: JointConfig, config_path: Path,
                 config_sha256: str, diagnostics: Optional[DriverDiagnostics] = None) -> None:
        super().__init__("arm_io")
        self._bus = bus
        self._config = config
        profile = json.dumps({
            "schema": "running_driver_profile_v1",
            "config_path": str(config_path),
            "sha256": config_sha256,
            "joint_names": config.joint_names,
            "device": config.device,
            "control_hz": config.control_hz,
            "publish_hz": config.publish_hz,
            "max_vel_rad_s": config.max_vel_rad_s,
            "fix4_settled_hold": True,
        }, sort_keys=True)
        self.declare_parameter(
            "jetsoncube_driver_profile", profile,
            ParameterDescriptor(read_only=True), ignore_override=True,
        )
        self.get_logger().info(f"Loaded driver profile: {profile}")

        self._measured: Optional[List[float]] = None
        self._commanded: Optional[List[float]] = None
        self._targets: Dict[str, float] = {}
        self._torque_enabled = False
        self._moving_to_target = False
        self._last_write_time = 0.0
        self._last_feedback_time = None
        self._last_target_time = None
        self._hold_pending = False
        self._settled_pose = None
        self._last_target_stamp = None
        self._unchanged_since = None
        self._diagnostics = diagnostics
        self._diagnostic_target_stamps: Dict[str, int] = {}
        self._diagnostic_feedback_stamp = None
        if diagnostics is not None:
            diagnostics.emit("profile", profile=json.loads(profile), servo_id=config.servo_id,
                             center_tick=config.center_tick, ticks_per_rev=config.ticks_per_rev,
                             sign=config.sign, zero_offset_rad=config.zero_offset_rad)

        # 이전 프로그램이 토크를 켠 채 종료되었을 수도 있으므로 실제 하드웨어에
        # 해제 명령을 보내고 나서 ROS 인터페이스를 시작한다.
        try:
            self._bus.disable_torque()
        except Exception as exc:
            raise RuntimeError(f"시작 시 토크 해제 실패: {exc}") from exc

        self._state_publisher = self.create_publisher(
            JointState,
            JOINT_STATE_TOPIC,
            10,
        )
        self._target_subscription = self.create_subscription(
            JointState,
            JOINT_TARGET_TOPIC,
            self._on_target,
            10,
        )
        self._torque_service = self.create_service(
            SetBool,
            TORQUE_SERVICE,
            self._on_set_torque,
        )
        self._settled_service = self.create_service(Trigger, "~/hold_settled", self._hold_settled)

        # 상태 읽기와 목표 쓰기는 서로 다른 주기로 실행된다.
        self._read_timer = self.create_timer(
            1.0 / self._config.publish_hz,
            self._read_and_publish,
        )
        self._control_timer = self.create_timer(
            1.0 / self._config.control_hz,
            self._control_step,
        )

        self.get_logger().info(
            f"Publishing measured positions on {JOINT_STATE_TOPIC}"
        )
        self.get_logger().info(
            f"Subscribing to targets on {JOINT_TARGET_TOPIC}"
        )
        self.get_logger().info(f"Torque service: {TORQUE_SERVICE}")
        self.get_logger().warning("Servo torque is disabled on startup")

    def _read_and_publish(self) -> None:
        """Read every servo and publish one JointState message."""
        try:
            self._measured = self._bus.read_positions()
        except Exception as exc:
            self.get_logger().error(f"관절값 읽기 실패: {exc}")
            if self._diagnostics is not None and self._torque_enabled:
                self._diagnostics.emit("feedback_error", error=str(exc))
            return

        self._last_feedback_time = time.monotonic()
        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.name = list(self._config.joint_names)
        message.position = list(self._measured)
        self._state_publisher.publish(message)
        if self._diagnostics is not None:
            stamp = message.header.stamp
            self._diagnostic_feedback_stamp = stamp.sec * 10**9 + stamp.nanosec
            if self._torque_enabled:
                self._diagnostics.emit("feedback", stamp_ros_ns=self._diagnostic_feedback_stamp,
                                       measured_rad=list(self._measured),
                                       position_tick=self._bus.last_position_ticks,
                                       servo_goal_readback_tick=None, load_raw=None,
                                       supply_voltage_v=None)

    def _on_set_torque(
        self,
        request: SetBool.Request,
        response: SetBool.Response,
    ) -> SetBool.Response:
        """Turn all servo torque on or off."""
        if request.data:
            if self._torque_enabled:
                response.success = True
                response.message = "실제 로봇 토크가 이미 켜져 있습니다."
                return response
            if self._measured is None:
                response.success = False
                response.message = (
                    "현재 관절값을 아직 읽지 못해 토크를 켤 수 없습니다."
                )
                return response

            # 토크를 켤 때 현재 자세를 첫 목표로 사용한다. 갑작스러운 이동을
            # 방지하고 현재 자세에서 그대로 힘이 들어가게 하기 위한 처리다.
            try:
                self._measured = self._bus.enable_torque_at_current_pose(
                    WRITE_SPEED,
                    WRITE_ACCELERATION,
                )
            except Exception as exc:
                response.success = False
                response.message = f"토크 활성화 실패: {exc}"
                self.get_logger().error(response.message)
                if self._diagnostics is not None:
                    self._diagnostics.emit("command_error", reason="torque_on", error=str(exc))
                return response

            self._commanded = list(self._measured)
            self._targets = dict(
                zip(self._config.joint_names, self._measured)
            )
            self._torque_enabled = True
            self._moving_to_target = False
            self._last_write_time = time.monotonic()
            self._last_feedback_time = self._last_write_time
            self._last_target_time = None
            self._hold_pending = False
            if self._diagnostics is not None:
                # Staging reads a newer sample directly and does not publish it to ROS.
                self._diagnostic_feedback_stamp = None
                self._diagnostic_target_stamps.clear()
                self._record_write("torque_on", self._measured, self._commanded)
            response.success = True
            response.message = "현재 자세를 유지하며 실제 로봇 토크를 켰습니다."
            self.get_logger().info(response.message)
            return response

        if not self._torque_enabled:
            response.success = True
            response.message = "실제 로봇 토크가 이미 꺼져 있습니다."
            return response

        try:
            self._bus.disable_torque()
        except Exception as exc:
            response.success = False
            response.message = f"토크 해제 실패: {exc}"
            self.get_logger().error(response.message)
            return response

        self._torque_enabled = False
        self._commanded = None
        self._settled_pose = self._unchanged_since = self._last_target_stamp = None
        self._targets.clear()
        self._moving_to_target = False
        self._last_target_time = None
        self._hold_pending = False
        if self._diagnostics is not None:
            self._diagnostic_target_stamps.clear()
            self._diagnostics.emit("torque_off", stamp_ros_ns=self.get_clock().now().nanoseconds)
        response.success = True
        response.message = "실제 로봇 토크를 해제했습니다."
        self.get_logger().warning(response.message)
        return response

    def _on_target(self, message: JointState) -> None:
        """Validate a full or partial JointState target and save it."""
        if not self._torque_enabled:
            self.get_logger().warning(
                "토크가 꺼져 있어 /joint_targets 명령을 무시합니다."
            )
            return
        if not message.name or len(message.name) != len(message.position):
            self.get_logger().error("name과 position 배열을 확인하세요.")
            return
        stamp_ns = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp_ns) / 1e9
        if stamp_ns <= 0 or not -0.01 <= age <= MAX_SAMPLE_AGE_S:
            self.get_logger().warning("오래되었거나 시각이 없는 관절 명령을 거부했습니다.")
            return
        if (self._hold_pending or self._last_feedback_time is None
                or time.monotonic() - self._last_feedback_time > MAX_SAMPLE_AGE_S):
            return
        if len(set(message.name)) != len(message.name):
            self.get_logger().error("같은 관절 이름을 중복해서 보낼 수 없습니다.")
            return

        accepted: Dict[str, float] = {}
        for name, raw_position in zip(message.name, message.position):
            if name not in self._config.joint_names:
                self.get_logger().error(f"알 수 없는 관절 이름: {name}")
                return
            position = float(raw_position)
            lower, upper = self._config.limit_rad[name]
            if not math.isfinite(position) or not lower <= position <= upper:
                self.get_logger().error(
                    f"{name}={position:.4f} rad 명령 거부; "
                    f"허용 범위=[{lower:.4f}, {upper:.4f}] rad"
                )
                return
            accepted[name] = position

        # 일부 관절만 들어오면 나머지 관절은 기존 목표를 유지한다.
        if (self._unchanged_since is None or self._last_target_time is None
                or accepted != self._targets):
            self._unchanged_since = time.monotonic()
        self._settled_pose = None
        self._last_target_stamp = stamp_ns if len(accepted) == len(self._config.joint_names) else None
        self._targets.update(accepted)
        self._moving_to_target = True
        self._last_target_time = time.monotonic()
        if self._diagnostics is not None:
            self._diagnostic_target_stamps.update({name: stamp_ns for name in accepted})
            self._diagnostics.emit("target_accepted", stamp_ros_ns=self.get_clock().now().nanoseconds,
                                   source_stamp_ros_ns=stamp_ns, target_rad_by_name=accepted)
        values = ", ".join(
            f"{name}={position:.3f}" for name, position in accepted.items()
        )
        self.get_logger().debug(f"Accepted real-arm target: {values} rad")

    def _hold_settled(self, request, response):
        """Finish a stationary stream without changing any servo setpoint."""
        now = time.monotonic()
        response.success = False
        response.message = "No fresh stationary full-arm target"
        if (not self._torque_enabled or self._hold_pending or self._moving_to_target
                or self._last_target_stamp is None or self._last_target_time is None
                or self._last_feedback_time is None or self._unchanged_since is None
                or now-self._last_target_time > .15 or now-self._last_feedback_time > .10
                or now-self._unchanged_since < .15):
            return response
        for name, actual, cmd in zip(self._config.joint_names, self._measured, self._commanded, strict=True):
            limit = .065 if name == "elbow_flex" else .025
            if not (abs(cmd-self._targets[name]) <= 1e-9 and abs(actual-cmd) <= limit):
                return response
        self._settled_pose = list(self._measured)
        self._last_target_time = None
        response.success = True
        response.message = json.dumps(dict(stamp_ns=self._last_target_stamp, command=self._commanded))
        if self._diagnostics is not None:
            self._diagnostics.emit("settled_hold", commanded_rad=list(self._commanded),
                                   measured_rad=self._settled_pose, source_stamp_ros_ns=self._last_target_stamp)
        return response

    def _record_write(self, reason, target, command):
        self._diagnostics.emit(
            "command_written", reason=reason, stamp_ros_ns=self.get_clock().now().nanoseconds,
            target_rad=list(target), commanded_rad=list(command),
            target_source_stamp_ros_ns_by_name=dict(self._diagnostic_target_stamps),
            feedback_stamp_ros_ns=self._diagnostic_feedback_stamp, measured_rad=list(self._measured),
            position_tick=self._bus.last_position_ticks,
            transmitted_goal_tick=self._bus.last_written_ticks,
            servo_goal_readback_tick=None, load_raw=None, supply_voltage_v=None,
        )

    def _control_step(self) -> None:
        """Move the saved command toward the target within velocity limits."""
        if not self._torque_enabled or self._commanded is None:
            return

        now = time.monotonic()
        if self._last_feedback_time is None or now - self._last_feedback_time > MAX_SAMPLE_AGE_S:
            if not self._hold_pending:
                self.get_logger().error("관절 피드백이 끊겨 새 서보 명령을 중지했습니다.")
            self._hold_pending = True
            return
        target_expired = (
            self._last_target_time is not None
            and now - self._last_target_time > MAX_SAMPLE_AGE_S
        )
        if self._settled_pose is not None and any(
                abs(q-ref) > .012 for q, ref in zip(self._measured, self._settled_pose, strict=True)):
            self._hold_pending = True
            self.get_logger().error("Settled hold drifted. Requesting a measured-position hold.")
        if self._hold_pending or target_expired:
            self._settled_pose = None
            self._hold_pending = True
            measured = list(self._measured)
            try:
                self._bus.write_positions(measured, WRITE_SPEED, WRITE_ACCELERATION)
            except Exception as exc:
                self.get_logger().error(f"실측 자세 유지 실패: {exc}")
                if self._diagnostics is not None:
                    self._diagnostics.emit("command_error", reason="timeout_hold", error=str(exc))
                return
            self._commanded = measured
            self._targets = dict(zip(self._config.joint_names, measured))
            self._moving_to_target = False
            self._last_write_time = now
            self._last_target_time = None
            self._hold_pending = False
            if self._diagnostics is not None:
                self._diagnostic_target_stamps.clear()
                self._record_write("timeout_hold", measured, measured)
            self.get_logger().warning("명령/피드백 시간 초과 후 실측한 관절 자세를 유지합니다.")
            return

        target = [
            self._targets.get(name, self._commanded[index])
            for index, name in enumerate(self._config.joint_names)
        ]
        heartbeat_period = 1.0 / self._config.heartbeat_hz
        if (
            not self._moving_to_target
            and now - self._last_write_time < heartbeat_period
        ):
            return

        # 한 제어 주기에 이동할 수 있는 최대 각도만큼 목표에 접근한다.
        dt = 1.0 / self._config.control_hz
        next_command: List[float] = []
        for index, name in enumerate(self._config.joint_names):
            current = self._commanded[index]
            difference = target[index] - current
            max_step = self._config.max_vel_rad_s[name] * dt
            step = max(-max_step, min(max_step, difference))
            next_command.append(current + step)

        try:
            self._bus.write_positions(
                next_command,
                WRITE_SPEED,
                WRITE_ACCELERATION,
            )
        except Exception as exc:
            self.get_logger().error(f"관절 목표 쓰기 실패: {exc}")
            if self._settled_pose is not None:
                self._hold_pending = True
            if self._diagnostics is not None:
                self._diagnostics.emit("command_error", reason="control", error=str(exc),
                                       commanded_rad=next_command)
            return

        self._commanded = next_command
        self._last_write_time = now
        if self._diagnostics is not None:
            self._record_write("control", target, next_command)
        reached = all(
            abs(goal - command) <= 1.0e-9
            for goal, command in zip(target, next_command)
        )
        if reached and self._moving_to_target:
            self._moving_to_target = False
            self.get_logger().info("목표 명령에 도달해 현재 목표를 유지합니다.")

    def stop(self) -> None:
        """Release torque before closing the serial connection."""
        try:
            # 쓰기 도중의 부분 실패에서는 내부 bool과 실제 토크가 다를 수 있다.
            self._bus.disable_torque()
            if rclpy.ok():
                self.get_logger().warning("종료 전에 실제 로봇 토크를 해제했습니다.")
            else:
                print("종료 전에 실제 로봇 토크를 해제했습니다.", flush=True)
        except Exception as exc:
            message = f"종료 중 토크 해제 실패: {exc}"
            if rclpy.ok():
                self.get_logger().error(message)
            else:
                print(message, flush=True)
        finally:
            self._bus.close()


def main(args=None) -> None:
    """Load the joint configuration and run one ArmIoNode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--diagnostics-jsonl", type=Path,
                        help="Create a new JSONL trace of active-arm feedback and commands")
    options = parser.parse_args(args)
    rclpy.init(args=[])
    bus = None
    node = None
    device_lock = None
    diagnostics = None
    try:
        config_path = options.config.resolve(strict=True)
        payload = config_path.read_bytes()
        config = parse_joint_config(payload)
        device = Path(config.device).resolve(strict=True)
        # Resolve serial aliases to the same local device before taking the lock.
        lock_key = f"{device.stat().st_rdev:x}"
        lock_path = Path(tempfile.gettempdir()) / f"jetsoncube-arm-{lock_key}.lock"
        device_lock = lock_path.open("a")
        try:
            fcntl.flock(device_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another JetsonCube driver is using {device}") from error
        if options.diagnostics_jsonl is not None:
            diagnostics = DriverDiagnostics(options.diagnostics_jsonl)
        bus = FeetechBus(config)
        node = ArmIoNode(bus, config, config_path, hashlib.sha256(payload).hexdigest(), diagnostics)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # 중복 SIGINT가 Viewer·ROS·시리얼 정리를 중단하지 않도록 한다.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            if node is not None:
                node.stop()
            elif bus is not None:
                # 노드 초기화에 실패한 경우에도 시리얼 포트를 정리한다.
                try:
                    bus.disable_torque()
                finally:
                    bus.close()
        finally:
            if node is not None:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            if device_lock is not None:
                device_lock.close()
            if diagnostics is not None:
                diagnostics.close()


if __name__ == "__main__":
    main()
