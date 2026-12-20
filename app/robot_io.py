"""Jetson ROS 2 joint feedback and explicit, calibrated target publishing."""

import json
import math
import os
import time
from pathlib import Path


JOINTS = (
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
)
PREPARED_RAD = (0.0, -1.0, 1.25, 0.35, 0.0, 0.43)
MESSAGE_TYPE = "sensor_msgs/msg/JointState"
TORQUE_SERVICE = "/robot/set_torque"


def _numbers(values, size, field):
    if not isinstance(values, (tuple, list)) or len(values) != size:
        raise ValueError(f"{field} must have {size} values")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) for value in values):
        raise ValueError(f"{field} must have only finite numbers")
    return tuple(float(value) for value in values)


def ordered_positions(message):
    names, positions = list(message.name), list(message.position)
    if len(names) != len(positions) or len(set(names)) != len(names):
        raise ValueError("JointState has duplicate names or mismatched arrays")
    if not all(name in names for name in JOINTS):
        raise ValueError("JointState is missing required arm or gripper joints")
    by_name = dict(zip(names, positions))
    return _numbers([by_name[name] for name in JOINTS], len(JOINTS), "JointState")


class RobotIO:
    """Subscribe to feedback. Create a target publisher only after arm()."""

    def __init__(self, config_path=None, enable_motion=False):
        if enable_motion and config_path is None:
            raise ValueError("Motion requires an explicit calibrated robot config")
        path = Path(config_path) if config_path else Path(__file__).with_name("robot.example.json")
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid robot config JSON in {path}: {exc}") from exc
        self.feedback_topic = config["feedback_topic"]
        self.target_topic = config["target_topic"]
        self.driver_node = config["driver_node"]
        if (any(not isinstance(name, str) or not name.startswith("/")
                for name in (self.feedback_topic, self.target_topic, self.driver_node))
                or self.feedback_topic == self.target_topic):
            raise ValueError("Robot config needs distinct absolute ROS topics and an absolute driver node name")
        self.max_age = _numbers([config["max_feedback_age_s"]], 1, "max_feedback_age_s")[0]
        self.home = _numbers(config["home_rad"], len(JOINTS), "home_rad")
        self.home_tolerance = _numbers([config["home_tolerance_rad"]], 1, "home_tolerance_rad")[0]
        if (not 0 < self.max_age <= 0.5 or not 0 < self.home_tolerance <= 0.15
                or any(abs(actual - expected) > 1e-9
                       for actual, expected in zip(self.home, PREPARED_RAD))):
            raise ValueError("Use the frozen ready pose and positive home/stale tolerances in the allowed range")
        if set(config["joints"]) != set(JOINTS):
            raise ValueError("Robot config needs all six named joints")
        self.joints = []
        for name in JOINTS:
            row = config["joints"][name]
            sign, offset, lower, upper, step = _numbers(
                [row["sign"], row["offset_rad"], row["min_rad"], row["max_rad"], row["max_step_rad"]],
                5, name,
            )
            if sign not in (-1, 1) or lower >= upper or not 0 < step <= 0.15:
                raise ValueError(f"{name} needs valid sign, driver radian limits and max step")
            self.joints.append((sign, offset, lower, upper, step))
        if enable_motion and config["calibrated"] is not True:
            raise ValueError("Robot config is uncalibrated. Verify signs, offsets, limits and prepared pose on the lab arm.")
        self._driver_sha256 = (config.get("commissioning") or {}).get("driver_config_sha256")

        import rclpy
        from rclpy.context import Context
        from rclpy.duration import Duration
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import JointState
        if enable_motion:
            from std_srvs.srv import SetBool

        self.motion_enabled = enable_motion
        self._ros = rclpy
        self._context = Context()
        self._message = JointState
        self._target_qos = QoSProfile(depth=1, lifespan=Duration(seconds=self.max_age))
        self._sample = None
        self._received = None
        self._stamp_ns = None
        self._error = "Waiting for valid joint feedback"
        self._last_target = None
        self._last_publish_ns = None
        self._publisher = None
        self._node = None
        self._executor = None
        rclpy.init(args=[], context=self._context)
        try:
            self._node = rclpy.create_node("team9_motion_joint_adapter", context=self._context)
            self._executor = SingleThreadedExecutor(context=self._context)
            self._executor.add_node(self._node)
            self._subscription = self._node.create_subscription(
                JointState, self.feedback_topic, self._receive,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
            )
            if enable_motion:
                self._torque_type = SetBool
                self._torque_client = self._node.create_client(SetBool, TORQUE_SERVICE)
        except Exception:
            self.close()
            raise

    def _receive(self, message):
        try:
            source_ns = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
            age = (self._node.get_clock().now().nanoseconds - source_ns) / 1e9
            if source_ns <= 0 or not -0.01 <= age <= self.max_age:
                raise ValueError(f"Invalid or stale JointState header age {age:.3f} s")
            if self._stamp_ns is not None and source_ns <= self._stamp_ns:
                return
            positions = ordered_positions(message)
            self._sample = [
                sign * position + offset
                for position, (sign, offset, *_rest) in zip(positions, self.joints)
            ]
            self._received = time.monotonic()
            self._stamp_ns = source_ns
        except ValueError as error:
            self._sample = None
            self._error = str(error)

    def _fresh(self):
        if self._sample is None or time.monotonic() - self._received > self.max_age:
            return False
        age = (self._node.get_clock().now().nanoseconds - self._stamp_ns) / 1e9
        return -0.01 <= age <= self.max_age

    def read(self, timeout=0.5):
        """Return the six latest fresh model-convention angles in radians."""
        timeout = _numbers([timeout], 1, "Feedback timeout")[0]
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if not self._context.ok():
                raise RuntimeError("ROS 2 joint feedback context has shut down")
            self._executor.spin_once(timeout_sec=0.0)
            if self._fresh():
                return list(self._sample)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                reason = self._error if self._sample is None else "Joint feedback is stale"
                raise TimeoutError(f"{self.feedback_topic}: {reason}")
            self._executor.spin_once(timeout_sec=min(remaining, 0.05))

    @staticmethod
    def _endpoint_name(info):
        return f"{info.node_namespace.rstrip('/')}/{info.node_name}"

    def _check_graph(self, publishers):
        states = self._node.get_publishers_info_by_topic(self.feedback_topic)
        targets = self._node.get_subscriptions_info_by_topic(self.target_topic)
        expected = (self.driver_node, MESSAGE_TYPE)
        if ([(self._endpoint_name(item), item.topic_type) for item in states] != [expected]
                or expected not in [(self._endpoint_name(item), item.topic_type) for item in targets]):
            raise RuntimeError(
                f"Expected only {self.driver_node} to provide {self.feedback_topic} "
                f"and also subscribe to {self.target_topic}. Stop the separate read-only servo process."
            )
        if self._node.count_publishers(self.target_topic) != publishers:
            raise RuntimeError("Competing joint target publisher or ROS discovery incomplete")

    def verify_driver_profile(self, expected_sha256=None):
        """Confirm the commissioned SHA against the driver owning ROS feedback."""
        from rcl_interfaces.msg import ParameterType
        from rcl_interfaces.srv import GetParameters

        expected_sha256 = self._driver_sha256 if expected_sha256 is None else expected_sha256
        if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
            raise ValueError("Robot commissioning is missing the expected driver SHA-256")
        publishers = int(self._publisher is not None)
        self._check_graph(publishers)
        client = self._node.create_client(GetParameters, self.driver_node + "/get_parameters")
        try:
            if not client.wait_for_service(timeout_sec=1.0):
                raise RuntimeError("Driver profile service unavailable. Start the V2 driver in this folder.")
            request = GetParameters.Request()
            request.names = ["jetsoncube_driver_profile"]
            future = client.call_async(request)
            until = time.monotonic() + 1.0
            while not future.done() and time.monotonic() < until:
                self._executor.spin_once(timeout_sec=max(0, min(.05, until - time.monotonic())))
            if not future.done():
                future.cancel()
                raise TimeoutError("Running driver did not return its loaded profile")
            response = future.result()
            if (response is None or len(response.values) != 1
                    or response.values[0].type != ParameterType.PARAMETER_STRING):
                raise RuntimeError("Running driver has no V2 profile. Restart the driver in this folder.")
            try:
                profile = json.loads(response.values[0].string_value)
            except ValueError as error:
                raise RuntimeError("Running driver returned an invalid profile") from error
            if (not isinstance(profile, dict) or profile.get("schema") != "running_driver_profile_v1"
                    or profile.get("sha256") != expected_sha256 or profile.get("joint_names") != list(JOINTS)):
                raise RuntimeError(
                    f"Running driver profile does not match the commissioned SHA-256 {expected_sha256}. "
                    "Stop the driver and restart it from the intended installation."
                )
            configured_path = os.environ.get("JETSON_CUBE_DRIVER_CONFIG")
            if configured_path and profile.get("config_path") != str(Path(configured_path).resolve()):
                raise RuntimeError("Driver is running from another installation. Restart it from this folder.")
            self._check_graph(publishers)
            return profile
        finally:
            self._node.destroy_client(client)

    def arm(self, checked_start=None, *, deadline=math.inf):
        """Enable the mapped driver at a checked pose before publishing targets."""
        if not self.motion_enabled:
            raise RuntimeError("Motor target publishing is disabled")
        if self._publisher is not None:
            raise RuntimeError("A motor target session is already active")
        sample = self.read()
        pose = self.home if checked_start is None else checked_start
        tolerance = self.home_tolerance if checked_start is None else .005
        self._require_pose(sample, pose, tolerance)
        self._to_driver(sample)
        self.verify_driver_profile()
        self._publisher = self._node.create_publisher(
            self._message, self.target_topic, self._target_qos,
        )
        self._last_target = sample
        try:
            match_deadline = min(deadline, time.monotonic() + 1.0)
            while self._publisher.get_subscription_count() == 0:
                if time.monotonic() >= match_deadline:
                    raise RuntimeError("Joint target driver has not matched the publisher")
                self._executor.spin_once(timeout_sec=0.05)
            self._check_graph(1)
            current = self.read(timeout=max(0, min(.25, deadline - time.monotonic())))
            self._require_pose(current, pose, tolerance)
            self._enable_torque(deadline)
            current = self.read(timeout=max(0, min(.25, deadline - time.monotonic())))
            self._require_pose(current, pose, tolerance)
            self._to_driver(current)
            self._last_target = current
            return current
        except Exception:
            self._node.destroy_publisher(self._publisher)
            self._publisher = None
            self._last_target = None
            raise

    @staticmethod
    def _require_pose(sample, pose, tolerance):
        if any(abs(actual - expected) > tolerance for actual, expected in zip(sample, pose)):
            raise RuntimeError("Actual arm differs from the checked start pose")

    def _enable_torque(self, deadline):
        stop = min(deadline, time.monotonic() + 2.0)
        if time.monotonic() >= stop or not self._torque_client.wait_for_service(
            timeout_sec=max(0, min(.5, stop - time.monotonic())),
        ):
            raise RuntimeError(f"Driver torque service unavailable: {TORQUE_SERVICE}")
        if time.monotonic() >= stop:
            raise TimeoutError("Preparation deadline before requesting torque")
        request = self._torque_type.Request()
        request.data = True
        future = self._torque_client.call_async(request)
        while not future.done() and time.monotonic() < stop:
            self._executor.spin_once(timeout_sec=max(0, min(.05, stop - time.monotonic())))
        if not future.done():
            future.cancel()
            raise TimeoutError("No torque acknowledgement. Check the arm's state at the rig.")
        result = future.result()
        if result is None or not result.success:
            raise RuntimeError(f"Driver rejected torque: {getattr(result, 'message', '')}")

    def validate_target(self, targets_rad):
        """Check model angles against the configured driver range without sending."""
        self._to_driver(_numbers(list(targets_rad), len(JOINTS), "Motor target"))

    def feedback_stamp(self):
        """Most recent accepted source timestamp for distinguishing fresh samples."""
        return self._stamp_ns

    def feedback_age(self):
        """Age of the last sample by receive time and by the source ROS clock."""
        if not self._fresh():
            raise TimeoutError("Joint feedback expired before command selection")
        return max(
            0.0,
            time.monotonic() - self._received,
            (self._node.get_clock().now().nanoseconds - self._stamp_ns) / 1e9,
        )

    def _to_driver(self, model_angles):
        command = []
        for name, angle, row in zip(JOINTS, model_angles, self.joints):
            sign, offset, lower, upper, _step = row
            position = sign * (angle - offset)
            if not math.isfinite(position) or not lower <= position <= upper:
                raise ValueError(f"{name} target is outside calibrated driver limits")
            command.append(position)
        return command

    def _publish(self, positions):
        message = self._message()
        message.header.stamp = self._node.get_clock().now().to_msg()
        message.name = list(JOINTS)
        message.position = positions
        self._publisher.publish(message)
        stamp = message.header.stamp
        self._last_publish_ns = stamp.sec * 10**9 + stamp.nanosec

    def prepare_settled_hold(self):
        """Discover the fix4 driver before arming. Do not send a service request."""
        from std_srvs.srv import Trigger
        self._hold_type = Trigger
        self._hold_client = self._node.create_client(Trigger, self.driver_node + "/hold_settled")
        if not self._hold_client.wait_for_service(timeout_sec=1.):
            raise RuntimeError("Fix4 settled hold service unavailable")

    def hold_settled(self, goal, deadline):
        """Require acknowledgement of the exact last target. Keep stop() available on errors."""
        if self._publisher is None or self._last_publish_ns is None:
            raise RuntimeError("No active target to hold")
        self._check_graph(1)
        # Allow the 30 Hz writer to process the final repeated command.
        time.sleep(.05)
        self._require_pose(self.read(timeout=0.), goal, .025)
        if time.monotonic() >= deadline:
            raise TimeoutError("Expired before hold handoff")
        future = self._hold_client.call_async(self._hold_type.Request())
        until = min(deadline, time.monotonic()+.12)
        while not future.done() and time.monotonic() < until:
            self._executor.spin_once(timeout_sec=max(0., min(.02, until-time.monotonic())))
        if not future.done():
            future.cancel()
            raise TimeoutError("Settled hold was not acknowledged")
        reply = future.result()
        if reply is None or not reply.success:
            raise RuntimeError("Driver rejected settled hold")
        ack = json.loads(reply.message)
        command = _numbers(ack["command"], len(JOINTS), "Acknowledged hold")
        if (ack["stamp_ns"] != self._last_publish_ns or any(
                abs(a-b) > 1e-9 for a, b in zip(command, self._to_driver(self._last_target), strict=True))):
            raise RuntimeError("Driver acknowledged a different target")
        return ack

    def finish_settled_hold(self):
        """Release only after an acknowledged and observed stationary handoff."""
        self._check_graph(1)
        self._node.destroy_publisher(self._publisher)
        self._publisher = self._last_target = self._last_publish_ns = None

    def send(self, targets_rad, *, before_publish=None):
        """Send a bounded model-angle target to the already running driver."""
        if self._publisher is None:
            raise RuntimeError("Motor target publisher is not armed")
        try:
            target = _numbers(list(targets_rad), len(JOINTS), "Motor target")
            actual = self.read(timeout=0.0)
            self._check_graph(1)
            positions = self._to_driver(target)
            for name, goal, measured, previous, row in zip(
                JOINTS, target, actual, self._last_target, self.joints,
            ):
                max_step = row[-1]
                if max(abs(goal - measured), abs(goal - previous)) > max_step:
                    raise RuntimeError(f"{name} target exceeds verified command step or tracking error")
            if before_publish is not None:
                before_publish(actual, self.feedback_stamp())
            self._publish(positions)
            self._last_target = target
        except (TypeError, ValueError, RuntimeError, TimeoutError):
            self.stop()
            raise

    def stop(self):
        """Request a hold at the fresh measured pose while the channel is valid."""
        publisher = self._publisher
        if publisher is None:
            return False
        try:
            self._check_graph(1)
            current = self.read(timeout=0.0)
            self._publish(self._to_driver(current))
            return publisher.wait_for_all_acked(self._target_qos.lifespan)
        except (RuntimeError, TimeoutError, ValueError):
            return False
        finally:
            self._node.destroy_publisher(publisher)
            self._publisher = None
            self._last_target = None

    def close(self):
        try:
            self.stop()
        finally:
            if self._executor is not None:
                self._executor.shutdown()
                self._executor = None
            if self._node is not None:
                self._node.destroy_node()
                self._node = None
            if self._context.ok():
                self._ros.shutdown(context=self._context)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
