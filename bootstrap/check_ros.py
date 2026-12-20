"""Load the middleware and ROS message types without opening robot hardware."""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool
from vassar_feetech_servo_sdk import ServoController
import yaml


def main() -> None:
    rclpy.init()
    try:
        node = Node("jetson_cube_runtime_check", enable_rosout=False, start_parameter_services=False)
        try:
            node.create_publisher(JointState, "~/type_probe", 1)
            node.create_subscription(JointState, "~/type_probe", lambda _message: None, 1)
            node.create_client(SetBool, "~/type_probe_service")
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()
    print(f"ROS types, middleware and driver dependencies ready ({ServoController.__name__}, PyYAML {yaml.__version__}).")


if __name__ == "__main__":
    main()
