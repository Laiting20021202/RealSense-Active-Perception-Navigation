import threading
import tkinter as tk
from tkinter import ttk
from typing import Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

from isaac_realsense_sim.robopoint_goal_bridge_node import decode_rgb_image


class RoboPointGuiRosNode(Node):
    """Small ROS-facing backend for the RoboPoint instruction GUI."""

    def __init__(self) -> None:
        super().__init__("robopoint_gui_node")

        self.declare_parameter("rgb_topic", "/camera/color/image_raw")
        self.declare_parameter("instruction_topic", "/user_instruction")
        self.declare_parameter("selected_pixel_topic", "/robopoint/selected_pixel")
        self.declare_parameter("response_topic", "/robopoint/response")
        self.declare_parameter("window_title", "RoboPoint Goal GUI")
        self.declare_parameter("max_display_width", 900)
        self.declare_parameter("max_display_height", 540)
        self.declare_parameter("refresh_ms", 66)

        self.rgb_topic = str(self.get_parameter("rgb_topic").value)
        self.instruction_topic = str(self.get_parameter("instruction_topic").value)
        self.selected_pixel_topic = str(self.get_parameter("selected_pixel_topic").value)
        self.response_topic = str(self.get_parameter("response_topic").value)

        self.lock = threading.Lock()
        self.latest_rgb: Optional[np.ndarray] = None
        self.latest_rgb_frame = ""
        self.latest_selected_pixel: Optional[Tuple[float, float, float]] = None
        self.last_instruction = ""
        self.last_response = "等待 RoboPoint 回覆。"
        self.chat_messages = ["RoboPoint: 等待 RGB-D 影像與自然語言指令。"]

        sensor_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        self.create_subscription(Image, self.rgb_topic, self.rgb_callback, sensor_qos)
        self.create_subscription(PointStamped, self.selected_pixel_topic, self.selected_pixel_callback, 10)
        self.create_subscription(String, self.response_topic, self.response_callback, 10)
        self.instruction_pub = self.create_publisher(String, self.instruction_topic, 10)

        self.get_logger().info(
            "RoboPoint GUI backend ready: "
            f"rgb={self.rgb_topic}, instruction={self.instruction_topic}, "
            f"selected_pixel={self.selected_pixel_topic}, response={self.response_topic}"
        )

    def rgb_callback(self, msg: Image) -> None:
        rgb = decode_rgb_image(msg)
        if rgb is None:
            self.get_logger().warn(
                f"Unsupported RGB image encoding '{msg.encoding}' on {self.rgb_topic}.",
                throttle_duration_sec=5.0,
            )
            return
        with self.lock:
            self.latest_rgb = rgb
            self.latest_rgb_frame = msg.header.frame_id

    def selected_pixel_callback(self, msg: PointStamped) -> None:
        with self.lock:
            if msg.point.x < 0.0 or msg.point.y < 0.0:
                self.latest_selected_pixel = None
            else:
                self.latest_selected_pixel = (float(msg.point.x), float(msg.point.y), float(msg.point.z))

    def response_callback(self, msg: String) -> None:
        text = msg.data.strip()
        if not text:
            return
        with self.lock:
            self.last_response = text
            self.chat_messages.append(f"RoboPoint: {text}")
            self.chat_messages = self.chat_messages[-8:]

    def publish_instruction(self, text: str) -> bool:
        instruction = text.strip()
        if not instruction:
            self.get_logger().warn("GUI instruction is empty; not publishing.")
            return False
        msg = String()
        msg.data = instruction
        self.instruction_pub.publish(msg)
        with self.lock:
            self.last_instruction = instruction
            self.chat_messages.append(f"You: {instruction}")
            self.chat_messages = self.chat_messages[-8:]
        self.get_logger().info(f"Published GUI instruction: '{instruction}'")
        return True

    def snapshot(self):
        with self.lock:
            rgb = None if self.latest_rgb is None else self.latest_rgb.copy()
            pixel = self.latest_selected_pixel
            frame = self.latest_rgb_frame
            last_instruction = self.last_instruction
            last_response = self.last_response
            chat_messages = list(self.chat_messages)
        return rgb, pixel, frame, last_instruction, last_response, chat_messages


class RoboPointGui:
    def __init__(self, root: tk.Tk, node: RoboPointGuiRosNode) -> None:
        self.root = root
        self.node = node
        self.max_width = max(160, int(node.get_parameter("max_display_width").value))
        self.max_height = max(120, int(node.get_parameter("max_display_height").value))
        self.refresh_ms = max(30, int(node.get_parameter("refresh_ms").value))

        self.photo = None
        self.current_scale = 1.0
        self.display_size = (self.max_width, self.max_height)

        self.root.title(str(node.get_parameter("window_title").value))
        self.root.geometry(f"{self.max_width + 28}x{self.max_height + 250}")

        outer = ttk.Frame(root, padding=10)
        outer.grid(row=0, column=0, sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(1, weight=1)

        title = ttk.Label(outer, text="RoboPoint 語意導航", font=("Sans", 14, "bold"))
        title.grid(row=0, column=0, sticky="w", pady=(0, 6))

        self.canvas = tk.Canvas(
            outer,
            width=self.max_width,
            height=self.max_height,
            background="#111111",
            highlightthickness=1,
            highlightbackground="#333333",
        )
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.create_text(
            self.max_width / 2,
            self.max_height / 2,
            text="waiting for /camera/color/image_raw",
            fill="#dddddd",
            tags=("status_text",),
        )

        self.chat = tk.Text(
            outer,
            height=6,
            wrap=tk.WORD,
            state=tk.DISABLED,
            background="#f7f7f7",
            foreground="#222222",
        )
        self.chat.grid(row=2, column=0, sticky="ew", pady=(8, 0))

        command_row = ttk.Frame(outer)
        command_row.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        command_row.columnconfigure(0, weight=1)

        self.entry = ttk.Entry(command_row)
        self.entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.entry.insert(0, "走到三角錐前")
        self.entry.bind("<Return>", self.send_instruction)

        self.send_button = ttk.Button(command_row, text="送出", command=self.send_instruction)
        self.send_button.grid(row=0, column=1, sticky="e")

        self.status = tk.StringVar(value="等待 RGB 影像與 RoboPoint selected pixel")
        status_label = ttk.Label(outer, textvariable=self.status)
        status_label.grid(row=4, column=0, sticky="w", pady=(6, 0))

        self.root.after(self.refresh_ms, self.update_view)

    def send_instruction(self, event=None) -> None:
        if self.node.publish_instruction(self.entry.get()):
            self.status.set("已送出指令，等待 RoboPoint selected pixel...")

    def update_view(self) -> None:
        rgb, pixel, frame, last_instruction, last_response, chat_messages = self.node.snapshot()
        self.update_chat(chat_messages)
        if rgb is None:
            self.root.after(self.refresh_ms, self.update_view)
            return

        display_rgb, scale = self.resize_for_display(rgb)
        h, w = display_rgb.shape[:2]
        self.canvas.configure(width=w, height=h)
        self.photo = self.numpy_rgb_to_photo(display_rgb)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)

        status_parts = [f"RGB {rgb.shape[1]}x{rgb.shape[0]}"]
        if frame:
            status_parts.append(f"frame={frame}")
        if last_instruction:
            status_parts.append(f"instruction='{last_instruction}'")

        if pixel is not None:
            u, v, depth_m = pixel
            self.draw_selected_pixel(u * scale, v * scale)
            depth_text = f", depth={depth_m:.2f}m" if depth_m > 0.0 else ""
            status_parts.append(f"selected u={u:.1f}, v={v:.1f}{depth_text}")
        else:
            status_parts.append("尚未收到 /robopoint/selected_pixel")

        if last_response:
            status_parts.append(f"reply={last_response}")
        self.status.set(" | ".join(status_parts))
        self.root.after(self.refresh_ms, self.update_view)

    def update_chat(self, messages) -> None:
        self.chat.configure(state=tk.NORMAL)
        self.chat.delete("1.0", tk.END)
        self.chat.insert(tk.END, "\n".join(messages))
        self.chat.configure(state=tk.DISABLED)
        self.chat.see(tk.END)

    def resize_for_display(self, rgb: np.ndarray) -> Tuple[np.ndarray, float]:
        height, width = rgb.shape[:2]
        scale = min(self.max_width / float(width), self.max_height / float(height), 1.0)
        if scale >= 0.999:
            return rgb, 1.0

        new_w = max(1, int(width * scale))
        new_h = max(1, int(height * scale))
        xs = np.clip((np.arange(new_w) / scale).astype(np.int32), 0, width - 1)
        ys = np.clip((np.arange(new_h) / scale).astype(np.int32), 0, height - 1)
        return rgb[ys[:, None], xs[None, :]], scale

    def numpy_rgb_to_photo(self, rgb: np.ndarray) -> tk.PhotoImage:
        rgb_u8 = np.ascontiguousarray(rgb.astype(np.uint8, copy=False))
        height, width = rgb_u8.shape[:2]
        header = f"P6\n{width} {height}\n255\n".encode("ascii")
        return tk.PhotoImage(data=header + rgb_u8.tobytes(), format="PPM")

    def draw_selected_pixel(self, x: float, y: float) -> None:
        radius = 10
        self.canvas.create_oval(
            x - radius,
            y - radius,
            x + radius,
            y + radius,
            outline="#ff3030",
            width=3,
        )
        self.canvas.create_line(x - 16, y, x + 16, y, fill="#ffff33", width=2)
        self.canvas.create_line(x, y - 16, x, y + 16, fill="#ffff33", width=2)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RoboPointGuiRosNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    def spin_ros() -> None:
        try:
            executor.spin()
        except (KeyboardInterrupt, ExternalShutdownException):
            pass

    spin_thread = threading.Thread(target=spin_ros, daemon=True)
    spin_thread.start()

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        node.get_logger().error(f"Cannot start RoboPoint GUI. Check DISPLAY / X11: {exc}")
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        return

    app = RoboPointGui(root, node)

    def on_close() -> None:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    try:
        root.mainloop()
    finally:
        del app
        if rclpy.ok():
            executor.shutdown()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
