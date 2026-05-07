import os
import signal
import subprocess
import time


TARGET_COMMS = {"gzserver", "gzclient"}
TARGET_TOKENS = (
    "spawn_simple_entity",
    "drl_goal_planner_node",
    "realsense_observation_node",
    "safety_filter_node",
    "mouse_goal_follower_node",
    "depthimage_to_laserscan_node",
    "moving_obstacle_controller_node",
)


def list_processes():
    output = subprocess.check_output(["ps", "-eo", "pid=,comm=,args="], text=True)
    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            pid_text, rest = line.split(None, 1)
            comm, args = rest.split(None, 1)
            yield int(pid_text), comm, args
        except ValueError:
            continue


def should_kill(pid: int, comm: str, args: str, self_pid: int, parent_pid: int) -> bool:
    if pid in (self_pid, parent_pid, 1):
        return False
    if comm in TARGET_COMMS:
        return True
    return any(token in args for token in TARGET_TOKENS)


def main() -> None:
    self_pid = os.getpid()
    parent_pid = os.getppid()
    victims = []
    for pid, comm, args in list_processes():
        if should_kill(pid, comm, args, self_pid, parent_pid):
            victims.append(pid)

    if not victims:
        return

    for pid in victims:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError:
            pass

    time.sleep(0.4)
    for pid in victims:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            continue
        except PermissionError:
            continue
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            pass


if __name__ == "__main__":
    main()
