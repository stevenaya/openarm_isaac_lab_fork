"""List the OpenArm environments registered with Isaac Lab."""

from isaaclab.cli import list_envs


if __name__ == "__main__":
    list_envs(["--keyword", "OpenArm"])
