"""Virtual social robot: animated avatar, Turkish TTS playback, lip sync, narration.

Originally developed by Emre Elmas as robot_module/; see src/robot/README.md.
The adaptation logic controls it through RobotController.
"""

from .controller import RobotController

__all__ = ["RobotController"]
