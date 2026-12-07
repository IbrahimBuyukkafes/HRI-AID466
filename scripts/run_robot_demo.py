r"""Robot demo: the virtual robot on its own, controlled from the keyboard.

Run from the project root (conda activate hri):  python scripts/run_robot_demo.py
Keys: SPACE play, 1-4 strategy, N next segment, A automatic, S stop, R reset,
      D debug text, ESC exit.  (Originally robot_module/main.py by Emre Elmas.)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pygame  # noqa: E402

from src.robot.controller import RobotController  # noqa: E402
from src.robot.settings import (  # noqa: E402
    BACKGROUND_COLOR, FPS, WINDOW_HEIGHT, WINDOW_TITLE, WINDOW_WIDTH,
)


def main():

    pygame.init()
    pygame.mixer.init()

    screen = pygame.display.set_mode(
        (WINDOW_WIDTH, WINDOW_HEIGHT)
    )

    pygame.display.set_caption(WINDOW_TITLE)

    clock = pygame.time.Clock()

    robot = RobotController(screen)

    robot.select_topic("bees")
    robot.preload_audio()

    font = pygame.font.SysFont("dejavusans,segoeui,arial", 18)

    running = True
    auto_mode = False
    debug_mode = True

    strategy = "standard"

    strategy_keys = {
        pygame.K_1: "standard",
        pygame.K_2: "short_summary",
        pygame.K_3: "question",
        pygame.K_4: "surprising_fact"
    }

    while running:

        dt = clock.tick(FPS) / 1000.0

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_SPACE:

                    if not robot.is_speaking():

                        robot.play_segment(strategy)

                elif event.key == pygame.K_s:

                    auto_mode = False
                    robot.stop()

                elif event.key == pygame.K_r:

                    auto_mode = False
                    robot.reset()
                    strategy = "standard"

                elif event.key == pygame.K_n:

                    # Works while speaking too: stops the current segment and
                    # moves on (previously N was silently ignored while speaking).
                    auto_mode = False
                    robot.next_segment(interrupt=True)
                    strategy = "standard"

                elif event.key in strategy_keys:

                    if not robot.is_speaking():

                        strategy = strategy_keys[
                            event.key
                        ]

                elif event.key == pygame.K_a:

                    if not robot.is_speaking():

                        robot.reset()

                        strategy = "standard"
                        auto_mode = True

                        robot.play_segment("standard")

                elif event.key == pygame.K_d:

                    debug_mode = not debug_mode

        if not running:
            break

        robot.update(dt)

        # Automatic narration
        if auto_mode and robot.is_segment_completed():

            if robot.next_segment():

                robot.play_segment("standard")

            else:

                auto_mode = False
                print("Topic completed!")

        screen.fill(BACKGROUND_COLOR)

        robot.draw()

        if debug_mode:

            status = robot.get_status()

            debug_lines = [
                f"Topic: {status['topic']}",

                f"Segment: {status['segment']}"
                f"/{status['total_segments']}",

                f"Selected strategy: {strategy}",

                f"Last played: {status['strategy']}",

                f"Speaking: {status['speaking']}",

                f"Automatic mode: {auto_mode}",

                f"Finished: {status['finished']}"
            ]

            for i, line in enumerate(debug_lines):

                surface = font.render(
                    line,
                    True,
                    (180, 190, 205)
                )

                screen.blit(
                    surface,
                    (25, 25 + i * 28)
                )

        pygame.display.flip()

    robot.stop()
    pygame.quit()


if __name__ == "__main__":
    main()
