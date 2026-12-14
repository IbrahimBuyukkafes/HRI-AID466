
"""
AID466 - Virtual Social Robot
Robot V2 - Modern Demo Interface

Features:
- Gradient background
- Soft ambient lighting
- Modern debug panel
- Participant mode
- Loading screen
- Automatic narration
- Manual strategy selection
"""

import sys
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pygame

from src.robot.controller import RobotController
from src.robot.settings import (
    BACKGROUND_COLOR,
    FPS,
    WINDOW_HEIGHT,
    WINDOW_TITLE,
    WINDOW_WIDTH,
)


# ==========================================
# UI COLORS
# ==========================================

CYAN = (103, 232, 249)
TEXT_PRIMARY = (232, 240, 248)
TEXT_SECONDARY = (148, 163, 184)
GREEN = (74, 222, 128)
AMBER = (251, 191, 36)


# ==========================================
# BACKGROUND
# ==========================================

def create_background(size):

    w, h = size

    background = pygame.Surface((w, h)).convert()

    top_color = (24, 34, 56)
    bottom_color = (8, 13, 24)

    # Vertical gradient
    for y in range(h):

        t = y / max(1, h - 1)

        color = tuple(
            int(top_color[i] +
                (bottom_color[i] - top_color[i]) * t)
            for i in range(3)
        )

        pygame.draw.line(
            background,
            color,
            (0, y),
            (w - 1, y)
        )

    # Smooth ambient glow
    glow_size = 320

    glow = pygame.Surface(
        (glow_size, glow_size),
        pygame.SRCALPHA
    )

    center = glow_size // 2

    for radius in range(center, 0, -1):

        strength = 1.0 - radius / center

        alpha = int(
            55 * strength ** 2
        )

        pygame.draw.circle(
            glow,
            (65, 140, 230, alpha),
            (center, center),
            radius
        )

    glow = pygame.transform.smoothscale(
        glow,
        (760, 760)
    )

    background.blit(
        glow,
        glow.get_rect(
            center=(w // 2, h // 2 + 10)
        )
    )

    return background


# ==========================================
# LOADING SCREEN
# ==========================================

def draw_loading_screen(screen, background):

    screen.blit(background, (0, 0))

    w, h = screen.get_size()

    card_width = 440
    card_height = 180

    card = pygame.Surface(
        (card_width, card_height),
        pygame.SRCALPHA
    )

    pygame.draw.rect(
        card,
        (10, 16, 28, 225),
        card.get_rect(),
        border_radius=24
    )

    pygame.draw.rect(
        card,
        (80, 130, 180, 100),
        card.get_rect(),
        width=1,
        border_radius=24
    )

    font = pygame.font.SysFont(
        "dejavusans", 27, bold=True
    )

    small_font = pygame.font.SysFont(
        "dejavusans", 15
    )

    title = font.render(
        "Robot hazırlanıyor...",
        True,
        TEXT_PRIMARY
    )

    subtitle = small_font.render(
        "Sesler ve animasyon verileri yükleniyor",
        True,
        TEXT_SECONDARY
    )

    card.blit(
        title,
        title.get_rect(
            center=(card_width // 2, 52)
        )
    )

    card.blit(
        subtitle,
        subtitle.get_rect(
            center=(card_width // 2, 91)
        )
    )

    # Loading indicator
    for i in range(3):

        pygame.draw.circle(
            card,
            CYAN,
            (
                card_width // 2 - 22 + i * 22,
                135
            ),
            5
        )

    screen.blit(
        card,
        card.get_rect(
            center=(w // 2, h // 2)
        )
    )

    pygame.display.flip()
    pygame.event.pump()


# ==========================================
# MODERN DEBUG PANEL
# ==========================================

def draw_debug_panel(
    screen,
    font,
    small_font,
    title_font,
    status,
    selected_strategy,
    auto_mode
):

    panel_width = 300
    panel_height = 350

    panel = pygame.Surface(
        (panel_width, panel_height),
        pygame.SRCALPHA
    )

    # Panel background
    pygame.draw.rect(
        panel,
        (10, 16, 28, 225),
        panel.get_rect(),
        border_radius=20
    )

    # Panel border
    pygame.draw.rect(
        panel,
        (75, 115, 165, 100),
        panel.get_rect(),
        width=1,
        border_radius=20
    )

    # Header status indicator
    pygame.draw.circle(
        panel,
        GREEN if status["speaking"] else CYAN,
        (22, 25),
        4
    )

    title = title_font.render(
        "ROBOT CONTROL",
        True,
        TEXT_PRIMARY
    )

    panel.blit(title, (35, 15))

    pygame.draw.line(
        panel,
        (45, 60, 82),
        (18, 47),
        (panel_width - 18, 47)
    )

    # Information rows
    rows = [
        (
            "Topic",
            str(status["topic"]).title()
        ),
        (
            "Segment",
            f"{status['segment']}/"
            f"{status['total_segments']}"
        ),
        (
            "Selected",
            selected_strategy.replace(
                "_", " "
            ).title()
        ),
        (
            "Last played",
            status["strategy"].replace(
                "_", " "
            ).title()
        ),
        (
            "Status",
            "Speaking" if status["speaking"]
            else "Idle"
        ),
        (
            "Auto mode",
            "Enabled" if auto_mode
            else "Disabled"
        ),
        (
            "Finished",
            "Yes" if status["finished"]
            else "No"
        )
    ]

    y = 65

    for label, value in rows:

        label_surface = small_font.render(
            label,
            True,
            TEXT_SECONDARY
        )

        value_color = TEXT_PRIMARY

        if label == "Status":
            value_color = (
                GREEN if status["speaking"]
                else CYAN
            )

        elif label == "Selected":
            value_color = CYAN

        elif label == "Auto mode" and auto_mode:
            value_color = GREEN

        elif label == "Finished" and status["finished"]:
            value_color = GREEN

        value_surface = font.render(
            value,
            True,
            value_color
        )

        panel.blit(
            label_surface,
            (18, y + 2)
        )

        panel.blit(
            value_surface,
            (
                panel_width - 18 -
                value_surface.get_width(),
                y
            )
        )

        y += 29

    # Segment progress
    progress = (
        status["segment"] /
        max(1, status["total_segments"])
    )

    progress = max(0.0, min(1.0, progress))

    bar_x = 18
    bar_y = 281
    bar_width = panel_width - 36

    pygame.draw.rect(
        panel,
        (35, 48, 68),
        (bar_x, bar_y, bar_width, 7),
        border_radius=4
    )

    pygame.draw.rect(
        panel,
        CYAN,
        (
            bar_x,
            bar_y,
            int(bar_width * progress),
            7
        ),
        border_radius=4
    )

    pygame.draw.line(
        panel,
        (45, 60, 82),
        (18, 302),
        (panel_width - 18, 302)
    )

    hint = small_font.render(
        "P: Participant   D: Debug",
        True,
        TEXT_SECONDARY
    )

    panel.blit(hint, (18, 316))

    screen.blit(panel, (24, 24))


# ==========================================
# BOTTOM CONTROL BAR
# ==========================================

def draw_control_bar(screen, small_font):

    w, h = screen.get_size()

    controls = (
        "SPACE  Play     "
        "1-4  Strategy     "
        "N  Next     "
        "A  Auto     "
        "S  Stop     "
        "R  Reset     "
        "P  Participant     "
        "ESC  Exit"
    )

    text = small_font.render(
        controls,
        True,
        TEXT_SECONDARY
    )

    bar_width = text.get_width() + 40
    bar_height = 40

    bar = pygame.Surface(
        (bar_width, bar_height),
        pygame.SRCALPHA
    )

    pygame.draw.rect(
        bar,
        (10, 16, 28, 185),
        bar.get_rect(),
        border_radius=14
    )

    pygame.draw.rect(
        bar,
        (75, 115, 165, 65),
        bar.get_rect(),
        width=1,
        border_radius=14
    )

    bar.blit(
        text,
        text.get_rect(
            center=(
                bar_width // 2,
                bar_height // 2
            )
        )
    )

    screen.blit(
        bar,
        bar.get_rect(
            midbottom=(w // 2, h - 16)
        )
    )


# ==========================================
# TOP RIGHT STATUS
# ==========================================

def draw_status_indicator(
    screen,
    small_font,
    speaking
):

    w, h = screen.get_size()

    label = (
        "SPEAKING" if speaking
        else "READY"
    )

    color = GREEN if speaking else CYAN

    text = small_font.render(
        label,
        True,
        color
    )

    badge_width = text.get_width() + 46

    badge = pygame.Surface(
        (badge_width, 34),
        pygame.SRCALPHA
    )

    pygame.draw.rect(
        badge,
        (10, 16, 28, 210),
        badge.get_rect(),
        border_radius=17
    )

    pygame.draw.circle(
        badge,
        color,
        (17, 17),
        4
    )

    badge.blit(text, (29, 8))

    screen.blit(
        badge,
        (w - badge_width - 24, 24)
    )


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    pygame.init()
    pygame.mixer.init()

    screen = pygame.display.set_mode(
        (WINDOW_WIDTH, WINDOW_HEIGHT)
    )

    pygame.display.set_caption(
        WINDOW_TITLE
    )

    # Background is generated once
    background = create_background(
        screen.get_size()
    )

    # Show loading screen before preloading
    draw_loading_screen(
        screen,
        background
    )

    robot = RobotController(screen)

    robot.select_topic("bees")

    robot.preload_audio()

    clock = pygame.time.Clock()

    font = pygame.font.SysFont(
        "dejavusans", 15
    )

    small_font = pygame.font.SysFont(
        "dejavusans", 13
    )

    title_font = pygame.font.SysFont(
        "dejavusans", 17, bold=True
    )

    running = True
    auto_mode = False
    debug_mode = True
    participant_mode = False

    strategy = "standard"

    strategy_keys = {
        pygame.K_1: "standard",
        pygame.K_2: "short_summary",
        pygame.K_3: "question",
        pygame.K_4: "surprising_fact"
    }

    try:

        while running:

            dt = min(
                clock.tick(FPS) / 1000.0,
                0.1
            )

            # ------------------------------
            # Keyboard controls
            # ------------------------------

            for event in pygame.event.get():

                if event.type == pygame.QUIT:

                    running = False

                elif event.type == pygame.KEYDOWN:

                    if event.key == pygame.K_ESCAPE:

                        running = False

                    elif event.key == pygame.K_SPACE:

                        if not robot.is_speaking():

                            robot.play_segment(
                                strategy
                            )

                    elif event.key == pygame.K_s:

                        auto_mode = False
                        robot.stop()

                    elif event.key == pygame.K_r:

                        auto_mode = False
                        robot.reset()
                        strategy = "standard"

                    elif event.key == pygame.K_n:

                        auto_mode = False

                        robot.next_segment(
                            interrupt=True
                        )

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

                            robot.play_segment(
                                "standard"
                            )

                    elif event.key == pygame.K_d:

                        debug_mode = not debug_mode

                    elif event.key == pygame.K_p:

                        participant_mode = (
                            not participant_mode
                        )

                        pygame.mouse.set_visible(
                            not participant_mode
                        )

            if not running:
                break

            # ------------------------------
            # Robot animations
            # ------------------------------

            robot.update(dt)

            # ------------------------------
            # Automatic narration
            # ------------------------------

            if (
                auto_mode
                and robot.is_segment_completed()
            ):

                if robot.next_segment():

                    robot.play_segment(
                        "standard"
                    )

                else:

                    auto_mode = False

                    print("Topic completed!")

            # ------------------------------
            # Rendering
            # ------------------------------

            screen.blit(
                background,
                (0, 0)
            )

            robot.draw()

            # UI hidden in participant mode
            if not participant_mode:

                status = robot.get_status()

                if debug_mode:

                    draw_debug_panel(
                        screen,
                        font,
                        small_font,
                        title_font,
                        status,
                        strategy,
                        auto_mode
                    )

                draw_status_indicator(
                    screen,
                    small_font,
                    status["speaking"]
                )

                draw_control_bar(
                    screen,
                    small_font
                )

            pygame.display.flip()

    finally:

        robot.stop()
        pygame.mouse.set_visible(True)
        pygame.quit()


if __name__ == "__main__":
    main()

