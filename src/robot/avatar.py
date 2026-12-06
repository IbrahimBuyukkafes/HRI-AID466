import pygame
import math
import random
from .settings import *  # noqa: F403

class RobotAvatar:

    def __init__(self, screen):
        self.screen = screen

        self.center_x = WINDOW_WIDTH // 2
        self.center_y = WINDOW_HEIGHT // 2

        self.mouth_openness = 0.0
        self.eye_openness = 1.0
        self.is_speaking = False
        
        # Animation settings
        self.base_center_y = self.center_y
        self.animation_time = 0.0

        # Blink settings
        self.blink_timer = 0.0
        self.next_blink = random.uniform(3.0, 6.0)
        self.blink_duration = 0.18
        self.is_blinking = False
        self.blink_progress = 0.0

    def draw_body(self):

        cx = self.center_x
        cy = self.center_y

        # Ground shadow
        pygame.draw.ellipse(
            self.screen,
            (5, 8, 14),
            (cx - 150, cy + 205, 300, 25)
        )

        # Neck
        pygame.draw.rect(
            self.screen,
            ROBOT_SHADOW_COLOR,
            (cx - 30, cy + 110, 60, 75),
            border_radius=15
        )

        # Base
        pygame.draw.rect(
            self.screen,
            ROBOT_BODY_COLOR,
            (cx - 110, cy + 165, 220, 45),
            border_radius=22
        )

    def draw_head(self):

        cx = self.center_x
        cy = self.center_y

        # Left ear
        pygame.draw.rect(
            self.screen,
            ROBOT_SHADOW_COLOR,
            (cx - 190, cy - 55, 50, 120),
            border_radius=24
        )

        # Right ear
        pygame.draw.rect(
            self.screen,
            ROBOT_SHADOW_COLOR,
            (cx + 140, cy - 55, 50, 120),
            border_radius=24
        )

        # Head shell
        pygame.draw.rect(
            self.screen,
            ROBOT_BODY_COLOR,
            (
                cx - ROBOT_WIDTH // 2,
                cy - ROBOT_HEIGHT // 2,
                ROBOT_WIDTH,
                ROBOT_HEIGHT
            ),
            border_radius=85
        )

        # Face panel
        pygame.draw.rect(
            self.screen,
            FACE_COLOR,
            (cx - 150, cy - 110, 300, 215),
            border_radius=65
        )

        # Status light
        pygame.draw.rect(
            self.screen,
            EYE_COLOR,
            (cx - 18, cy - 155, 36, 7),
            border_radius=4
        )

    def draw_eyes(self):

        cx = self.center_x
        cy = self.center_y

        eye_width = 45
        eye_height = max(
            3, int(65 * self.eye_openness)
        )

        eye_y = cy - 30 - eye_height // 2

        for offset in [-70, 70]:

            pygame.draw.rect(
                self.screen,
                EYE_COLOR,
                (
                    cx + offset - eye_width // 2,
                    eye_y,
                    eye_width,
                    eye_height
                ),
                border_radius=min(22, eye_height // 2)
            )

    def draw_mouth(self):

        cx = self.center_x
        cy = self.center_y

        if self.is_speaking:

            mouth_height = max(
                3, int(45 * self.mouth_openness)
            )

            mouth_width = int(
                40 + 30 * self.mouth_openness
            )

            pygame.draw.ellipse(
                self.screen,
                MOUTH_COLOR,
                (
                    cx - mouth_width // 2,
                    cy + 58 - mouth_height // 2,
                    mouth_width,
                    mouth_height
                )
            )

        else:

            pygame.draw.arc(
                self.screen,
                MOUTH_COLOR,
                (cx - 35, cy + 35, 70, 42),
                3.14,
                6.28,
                5
            )

    def draw(self):

        self.draw_body()
        self.draw_head()
        self.draw_eyes()
        self.draw_mouth()
        
        
        
    def update(self, dt):

        self.animation_time += dt

        # Subtle idle movement
        self.center_y = int(
            self.base_center_y
            + math.sin(self.animation_time * 1.5) * 3
        )

        # Blink animation
        if not self.is_blinking:

            self.blink_timer += dt

            if self.blink_timer >= self.next_blink:
                self.is_blinking = True
                self.blink_progress = 0.0

        else:

            self.blink_progress += dt

            progress = min(
                self.blink_progress / self.blink_duration,
                1.0
            )

            self.eye_openness = (
                1.0 - math.sin(progress * math.pi)
            )

            if progress >= 1.0:

                self.is_blinking = False
                self.eye_openness = 1.0
                self.blink_timer = 0.0
                self.next_blink = random.uniform(3.0, 6.0)
                

    def set_speaking(self, speaking):

        self.is_speaking = speaking

        if not speaking:
            self.mouth_openness = 0.0

    def set_mouth_openness(self, value):

        self.mouth_openness = max(
            0.0, min(1.0, value)
        )     
