"""Two synchronized MuJoCo views with physical state overlays."""

import math
from functools import lru_cache

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PANEL_WIDTH = 480
PANEL_HEIGHT = 360
SIZE = (2 * PANEL_WIDTH, PANEL_HEIGHT + 88)
GOAL_COLOR = (0.25, 0.96, 0.62, 1.0)
FOOT_COLOR = (1.0, 0.72, 0.25, 1.0)
INK = "#edf2f6"
BACKGROUND = "#101a25"
font = lru_cache(maxsize=8)(ImageFont.load_default)


def banner(lines):
    image = Image.new("RGB", SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)
    for (font_size, color, line), y in zip(lines, (9, 39, 60)):
        draw.text((12, y), line, fill=color, font=font(font_size))
    return image


def result_card(summary, rows):
    image = banner([(25, INK, "Advanced pick and place / evaluation complete")])
    draw = ImageDraw.Draw(image)
    text = f'{summary["successes"]}/{summary["episodes"]} complete successes'
    draw.text((42, 90), text, fill=INK, font=font(43))
    draw.text((42, 155), summary["result_label"], fill="#70eab2", font=font(24))
    for index, row in enumerate(rows):
        x, y = 42 + 184 * (index % 5), 232 + 51 * (index // 5)
        color = "#70eab2" if row["success"] else "#ffb840"
        result = "PASS" if row["success"] else "FAIL"
        draw.text((x, y), f"Seed {row['seed']:02d} {result}", fill=color, font=font(19))
    draw.text((42, 370), summary["policy_sha256"][:24], fill=INK, font=font(18))
    return image


class Scene:
    def __init__(self, env):
        self.env = env
        self.renderer = mujoco.Renderer(env.model, height=PANEL_HEIGHT, width=PANEL_WIDTH)
        self.top = self.camera(90, -90, 0.72, [0.255, 0, 0.045])
        self.side = self.camera(145, -26, 0.86, [0.25, 0, 0.11])
        self.cube_id = env.model.geom("object_cube_geom").id

    @staticmethod
    def camera(azimuth, elevation, distance, focus):
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
        camera.lookat[:] = focus
        return camera

    def close(self):
        self.renderer.close()

    def square(self, vertices, color):
        scene = self.renderer.scene
        for first, second in zip(vertices, np.roll(vertices, -1, axis=0)):
            geom = scene.geoms[scene.ngeom]
            scene.ngeom += 1
            shape = mujoco.mjtGeom.mjGEOM_CAPSULE
            mujoco.mjv_initGeom(geom, shape, np.zeros(3), np.zeros(3), np.eye(3).ravel(), color)
            mujoco.mjv_connector(geom, shape, 0.0014, first, second)

    def borders(self, info):
        floor = info.get("surface_z", -0.0048495945)
        signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        goal = np.column_stack((np.array([0.390, 0]) + 0.025 * signs, np.full(4, floor + 0.001)))
        self.square(goal, GOAL_COLOR)
        position = self.env.data.geom_xpos[self.cube_id]
        rotation = self.env.data.geom_xmat[self.cube_id].reshape(3, 3)
        half_size = info.get("cube_half_size", 0.0125)
        vertical_axis = int(np.argmax(abs(rotation[2])))
        corners = np.zeros((4, 3))
        corners[:, vertical_axis] = -math.copysign(half_size, rotation[2, vertical_axis])
        corners[:, [axis for axis in range(3) if axis != vertical_axis]] = half_size * signs
        corners = position + corners @ rotation.T
        corners[:, 2] = np.maximum(corners[:, 2], floor + 0.0012)
        self.square(corners, FOOT_COLOR)

    def frame(self, release, episode, seed, initial_pose, info, label):
        x, y, yaw = initial_pose
        elapsed = float(self.env.data.time)
        status = info.get("reason") or info.get("phase", "approach")
        detail = f"{status.upper()}   |   hold {info.get('hold_time', 0):.2f} / 2.00 s"
        image = banner([
            (23, INK, f"{label}   |   Trial {episode:02d}   |   Seed {seed}   |   {elapsed:05.2f} s"),
            (15, "#b8cddd", f"{release['release_id']}  {release['policy_sha256'][:10]}   "
             f"|   start ({x:.4f}, {y:.4f}) m   |   yaw {yaw:.3f} rad"),
            (16, "#70eab2" if info.get("success") else INK, detail),
        ])
        for index, (camera, name) in enumerate(((self.top, "TOP"), (self.side, "OBLIQUE"))):
            self.renderer.update_scene(self.env.data, camera=camera)
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            self.borders(info)
            image.paste(Image.fromarray(self.renderer.render()), (index * PANEL_WIDTH, 88))
            ImageDraw.Draw(image).text(
                (index * PANEL_WIDTH + 12, 98), name, fill=INK, stroke_width=2,
                stroke_fill=BACKGROUND, font=font(16),
            )
        draw = ImageDraw.Draw(image)
        for text, x, color in (
            ("Goal outline", 12, "#70eab2"), ("Cube bottom outline", 130, "#ffb840"),
            (release["action"], PANEL_WIDTH + 12, INK),
        ):
            draw.text((x, SIZE[1] - 23), text, fill=color, stroke_width=2, stroke_fill=BACKGROUND,
                      font=font(13))
        draw.text((PANEL_WIDTH + 12, SIZE[1] - 42), release["observation"], fill=INK,
                  stroke_width=2, stroke_fill=BACKGROUND, font=font(13))
        return image
