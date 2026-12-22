import math
import random

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import zoom


class RandomSceneWithPillars:
    def __init__(self, matrix_size=10, pillar_density=0.2):
        self.matrix_size = matrix_size  # 矩阵大小
        self.pillar_density = pillar_density  # 柱子密度

    def has_path(self, matrix, start, end):
        """广度优先搜索，检查从 start 到 end 是否有通路"""
        n = len(matrix)
        visited = [[False] * n for _ in range(n)]
        queue = [start]
        visited[start[0]][start[1]] = True

        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        while queue:
            x, y = queue.pop(0)
            if (x, y) == end:
                return True

            for dx, dy in directions:
                nx, ny = x + dx, y + dy
                if 0 <= nx < n and 0 <= ny < n and not visited[nx][ny] and matrix[nx][ny] == 0:
                    visited[nx][ny] = True
                    queue.append((nx, ny))

        return False

    def rectangle_distance(self, r1, r2):
        """
        计算两个矩形边界之间的距离
        r1, r2是4元组 (x1, y1, x2, y2) 左上和右下坐标
        返回非负距离，矩形重叠或相邻时距离为0
        """
        left1, top1, right1, bottom1 = r1
        left2, top2, right2, bottom2 = r2

        # 横向距离
        if right1 < left2:
            dx = left2 - right1 - 1
        elif right2 < left1:
            dx = left1 - right2 - 1
        else:
            dx = 0

        # 纵向距离
        if bottom1 < top2:
            dy = top2 - bottom1 - 1
        elif bottom2 < top1:
            dy = top1 - bottom2 - 1
        else:
            dy = 0

        # 实际距离是横纵距离中的较大者（因为必须两个方向都满足）
        return max(dx, dy)

    def generate_pillars(
        self, n, pillar_density, safe_centers=[(1, 1), (None, None)], safe_radius=3.5, min_boundary_dist=1
    ):
        matrix = [[0] * n for _ in range(n)]
        max_pillar_size = max(1, n // 18)
        placed_rects = []  # 记录柱子边界框 (x1,y1,x2,y2)

        for i in range(n):
            for j in range(n):
                # 跳过安全区
                in_safe_zone = False
                for cx, cy in safe_centers:
                    if cx is not None and cy is not None:
                        dist = math.sqrt((i - cx) ** 2 + (j - cy) ** 2)
                        if dist <= safe_radius:
                            in_safe_zone = True
                            break
                if in_safe_zone:
                    continue

                if random.random() < pillar_density:
                    size = random.randint(1, max_pillar_size)

                    # 新柱子边界框
                    x1 = max(0, i - size // 2)
                    y1 = max(0, j - size // 2)
                    x2 = min(n - 1, i + size // 2)
                    y2 = min(n - 1, j + size // 2)
                    new_rect = (x1, y1, x2, y2)

                    # 检查与已有柱子边界距离是否 >= min_boundary_dist + 1
                    # 注意边界距离函数中-1，保证实际间隔>=min_boundary_dist
                    too_close = False
                    for rect in placed_rects:
                        if self.rectangle_distance(new_rect, rect) < min_boundary_dist:
                            too_close = True
                            break
                    if too_close:
                        continue

                    # 检查该区域内是否已有柱子
                    valid = True
                    for x in range(x1, x2 + 1):
                        for y in range(y1, y2 + 1):
                            if matrix[x][y] == 1:
                                valid = False
                                break
                        if not valid:
                            break

                    if valid:
                        for x in range(x1, x2 + 1):
                            for y in range(y1, y2 + 1):
                                matrix[x][y] = 1
                        placed_rects.append(new_rect)

        return matrix

    def generate_scene(self):
        """生成场景并返回起点和终点位置"""
        # 生成柱子矩阵
        while True:
            matrix = self.generate_pillars(self.matrix_size, self.pillar_density)
            # 确保起点和终点无障碍
            matrix[0][0] = 0
            matrix[-1][-1] = 0
            # 检查路径
            if self.has_path(matrix, (0, 0), (self.matrix_size - 1, self.matrix_size - 1)):
                break

        # 找到起点和终点位置
        start_pos = (1, 1)
        end_pos = (self.matrix_size - 2, self.matrix_size - 2)

        return start_pos, end_pos, matrix

    def print_map(self, matrix):
        """输出矩阵的图示，0代表空白，1代表柱子"""
        for row in matrix:
            print(" ".join(str(cell) for cell in row))
        print()

    def plot_matrix(self, matrix, scale=10, start=None, end=None):
        """根据矩阵生成图像，0为白色，1为黑色，标出起点和终点"""
        matrix = np.array(matrix)
        plt.figure(figsize=(matrix.shape[1] * scale / 100, matrix.shape[0] * scale / 100))
        plt.imshow(matrix, cmap="binary", interpolation="nearest")
        if start:
            plt.scatter(start[1], start[0], color="green", s=100, label="Start", marker="^")
        if end:
            plt.scatter(end[1], end[0], color="red", s=100, label="End", marker="o")
        plt.legend()
        plt.axis("off")
        plt.show()

    def upscale_matrix(self, matrix, new_size):
        """通过插值将矩阵放大"""
        matrix = np.array(matrix)
        scale_factor = new_size / matrix.shape[0]
        upscaled_matrix = zoom(matrix, scale_factor, order=0)
        return upscaled_matrix

    def check_and_generate_matrix(self, original_matrix, new_size):
        """放大矩阵后检查是否有通路，若没有则重新生成"""
        upscaled_matrix = self.upscale_matrix(original_matrix, new_size)
        new_size += 2
        upscaled_matrix = np.pad(upscaled_matrix, 1, constant_values=1)
        if self.has_path(upscaled_matrix, (1, 1), (new_size - 2, new_size - 2)):
            return upscaled_matrix
        else:
            return self.generate_scene()[2]

    def select_end_position(self, matrix, start, radius):
        """选择一个距离起点半径为radius外的0位置作为end"""
        x_start, y_start = start
        candidates = []
        for i in range(len(matrix)):
            for j in range(len(matrix[i])):
                if matrix[i][j] == 0:
                    distance = math.sqrt((i - x_start) ** 2 + (j - y_start) ** 2)
                    if radius + 1 > distance > radius:
                        candidates.append((i, j))
        return random.choice(candidates) if candidates else None

    def find_valid_end(self, matrix, start, radius):
        """找到一个距离start半径radius外且从start到end有通路的end"""
        while True:
            goal_cell = self.select_end_position(matrix, start, radius)
            if goal_cell and self.has_path(matrix, start, goal_cell):
                return goal_cell


def generate_grid_and_goal(difficulty):
    """Sample the obstacle grid and a reachable goal cell at the requested difficulty."""
    if difficulty == 1:
        matrix_size = 2
        distance = 10
    elif difficulty == 2:
        matrix_size = 6
        distance = 16
    elif difficulty == 3:
        matrix_size = 8
        distance = 16
    elif difficulty == 4:
        matrix_size = 10
        distance = 16
    elif difficulty == 5:
        matrix_size = 12
        distance = 16
    elif difficulty == 6:
        matrix_size = 14
        distance = 16

    random_scene = RandomSceneWithPillars(matrix_size, 0.5)
    start, _, matrix = random_scene.generate_scene()
    upscaled_matrix = random_scene.check_and_generate_matrix(matrix, 14)
    goal_cell = random_scene.find_valid_end(upscaled_matrix, start, distance)
    return np.array(upscaled_matrix), np.array(goal_cell)


if __name__ == "__main__":
    generate_grid_and_goal(6)
