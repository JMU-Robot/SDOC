# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

import numpy as np
import omni.isaac.lab.sim as sim_utils
import torch
import trimesh
from omni.isaac.lab.terrains import SubTerrainBaseCfg
from omni.isaac.lab.terrains.trimesh.utils import make_border
from omni.isaac.lab.utils import configclass


def build_grid_terrain(difficulty: float, cfg: "MeshUniformGridTerrainCfg") -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a terrain with cells of uniform height and fixed width."""
    matrix = np.asarray(cfg.mesh_info[0])
    if cfg.size[0] != cfg.size[1]:
        raise ValueError(f"The terrain must be square. Received size: {cfg.size}.")
    # resolve the terrain configuration
    grid_base_height = cfg.grid_height
    offsets = matrix
    matrix = (matrix * (1 - grid_base_height)) - offsets * grid_base_height

    # initialize list of meshes
    meshes_list = list()
    # compute the number of boxes in each direction
    num_boxes_x = int(cfg.size[0] / cfg.grid_width)
    num_boxes_y = int(cfg.size[1] / cfg.grid_width)
    # constant parameters
    terrain_height = 1.0
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    # generate the border
    border_width = cfg.size[0] - min(num_boxes_x, num_boxes_y) * cfg.grid_width
    if border_width > 0:
        # compute parameters for the border
        border_center = (0.5 * cfg.size[0], 0.5 * cfg.size[1], -terrain_height / 2)
        border_inner_size = (cfg.size[0] - border_width, cfg.size[1] - border_width)
        # create border meshes
        make_borders = make_border(cfg.size, border_inner_size, terrain_height, border_center)
        meshes_list += make_borders
    else:
        raise RuntimeError("Border width must be greater than 0! Adjust the parameter 'cfg.grid_width'.")
    # create a template grid of terrain height
    grid_dim = [cfg.grid_width, cfg.grid_width, terrain_height]
    grid_position = [0.5 * cfg.grid_width, 0.5 * cfg.grid_width, -terrain_height / 2]
    template_box = trimesh.creation.box(grid_dim, trimesh.transformations.translation_matrix(grid_position))
    # extract vertices and faces of the box to create a template
    template_vertices = template_box.vertices  # (8, 3)
    template_faces = template_box.faces

    # repeat the template box vertices to span the terrain (num_boxes_x * num_boxes_y, 8, 3)
    vertices = torch.tensor(template_vertices, device=device).repeat(num_boxes_x * num_boxes_y, 1, 1)
    # create a meshgrid to offset the vertices
    x = torch.arange(0, num_boxes_x, device=device)
    y = torch.arange(0, num_boxes_y, device=device)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    xx = xx.flatten().view(-1, 1)
    yy = yy.flatten().view(-1, 1)
    xx_yy = torch.cat((xx, yy), dim=1)
    # offset the vertices
    offsets = cfg.grid_width * xx_yy + border_width / 2
    vertices[:, :, :2] += offsets.unsqueeze(1)

    # add HEIGHT uniform to the vertices provided in the matrix
    num_boxes = len(vertices)

    h_offset = torch.zeros((num_boxes, 3), device=device)
    h_offset[:, 2] = torch.tensor(matrix.flatten(), device=device)
    vertices_offset = torch.zeros((num_boxes, 4, 3), device=device)
    vertices_offset += h_offset.unsqueeze(1)
    # add height only to the top vertices of the box
    vertices[vertices[:, :, 2] == 0] += vertices_offset.view(-1, 3)
    # move to numpy
    vertices = vertices.reshape(-1, 3).cpu().numpy()

    # create faces for boxes (num_boxes, 12, 3). Each box has 6 faces with 2 triangles
    faces = torch.tensor(template_faces, device=device).repeat(num_boxes, 1, 1)
    face_offsets = torch.arange(0, num_boxes, device=device).unsqueeze(1).repeat(1, 12) * 8
    faces += face_offsets.unsqueeze(2)
    # move to numpy
    faces = faces.view(-1, 3).cpu().numpy()
    # convert to trimesh
    grid_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    meshes_list.append(grid_mesh)

    # origin of the terrain
    # origin = np.array([0.5 * cfg.size[0], 0.5 * cfg.size[1], 0])
    origin = np.array([0.66, 0.66, 0.0])
    return meshes_list, origin


@configclass
class MeshUniformGridTerrainCfg(SubTerrainBaseCfg):
    """Grid and goal are lists so the official terrain hash can serialize them."""

    function = build_grid_terrain
    mesh_info: tuple[list, list] = MISSING
    grid_width: float = MISSING
    grid_height: float = MISSING


def compute_goal_positions(env):
    robot_origins = env.scene["terrain"].env_origins
    grid_goals = []
    grid_widths = []
    terrain_cfg = env.cfg.scene.terrain_importer_cfg.terrain_generator
    for terrain in terrain_cfg.sub_terrains.values():
        grid_goals.append(terrain.mesh_info[1])
        grid_widths.append(terrain.grid_width)  # 获取每个 terrain 的 grid_width

    grid_goals = torch.tensor(grid_goals).to(env.device)
    grid_widths = torch.tensor(grid_widths).to(env.device)  # 转成 tensor

    # 获取 y 轴唯一值并验证长度
    unique_origin_y = torch.unique(robot_origins[:, 1])
    if len(grid_goals) != len(unique_origin_y):
        raise ValueError(
            f"地形数量 ({len(grid_goals)}) 与 y 轴分布数量 ({len(unique_origin_y)}) 不匹配。"
            "请检查地形配置或场景生成参数。"
        )

    grid_indices = [(robot_origins[:, 1] == y_val).nonzero(as_tuple=True)[0] for y_val in unique_origin_y]
    end_positions = robot_origins.clone()
    start_goal_positions_env = torch.zeros((len(robot_origins), 2, robot_origins.size(1))).to(env.device)

    for i, indices in enumerate(grid_indices):
        # 注意这里使用各自的 grid_width 缩放
        relative_end = grid_goals[i] * grid_widths[i]
        end_positions[indices, :2] += relative_end
        for idx in indices:
            origin = robot_origins[idx]
            start_goal_positions_env[idx, 0, :] = robot_origins[idx] - origin
            start_goal_positions_env[idx, 1, :] = end_positions[idx] - origin

    return end_positions.cpu().numpy(), start_goal_positions_env


def spawn_goal_markers(target_pos):
    cfg_cone = sim_utils.ConeCfg(
        radius=0.1,
        height=10,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),  # 设置绿色
    )
    for i, coord in enumerate(target_pos):
        prim_path = f"/World/Objects/Cone_{i}"  # 唯一路径
        cfg_cone.func(prim_path, cfg_cone, translation=coord)


def configure_goal(env):
    goal_positions_w, start_goal_positions_env = compute_goal_positions(env)
    spawn_goal_markers(goal_positions_w)
    env.set_target_pos(start_goal_positions_env[:, 1, :])
