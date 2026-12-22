import terrain_generator as terrain_gen

from omni.isaac.lab.terrains.terrain_generator_cfg import TerrainGeneratorCfg

from terrain_generation import generate_grid_and_goal


def generate_matrix(difficulty):
    # Isaac Lab 的地形配置哈希需要可序列化的列表。
    return tuple(array.tolist() for array in generate_grid_and_goal(difficulty))



NAV_RANDOM_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(16.0, 16.0),
    border_width=200.0,
    num_rows=1,
    num_cols=6,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "uniform_grid1": terrain_gen.MeshUniformGridTerrainCfg(
            mesh_info = generate_matrix(1),
            proportion=0.2,
            grid_width=0.99999,
            grid_height=0.1,
        ),
        "uniform_grid2": terrain_gen.MeshUniformGridTerrainCfg(
            mesh_info = generate_matrix(2),
            proportion=0.2,
            grid_width=0.99999,
            grid_height=0.1,
        ),
        "uniform_grid3": terrain_gen.MeshUniformGridTerrainCfg(
            mesh_info = generate_matrix(3),
            proportion=0.2,
            grid_width=0.99999,
            grid_height=0.1,
        ),
        "uniform_grid4": terrain_gen.MeshUniformGridTerrainCfg(
            mesh_info = generate_matrix(4),
            proportion=0.2,
            grid_width=0.99999,
            grid_height=0.1,
        ),
        "uniform_grid5": terrain_gen.MeshUniformGridTerrainCfg(
            mesh_info = generate_matrix(5),
            proportion=0.2,
            grid_width=0.99999,
            grid_height=0.1,
        ),
        "uniform_grid6": terrain_gen.MeshUniformGridTerrainCfg(
            mesh_info = generate_matrix(6),
            proportion=0.2,
            grid_width=0.99999,
            grid_height=0.1,
        ),
    },
)
