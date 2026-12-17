# Simulation Assets (User-Supplied)

3D robot meshes, target object meshes, textures, and MuJoCo asset XMLs are **not** bundled in this repository.
To run the MuJoCo simulation (`scene_place.xml` / `sac_train/`), place your local assets under this directory with the following structure:

```text
asset/
├── robotis_omy/
│   ├── omy.xml                         # Manipulator MJCF model
│   └── assets/*.stl                    # Link/gripper meshes referenced by omy.xml
├── object/
│   ├── visual/
│   │   ├── textured.obj                # Target object visual mesh
│   │   └── texture_map.png             # Target object texture
│   └── collision_decomp/
│       └── object_collision_0..31.obj  # Convex decomposition collision meshes
└── tabletop/
    ├── mesh/
    │   └── light_wood_v3.png           # Tabletop texture
    └── object/
        ├── object_table_asset.xml      # Table texture/material definitions
        └── object_table_body.xml       # Table body and camera definitions
```

## Notes

- **Robot model**: Place your manipulator MJCF/STL files under `asset/robotis_omy/`, or adapt `scene_place.xml` and `omy.urdf` to match your robot.
- **Target object mesh**: Place your visual mesh and convex collision decomposition pieces (e.g., via CoACD or V-HACD) matching the `<mesh>` entries in `scene_place.xml`.
- **Tabletop & cameras**: `sac_train/env.py` expects a table body named `front_object_table` (tabletop at `z = 0.80 m`) and camera `agentview` (plus optional `topview` / `sideview`).
