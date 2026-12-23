# Task packages

Direktori ini mengelompokkan package tugas RoboCup@Home, mengikuti struktur
`src/task/` pada workspace acuan.

- `gpsr/` — package ROS **General Purpose Service Robot** (`gpsr`).
  - `gpsr/athomesim_gpsr/` — modul Python implementasi GPSR (`planner`, `search`,
    `task`, `cli`).
  - `gpsr/config/`, `gpsr/launch/`, `gpsr/scripts/`, `gpsr/test/` — konfigurasi,
    launch, entry point, dan unit test.

Build package:

```bash
colcon build --symlink-install --packages-up-to gpsr
```
