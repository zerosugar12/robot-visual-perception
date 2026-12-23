# GPSR task package

Package ROS 2 `gpsr` untuk tugas General Purpose Service Robot. Kode implementasi
berada di modul Python `athomesim_gpsr/` di dalam package ini.

```bash
ros2 launch gpsr gpsr.launch.py
ros2 run gpsr gpsr --text "Find a coke in the kitchen."
```

Konfigurasi peta semantik ada di `config/semantic_map.yaml`, sedangkan unit test
berada di `test/test_task.py`.
