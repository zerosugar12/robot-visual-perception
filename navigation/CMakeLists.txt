cmake_minimum_required(VERSION 3.8)
project(navigation)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  launch
  config
  behavior_trees
  map
  rviz
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS scripts/rviz_shader_fix DESTINATION share/${PROJECT_NAME}/scripts)

ament_environment_hooks("env_hooks/cyclonedds.sh")

ament_package()
