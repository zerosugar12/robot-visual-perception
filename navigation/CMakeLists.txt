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

ament_environment_hooks("env_hooks/cyclonedds.sh")

ament_package()
