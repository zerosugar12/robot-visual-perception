cmake_minimum_required(VERSION 3.8)
project(athomesim_navigation)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  launch
  config
  behavior_trees
  map
  rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
