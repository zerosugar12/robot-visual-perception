cmake_minimum_required(VERSION 3.8)
project(omnibot_vision)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/Ask.srv"
  "srv/AskImage.srv"
  DEPENDENCIES sensor_msgs
)

# The rosidl generator already installs the omnibot_vision Python package;
# add the node modules next to the generated srv interfaces.
install(FILES
  omnibot_vision/images.py
  omnibot_vision/node.py
  omnibot_vision/cli.py
  DESTINATION ${PYTHON_INSTALL_DIR}/omnibot_vision
)

install(PROGRAMS
  scripts/vqa_node
  scripts/vqa_cli
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

ament_export_dependencies(rosidl_default_runtime)
ament_package()
