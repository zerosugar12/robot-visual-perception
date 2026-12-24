cmake_minimum_required(VERSION 3.8)
project(vision)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/Locate.srv"
  "srv/Ask.srv"
  "srv/AskImage.srv"
  DEPENDENCIES sensor_msgs
)

rosidl_get_typesupport_target(vision_typesupport ${PROJECT_NAME} rosidl_typesupport_cpp)
add_executable(vision_node src/main.cpp)
target_compile_features(vision_node PRIVATE cxx_std_17)
ament_target_dependencies(vision_node rclcpp sensor_msgs)
target_link_libraries(vision_node pybind11::embed "${vision_typesupport}")
set(vision_python "${CMAKE_CURRENT_SOURCE_DIR}/../.venv-vision/bin/python")
if(NOT EXISTS "${vision_python}")
  set(vision_python "${Python3_EXECUTABLE}")
endif()
target_compile_definitions(vision_node PRIVATE VISION_PYTHON="${vision_python}")
install(TARGETS vision_node DESTINATION lib/${PROJECT_NAME})

pybind11_add_module(pipeline MODULE NO_EXTRAS src/main.cpp)
target_compile_definitions(pipeline PRIVATE VISION_PIPELINE_MODULE)
target_compile_features(pipeline PRIVATE cxx_std_17)
install(TARGETS pipeline LIBRARY DESTINATION ${PYTHON_INSTALL_DIR}/vision)

# The rosidl generator already installs the vision Python package;
# add the node modules next to the generated srv interfaces.
install(FILES
  vision/vlm.py
  vision/detector.py
  DESTINATION ${PYTHON_INSTALL_DIR}/vision
)

install(PROGRAMS
  scripts/vision_cli
  DESTINATION lib/${PROJECT_NAME}
)
install(FILES config.yaml DESTINATION share/${PROJECT_NAME})
install(DIRECTORY launch models DESTINATION share/${PROJECT_NAME}
  PATTERN ".cache" EXCLUDE PATTERN ".gitignore" EXCLUDE PATTERN "__pycache__" EXCLUDE)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(vision_test test/test_vision.py)
endif()

ament_export_dependencies(rosidl_default_runtime)
ament_package()
