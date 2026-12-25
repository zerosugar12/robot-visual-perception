cmake_minimum_required(VERSION 3.8)
project(vision)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS imgproc highgui)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/Locate.srv"
  "srv/Ask.srv"
  "srv/AskImage.srv"
  DEPENDENCIES sensor_msgs geometry_msgs
)

rosidl_get_typesupport_target(vision_typesupport ${PROJECT_NAME} rosidl_typesupport_cpp)
add_executable(vision_node src/main.cpp)
target_compile_features(vision_node PRIVATE cxx_std_17)
target_include_directories(vision_node PRIVATE include)
ament_target_dependencies(vision_node rclcpp sensor_msgs cv_bridge)
target_link_libraries(vision_node pybind11::embed "${vision_typesupport}" ${OpenCV_LIBS})
set(vision_python "${CMAKE_CURRENT_SOURCE_DIR}/../.venv-vision/bin/python")
if(NOT EXISTS "${vision_python}")
  set(vision_python "${Python3_EXECUTABLE}")
endif()
target_compile_definitions(vision_node PRIVATE VISION_PYTHON="${vision_python}")
install(TARGETS vision_node DESTINATION lib/${PROJECT_NAME})

find_package(Boost REQUIRED COMPONENTS program_options)
find_package(yaml-cpp REQUIRED)
set(search_dependencies ament_index_cpp message_filters nav2_msgs rclcpp_action tf2_geometry_msgs tf2_ros)
foreach(dependency IN LISTS search_dependencies)
  find_package(${dependency} REQUIRED)
endforeach()

add_executable(find_object src/object_finder.cpp)
target_compile_features(find_object PRIVATE cxx_std_17)
target_include_directories(find_object PRIVATE include)
ament_target_dependencies(find_object rclcpp sensor_msgs geometry_msgs ${search_dependencies})
target_link_libraries(find_object Boost::program_options yaml-cpp "${vision_typesupport}")
install(TARGETS find_object DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})

pybind11_add_module(pipeline MODULE NO_EXTRAS src/visual_grounding.cpp)
target_compile_features(pipeline PRIVATE cxx_std_17)
target_include_directories(pipeline PRIVATE include)
install(TARGETS pipeline LIBRARY DESTINATION ${PYTHON_INSTALL_DIR}/vision)

install(DIRECTORY include/ DESTINATION include)

# The rosidl generator already installs the vision Python package;
# add the node modules next to the generated srv interfaces.
install(FILES
  src/florence_inference.py
  DESTINATION ${PYTHON_INSTALL_DIR}/vision
)

install(PROGRAMS
  scripts/vision_cli
  DESTINATION lib/${PROJECT_NAME}
)
install(FILES config.yaml DESTINATION share/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME} PATTERN "__pycache__" EXCLUDE)
install(DIRECTORY models/florence2 DESTINATION share/${PROJECT_NAME}/models OPTIONAL
  PATTERN ".cache" EXCLUDE PATTERN ".gitignore" EXCLUDE PATTERN "__pycache__" EXCLUDE)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
