cmake_minimum_required(VERSION 3.8)
project(gazebo)

find_package(ament_cmake REQUIRED)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS highgui)
add_executable(camera_view src/camera_view.cpp)
target_compile_features(camera_view PRIVATE cxx_std_17)
ament_target_dependencies(camera_view rclcpp sensor_msgs cv_bridge)
target_link_libraries(camera_view ${OpenCV_LIBS})
install(TARGETS camera_view DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/rviz_shader_fix DESTINATION share/${PROJECT_NAME}/scripts)

install(
  DIRECTORY
    launch
    config
    rviz
  DESTINATION
    share/${PROJECT_NAME}
)

ament_package()
