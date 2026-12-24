cmake_minimum_required(VERSION 3.8)
project(tasks)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(ament_cmake REQUIRED)
find_package(Boost REQUIRED COMPONENTS program_options)
find_package(OpenCV REQUIRED COMPONENTS imgcodecs)
find_package(yaml-cpp REQUIRED)
set(ros_deps ament_index_cpp vision cv_bridge geometry_msgs message_filters
    nav2_msgs rclcpp rclcpp_action sensor_msgs tf2_geometry_msgs tf2_ros)
foreach(dep IN LISTS ros_deps)
  find_package(${dep} REQUIRED)
endforeach()

add_library(task_strategy STATIC src/strategy.cpp)
target_include_directories(task_strategy PUBLIC include)
target_compile_features(task_strategy PUBLIC cxx_std_17)
target_link_libraries(task_strategy PUBLIC yaml-cpp)

add_executable(tasks_node src/main.cpp)
ament_target_dependencies(tasks_node ${ros_deps})
target_link_libraries(tasks_node task_strategy Boost::program_options ${OpenCV_LIBS})
install(TARGETS tasks_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

ament_package()
