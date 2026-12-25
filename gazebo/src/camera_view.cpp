#include <chrono>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/highgui.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

int main(int argc, char **argv) {
  using namespace std::chrono_literals;
  using Image = sensor_msgs::msg::Image;
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("camera_view");
  constexpr auto title = "Robot POV";
  cv::namedWindow(title, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
  cv::resizeWindow(title, 480, 480);
  auto sub = node->create_subscription<Image>(
      "/camera/image", rclcpp::SensorDataQoS().keep_last(1),
      [&](Image::ConstSharedPtr frame) {
        try {
          cv::imshow(title, cv_bridge::toCvShare(frame, "bgr8")->image);
        } catch (const cv_bridge::Exception &e) {
          RCLCPP_WARN_THROTTLE(node->get_logger(), *node->get_clock(), 5000, "%s", e.what());
        }
      });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  while (rclcpp::ok()) {
    executor.spin_some(10ms);
    const auto key = cv::waitKey(20);
    if (key == 27 || key == 'q' || cv::getWindowProperty(title, cv::WND_PROP_VISIBLE) < 1)
      break;
  }
  cv::destroyAllWindows();
  rclcpp::shutdown();
}
