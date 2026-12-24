#pragma once

#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace tasks {
struct Pose { double x, y, yaw; };
struct Point { double x, y, z; };
struct View {
  std::string room, surface;
  Pose pose;
};
struct Mission {
  std::string intent, target, room = "apartment", relation, selector;
  std::vector<std::string> references;
  std::string describe() const;
};

using Views = std::map<std::string, View>;
using Scores = std::map<std::string, double>;
using History = std::set<std::string>;
Views load_views(const std::string &path);

class MotionWatch {
 public:
  bool stalled(double x, double y, int seconds);
 private:
  double x_{}, y_{};
  std::optional<int> since_;
};

// The search policy can run against ROS or a test robot.
struct Robot {
  virtual ~Robot() = default;
  virtual Point position() = 0;
  virtual std::optional<double> path_length(const View &) = 0;
  virtual bool navigate(Pose, bool transit) = 0;
  virtual std::optional<double> score_image(const Mission &, const std::string &name) = 0;
  virtual std::optional<Point> observe(const Mission &, const std::string &name, const View &) = 0;
};

class TaskManager {
 public:
  explicit TaskManager(Views views);
  Mission understand(std::string command) const;
  std::vector<std::string> available(const Mission &, const History &) const;
  std::optional<std::string> next_view(const Mission &, const History &,
                                       const Scores &distances, const Scores &scores = {}) const;
  std::optional<std::string> preview(const Mission &) const;
  bool approach(Robot &, const View &) const;
  int execute(Robot &, const Mission &) const;
 private:
  Views views_;
};
}  // namespace tasks
