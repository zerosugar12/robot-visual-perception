#include "tasks/strategy.hpp"
#include <gtest/gtest.h>

namespace tasks {
namespace {
const auto views = load_views(MAP_FILE);
const TaskManager manager(views);

TEST(Strategy, ScopeAndRanking) {
  auto m = manager.understand("Get me a coke from the kitchen.");
  EXPECT_EQ(m.intent, "fetch");
  EXPECT_EQ(m.target, "coke");
  EXPECT_EQ(m.room, "kitchen");
  EXPECT_EQ(manager.available(m, {}), (std::vector<std::string>{
      "counter", "counter left", "dining table", "shelves"}));
  auto other = manager.understand("Locate the Coke on the dining table in the kitchen.");
  EXPECT_EQ(other.intent, "find");
  EXPECT_EQ(other.room, "kitchen");
  auto all = manager.understand("Find the Coke in the apartment.");
  EXPECT_EQ(manager.available(all, {}).size(), views.size());
  Scores paths{{"counter", 5.4}, {"dining table", 3.3}, {"counter left", 5.1}};
  EXPECT_EQ(manager.next_view(m, {}, paths, {{"counter", .8}}), "counter");
  History visited{"counter", "counter left"};
  EXPECT_EQ(manager.next_view(m, visited, paths), "dining table");
  visited.insert("dining table");
  EXPECT_FALSE(manager.next_view(m, visited, paths));
}

class Rejected : public testing::TestWithParam<std::string> {};
TEST_P(Rejected, RejectCommand) {
  EXPECT_THROW(manager.understand(GetParam()), std::invalid_argument);
}
INSTANTIATE_TEST_SUITE_P(Commands, Rejected, testing::Values(
    "Do not get me a coke from the kitchen.",
    "Go to the cabinet and tell me how many objects are on it.",
    "Count Coke cans in the kitchen.", "Find a cup in the garage.",
    "Find a mug in the kitchen in the bedroom.", "Find a coke and a bottle.",
    "Find a cup beside the plate behind a book.", "Find a bottle without a label.",
    "Find an apple in the kitchen or bedroom."));

struct Example {
  std::string command, target, room, relation;
  std::vector<std::string> references;
};
class Parsed : public testing::TestWithParam<Example> {};
TEST_P(Parsed, ParseCommand) {
  const auto &example = GetParam();
  auto m = manager.understand(example.command);
  EXPECT_EQ(m.target, example.target);
  EXPECT_EQ(m.room, example.room);
  EXPECT_EQ(m.relation, example.relation);
  EXPECT_EQ(m.references, example.references);
}
INSTANTIATE_TEST_SUITE_P(Commands, Parsed, testing::ValuesIn(std::vector<Example>{
    {"Find a blue can in the kitchen.", "blue can", "kitchen", "", {}},
    {"Get me water from the kitchen.", "water", "kitchen", "", {}},
    {"Search the living room for an orange juice carton.", "orange juice carton", "living room", "", {}},
    {"Locate the green apple.", "green apple", "apartment", "", {}},
    {"Look for a mug on the desk.", "mug", "study", "", {}},
    {"Go to the kitchen, find a coke, and bring it to me.", "coke", "kitchen", "", {}},
    {"Find a fruit in the kitchen.", "fruit", "kitchen", "", {}},
    {"Find something to eat in the kitchen.", "something to eat", "kitchen", "", {}},
    {"Find something to drink from in the kitchen.", "something to drink from", "kitchen", "", {}},
    {"Find something to read in the kitchen.", "something to read", "kitchen", "", {}},
    {"Find the apple beside the mug in the kitchen.", "apple", "kitchen", "beside", {"mug"}},
    {"Find a fruit to the left of a cup in the kitchen.", "fruit", "kitchen", "left of", {"cup"}},
    {"Find the mug in front of the book in the kitchen.", "mug", "kitchen", "in front of", {"book"}},
    {"Find the cup between a bottle and an apple in the kitchen.", "cup", "kitchen", "between", {"bottle", "apple"}}
}));

TEST(Strategy, Selector) {
  auto m = manager.understand("Find the nearest apple.");
  EXPECT_EQ(m.selector, "nearest");
  EXPECT_EQ(m.target, "apple");
}
TEST(Strategy, Function) {
  EXPECT_EQ(manager.understand("Find something to brush my teeth in the study.").target,
            "something to brush my teeth");
  EXPECT_EQ(manager.understand("Find something to turn on the TV.").target,
            "something to turn on the tv");
}
TEST(Strategy, MotionRecovery) {
  MotionWatch watch;
  EXPECT_FALSE(watch.stalled(0, 0, 0));
  EXPECT_FALSE(watch.stalled(.01, 0, 25));
  EXPECT_FALSE(watch.stalled(0, .15, 35));
  EXPECT_FALSE(watch.stalled(0, .16, 74));
  EXPECT_TRUE(watch.stalled(0, .14, 75));
}

struct FakeRobot : Robot {
  Point start{2, 2, 0};
  std::vector<Pose> goals;
  std::vector<bool> transit;
  std::vector<std::string> observed;
  size_t fail_at = 0;
  bool reachable = true;
  Point position() override { return start; }
  std::optional<double> path_length(const View &v) override {
    if (!reachable) return std::nullopt;
    return v.surface == "counter" ? 4.0 : 2.0;
  }
  bool navigate(Pose pose, bool passing) override {
    goals.push_back(pose);
    transit.push_back(passing);
    return goals.size() != fail_at;
  }
  std::optional<double> score_image(const Mission &, const std::string &name) override {
    return name == "counter" ? .9 : 0;
  }
  std::optional<Point> observe(const Mission &, const std::string &name, const View &) override {
    observed.push_back(name);
    return Point{1, 2, 3};
  }
};
TEST(Strategy, StopOnFailedTransit) {
  FakeRobot robot;
  robot.start = {.63, -1.72, 0};
  robot.fail_at = 2;
  EXPECT_FALSE(manager.approach(robot, views.at("bed")));
  ASSERT_EQ(robot.goals.size(), 2u);
  EXPECT_EQ(robot.goals[0].x, .55);
  EXPECT_EQ(robot.goals[1].x, -2.69);
  EXPECT_TRUE(robot.transit[0] && robot.transit[1]);
}
TEST(Strategy, SkipFailureAndStopOnConfirmation) {
  FakeRobot robot;
  robot.fail_at = 1;
  TaskManager policy({{"counter", views.at("counter")}, {"dining table", views.at("dining table")}});
  EXPECT_EQ(policy.execute(robot, manager.understand("Find an apple in the kitchen.")), 0);
  ASSERT_EQ(robot.goals.size(), 2u);
  EXPECT_EQ(robot.goals.front().x, views.at("counter").pose.x);
  EXPECT_EQ(robot.observed, std::vector<std::string>{"dining table"});
}
TEST(Strategy, NoPath) {
  FakeRobot robot;
  robot.reachable = false;
  EXPECT_EQ(manager.execute(robot, manager.understand("Find a mug.")), 2);
  EXPECT_TRUE(robot.goals.empty());
  EXPECT_TRUE(robot.observed.empty());
}
}  // namespace
}  // namespace tasks
