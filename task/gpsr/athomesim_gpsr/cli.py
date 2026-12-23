"""Command-line front end for AthomeSim GPSR search."""

import argparse
import math
import sys

import rclpy
from rclpy.signals import SignalHandlerOptions

from athomesim_gpsr.planner import LanguagePolicy


def run(argv=None):
    parser = argparse.ArgumentParser(description='GPSR semantic object search, without grasping')
    parser.add_argument('--text', required=True, help='Text command for the robot')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args(argv)
    text = args.text.strip()
    print('Command:', text, flush=True)
    print('Loading local language planner...', flush=True)
    policy = LanguagePolicy()
    mission = policy.understand(text)
    print('Plan:', mission.describe(), flush=True)
    if args.plan_only:
        # Offline preview without a running map server. Use the launch spawn as reference.
        distances = {k: math.hypot(v.pose[0]+2.5, v.pose[1]+0.5)
                     for k, v in mission.available({}).items()}
        print('Preview (straight-line distance from spawn):',
              policy.next_view(mission, {}, distances))
        return 0
    from athomesim_gpsr.search import Search
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = Search()
    try:
        return node.execute(mission, policy)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main(argv=None):
    try:
        return run(argv)
    except (RuntimeError, ValueError, OSError) as error:
        return str(error)
    except KeyboardInterrupt:
        return 130
