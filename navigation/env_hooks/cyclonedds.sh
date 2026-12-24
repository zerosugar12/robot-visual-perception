# Default to CycloneDDS: FastDDS service discovery stalls Nav2 composable nodes
# in this environment, leaving Nav2 inactive and RViz without map/TF.
if [ -z "${RMW_IMPLEMENTATION:-}" ]; then
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
fi
