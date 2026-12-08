"""Historical name for the same buffer-aware floor ranking."""

from heuristics.floor_building import FloorBuilding


class FloorBuildingBuffer(FloorBuilding):
    name = "floor_building_buffer"
