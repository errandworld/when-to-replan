#AI generated docstring
"""Upper bound on how many actions a single local repair may take.

When a step in the agent's plan fails (a road is closed, a station is offline, an item has
moved), local repair asks the model to fix only that step. To keep the repair fair and bounded,
the number of write actions it may use is capped at the fewest actions that would accomplish the
step from the world's true current state, plus a small fixed slack (added by the caller).

The true state includes disruptions the agent has not noticed yet, so the agent must never see it.
For that reason the harness computes the minimum here, from its own mirror of the simulation,
and hands the loop only a number. The loop applies it by truncating the model's repair after the
model has answered. The number is deliberately not included in the prompt, since it could reveal
a disruption the agent has not discovered.

The minimum for each kind of step, measured over roads that are open right now:

  move X     the shortest route from the current location to X.
  pick I     the shortest route to where I lies, plus one action for the pick.
  drop I     one action.
  use S ...  the shortest route to the nearest online station of S's type, plus one action for
             the use. This assumes the needed items are already carried. If they are not, or S
             is unknown, no cap is applied (None). The walk back to S's original location is
             not counted; the caller's slack is what absorbs it.

Read-only tools (look, status, read_map) are not write actions and have no cap.
"""
 
from collections import deque
from typing import Any, Callable
 
from app.checker import Trigger
from app.plan import PlanStep
from errandworld.types import road_key
 
 
def make_repair_limit(shadow: Any) -> Callable[[PlanStep, Trigger], "int | None"]:
    """The `repair_limit` callback for run_local_repair, reading `shadow`'s true world."""
 
    def limit(step: PlanStep, trigger: Trigger) -> "int | None":
        return repair_min(shadow.world, step)
 
    return limit
 
 
def repair_min(world: Any, step: PlanStep) -> "int | None":
    """Fewest write actions that achieve what `step` set out to do, from the true current state.
    None when it cannot be computed (no cap is applied)."""
    here = world.agent_location
    args = step.args
    if step.tool == "move":
        return _distance(world, here, args.get("location"))
    if step.tool == "pick":
        item = args.get("item")
        if item in world.inventory:
            return 0
        where = world.item_location.get(item)
        steps = _distance(world, here, where)
        return None if steps is None else steps + 1
    if step.tool == "drop":
        return 1
    if step.tool == "use":
        return _use_cost(world, here, args)
    return None  # look, status, read_map are reads: they are not write actions and have no cap
 
 
def _use_cost(world: Any, here: str, args: dict[str, Any]) -> "int | None":
    station, items = args.get("station"), args.get("items") or []
    if station not in world.station_type or any(item not in world.inventory for item in items):
        return None
    kind = world.station_type[station]
    distances = [
        _distance(world, here, world.station_location[other])
        for other, other_kind in world.station_type.items()
        if other_kind == kind and world.station_online[other]
    ]
    reachable = [d for d in distances if d is not None]
    return min(reachable) + 1 if reachable else None
 
 
def _distance(world: Any, source: str, target: Any) -> "int | None":
    """Fewest moves from source to target over roads that are open right now."""
    if target is None or target not in world.location_names:
        return None
    if source == target:
        return 0
    seen, queue = {source}, deque([(source, 0)])
    while queue:
        node, dist = queue.popleft()
        for nxt in world.neighbors(node):
            if nxt in seen or not world.roads_open[road_key(node, nxt)]:
                continue
            if nxt == target:
                return dist + 1
            seen.add(nxt)
            queue.append((nxt, dist + 1))
    return None