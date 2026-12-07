"""Check one test game per task type: its official path wins at its last step and not before. python -m env_alfworld.smoke"""

import time

from env_alfworld.adapter import ALFWorld

# the first valid_unseen game of each task type, in sorted folder order
TASKS = [
    "alfworld/pick_and_place_simple/trial_T20190908_125200_737896",
    "alfworld/look_at_obj_in_light/trial_T20190908_222917_366542",
    "alfworld/pick_clean_then_place_in_recep/trial_T20190909_061130_844814",
    "alfworld/pick_heat_then_place_in_recep/trial_T20190906_182259_116320",
    "alfworld/pick_cool_then_place_in_recep/trial_T20190908_091747_866951",
    "alfworld/pick_two_obj_and_place/trial_T20190907_050942_897916",
]

t = time.time()
env = ALFWorld()
for task_id in TASKS:
    gold = env.gold_actions(task_id)
    obs = env.reset(task_id)
    assert obs.startswith("You are in the middle of a room"), obs
    assert env.task_text.startswith("Your task is to: "), env.task_text
    results = [env.step(a) for a in gold]
    assert all(r.score == 0.0 and not r.done for r in results[:-1]), task_id
    assert results[-1].score == 1.0 and results[-1].done, task_id
assert not env.step("fly to the moon").valid
env.close()
print(f"ok: {len(TASKS)} test games, one per task type, each won at its last official step ({time.time() - t:.1f}s)")
