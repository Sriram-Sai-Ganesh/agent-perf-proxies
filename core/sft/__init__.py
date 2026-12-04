"""Training data for the LoRA fine-tunes: paths replayed in the environment, then rendered as the scaffold's chats.

The steps, in order:
    core.sft.eto       ETO's expert trajectories as paths to replay (root venv)
    core.sft.replay    replay gold and ETO paths, inject failing actions (an environment venv)
    core.sft.thoughts  write the thoughts gold paths lack, with a served model (root venv)
    core.sft.render    one data mix as training chats (root venv)
    train/sft.py       LoRA training on those chats (train venv)
"""
