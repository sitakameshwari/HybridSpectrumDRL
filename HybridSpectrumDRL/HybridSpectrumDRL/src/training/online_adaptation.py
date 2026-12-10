def enable_adaptation(agent):
    if agent.method in ('no_adapt','random','heuristic'): return False
    agent.begin_adaptation(); return True
