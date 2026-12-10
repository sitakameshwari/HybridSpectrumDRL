BASELINES=('random','heuristic','q_learning','dqn','ddqn','a2c','ppo','drqn','predictive_dqn','dyna','ppo_lagrangian')
ABLATIONS=('mf_only','mb_only','fixed_fusion','inverted_fusion','no_safety','no_pretrain','no_adapt','no_per')
METHODS=('hybrid',)+BASELINES+ABLATIONS
