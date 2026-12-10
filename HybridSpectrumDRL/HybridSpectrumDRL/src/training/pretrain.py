from src.models.lstm_predictor import pretrain

def initialize(agent,cfg,seed):
    if agent.predictor is None or agent.method=='no_pretrain': return []
    return pretrain(agent.predictor,cfg,seed,agent.device)
