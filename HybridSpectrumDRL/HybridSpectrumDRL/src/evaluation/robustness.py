def condition_sets(c,experiment):
    if experiment=='congestion': return [(s,{'scenario':s},{}) for s in ('low','medium','high')]
    if experiment=='robustness':
        return [('perfect',{},{}),('sensing_5pct',{'miss_detection':.05,'false_alarm':.05},{}),('sensing_10pct',{'miss_detection':.10,'false_alarm':.10},{}),('sinr_error',{'sinr_error_db':2.},{}),('delayed_csi',{'csi_delay':2},{}),('observation_delay',{'observation_delay':1},{}),('combined',{'miss_detection':.1,'false_alarm':.1,'sinr_error_db':2.,'csi_delay':2,'observation_delay':1},{}),('rician',{'fading':'rician'},{}),('periodic',{'periodic_traffic':True},{})]
    if experiment=='drift': return [(f'drift_{"adapt" if a else "frozen"}',{},dict(episodes=c['drift_episodes'],adapt=a,drift=True)) for a in (False,True)]
    if experiment=='burst': return [(f'burst_{"adapt" if a else "frozen"}',{},dict(episodes=1,adapt=a,burst=True,trace=True)) for a in (False,True)]
    raise ValueError(experiment)
