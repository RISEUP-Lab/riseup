"""Online novelty detection's models: the per-person scorer and its forecasters.

A **detector** learns one person's own normal from their past days and scores each new day by how
unusual it is. It fits nothing across people, so it is fitted on no one and scores
everyone it is handed. This package holds the forecasters (:mod:`.forecasters`), the online scorer
(:mod:`.scorer`) and the stream round that runs it over a split's ``pretrain_held_out`` people and
writes the scores (:mod:`.rounds`). The alarm policies that turn scores into alarms are ``analysis``'s
(``riseup.analysis.novelty.alarms``), since they are decision rules read off stored scores.
"""
