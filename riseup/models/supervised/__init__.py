"""Supervised array models: torch classifiers and regressors over a unit's hourly arrays.

Three modules, read in this order:

- ``base`` -- the one training loop (:class:`~riseup.models.supervised.base.ArrayModelBase`)
  behind a scikit-learn-like interface: AdamW, early stopping on a tuning fold,
  the best state kept in memory, no file written; a classifier
  (:class:`~riseup.models.supervised.base.SupervisedArrayModel`: weighted
  cross-entropy, ``predict_proba``) and a regressor
  (:class:`~riseup.models.supervised.base.SupervisedArrayRegressor`: the weighted
  squared error or Huber loss of the standardised target, ``predict``).
- ``networks`` -- the torch modules: four unit encoders (MLP, CNN, LSTM,
  Transformer) and the sequence network (a CNN trunk per unit, then an LSTM or
  a Transformer across a coverage block's units).
- ``models`` -- the registered models, each a base subclass naming its network
  and its sizes (``registry.MODELS``): six classifiers (``mlp``, ``cnn``,
  ``lstm``, ``transformer``, ``seq_lstm``, ``seq_transformer``) and a regressor
  for each unit-level one (``mlp_regressor``, ``cnn_regressor``,
  ``lstm_regressor``, ``transformer_regressor``).

Importing this package imports no torch; its modules do.
"""
