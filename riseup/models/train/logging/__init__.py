"""Where a run's numbers go.

``local`` is **the record**: a JSON-lines scalar log plus TensorBoard event
files, holding everything, including figures, histograms and text. ``wandb_sink``
is an optional *export*: finite scalars only, each checked against the
disclosure floor. Both take the same :class:`~riseup.models.train.meters.Scalar`.
"""
