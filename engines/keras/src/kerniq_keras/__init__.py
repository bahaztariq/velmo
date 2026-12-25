"""The old name of velmo_keras. Saved models refer to their classes by module name, so `kerniq_keras` must keep working."""

from velmo_api.legacy import alias

alias("kerniq_keras", "velmo_keras")
