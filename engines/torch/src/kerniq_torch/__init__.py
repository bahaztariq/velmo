"""The old name of velmo_torch. Saved models refer to their classes by module name, so `kerniq_torch` must keep working."""

from velmo_api.legacy import alias

alias("kerniq_torch", "velmo_torch")
