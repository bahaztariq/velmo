"""Convert table columns to another type.

The classic engine runs this function, and codegen copies its source into exported scripts, so both
always convert the same way. It must stay self-contained: the API has no pandas, so imports live inside.
"""


def change_type(df, columns, to="number", decimal_mark="dot", date_order="month_first", if_invalid="stop"):
    """Convert columns to "number", "text", "date" or "true_false" (1 or 0).

    Every value is read on its own, never by guessing a format from its neighbours, so a single row
    at prediction time converts exactly as it did in training. Blank values stay missing.
    if_invalid: "stop" raises an error, "missing" empties the value, "drop_rows" removes the row.
    """
    import pandas as pd

    def as_text(v):
        if isinstance(v, pd.Timestamp):
            return str(v).removesuffix(" 00:00:00")
        # 1.0 and 1 are the same code; a gap elsewhere in the column turns whole numbers into floats
        return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)

    def read_number(t):
        thousands, point = (",", r"\.") if decimal_mark == "dot" else (r"\.", ",")
        t = t.str.replace(r"^([+-]?)\s*[$€£¥₹]\s*", r"\1", regex=True).str.replace(r"\s*[$€£¥₹%]$", "", regex=True)
        grouped = t.str.fullmatch(rf"[+-]?\d{{1,3}}([{thousands}\s]\d{{2,3}})*[{thousands}\s]\d{{3}}({point}\d+)?").fillna(False).astype(bool)
        t = t.where(~grouped, t.str.replace(rf"[{thousands}\s]", "", regex=True))
        if decimal_mark != "dot":
            t = t.str.replace(",", ".")
        n = pd.to_numeric(t, errors="coerce")
        return n.where(n.abs() != float("inf"))

    def read_date(t):
        out = pd.Series(pd.NaT, index=t.index, dtype="datetime64[us]")

        def fill(mask, **how):
            mask = mask.fillna(False).astype(bool)
            if mask.any():
                values = pd.to_numeric(t[mask]) if "unit" in how else t[mask]
                out[mask] = pd.to_datetime(values, errors="coerce", utc=True, **how).dt.tz_localize(None).astype("datetime64[us]")

        for pattern, how in ((r"\d{4}", {"format": "%Y"}), (r"\d{8}", {"format": "%Y%m%d"}), (r"\d{10}", {"unit": "s"}), (r"\d{13}", {"unit": "ms"})):
            fill(t.str.fullmatch(pattern), **how)
        parts = t.str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-](?:\d{4}|\d{2})(?!\d)")
        short = parts[0].notna()
        fill(~t.str.fullmatch(r"\d+").fillna(True).astype(bool) & ~short & t.str.contains(r"\d{4}").fillna(False).astype(bool), format="mixed")
        fill(short, format="mixed", dayfirst=date_order == "day_first")
        # pandas swaps day and month when the first reading is impossible; count those as unreadable instead
        month = pd.to_numeric(parts[1 if date_order == "day_first" else 0], errors="coerce")
        return out.where(~short | (out.dt.month == month))

    def read_true_false(t):
        words = {"true": 1, "t": 1, "yes": 1, "y": 1, "on": 1, "1": 1, "false": 0, "f": 0, "no": 0, "n": 0, "off": 0, "0": 0}
        return pd.to_numeric(t.str.lower().map(words))

    if not columns:
        raise ValueError("Choose the columns to convert")
    readers = {"number": read_number, "date": read_date, "true_false": read_true_false}
    if to != "text" and to not in readers:
        raise ValueError(f"Unknown column type {to!r}")
    df = df.copy()
    drop = pd.Series(False, index=df.index)
    for c in columns:
        if c not in df.columns:
            continue
        s = df[c]
        if to == "number" and pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            continue
        t = s.astype(object).map(as_text, na_action="ignore")
        t = t.where(s.notna(), float("nan"))
        if to == "text":
            df[c] = t
            continue
        t = t.str.strip() if s.notna().any() else t.astype("str")
        missing = s.isna() | t.str.lower().isin(["", "na", "n/a", "nan", "null", "none", "-"])
        t = t.where(~missing, float("nan"))
        new = s.astype("int64") if to == "number" and s.dtype == bool else readers[to](t)
        bad = new.isna() & ~missing
        if bad.any() and if_invalid == "stop":
            examples = ", ".join(repr(v) for v in t[bad].unique()[:3])
            kind = {"number": "numbers", "date": "dates", "true_false": "true or false"}[to]
            raise ValueError(f"Column {c!r}: {int(bad.sum()):,} of {len(s):,} values can't be read as {kind}, e.g. {examples}. "
                             "Check the step's settings, or choose to make these values missing or drop their rows")
        drop |= bad
        df[c] = new
    return df[~drop].reset_index(drop=True) if if_invalid == "drop_rows" and drop.any() else df
