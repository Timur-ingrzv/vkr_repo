from typing import Union

import polars as pl
import torch


def convert_to_polars(data: dict[str, Union[list, torch.Tensor]]) -> pl.DataFrame:
    columns_to_explode = []

    for key, value in data.items():
        if isinstance(value, torch.Tensor):
            if value.ndim == 2:
                columns_to_explode.append(key)

            data[key] = value.tolist()

    data = pl.DataFrame(data)
    return data.explode(columns_to_explode) if columns_to_explode else data
