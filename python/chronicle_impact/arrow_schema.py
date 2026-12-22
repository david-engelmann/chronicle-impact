"""Canonical Apache Arrow schema for ``chronicle.twin_path.v1``."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as pa_ipc

ARM_FREE = 0
ARM_VISIBLE = 1
ARM_BLIND = 2

SCHEMA_NAME = "chronicle.twin_path.v1"

TWIN_PATH_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("ts_event_ns", pa.timestamp("ns"), nullable=False),
        pa.field("arm_id", pa.uint8(), nullable=False),
        pa.field("mid_px_1e9", pa.int64(), nullable=False),
        pa.field("efficient_px_1e9", pa.int64(), nullable=False),
        pa.field(
            "bid_depth_l1_l10",
            pa.list_(pa.field("item", pa.int64(), nullable=False), 10),
            nullable=False,
        ),
        pa.field(
            "ask_depth_l1_l10",
            pa.list_(pa.field("item", pa.int64(), nullable=False), 10),
            nullable=False,
        ),
        pa.field("child_fill_qty", pa.int64(), nullable=False),
    ],
    metadata={b"schema_id": SCHEMA_NAME.encode("ascii")},
)


def validate_twin_path_table(table: pa.Table) -> None:
    """Validate that an Arrow table matches ``chronicle.twin_path.v1`` strictly."""
    expected_names = [field.name for field in TWIN_PATH_SCHEMA]
    actual_names = [field.name for field in table.schema]
    if actual_names != expected_names:
        raise ValueError(f"schema column mismatch: expected {expected_names}, got {actual_names}")

    for exp_field in TWIN_PATH_SCHEMA:
        act_field = table.schema.field(exp_field.name)
        if not act_field.type.equals(exp_field.type):
            raise ValueError(
                f"column {exp_field.name!r} type mismatch: "
                f"expected {exp_field.type}, got {act_field.type}"
            )
        if table.column(exp_field.name).null_count > 0:
            raise ValueError(f"column {exp_field.name!r} contains unexpected nulls")

    arm_col = table.column("arm_id").to_pylist()
    invalid_arms = {a for a in arm_col if a not in (ARM_FREE, ARM_VISIBLE, ARM_BLIND)}
    if invalid_arms:
        raise ValueError(f"invalid arm_id values: {sorted(invalid_arms)}")


def write_twin_path_ipc(table: pa.Table, path: str | Path) -> None:
    """Validate and write a ``chronicle.twin_path.v1`` IPC stream file."""
    validate_twin_path_table(table)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pa.OSFile(str(out), "wb") as sink:
        with pa_ipc.new_stream(sink, TWIN_PATH_SCHEMA) as writer:
            for batch in table.to_batches():
                writer.write_batch(batch.cast(TWIN_PATH_SCHEMA))


def read_twin_path_ipc(path: str | Path) -> pa.Table:
    """Read and validate a ``chronicle.twin_path.v1`` IPC stream file."""
    with pa.OSFile(str(path), "rb") as source:
        with pa_ipc.open_stream(source) as reader:
            table = reader.read_all()
    validate_twin_path_table(table)
    return table


def table_to_ipc_bytes(table: pa.Table) -> bytes:
    """Serialize a validated ``chronicle.twin_path.v1`` table to Arrow IPC stream bytes."""
    validate_twin_path_table(table)
    sink = pa.BufferOutputStream()
    with pa_ipc.new_stream(sink, TWIN_PATH_SCHEMA) as writer:
        for batch in table.to_batches():
            writer.write_batch(batch.cast(TWIN_PATH_SCHEMA))
    return sink.getvalue().to_pybytes()
