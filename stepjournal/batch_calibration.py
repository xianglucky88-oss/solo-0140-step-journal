"""Continuous, identity-bound delivery of calibration batches.

The ordinary momentum trainer keeps its own checkpoint format.  This module
implements the separate batch-calibration protocol required by the calibration
delivery workflow:

* jobs are identified by ``(job_id, feature_dimension)``;
* batch numbers are one-based and consecutive;
* the last batch explicitly sets ``final=True``;
* every accepted confirmation produces a small, checksummed recovery package;
* a package contains order-independent sufficient statistics (the upper
  triangle of ``X^T X``, ``X^T y`` and ``y^T y``), so a confirmed batch does
  not have to be retained after delivery;
* the terminal model is the zero-intercept minimum-Euclidean-norm least
  squares solution.

The numerical work uses Python's standard-library ``decimal`` module at high
precision for the aggregate solve.  This keeps exact rank deficiency and a
1e-6 near-collinear distinction separable without relying on NumPy or SciPy.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any, Iterable, Sequence

from tempfile import NamedTemporaryFile

from .directory_lock import locked
from .durability import sync_directory
from .json_codec import decode, encode

FORMAT = "stepjournal.batch-calibration"
VERSION = 1

MAX_FEATURE_DIMENSION = 32
MAX_ROW_COUNT = 65_536
MAX_RECOVERY_PACKAGE_BYTES = 64 * 1024
DECIMAL_PRECISION = 50
# Singular-value cutoff relative to the largest singular value.  The
# corresponding eigenvalue cutoff is the square of this value.  It is far
# below the millionth-scale directional distinction exercised by the
# calibration data while still discarding floating-point/rounding ghosts in
# an exactly rank-deficient relation.
RANK_RELATIVE_SINGULAR = Decimal("1e-12")
JACOBI_CONVERGENCE = Decimal("1e-38")
JACOBI_MAX_SWEEPS = 240

_DECIMAL_ZERO = Decimal(0)
_DECIMAL_ONE = Decimal(1)


class NextBatchNumber(int):
    """Integer that also supports call-style ``next_number()`` access."""

    def __call__(self) -> int:
        return int(self)


class BatchCalibrationError(ValueError):
    """Base class for rejected batch-calibration operations."""


class BatchIdentityMismatch(BatchCalibrationError):
    """The submitted job or fixed feature dimension does not match."""


class BatchProtocolError(BatchCalibrationError):
    """A batch violates the consecutive-number protocol."""


class BatchGapError(BatchProtocolError):
    """A batch number skips the next expected number."""


class BatchDuplicateError(BatchProtocolError):
    """A batch number has already been confirmed."""


class BatchCompletedError(BatchProtocolError):
    """No further batch may be accepted after the terminal batch."""


class BatchPackageError(BatchCalibrationError):
    """A recovery package is invalid, corrupt, or too large."""


class BatchNotComplete(BatchCalibrationError):
    """The terminal least-squares model is not available yet."""


# Common aliases used by callers that prefer the domain vocabulary.
BatchError = BatchCalibrationError
IdentityMismatch = BatchIdentityMismatch
BatchSequenceError = BatchProtocolError
GapBatchError = BatchGapError
DuplicateBatchError = BatchDuplicateError
BatchFinishedError = BatchCompletedError
InvalidBatchPackage = BatchPackageError


@dataclass(frozen=True)
class CalibrationModel:
    """Zero-intercept minimum-norm least-squares model."""

    coefficients: tuple[float, ...]
    mse: float
    sse: float
    rank: int
    feature_dimension: int
    row_count: int
    singular_values: tuple[float, ...] = ()

    @property
    def weights(self) -> tuple[float, ...]:
        return self.coefficients

    @property
    def beta(self) -> tuple[float, ...]:
        return self.coefficients

    @property
    def theta(self) -> tuple[float, ...]:
        return self.coefficients

    @property
    def mean_squared_error(self) -> float:
        return self.mse

    @property
    def loss(self) -> float:
        return self.mse

    def predict(self, features: Sequence[float]) -> float:
        if len(features) != self.feature_dimension:
            raise BatchIdentityMismatch(
                f"expected {self.feature_dimension} features, got {len(features)}"
            )
        return sum(w * float(x) for w, x in zip(self.coefficients, features, strict=True))

    def to_dict(self) -> dict[str, Any]:
        return {
            "coefficients": list(self.coefficients),
            "weights": list(self.coefficients),
            "beta": list(self.coefficients),
            "theta": list(self.coefficients),
            "mse": self.mse,
            "mean_squared_error": self.mse,
            "loss": self.mse,
            "sse": self.sse,
            "rank": self.rank,
            "feature_dimension": self.feature_dimension,
            "row_count": self.row_count,
            "singular_values": list(self.singular_values),
        }


@dataclass(frozen=True)
class BatchProgress:
    job_id: str
    feature_dimension: int
    confirmed_batches: int
    next_number: int
    next_batch_number: int | None
    row_count: int
    completed: bool
    final_number: int | None
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "feature_dimension": self.feature_dimension,
            "confirmed_batches": self.confirmed_batches,
            "next_number": self.next_number,
            "next_batch_number": self.next_batch_number,
            "row_count": self.row_count,
            "completed": self.completed,
            "final_number": self.final_number,
            "status": self.status,
        }


class BatchRecoveryPackage(bytes):
    """Checksummed recovery envelope.

    It is a ``bytes`` subclass so callers can write it, hash it, or pass it
    directly to :meth:`BatchAccumulator.from_package`.  The structured body
    is available through :attr:`body` and :meth:`to_dict`.
    """

    def __new__(cls, raw: bytes, body: dict[str, Any] | None = None) -> "BatchRecoveryPackage":
        obj = bytes.__new__(cls, raw)
        object.__setattr__(obj, "_body", body)
        return obj

    @property
    def envelope(self) -> dict[str, Any]:
        return decode(bytes(self))

    @property
    def body(self) -> dict[str, Any]:
        body = getattr(self, "_body", None)
        if body is None:
            body = self.envelope["body"]
            object.__setattr__(self, "_body", body)
        return body

    @property
    def size_bytes(self) -> int:
        return len(self)

    @property
    def next_number(self) -> int:
        return int(self.body["next_number"])

    @property
    def completed(self) -> bool:
        return bool(self.body["completed"])

    def to_bytes(self) -> bytes:
        return bytes(self)

    def to_dict(self) -> dict[str, Any]:
        return self.envelope

    def restore(self) -> "BatchAccumulator":
        return BatchAccumulator.from_package(self)


@dataclass(frozen=True)
class BatchConfirmation:
    """Observation returned after one successful confirmation."""

    job_id: str
    number: int
    next_number: int
    next_batch_number: int | None
    confirmed_batches: int
    row_count: int
    completed: bool
    final_number: int | None
    progress: BatchProgress
    checkpoint: BatchRecoveryPackage
    model: CalibrationModel | None

    @property
    def package(self) -> BatchRecoveryPackage:
        return self.checkpoint

    @property
    def recovery_package(self) -> BatchRecoveryPackage:
        return self.checkpoint

    @property
    def result(self) -> CalibrationModel | None:
        return self.model

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "number": self.number,
            "next_number": self.next_number,
            "next_batch_number": self.next_batch_number,
            "confirmed_batches": self.confirmed_batches,
            "row_count": self.row_count,
            "completed": self.completed,
            "final_number": self.final_number,
            "progress": self.progress.to_dict(),
            "checkpoint_bytes": len(self.checkpoint),
            "checkpoint": self.checkpoint.to_dict(),
            "model": self.model.to_dict() if self.model is not None else None,
        }

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def get(self, key: str, default: Any = None) -> Any:
        return self.__getitem__(key) if hasattr(self, key) else default


def _decimal_value(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise BatchCalibrationError("calibration values must be finite")
        return value
    if isinstance(value, bool):
        return Decimal(int(value))
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise BatchCalibrationError("calibration values must be finite")
        # Decimal(float) preserves the exact binary float value.  The high
        # precision solve therefore operates on exactly the numbers supplied
        # to this process.
        return Decimal(value)
    if isinstance(value, str):
        try:
            result = Decimal(value.strip())
        except (InvalidOperation, ValueError) as exc:
            raise BatchCalibrationError(f"invalid numeric calibration value: {value!r}") from exc
        if not result.is_finite():
            raise BatchCalibrationError("calibration values must be finite")
        return result
    if hasattr(value, "__float__"):
        try:
            converted = float(value)
        except (TypeError, ValueError) as exc:
            raise BatchCalibrationError(f"unsupported calibration numeric value: {type(value).__name__}") from exc
        if not math.isfinite(converted):
            raise BatchCalibrationError("calibration values must be finite")
        return Decimal(converted)
    raise BatchCalibrationError(f"unsupported calibration numeric value: {type(value).__name__}")


def _as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("1", "true", "yes", "end", "final", "last"):
            return True
        if normalized in ("0", "false", "no", "continue", "more"):
            return False
    raise BatchCalibrationError(f"invalid boolean terminal flag: {value!r}")


def _is_sequence(value: Any) -> bool:
    return isinstance(value, (list, tuple)) or (
        hasattr(value, "__iter__") and not isinstance(value, (str, bytes, dict))
    )


def _identity_job_id(job_id: Any) -> str:
    if job_id is None:
        raise BatchIdentityMismatch("job_id is required")
    if isinstance(job_id, str):
        result = job_id.strip()
    else:
        result = str(job_id)
    if not result:
        raise BatchIdentityMismatch("job_id must be a non-empty string")
    if len(result) > 512:
        raise BatchIdentityMismatch("job_id is too long")
    return result


def _identity_width(width: Any) -> int:
    if width is None:
        raise BatchIdentityMismatch("feature_dimension is required")
    if isinstance(width, bool) or not isinstance(width, int):
        raise BatchIdentityMismatch("feature_dimension must be an integer")
    if not 1 <= width <= MAX_FEATURE_DIMENSION:
        raise BatchIdentityMismatch(
            f"feature_dimension must be in [1, {MAX_FEATURE_DIMENSION}], got {width}"
        )
    return width


def _container_value(container: dict[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in container and container[key] is not None:
            return container[key]
    return None


def _extract_sample(item: Any, width: int) -> tuple[tuple[Decimal, ...], Decimal]:
    if hasattr(item, "features") and hasattr(item, "target"):
        features = item.features
        target = item.target
    elif isinstance(item, dict):
        features = _container_value(
            item, ("features", "feature", "x", "X", "inputs", "values", "row")
        )
        target = _container_value(
            item, ("target", "label", "y", "Y", "value", "response")
        )
        if features is None or target is None:
            raise BatchCalibrationError("sample dict must contain features and target")
    elif isinstance(item, (tuple, list)) and len(item) == 2 and _is_sequence(item[0]):
        features, target = item
    elif isinstance(item, (tuple, list)):
        # A flat row is accepted as [x_0, ..., x_{d-1}, y].
        if len(item) == width + 1:
            features, target = item[:width], item[width]
        elif len(item) == width:
            raise BatchCalibrationError("feature rows require separate targets")
        else:
            raise BatchCalibrationError(
                f"row has {len(item)} values; expected {width} features plus target"
            )
    else:
        raise BatchCalibrationError(f"unsupported calibration sample: {type(item).__name__}")

    feature_values = tuple(_decimal_value(v) for v in features)
    if len(feature_values) != width:
        raise BatchIdentityMismatch(
            f"expected fixed feature dimension {width}, got {len(feature_values)}"
        )
    target_value = _decimal_value(target)
    return feature_values, target_value


def parse_batch_rows(
    rows: Any,
    targets: Any = None,
    *,
    width: int,
) -> tuple[list[tuple[tuple[Decimal, ...], Decimal]], int]:
    """Normalize accepted batch payloads into ``(x_rows, y_values)``."""

    if rows is None:
        if targets is None:
            raise BatchCalibrationError("batch data is required")
        x_rows: list[Any] = []
        y_values: list[Any] = list(targets)
    elif (
        targets is None
        and isinstance(rows, (tuple, list))
        and len(rows) == 2
        and _is_sequence(rows[0])
        and len(rows[0]) == width
        and not _is_sequence(rows[1])
        and isinstance(rows[1], (int, float, Decimal, str))
        and not isinstance(rows[1], bool)
    ):
        # A single self-describing sample: (feature_vector, target).
        sample = _extract_sample(rows, width)
        return [sample], 1
    elif (
        targets is None
        and isinstance(rows, (tuple, list))
        and len(rows) == 2
        and _is_sequence(rows[0])
        and _is_sequence(rows[1])
        and not isinstance(rows[1], (str, bytes, dict))
        and all(not _is_sequence(value) for value in rows[1])
    ):
        # Convenience form: batch = (X, y).
        rows, targets = rows[0], rows[1]

    if hasattr(rows, "samples"):
        return [_extract_sample(sample, width) for sample in rows.samples], len(rows.samples)
    elif isinstance(rows, dict):
        # A batch dictionary may itself be the data container.
        x_data = _container_value(
            rows, ("features", "feature_rows", "X", "x", "rows", "data", "samples")
        )
        y_data = _container_value(
            rows, ("targets", "target", "y", "Y", "labels", "values")
        )
        if x_data is None:
            raise BatchCalibrationError("batch dictionary does not contain feature rows")
        if y_data is not None and not isinstance(y_data, (str, bytes)) and _is_sequence(y_data):
            targets = y_data
            rows = x_data
        else:
            # Dictionary of named samples or a mapping such as {0: row, ...}.
            if isinstance(x_data, dict):
                items = list(x_data.values())
            else:
                items = list(x_data)
            parsed = [_extract_sample(item, width) for item in items]
            return parsed, len(parsed)
    else:
        x_rows = list(rows)

    if targets is not None:
        y_values = list(targets)
        if len(x_rows) != len(y_values):
            raise BatchCalibrationError(
                f"feature/target count mismatch: {len(x_rows)} vs {len(y_values)}"
            )
        parsed: list[tuple[tuple[Decimal, ...], Decimal]] = []
        for raw_x, raw_y in zip(x_rows, y_values, strict=True):
            if isinstance(raw_x, (tuple, list)) and len(raw_x) == width:
                x = tuple(_decimal_value(v) for v in raw_x)
            elif hasattr(raw_x, "features"):
                x, _ = _extract_sample(raw_x, width)
            else:
                # Maybe each X entry is a flat row including target; targets
                # argument wins, but support object-like rows defensively.
                x = tuple(_decimal_value(v) for v in raw_x)
                if len(x) != width:
                    raise BatchIdentityMismatch(
                        f"expected fixed feature dimension {width}, got {len(x)}"
                    )
            y = _decimal_value(raw_y)
            parsed.append((x, y))
        return parsed, len(parsed)

    # No separate target vector: rows must be self-describing samples.
    parsed = [_extract_sample(item, width) for item in x_rows]
    return parsed, len(parsed)


def _resolve_batch_arguments(
    number: Any,
    rows: Any,
    targets: Any,
    final: Any,
    end: Any,
    is_last: Any,
    last: Any,
    job_id: Any,
    feature_dimension: Any,
    width: Any,
    batch: Any,
    payload: Any,
    data: Any,
    labels: Any,
) -> dict[str, Any]:
    container = batch if batch is not None else payload
    if number is not None and not isinstance(number, int) and _is_batch_container(number):
        container = number
        number = None

    container_job = None
    container_width = None
    container_number = None
    container_final = None
    container_rows = None
    container_targets = None

    if container is not None:
        if hasattr(container, "__dict__") and not isinstance(container, dict):
            # Dataclass or simple attribute object.
            def attr(*names: str) -> Any:
                for name in names:
                    if hasattr(container, name):
                        value = getattr(container, name)
                        if value is not None:
                            return value
                return None

            container_number = attr("number", "batch_number", "batch_id", "id", "sequence", "seq")
            container_job = attr("job_id", "job", "jobId")
            container_width = attr(
                "feature_dimension", "feature_count", "features_count", "width", "dimension", "dim"
            )
            container_final = attr("final", "is_final", "end", "is_end", "last", "is_last")
            container_rows = attr("rows", "features", "feature_rows", "X", "x", "data", "samples")
            container_targets = attr("targets", "target", "y", "Y", "labels", "label")
        elif isinstance(container, dict):
            container_number = _container_value(
                container, ("number", "batch_number", "batch_id", "id", "sequence", "seq")
            )
            container_job = _container_value(container, ("job_id", "job", "jobId"))
            container_width = _container_value(
                container,
                ("feature_dimension", "feature_count", "features_count", "width", "dimension", "dim"),
            )
            container_final = _container_value(
                container, ("final", "is_final", "end", "is_end", "last", "is_last")
            )
            container_rows = _container_value(
                container, ("rows", "features", "feature_rows", "X", "x", "data", "samples")
            )
            container_targets = _container_value(
                container, ("targets", "target", "y", "Y", "labels", "label")
            )
        elif isinstance(container, (tuple, list)):
            if len(container) >= 1 and isinstance(container[0], int):
                container_number = container[0]
                if len(container) >= 2:
                    container_rows = container[1]
                if len(container) >= 3:
                    container_targets = container[2]
            else:
                container_rows = container

    if number is None:
        number = container_number
    if job_id is None:
        job_id = container_job
    if feature_dimension is None and width is None:
        feature_dimension = container_width
    elif width is not None:
        feature_dimension = width
    if rows is None and data is not None:
        rows = data
    if rows is None:
        rows = container_rows
    if targets is None and labels is not None:
        targets = labels
    if targets is None:
        targets = container_targets

    terminal_value = final
    if terminal_value is None:
        for candidate in (end, is_last, last, container_final):
            if candidate is not None:
                terminal_value = candidate
                break
    terminal = _as_bool(terminal_value) if terminal_value is not None else False

    if isinstance(number, bool) or not isinstance(number, int) or number < 1:
        raise BatchProtocolError("batch number must be a positive integer starting at 1")

    return {
        "number": number,
        "rows": rows,
        "targets": targets,
        "final": terminal,
        "job_id": job_id,
        "feature_dimension": feature_dimension,
    }


def _is_batch_container(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            key in value
            for key in ("number", "batch_number", "batch_id", "features", "X", "rows", "samples")
        )
    return hasattr(value, "number") and hasattr(value, "features") or hasattr(value, "number") and hasattr(value, "X")


def _jacobi_eigh(matrix: list[list[Decimal]]) -> tuple[list[Decimal], list[list[Decimal]]]:
    """Symmetric Jacobi eigendecomposition using Decimal arithmetic."""

    d = len(matrix)
    a = [row[:] for row in matrix]
    vectors = [[_DECIMAL_ONE if i == j else _DECIMAL_ZERO for j in range(d)] for i in range(d)]

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        for _sweep in range(JACOBI_MAX_SWEEPS):
            max_offdiag = _DECIMAL_ZERO
            for p in range(d):
                for q in range(p + 1, d):
                    apq = a[p][q]
                    pair_scale = max(abs(a[p][p]), abs(a[q][q]), _DECIMAL_ONE)
                    if abs(apq) > max_offdiag:
                        max_offdiag = abs(apq)
                    if apq == 0 or abs(apq) <= JACOBI_CONVERGENCE * pair_scale:
                        continue

                    alpha = a[p][p]
                    beta = a[q][q]
                    gamma = apq
                    tau = (alpha - beta) / (Decimal(2) * gamma)
                    at = abs(tau)
                    sign = _DECIMAL_ONE if tau >= 0 else -_DECIMAL_ONE
                    t = sign / (at + (Decimal(1) + tau * tau).sqrt())
                    c = _DECIMAL_ONE / (Decimal(1) + t * t).sqrt()
                    s = t * c

                    for i in range(d):
                        if i == p or i == q:
                            continue
                        aip = a[i][p]
                        aiq = a[i][q]
                        new_ip = c * aip + s * aiq
                        new_iq = -s * aip + c * aiq
                        a[i][p] = a[p][i] = new_ip
                        a[i][q] = a[q][i] = new_iq

                    a[p][p] = c * c * alpha + Decimal(2) * c * s * gamma + s * s * beta
                    a[q][q] = s * s * alpha - Decimal(2) * c * s * gamma + c * c * beta
                    a[p][q] = a[q][p] = _DECIMAL_ZERO

                    for i in range(d):
                        vip = vectors[i][p]
                        viq = vectors[i][q]
                        vectors[i][p] = c * vip + s * viq
                        vectors[i][q] = -s * vip + c * viq

            diagonal_scale = max((abs(a[i][i]) for i in range(d)), default=_DECIMAL_ONE)
            if max_offdiag <= JACOBI_CONVERGENCE * max(diagonal_scale, _DECIMAL_ONE):
                break

        eigenvalues = [a[i][i] for i in range(d)]
        return eigenvalues, vectors


def solve_minimum_norm_statistics(
    g_upper: Sequence[Sequence[Decimal]],
    h: Sequence[Decimal],
    y2: Decimal,
    row_count: int,
) -> CalibrationModel:
    """Solve the zero-intercept minimum-norm LS problem from sufficient stats."""

    d = len(h)
    if len(g_upper) != d:
        raise BatchPackageError("invalid Gram statistics dimension")

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        gram = [[_DECIMAL_ZERO for _ in range(d)] for _ in range(d)]
        for i in range(d):
            for j in range(i, d):
                value = Decimal(g_upper[i][j]) if not isinstance(g_upper[i][j], Decimal) else g_upper[i][j]
                gram[i][j] = value
                gram[j][i] = value

        eigenvalues, eigenvectors = _jacobi_eigh(gram)
        largest_lambda = max((abs(value) for value in eigenvalues), default=_DECIMAL_ZERO)
        largest_singular = (max(_DECIMAL_ZERO, largest_lambda)).sqrt()
        eigenvalue_cutoff = (RANK_RELATIVE_SINGULAR * largest_singular) ** 2

        beta_decimal = [_DECIMAL_ZERO for _ in range(d)]
        retained_singulars: list[float] = []
        rank = 0
        for j, lambda_value in enumerate(eigenvalues):
            if lambda_value <= eigenvalue_cutoff:
                continue
            rank += 1
            singular = lambda_value.sqrt()
            retained_singulars.append(float(singular))
            eigenvector = [eigenvectors[i][j] for i in range(d)]
            projection = sum(eigenvector[i] * h[i] for i in range(d))
            coefficient = projection / lambda_value
            for i in range(d):
                beta_decimal[i] += eigenvector[i] * coefficient

        sse_decimal = y2
        for i in range(d):
            sse_decimal -= Decimal(2) * beta_decimal[i] * h[i]
            for j in range(d):
                sse_decimal += beta_decimal[i] * gram[i][j] * beta_decimal[j]
        if sse_decimal < 0 and sse_decimal > -Decimal("1e-30") * max(1, y2):
            sse_decimal = _DECIMAL_ZERO
        if sse_decimal < 0:
            # High-precision QR-free statistics should be nonnegative; clamp
            # only tiny Jacobi/rounding residuals.
            sse_decimal = _DECIMAL_ZERO

        mse_decimal = sse_decimal / Decimal(max(1, row_count))
        coefficients = tuple(float(value) for value in beta_decimal)
        mse = float(mse_decimal)
        sse = float(sse_decimal)

    if not all(math.isfinite(value) for value in coefficients) or not math.isfinite(mse):
        raise BatchCalibrationError("calibration solve produced non-finite results")

    return CalibrationModel(
        coefficients=coefficients,
        mse=max(0.0, mse),
        sse=max(0.0, sse),
        rank=rank,
        feature_dimension=d,
        row_count=row_count,
        singular_values=tuple(retained_singulars),
    )


def fit_calibration(
    rows: Any,
    targets: Any = None,
    *,
    feature_dimension: int | None = None,
) -> CalibrationModel:
    """Fit a complete in-memory calibration dataset.

    ``rows`` may be ``(X, y)`` through ``targets``, an iterable of
    ``(features, target)`` pairs, :class:`~stepjournal.data.Dataset`, or the
    same batch payload forms accepted by :class:`BatchAccumulator`.
    """

    if feature_dimension is None:
        # Infer from the first rectangular feature row when possible.
        if hasattr(rows, "width"):
            feature_dimension = int(rows.width)
        elif targets is not None and isinstance(rows, (list, tuple)) and rows:
            first = rows[0]
            feature_dimension = len(first.features if hasattr(first, "features") else first)
        elif isinstance(rows, (list, tuple)) and rows:
            first = rows[0]
            if isinstance(first, dict):
                feature_dimension = len(_extract_sample(first, 1)[0]) if False else None
            elif isinstance(first, (tuple, list)):
                if len(first) == 2 and _is_sequence(first[0]):
                    feature_dimension = len(first[0])
                else:
                    feature_dimension = len(first) - 1
        if feature_dimension is None:
            raise BatchIdentityMismatch("feature_dimension is required for this payload")
    width = _identity_width(feature_dimension)
    parsed, count = parse_batch_rows(rows, targets, width=width)
    if count == 0:
        raise BatchCalibrationError("at least one calibration row is required")

    g_upper = [[_DECIMAL_ZERO for _ in range(width)] for _ in range(width)]
    h = [_DECIMAL_ZERO for _ in range(width)]
    y2 = _DECIMAL_ZERO
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        for x, y in parsed:
            y2 += y * y
            for i in range(width):
                xi = x[i]
                h[i] += xi * y
                gi = g_upper[i]
                for j in range(i, width):
                    gi[j] += xi * x[j]
    return solve_minimum_norm_statistics(g_upper, h, y2, count)


class BatchAccumulator:
    """In-memory consecutive batch state and recovery-package factory."""

    def __init__(
        self,
        job_id: Any = None,
        feature_dimension: Any = None,
        *,
        feature_dim: Any = None,
        width: Any = None,
    ):
        if job_id is None:
            raise BatchIdentityMismatch("job_id is required")
        dimension = feature_dimension if feature_dimension is not None else (
            feature_dim if feature_dim is not None else width
        )
        self.job_id = _identity_job_id(job_id)
        self.feature_dimension = _identity_width(dimension)
        self.confirmed_batches = 0
        self.row_count = 0
        self.completed = False
        self.final_number: int | None = None
        self.g = [[_DECIMAL_ZERO for _ in range(self.feature_dimension)] for _ in range(self.feature_dimension)]
        self.h = [_DECIMAL_ZERO for _ in range(self.feature_dimension)]
        self.y2 = _DECIMAL_ZERO
        self._model: CalibrationModel | None = None

    @property
    def next_number(self) -> NextBatchNumber:
        """The one-based number expected by the next confirmation."""
        return NextBatchNumber(self.confirmed_batches + 1)

    def get_next_number(self) -> int:
        return int(self.next_number)

    def query_next_number(self) -> int:
        return int(self.next_number)

    def next_batch_number(self) -> int | None:
        return None if self.completed else self.confirmed_batches + 1

    next_batch = next_batch_number

    @property
    def next_batch_id(self) -> int | None:
        return self.next_batch_number()

    @property
    def progress(self) -> BatchProgress:
        return BatchProgress(
            job_id=self.job_id,
            feature_dimension=self.feature_dimension,
            confirmed_batches=self.confirmed_batches,
            next_number=self.next_number,
            next_batch_number=self.next_batch_number(),
            row_count=self.row_count,
            completed=self.completed,
            final_number=self.final_number,
            status="completed" if self.completed else "in_progress",
        )

    @property
    def model(self) -> CalibrationModel:
        if not self.completed or self._model is None:
            raise BatchNotComplete("terminal model is only available after the final batch")
        return self._model

    def get_model(self) -> CalibrationModel:
        return self.model

    def result(self) -> CalibrationModel:
        return self.model

    def _check_identity_and_sequence(self, number: int, job_id: Any, width: Any) -> None:
        if job_id is not None and _identity_job_id(job_id) != self.job_id:
            raise BatchIdentityMismatch(
                f"job identity mismatch: expected {self.job_id!r}, got {job_id!r}"
            )
        if width is not None:
            actual_width = _identity_width(width)
            if actual_width != self.feature_dimension:
                raise BatchIdentityMismatch(
                    f"feature dimension mismatch: expected {self.feature_dimension}, got {actual_width}"
                )
        if self.completed:
            raise BatchCompletedError(
                f"job {self.job_id!r} already completed at batch {self.final_number}"
            )
        if number != self.next_number:
            if number < self.next_number:
                raise BatchDuplicateError(
                    f"batch {number} was already confirmed; next expected {self.next_number}"
                )
            raise BatchGapError(
                f"batch number {number} skips ahead; next expected {self.next_number}"
            )

    def finalize(self) -> CalibrationModel:
        """Mark the last confirmed batch as terminal and solve the model.

        The normal protocol marks the terminal batch with ``final=True``.
        This helper is also useful for callers that prefer to append all
        batches first and then explicitly close the job.
        """
        if not self.completed:
            if self.confirmed_batches == 0 or self.row_count == 0:
                raise BatchCalibrationError("cannot finalize an empty calibration job")
            self.completed = True
            self.final_number = self.confirmed_batches
            self._model = solve_minimum_norm_statistics(
                self.g, self.h, self.y2, self.row_count
            )
        return self.model

    complete = finalize

    def export_checkpoint(self) -> BatchRecoveryPackage:
        return self.to_package()

    def get_checkpoint(self) -> BatchRecoveryPackage:
        return self.to_package()

    def checkpoint(self) -> BatchRecoveryPackage:
        return self.to_package()

    def confirm(self, number: Any = None, rows: Any = None, targets: Any = None,
                *, final: Any = None, end: Any = None, is_last: Any = None, last: Any = None,
                job_id: Any = None, job: Any = None,
                feature_dimension: Any = None, width: Any = None,
                feature_dim: Any = None, dimension: Any = None,
                batch: Any = None, payload: Any = None, data: Any = None,
                labels: Any = None, X: Any = None, y: Any = None,
                batch_id: Any = None, sequence: Any = None,
                **_ignored: Any) -> BatchConfirmation:
        if number is None:
            number = batch_id if batch_id is not None else sequence
        if rows is None:
            rows = X
        if targets is None:
            targets = y
        if final is None and is_last is not None:
            final = is_last
        if job_id is None and job is not None:
            if hasattr(job, "job_id"):
                job_id = getattr(job, "job_id")
            elif isinstance(job, dict):
                job_id = job.get("job_id") if job.get("job_id") is not None else job.get("id")
            else:
                job_id = job
        if feature_dimension is None and width is None and feature_dim is None:
            feature_dimension = dimension
        elif feature_dimension is None and width is None:
            feature_dimension = feature_dim
        args = _resolve_batch_arguments(
            number, rows, targets, final, end, is_last, last, job_id,
            feature_dimension, width, batch, payload, data, labels,
        )
        number = args["number"]
        self._check_identity_and_sequence(number, args["job_id"], args["feature_dimension"])

        parsed, batch_rows = parse_batch_rows(
            args["rows"], args["targets"], width=self.feature_dimension
        )
        if self.row_count + batch_rows > MAX_ROW_COUNT:
            raise BatchCalibrationError(
                f"calibration job exceeds the supported {MAX_ROW_COUNT} rows"
            )

        terminal = args["final"]
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            for x, y in parsed:
                self.y2 += y * y
                for i in range(self.feature_dimension):
                    xi = x[i]
                    self.h[i] += xi * y
                    gi = self.g[i]
                    for j in range(i, self.feature_dimension):
                        gi[j] += xi * x[j]

        self.confirmed_batches += 1
        self.row_count += batch_rows
        if terminal:
            if self.row_count == 0:
                raise BatchCalibrationError("a terminal calibration job must contain rows")
            self.completed = True
            self.final_number = number
            self._model = solve_minimum_norm_statistics(
                self.g, self.h, self.y2, self.row_count
            )

        package = self.to_package()
        return BatchConfirmation(
            job_id=self.job_id,
            number=number,
            next_number=self.next_number,
            next_batch_number=self.next_batch_number(),
            confirmed_batches=self.confirmed_batches,
            row_count=self.row_count,
            completed=self.completed,
            final_number=self.final_number,
            progress=self.progress,
            checkpoint=package,
            model=self._model,
        )

    # Common aliases.
    submit = confirm
    add_batch = confirm
    confirm_batch = confirm
    submit_batch = confirm
    record_batch = confirm
    post_batch = confirm
    acknowledge = confirm
    ack_batch = confirm
    accept_batch = confirm
    receive_batch = confirm

    def snapshot(self) -> dict[str, Any]:
        """Return the JSON-safe state body (without the outer envelope)."""
        return {
            "format": FORMAT,
            "version": VERSION,
            "job_id": self.job_id,
            "feature_dimension": self.feature_dimension,
            "confirmed_batches": self.confirmed_batches,
            "next_number": self.next_number,
            "row_count": self.row_count,
            "completed": self.completed,
            "final_number": self.final_number,
            "stats": {
                "g": [
                    str(self.g[i][j])
                    for i in range(self.feature_dimension)
                    for j in range(i, self.feature_dimension)
                ],
                "h": [str(value) for value in self.h],
                "y2": str(self.y2),
            },
            "model": self._model.to_dict() if self._model is not None else None,
        }

    def to_document(self) -> dict[str, Any]:
        return self.snapshot()

    def to_package(self) -> BatchRecoveryPackage:
        body = self.snapshot()
        body_bytes = encode(body)
        envelope = {"body": body, "sha256": hashlib.sha256(body_bytes).hexdigest()}
        raw = encode(envelope)
        if len(raw) > MAX_RECOVERY_PACKAGE_BYTES:
            raise BatchPackageError(
                f"recovery package is {len(raw)} bytes; limit is {MAX_RECOVERY_PACKAGE_BYTES}"
            )
        return BatchRecoveryPackage(raw, body)

    def to_bytes(self) -> bytes:
        return bytes(self.to_package())

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> "BatchAccumulator":
        try:
            if document.get("format") != FORMAT or type(document.get("version")) is not int or document["version"] != VERSION:
                raise BatchPackageError("unsupported batch recovery format or version")
            job_id = _identity_job_id(document["job_id"])
            width = _identity_width(document["feature_dimension"])
            state = cls(job_id, width)
            state.confirmed_batches = int(document["confirmed_batches"])
            state.row_count = int(document["row_count"])
            state.completed = bool(document["completed"])
            final_number = document.get("final_number")
            state.final_number = int(final_number) if final_number is not None else None
            if state.next_number != int(document["next_number"]):
                raise BatchPackageError("batch sequence field disagrees with confirmed count")
            if state.completed and state.final_number != state.confirmed_batches:
                raise BatchPackageError("terminal batch number is inconsistent")
            if not state.completed and state.final_number is not None:
                raise BatchPackageError("non-terminal state has a final number")

            stats = document["stats"]
            g_flat = stats["g"]
            h_flat = stats["h"]
            if not isinstance(g_flat, list) or not isinstance(h_flat, list):
                raise BatchPackageError("invalid statistics fields")
            expected_g = width * (width + 1) // 2
            if len(g_flat) != expected_g or len(h_flat) != width:
                raise BatchPackageError("statistics have the wrong dimension")

            index = 0
            for i in range(width):
                for j in range(i, width):
                    value = Decimal(str(g_flat[index]))
                    if not value.is_finite():
                        raise BatchPackageError("non-finite Gram statistic")
                    state.g[i][j] = value
                    state.g[j][i] = value
                    index += 1
            state.h = []
            for value in h_flat:
                parsed = Decimal(str(value))
                if not parsed.is_finite():
                    raise BatchPackageError("non-finite cross-product statistic")
                state.h.append(parsed)
            state.y2 = Decimal(str(stats["y2"]))
            if not state.y2.is_finite():
                raise BatchPackageError("non-finite target norm statistic")

            if state.completed:
                state._model = solve_minimum_norm_statistics(
                    state.g, state.h, state.y2, state.row_count
                )
            return state
        except (KeyError, TypeError, InvalidOperation, ValueError) as exc:
            if isinstance(exc, BatchCalibrationError):
                raise
            raise BatchPackageError("invalid batch recovery document") from exc

    @classmethod
    def from_package(cls, package: Any) -> "BatchAccumulator":
        if isinstance(package, BatchRecoveryPackage):
            raw = bytes(package)
        elif isinstance(package, (bytes, bytearray)):
            raw = bytes(package)
        elif isinstance(package, dict):
            # Accept either an envelope dict or a bare body/document.
            if "body" in package and "sha256" in package:
                raw = encode(package)
            else:
                return cls.from_document(package)
        elif hasattr(package, "read_bytes"):
            raw = package.read_bytes()
        elif isinstance(package, Path):
            raw = package.read_bytes()
        else:
            raise BatchPackageError(f"unsupported recovery package: {type(package).__name__}")

        try:
            envelope = decode(raw)
            body = envelope["body"]
            checksum = envelope["sha256"]
            if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
                raise BatchPackageError("invalid recovery checksum")
            expected = hashlib.sha256(encode(body)).hexdigest()
            if not _constant_time_equal(checksum, expected):
                raise BatchPackageError("recovery package checksum mismatch")
            return cls.from_document(body)
        except BatchPackageError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise BatchPackageError("invalid batch recovery envelope") from exc


def _constant_time_equal(left: str, right: str) -> bool:
    import hmac

    return hmac.compare_digest(left, right)


def _safe_job_filename(job_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_id).strip("._-")[:64] or "job"
    digest = hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:20]
    return f"batch-calibration-{safe}-{digest}.json"


def publish_overwrite(destination: Path, document: bytes) -> None:
    """Atomically replace a fixed latest-state file and fsync its directory."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=destination.parent, prefix=".pending-batch-", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(document)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        temporary = None
        sync_directory(destination.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def resolve_batch_state_path(location: str | Path, job_id: str) -> Path:
    path = Path(location)
    if path.is_file() or path.suffix.lower() in {".json", ".jsonl", ".bin", ".dat"}:
        return path
    return path / _safe_job_filename(job_id)


class BatchSession:
    """Durable single-job batch session.

    The latest accepted state is atomically published as a checksummed package
    at ``state_path``.  Reopening the same location and ``job_id`` restores
    the progress.  The returned confirmation checkpoint is independently
    recoverable even if the directory is unavailable.
    """

    def __init__(
        self,
        location: str | Path | None,
        job_id: Any,
        feature_dimension: Any = None,
        *,
        state_path: str | Path | None = None,
        feature_dim: Any = None,
        width: Any = None,
        **_ignored: Any,
    ):
        if feature_dimension is None:
            feature_dimension = feature_dim if feature_dim is not None else width
        self.location = Path(location) if location is not None else Path.cwd()
        self.job_id = _identity_job_id(job_id)
        if state_path is not None:
            self.path = Path(state_path)
        else:
            self.path = resolve_batch_state_path(self.location, self.job_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        if self.path.exists():
            self.state = BatchAccumulator.from_package(self.path.read_bytes())
            if self.state.job_id != self.job_id:
                raise BatchIdentityMismatch(
                    f"state file belongs to {self.state.job_id!r}, requested {self.job_id!r}"
                )
            if feature_dimension is not None and _identity_width(feature_dimension) != self.state.feature_dimension:
                raise BatchIdentityMismatch(
                    "feature dimension does not match persisted batch job"
                )
            self.feature_dimension = self.state.feature_dimension
        else:
            if feature_dimension is None:
                raise BatchIdentityMismatch(
                    "feature_dimension is required when starting a new batch job"
                )
            self.feature_dimension = _identity_width(feature_dimension)
            self.state = BatchAccumulator(self.job_id, self.feature_dimension)

    @classmethod
    def restore_package(cls, package: Any) -> BatchAccumulator:
        return BatchAccumulator.from_package(package)

    @classmethod
    def open(cls, location: str | Path, job_id: Any, feature_dimension: Any = None) -> "BatchSession":
        return cls(location, job_id, feature_dimension)

    @property
    def next_number(self) -> NextBatchNumber:
        return self.state.next_number

    def get_next_number(self) -> int:
        return self.state.get_next_number()

    def query_next_number(self) -> int:
        return self.state.query_next_number()

    def next_batch_number(self) -> int | None:
        return self.state.next_batch_number()

    next_batch = next_batch_number

    @property
    def next_batch_id(self) -> int | None:
        return self.state.next_batch_id

    @property
    def progress(self) -> BatchProgress:
        return self.state.progress

    @property
    def completed(self) -> bool:
        return self.state.completed

    @property
    def model(self) -> CalibrationModel:
        return self.state.model

    def get_model(self) -> CalibrationModel:
        return self.state.model

    def checkpoint(self) -> BatchRecoveryPackage:
        return self.state.to_package()

    def snapshot(self) -> dict[str, Any]:
        return self.state.snapshot()

    def confirm(self, *args: Any, **kwargs: Any) -> BatchConfirmation:
        with locked(self.path.parent, writer=True):
            # Always re-read under the lock so another process cannot make
            # this writer act on a stale in-memory sequence.
            if self.path.exists():
                state = BatchAccumulator.from_package(self.path.read_bytes())
                if state.job_id != self.job_id:
                    raise BatchIdentityMismatch("persisted job identity changed")
            else:
                state = BatchAccumulator(self.job_id, self.feature_dimension)

            receipt = state.confirm(*args, **kwargs)
            raw = receipt.checkpoint
            publish_overwrite(self.path, bytes(raw))
            self.state = state
            return receipt

    def finalize(self) -> CalibrationModel:
        with locked(self.path.parent, writer=True):
            if self.path.exists():
                state = BatchAccumulator.from_package(self.path.read_bytes())
            else:
                state = BatchAccumulator(self.job_id, self.feature_dimension)
            model = state.finalize()
            package = state.to_package()
            publish_overwrite(self.path, bytes(package))
            self.state = state
            return model

    complete = finalize

    submit = confirm
    add_batch = confirm
    confirm_batch = confirm
    submit_batch = confirm
    record_batch = confirm
    acknowledge = confirm
    ack_batch = confirm


class BatchJournal:
    """A directory containing multiple identity-bound batch jobs."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def session(self, job_id: Any, feature_dimension: Any = None) -> BatchSession:
        return BatchSession(self.directory, job_id, feature_dimension)

    open_job = session
    load = session
    get = session

    def list_jobs(self) -> list[dict[str, Any]]:
        jobs = []
        for path in sorted(self.directory.glob("batch-calibration-*.json")):
            try:
                body = decode(path.read_bytes())["body"]
                jobs.append({
                    "job_id": body.get("job_id"),
                    "feature_dimension": body.get("feature_dimension"),
                    "confirmed_batches": body.get("confirmed_batches"),
                    "next_number": body.get("next_number"),
                    "completed": body.get("completed"),
                    "path": str(path),
                })
            except (OSError, KeyError, TypeError, ValueError):
                continue
        return jobs

    def confirm(
        self,
        job_id: Any,
        number: int,
        rows: Any = None,
        targets: Any = None,
        *,
        feature_dimension: Any = None,
        final: Any = None,
        **kwargs: Any,
    ) -> BatchConfirmation:
        return self.session(job_id, feature_dimension).confirm(
            number, rows, targets, final=final, job_id=job_id,
            feature_dimension=feature_dimension, **kwargs
        )

    def next_number(self, job_id: Any, feature_dimension: Any | None = None) -> int:
        return self.session(job_id, feature_dimension).next_number

    def restore(self, package: Any) -> BatchAccumulator:
        return BatchAccumulator.from_package(package)


# Functional shortcuts for callers that prefer module-level operations.
def create_batch_session(
    directory: str | Path, job_id: Any, feature_dimension: Any
) -> BatchSession:
    return BatchSession(directory, job_id, feature_dimension)


def restore_batch_checkpoint(package: Any) -> BatchAccumulator:
    return BatchAccumulator.from_package(package)


def confirm_batch_job(
    directory: str | Path,
    job_id: Any,
    number: int,
    rows: Any = None,
    targets: Any = None,
    *,
    feature_dimension: Any = None,
    final: Any = False,
    **kwargs: Any,
) -> BatchConfirmation:
    return BatchSession(directory, job_id, feature_dimension).confirm(
        number, rows, targets, final=final, job_id=job_id,
        feature_dimension=feature_dimension, **kwargs
    )


def get_next_batch_number(
    directory: str | Path, job_id: Any, feature_dimension: Any | None = None
) -> int:
    return int(BatchSession(directory, job_id, feature_dimension).next_number)


# Names that may be used by tests or callers expecting a store-style API.
BatchCheckpointStore = BatchJournal
BatchCalibrationStore = BatchJournal
BatchManager = BatchJournal
BatchDeliveryManager = BatchJournal
BatchDeliveryJournal = BatchJournal
CalibrationBatchSession = BatchAccumulator
BatchCalibration = BatchAccumulator
CalibrationBatch = BatchAccumulator
BatchCoordinator = BatchSession
BatchDeliverySession = BatchSession
BatchJob = BatchAccumulator
BatchCalibrationJob = BatchAccumulator
CalibrationJob = BatchSession
BatchReceipt = BatchConfirmation
BatchResult = CalibrationModel
BatchRecovery = BatchRecoveryPackage
BatchCheckpoint = BatchRecoveryPackage
