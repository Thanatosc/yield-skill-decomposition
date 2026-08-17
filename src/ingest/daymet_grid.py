"""Range-addressable Daymet V4 R1 grid access and county aggregation.

The formal path reads one contiguous Iowa/Illinois spatial window in small
time batches, selects only positive-weight cells, and applies a SciPy sparse
county-by-cell matrix.  This avoids both full-granule downloads and one remote
read per county.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from src.features.area_weighted_weather import GridWeight, sha256_file
from src.ingest.credentials import resolve_local_secret
from src.ingest.earthdata import EarthdataS3Credentials, fetch_earthdata_s3_credentials

DAYMET_S3_BUCKET = "ornl-cumulus-prod-protected"
DAYMET_S3_PREFIX = "daymet/Daymet_Daily_V4R1/data"
DAYMET_HTTPS_ORIGIN = "https://data.ornldaac.earthdata.nasa.gov/protected"
DAYMET_OPENDAP_ORIGIN = "https://opendap.earthdata.nasa.gov"
DAYMET_OPENDAP_COLLECTION = "C2532426483-ORNL_CLOUD"
ALLOWED_VARIABLES = {"dayl", "prcp", "srad", "swe", "tmax", "tmin", "vp"}
DAYMET_DAYS_PER_YEAR = 365
DAYMET_X_METERS = np.arange(-4560250.0, 3252750.0 + 1.0, 1000.0)
DAYMET_Y_METERS = np.arange(4984000.0, -3090000.0 - 1.0, -1000.0)


def _daymet_proxy() -> str | None:
    value = os.environ.get("PHASE2_EARTHDATA_PROXY", "").strip()
    return value or None


class DaymetGridError(RuntimeError):
    """Raised when a remote Daymet granule violates the expected grid contract."""


@dataclass(frozen=True)
class DaymetGridCoordinates:
    x: np.ndarray
    y: np.ndarray
    source_uri: str
    validation: dict[str, Any]


@dataclass(frozen=True)
class SparseCountyWeightPlan:
    county_fips: tuple[str, ...]
    min_y: int
    max_y: int
    min_x: int
    max_x: int
    active_flat_indices: np.ndarray
    weight_matrix: Any

    @property
    def height(self) -> int:
        return self.max_y - self.min_y + 1

    @property
    def width(self) -> int:
        return self.max_x - self.min_x + 1


def daymet_s3_uri(variable: str, year: int) -> str:
    if variable not in ALLOWED_VARIABLES:
        raise ValueError(f"unsupported Daymet variable: {variable}")
    if not 1980 <= int(year) <= 2100:
        raise ValueError("Daymet year is outside a plausible range")
    filename = f"daymet_v4_daily_na_{variable}_{int(year)}.nc"
    return f"s3://{DAYMET_S3_BUCKET}/{DAYMET_S3_PREFIX}/{filename}"


def daymet_https_uri(variable: str, year: int) -> str:
    """Return the CMR-advertised protected HTTPS URL for a Daymet granule."""

    s3_uri = daymet_s3_uri(variable, year)
    key = s3_uri.removeprefix(f"s3://{DAYMET_S3_BUCKET}/")
    return f"{DAYMET_HTTPS_ORIGIN}/{key}"


def daymet_opendap_uri(variable: str, year: int) -> str:
    """Return the frozen official OPeNDAP endpoint for one Daymet granule."""

    if variable not in ALLOWED_VARIABLES:
        raise ValueError(f"unsupported Daymet variable: {variable}")
    if not 1980 <= int(year) <= 2100:
        raise ValueError("Daymet year is outside a plausible range")
    filename = f"Daymet_Daily_V4R1.daymet_v4_daily_na_{variable}_{int(year)}.nc"
    return (
        f"{DAYMET_OPENDAP_ORIGIN}/collections/{DAYMET_OPENDAP_COLLECTION}"
        f"/granules/{filename}"
    )


@contextmanager
def _open_opendap_dataset(
    variable: str,
    year: int,
    *,
    timeout: float = 180.0,
) -> Any:
    """Open an official Daymet OPeNDAP dataset with local Bearer auth."""

    try:
        import requests
        from pydap.client import open_url
    except ImportError as exc:
        raise RuntimeError("requests and pydap are required for Daymet OPeNDAP reads") from exc
    token = resolve_local_secret("NASA_EARTHDATA_TOKEN")
    session = requests.Session()
    session.trust_env = False
    proxy = _daymet_proxy()
    if proxy:
        session.proxies.update({"http": proxy, "https": proxy})
    session.headers.update({"Authorization": f"Bearer {token}"})
    uri = daymet_opendap_uri(variable, year)
    try:
        dataset = open_url(
            uri,
            session=session,
            timeout=float(timeout),
            protocol="dap2",
            session_kwargs={"trust_env": False},
            get_kwargs=(
                {"proxies": {"http": proxy, "https": proxy}}
                if proxy
                else {"proxies": {"http": None, "https": None}}
            ),
        )
        yield dataset, {
            "method": "official_opendap_bearer_subsetting",
            "source_uri": uri,
            "fallback_used": False,
            "full_granule_downloaded": False,
        }
    finally:
        session.close()


def _s3_authorization_failure(error: BaseException) -> bool:
    rendered = str(error).lower()
    return isinstance(error, PermissionError) or any(
        marker in rendered for marker in ("forbidden", "accessdenied", "access denied", "403")
    )


@contextmanager
def _open_remote_file(
    uri: str,
    credentials: EarthdataS3Credentials,
    *,
    block_size: int = 8 * 1024 * 1024,
) -> Any:
    """Open an official granule by S3, falling back to Bearer HTTPS ranges."""

    try:
        import s3fs
    except ImportError as exc:
        raise RuntimeError("s3fs is required for Daymet range reads") from exc
    filesystem = s3fs.S3FileSystem(
        **credentials.s3fs_options(),
        default_block_size=block_size,
        default_fill_cache=False,
    )
    remote = None
    transport: dict[str, Any]
    try:
        remote = filesystem.open(
            uri,
            mode="rb",
            block_size=block_size,
            fill_cache=False,
        )
        transport = {
            "method": "earthdata_temporary_s3_credentials",
            "source_uri": uri,
            "fallback_used": False,
        }
    except Exception as exc:
        if not _s3_authorization_failure(exc):
            raise
        try:
            import fsspec
        except ImportError as import_error:
            raise RuntimeError("fsspec is required for Daymet HTTPS range reads") from import_error
        token = resolve_local_secret("NASA_EARTHDATA_TOKEN")
        key = uri.removeprefix(f"s3://{DAYMET_S3_BUCKET}/")
        https_uri = f"{DAYMET_HTTPS_ORIGIN}/{key}"
        proxy = _daymet_proxy()
        http = fsspec.filesystem(
            "https",
            headers={"Authorization": f"Bearer {token}"},
            client_kwargs={"trust_env": False},
            **({"proxy": proxy} if proxy else {}),
        )
        remote = http.open(
            https_uri,
            mode="rb",
            block_size=block_size,
            cache_type="bytes",
        )
        transport = {
            "method": "https_bearer_range_fallback",
            "source_uri": https_uri,
            "fallback_used": True,
            "s3_failure_type": type(exc).__name__,
            "s3_failure": "authorization_denied",
        }
    try:
        yield remote, transport
    finally:
        if remote is not None:
            remote.close()


def _attribute(attrs: Any, name: str, default: Any = None) -> Any:
    value = attrs.get(name, default)
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="strict")
    return value


def _coordinate_scale(units: object, coordinates: np.ndarray, axis: str) -> tuple[float, str]:
    rendered = " ".join(str(units or "").strip().lower().replace("_", " ").split())
    if rendered in {"m", "meter", "meters", "metre", "metres"}:
        return 1.0, "explicit_meters"
    if rendered in {"km", "kilometer", "kilometers", "kilometre", "kilometres"}:
        return 1000.0, "explicit_kilometers"
    spacing = np.diff(coordinates)
    if len(spacing) and np.allclose(np.abs(spacing), 1000.0):
        return 1.0, "inferred_meters"
    if len(spacing) and np.allclose(np.abs(spacing), 1.0):
        return 1000.0, "inferred_kilometers"
    raise DaymetGridError(f"Daymet {axis} coordinate units are missing or unsupported: {units!r}")


def validate_daymet_coordinates(
    x_coordinates: Sequence[float],
    y_coordinates: Sequence[float],
    *,
    x_units: object = None,
    y_units: object = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Normalize official coordinate arrays to meters and verify every grid center."""

    raw_x = np.asarray(x_coordinates, dtype=float)
    raw_y = np.asarray(y_coordinates, dtype=float)
    if raw_x.ndim != 1 or raw_y.ndim != 1 or not np.isfinite(raw_x).all() or not np.isfinite(raw_y).all():
        raise DaymetGridError("Daymet x/y coordinate arrays must be finite and one-dimensional")
    x_scale, x_unit_source = _coordinate_scale(x_units, raw_x, "x")
    y_scale, y_unit_source = _coordinate_scale(y_units, raw_y, "y")
    x = raw_x * x_scale
    y = raw_y * y_scale
    if x.shape != DAYMET_X_METERS.shape or not np.allclose(
        x, DAYMET_X_METERS, atol=1e-6, rtol=0.0
    ):
        raise DaymetGridError("Daymet x coordinates do not match the frozen official grid")
    if y.shape != DAYMET_Y_METERS.shape or not np.allclose(
        y, DAYMET_Y_METERS, atol=1e-6, rtol=0.0
    ):
        raise DaymetGridError("Daymet y coordinates do not match the frozen official grid")
    report = {
        "status": "PASS",
        "coordinate_units_normalized_to": "meters",
        "x_unit_source": x_unit_source,
        "y_unit_source": y_unit_source,
        "x_count": len(x),
        "y_count": len(y),
        "x_start_m": float(x[0]),
        "x_end_m": float(x[-1]),
        "y_start_m": float(y[0]),
        "y_end_m": float(y[-1]),
        "spacing_m": 1000.0,
    }
    return x, y, report


def validate_daymet_time_axis(
    values: Sequence[float],
    *,
    units: object,
    calendar: object,
    year: int,
) -> dict[str, Any]:
    """Verify the official 365-day Daymet calendar, including leap-year handling."""

    time_values = np.asarray(values, dtype=float)
    if time_values.ndim != 1 or len(time_values) != DAYMET_DAYS_PER_YEAR:
        raise DaymetGridError(
            f"Daymet year must contain exactly {DAYMET_DAYS_PER_YEAR} days, got {time_values.shape}"
        )
    if not np.isfinite(time_values).all() or not np.allclose(np.diff(time_values), 1.0):
        raise DaymetGridError("Daymet time coordinates must be finite consecutive daily values")
    rendered_units = str(units or "").strip()
    if not rendered_units:
        raise DaymetGridError("Daymet time coordinate is missing units")
    rendered_calendar = str(calendar or "standard").strip() or "standard"
    try:
        from netCDF4 import num2date
    except ImportError as exc:
        raise RuntimeError("netCDF4 is required to validate the Daymet calendar") from exc
    try:
        decoded = num2date(
            time_values,
            units=rendered_units,
            calendar=rendered_calendar,
            only_use_cftime_datetimes=True,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise DaymetGridError(f"Daymet time coordinate could not be decoded: {exc}") from None
    observed = [(int(item.year), int(item.month), int(item.day)) for item in decoded]
    start = date(int(year), 1, 1)
    expected = [
        (item.year, item.month, item.day)
        for item in (start + timedelta(days=offset) for offset in range(DAYMET_DAYS_PER_YEAR))
    ]
    if observed != expected:
        raise DaymetGridError(
            "Daymet time axis does not follow the frozen calendar "
            "(leap day retained and December 31 omitted in leap years)"
        )
    return {
        "status": "PASS",
        "year": int(year),
        "day_count": len(observed),
        "calendar_attribute": rendered_calendar,
        "units": rendered_units,
        "first_date": "-".join(f"{value:02d}" for value in observed[0]),
        "last_date": "-".join(f"{value:02d}" for value in observed[-1]),
        "leap_day_present": (int(year), 2, 29) in observed,
        "leap_year_december_31_omitted": (int(year), 12, 31) not in observed,
    }


def load_grid_coordinates(
    variable: str,
    year: int,
    credentials: EarthdataS3Credentials,
) -> DaymetGridCoordinates:
    uri = daymet_s3_uri(variable, year)
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("h5py is required for Daymet HDF5 range reads") from exc
    with _open_remote_file(uri, credentials) as (remote, transport), h5py.File(
        remote, mode="r"
    ) as dataset:
        if "x" not in dataset or "y" not in dataset:
            raise DaymetGridError("Daymet granule is missing x/y coordinate arrays")
        x, y, validation = validate_daymet_coordinates(
            dataset["x"][:],
            dataset["y"][:],
            x_units=_attribute(dataset["x"].attrs, "units"),
            y_units=_attribute(dataset["y"].attrs, "units"),
        )
    validation["transport"] = transport
    return DaymetGridCoordinates(
        x=x,
        y=y,
        source_uri=str(transport["source_uri"]),
        validation=validation,
    )


def _variable_dataset(dataset: Any, variable: str) -> Any:
    if variable in dataset:
        return dataset[variable]
    candidates = [key for key in dataset if key.lower() == variable.lower()]
    if len(candidates) == 1:
        return dataset[candidates[0]]
    raise DaymetGridError(f"Daymet granule does not contain variable {variable!r}")


def _variable_attributes(variable: Any) -> Any:
    attrs = getattr(variable, "attrs", None)
    if attrs is not None:
        return attrs
    return getattr(variable, "attributes", {})


def _materialize_remote_slice(value: Any) -> np.ndarray:
    """Convert h5py or PyDAP slice results into a NumPy array."""

    if not isinstance(value, (np.ndarray, np.generic)):
        data = getattr(value, "data", None)
        if data is not None:
            value = data
    return np.asarray(value)


class _RemoteArrayAdapter:
    """Expose consistent NumPy-like slicing for h5py and lazy PyDAP arrays."""

    def __init__(
        self,
        variable: Any,
        *,
        retry_delays: Sequence[float] = (1.0, 3.0),
    ) -> None:
        self.variable = variable
        self.shape = tuple(map(int, variable.shape))
        self.attrs = _variable_attributes(variable)
        self.retry_delays = tuple(float(value) for value in retry_delays)

    def __getitem__(self, key: Any) -> np.ndarray:
        attempts = len(self.retry_delays) + 1
        for attempt in range(1, attempts + 1):
            try:
                return _materialize_remote_slice(self.variable[key])
            except Exception:
                if attempt >= attempts:
                    raise
                time.sleep(max(0.0, self.retry_delays[attempt - 1]))
        raise AssertionError("unreachable remote array retry state")


def build_sparse_county_weight_plan(
    weights_by_county: Mapping[str, Sequence[GridWeight]],
) -> SparseCountyWeightPlan:
    """Compile county weights into one sparse matrix over active window cells."""

    if not weights_by_county:
        raise DaymetGridError("weights_by_county cannot be empty")
    counties = tuple(sorted(str(value).zfill(5) for value in weights_by_county))
    flattened = [item for county in counties for item in weights_by_county[county]]
    if not flattened:
        raise DaymetGridError("county weights contain no positive cells")
    min_y = min(item.y_index for item in flattened)
    max_y = max(item.y_index for item in flattened)
    min_x = min(item.x_index for item in flattened)
    max_x = max(item.x_index for item in flattened)
    width = max_x - min_x + 1
    local_flat = np.asarray(
        [
            (item.y_index - min_y) * width + (item.x_index - min_x)
            for item in flattened
        ],
        dtype=np.int64,
    )
    active = np.unique(local_flat)
    active_column = np.searchsorted(active, local_flat)
    row_index: list[int] = []
    seen: set[tuple[str, int, int]] = set()
    for county_number, county in enumerate(counties):
        for item in weights_by_county[county]:
            identity = (county, item.y_index, item.x_index)
            if identity in seen:
                raise DaymetGridError(f"duplicate county/grid weight: {identity}")
            seen.add(identity)
            row_index.append(county_number)
    try:
        from scipy.sparse import csr_matrix
    except ImportError as exc:
        raise RuntimeError("SciPy is required for sparse Daymet county aggregation") from exc
    matrix = csr_matrix(
        (
            np.asarray([item.normalized_weight for item in flattened], dtype=float),
            (np.asarray(row_index, dtype=np.int32), active_column.astype(np.int32)),
        ),
        shape=(len(counties), len(active)),
    )
    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    if not np.allclose(row_sums, 1.0, atol=1e-10):
        raise DaymetGridError("sparse county weight rows do not sum to one")
    return SparseCountyWeightPlan(
        county_fips=counties,
        min_y=min_y,
        max_y=max_y,
        min_x=min_x,
        max_x=max_x,
        active_flat_indices=active,
        weight_matrix=matrix,
    )


def build_sparse_county_weight_plan_arrays(
    county_fips: Sequence[str],
    x_index: Sequence[int],
    y_index: Sequence[int],
    normalized_weight: Sequence[float],
    *,
    x_center_m: Sequence[float] | None = None,
    y_center_m: Sequence[float] | None = None,
) -> SparseCountyWeightPlan:
    """Compile compact weight arrays without materializing Python row objects."""

    county_values = np.asarray(county_fips).astype("U5")
    x_values = np.asarray(x_index, dtype=np.int64)
    y_values = np.asarray(y_index, dtype=np.int64)
    weight_values = np.asarray(normalized_weight, dtype=float)
    arrays = (county_values, x_values, y_values, weight_values)
    if any(value.ndim != 1 for value in arrays):
        raise DaymetGridError("compact county weight arrays must be one-dimensional")
    count = len(county_values)
    if count < 1 or any(len(value) != count for value in arrays):
        raise DaymetGridError("compact county weight arrays have inconsistent lengths")
    if (
        np.any(np.char.str_len(county_values) != 5)
        or not np.all(np.char.isnumeric(county_values))
    ):
        raise DaymetGridError("compact county weights contain invalid county FIPS")
    if (
        np.any(x_values < 0)
        or np.any(x_values >= len(DAYMET_X_METERS))
        or np.any(y_values < 0)
        or np.any(y_values >= len(DAYMET_Y_METERS))
    ):
        raise DaymetGridError("compact county weight indices lie outside the Daymet grid")
    if not np.isfinite(weight_values).all() or np.any(weight_values <= 0.0):
        raise DaymetGridError("compact county weights must be finite and positive")

    if x_center_m is not None:
        x_centers = np.asarray(x_center_m, dtype=float)
        if x_centers.ndim != 1 or len(x_centers) != count:
            raise DaymetGridError("compact x-center array has an inconsistent shape")
        if not np.isfinite(x_centers).all() or not np.allclose(
            x_centers,
            DAYMET_X_METERS[x_values],
            atol=1e-6,
            rtol=0.0,
        ):
            raise DaymetGridError("compact x centers do not match the frozen Daymet grid")
    if y_center_m is not None:
        y_centers = np.asarray(y_center_m, dtype=float)
        if y_centers.ndim != 1 or len(y_centers) != count:
            raise DaymetGridError("compact y-center array has an inconsistent shape")
        if not np.isfinite(y_centers).all() or not np.allclose(
            y_centers,
            DAYMET_Y_METERS[y_values],
            atol=1e-6,
            rtol=0.0,
        ):
            raise DaymetGridError("compact y centers do not match the frozen Daymet grid")

    counties = tuple(sorted(np.unique(county_values).tolist()))
    county_number = np.searchsorted(np.asarray(counties), county_values)
    grid_number = y_values * len(DAYMET_X_METERS) + x_values
    identities = county_number.astype(np.int64) * (
        len(DAYMET_X_METERS) * len(DAYMET_Y_METERS)
    ) + grid_number
    if len(np.unique(identities)) != count:
        raise DaymetGridError("compact county weights contain duplicate county/grid rows")

    min_y = int(y_values.min())
    max_y = int(y_values.max())
    min_x = int(x_values.min())
    max_x = int(x_values.max())
    width = max_x - min_x + 1
    local_flat = (y_values - min_y) * width + (x_values - min_x)
    active = np.unique(local_flat)
    active_column = np.searchsorted(active, local_flat)
    try:
        from scipy.sparse import csr_matrix
    except ImportError as exc:
        raise RuntimeError("SciPy is required for sparse Daymet county aggregation") from exc
    matrix = csr_matrix(
        (
            weight_values,
            (county_number.astype(np.int32), active_column.astype(np.int32)),
        ),
        shape=(len(counties), len(active)),
    )
    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    if not np.allclose(row_sums, 1.0, atol=1e-10):
        raise DaymetGridError("compact sparse county weight rows do not sum to one")
    return SparseCountyWeightPlan(
        county_fips=counties,
        min_y=min_y,
        max_y=max_y,
        min_x=min_x,
        max_x=max_x,
        active_flat_indices=active.astype(np.int64),
        weight_matrix=matrix,
    )


def _fill_values(variable: Any) -> list[float]:
    output: list[float] = []
    for name in ("_FillValue", "missing_value"):
        value = _attribute(variable.attrs, name)
        if value is None:
            continue
        values = np.asarray(value).ravel()
        output.extend(float(item) for item in values)
    return output


def aggregate_sparse_window(
    values: Any,
    plan: SparseCountyWeightPlan,
    *,
    batch_days: int = 16,
    fill_values: Sequence[float] = (),
    scale_factor: float = 1.0,
    add_offset: float = 0.0,
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Aggregate a time,y,x array with bounded-memory time batches."""

    if batch_days < 1:
        raise ValueError("batch_days must be positive")
    if len(values.shape) != 3:
        raise DaymetGridError(f"Daymet variable must have time,y,x dimensions, got {values.shape}")
    time_count, y_count, x_count = map(int, values.shape)
    if plan.min_y < 0 or plan.min_x < 0 or plan.max_y >= y_count or plan.max_x >= x_count:
        raise DaymetGridError("county weight window lies outside the Daymet granule")
    output = np.empty((time_count, len(plan.county_fips)), dtype=float)
    for start in range(0, time_count, batch_days):
        stop = min(start + batch_days, time_count)
        raw = np.asarray(
            values[
                start:stop,
                plan.min_y : plan.max_y + 1,
                plan.min_x : plan.max_x + 1,
            ],
            dtype=float,
        )
        selected_raw = raw.reshape(stop - start, -1)[:, plan.active_flat_indices]
        invalid = ~np.isfinite(selected_raw)
        for fill in fill_values:
            invalid |= selected_raw == float(fill)
        if invalid.any():
            raise DaymetGridError(
                "positive-weight Daymet cells contain missing, fill, or non-finite values"
            )
        selected = selected_raw * float(scale_factor) + float(add_offset)
        if not np.isfinite(selected).all():
            raise DaymetGridError("decoded positive-weight Daymet values are non-finite")
        output[start:stop] = np.asarray(plan.weight_matrix.dot(selected.T).T)
        if progress is not None:
            progress(stop, time_count)
    return output


def _validate_weight_coordinates(
    weights_by_county: Mapping[str, Sequence[GridWeight]],
    x: np.ndarray,
    y: np.ndarray,
) -> None:
    for county, weights in weights_by_county.items():
        if not weights:
            raise DaymetGridError(f"county {county} has no weights")
        for item in weights:
            if not 0 <= item.x_index < len(x) or not 0 <= item.y_index < len(y):
                raise DaymetGridError(f"county {county} weight index is outside official grid")
            if not np.isclose(item.x_center_m, x[item.x_index], atol=1e-6):
                raise DaymetGridError(f"county {county} x center does not match official grid")
            if not np.isclose(item.y_center_m, y[item.y_index], atol=1e-6):
                raise DaymetGridError(f"county {county} y center does not match official grid")


def _aggregate_open_dataset(
    dataset: Any,
    variable: str,
    year: int,
    weights_by_county: Mapping[str, Sequence[GridWeight]] | SparseCountyWeightPlan,
    *,
    batch_days: int,
    progress: Callable[[int, int], None] | None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Validate and aggregate one already-open h5py or PyDAP dataset."""

    if "x" not in dataset or "y" not in dataset or "time" not in dataset:
        raise DaymetGridError("Daymet granule is missing x, y, or time coordinates")
    x_variable = _RemoteArrayAdapter(dataset["x"])
    y_variable = _RemoteArrayAdapter(dataset["y"])
    time_variable = _RemoteArrayAdapter(dataset["time"])
    x, y, coordinate_report = validate_daymet_coordinates(
        x_variable[:],
        y_variable[:],
        x_units=_attribute(x_variable.attrs, "units"),
        y_units=_attribute(y_variable.attrs, "units"),
    )
    time_report = validate_daymet_time_axis(
        time_variable[:],
        units=_attribute(time_variable.attrs, "units"),
        calendar=_attribute(time_variable.attrs, "calendar", "standard"),
        year=year,
    )
    if isinstance(weights_by_county, SparseCountyWeightPlan):
        plan = weights_by_county
    else:
        _validate_weight_coordinates(weights_by_county, x, y)
        plan = build_sparse_county_weight_plan(weights_by_county)
    values = _RemoteArrayAdapter(_variable_dataset(dataset, variable))
    expected_shape = (DAYMET_DAYS_PER_YEAR, len(y), len(x))
    if values.shape != expected_shape:
        raise DaymetGridError(
            f"Daymet variable {variable} shape {values.shape} does not match {expected_shape}"
        )
    aggregated = aggregate_sparse_window(
        values,
        plan,
        batch_days=batch_days,
        fill_values=_fill_values(values),
        scale_factor=float(_attribute(values.attrs, "scale_factor", 1.0)),
        add_offset=float(_attribute(values.attrs, "add_offset", 0.0)),
        progress=progress,
    )
    output = {
        county: aggregated[:, index]
        for index, county in enumerate(plan.county_fips)
    }
    return output, {
        "county_count": len(output),
        "daily_count": len(next(iter(output.values()))),
        "coordinate_validation": coordinate_report,
        "time_validation": time_report,
        "read_strategy": "contiguous_region_window_time_batches_then_sparse_active_cells",
        "batch_days": int(batch_days),
        "window": {
            "min_y": plan.min_y,
            "max_y": plan.max_y,
            "min_x": plan.min_x,
            "max_x": plan.max_x,
            "height": plan.height,
            "width": plan.width,
            "active_cell_count": len(plan.active_flat_indices),
        },
    }


def aggregate_counties_for_variable_year(
    variable: str,
    year: int,
    credentials: EarthdataS3Credentials | None,
    weights_by_county: Mapping[str, Sequence[GridWeight]] | SparseCountyWeightPlan,
    *,
    batch_days: int = 16,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read one variable-year granule and return county-daily area means."""

    if not weights_by_county:
        raise ValueError("weights_by_county cannot be empty")
    credential_report: dict[str, Any]
    try:
        with _open_opendap_dataset(variable, year) as (dataset, transport):
            output, report = _aggregate_open_dataset(
                dataset,
                variable,
                year,
                weights_by_county,
                batch_days=batch_days,
                progress=progress,
            )
        credential_report = {
            "provider": "NASA Earthdata ORNL DAAC",
            "authentication": "bearer_user_environment",
            "temporary_s3_credentials_requested": False,
            "credential_values_persisted": False,
        }
    except Exception as opendap_error:  # noqa: BLE001 - official range fallback is intentional
        try:
            fallback_credentials = credentials or fetch_earthdata_s3_credentials()
        except Exception as fallback_setup_error:  # noqa: BLE001 - combine redacted failure types
            raise DaymetGridError(
                "official OPeNDAP failed and official range fallback setup also failed: "
                f"opendap={type(opendap_error).__name__}, "
                f"fallback={type(fallback_setup_error).__name__}: {fallback_setup_error}"
            ) from None
        uri = daymet_s3_uri(variable, year)
        try:
            import h5py
        except ImportError as exc:
            raise RuntimeError("h5py is required for Daymet HDF5 range reads") from exc
        with _open_remote_file(uri, fallback_credentials) as (remote, transport), h5py.File(
            remote, mode="r"
        ) as dataset:
            output, report = _aggregate_open_dataset(
                dataset,
                variable,
                year,
                weights_by_county,
                batch_days=batch_days,
                progress=progress,
            )
        transport.update(
            {
                "fallback_from": "official_opendap_bearer_subsetting",
                "opendap_failure_type": type(opendap_error).__name__,
                "full_granule_downloaded": False,
            }
        )
        credential_report = fallback_credentials.public_summary()
        credential_report["temporary_s3_credentials_requested"] = True
    report.update({
        "variable": variable,
        "year": int(year),
        "source_uri": transport["source_uri"],
        "source_transport": transport,
        "earthdata_credentials": credential_report,
        "credential_values_persisted": False,
    })
    return output, report


def load_weight_manifest(path: Path) -> tuple[dict[str, list[GridWeight]], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("weights") if isinstance(payload, Mapping) else None
    if rows is None and isinstance(payload, Mapping) and payload.get("weights_file"):
        weights_path = path.parent / str(payload["weights_file"])
        if not weights_path.exists():
            raise DaymetGridError(f"weight matrix is missing: {weights_path}")
        expected_checksum = str(
            (payload.get("manifest") or {}).get("weights_file_sha256") or ""
        ).upper()
        if expected_checksum and sha256_file(weights_path) != expected_checksum:
            raise DaymetGridError("weight matrix checksum does not match manifest")
        matrix = np.load(weights_path, allow_pickle=False)
        required = {
            "county_fips",
            "x_index",
            "y_index",
            "x_center_m",
            "y_center_m",
            "intersection_area_m2",
            "normalized_weight",
        }
        missing = sorted(required - set(matrix.files))
        if missing:
            raise DaymetGridError(f"weight matrix is missing arrays: {missing}")
        count = len(matrix["county_fips"])
        if any(len(matrix[name]) != count for name in required):
            raise DaymetGridError("weight matrix arrays have inconsistent lengths")
        rows = [
            {name: matrix[name][index].item() for name in required}
            for index in range(count)
        ]
    if not isinstance(rows, list):
        raise DaymetGridError("weight manifest must contain weights or a weights_file")
    output: dict[str, list[GridWeight]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise DaymetGridError("weight manifest row must be an object")
        item = GridWeight(
            county_fips=str(row["county_fips"]).zfill(5),
            x_index=int(row["x_index"]),
            y_index=int(row["y_index"]),
            x_center_m=float(row["x_center_m"]),
            y_center_m=float(row["y_center_m"]),
            intersection_area_m2=float(row["intersection_area_m2"]),
            normalized_weight=float(row["normalized_weight"]),
        )
        output.setdefault(item.county_fips, []).append(item)
    manifest = dict(payload.get("manifest") or {})
    if payload.get("weights_file"):
        manifest["weights_file"] = str(payload["weights_file"])
    return dict(sorted(output.items())), manifest


def load_sparse_weight_plan(
    path: Path,
) -> tuple[SparseCountyWeightPlan, dict[str, Any]]:
    """Load and verify a manifest directly into its reusable sparse plan."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise DaymetGridError("weight manifest must contain an object")
    manifest = dict(payload.get("manifest") or {})
    weights_file = payload.get("weights_file")
    if weights_file:
        weights_path = path.parent / str(weights_file)
        if not weights_path.is_file():
            raise DaymetGridError(f"weight matrix is missing: {weights_path}")
        expected_checksum = str(manifest.get("weights_file_sha256") or "").upper()
        if expected_checksum and sha256_file(weights_path) != expected_checksum:
            raise DaymetGridError("weight matrix checksum does not match manifest")
        required = {
            "county_fips",
            "x_index",
            "y_index",
            "x_center_m",
            "y_center_m",
            "intersection_area_m2",
            "normalized_weight",
        }
        with np.load(weights_path, allow_pickle=False) as matrix:
            missing = sorted(required - set(matrix.files))
            if missing:
                raise DaymetGridError(f"weight matrix is missing arrays: {missing}")
            count = len(matrix["county_fips"])
            if any(len(matrix[name]) != count for name in required):
                raise DaymetGridError("weight matrix arrays have inconsistent lengths")
            intersection = np.asarray(matrix["intersection_area_m2"], dtype=float)
            if not np.isfinite(intersection).all() or np.any(intersection <= 0.0):
                raise DaymetGridError(
                    "weight matrix intersection areas must be finite and positive"
                )
            plan = build_sparse_county_weight_plan_arrays(
                matrix["county_fips"],
                matrix["x_index"],
                matrix["y_index"],
                matrix["normalized_weight"],
                x_center_m=matrix["x_center_m"],
                y_center_m=matrix["y_center_m"],
            )
        manifest["weights_file"] = str(weights_file)
        manifest["weight_row_count_loaded"] = count
        return plan, manifest

    weights, manifest = load_weight_manifest(path)
    return build_sparse_county_weight_plan(weights), manifest
