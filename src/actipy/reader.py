"""
Device file reader and high-level processing pipeline.

This module provides functions to read accelerometer data from various device
formats and apply a full processing pipeline including filtering, calibration,
nonwear detection, and resampling.

Supported Devices
-----------------
- Axivity AX3/AX6 (.cwa files)
- Actigraph (.gt3x files)
- GENEActiv (.bin files)
- Matrix (.bin files)
- Generic time series (.csv and .pkl files with time, x, y, z)

Main Functions
--------------
read_device : Read device file and apply processing pipeline
process : Apply processing pipeline to existing DataFrame

The module uses Java-based parsers for most device types (via subprocess calls),
and a pure Python parser for Matrix devices. All parsers output data in a
consistent pandas DataFrame format with a DateTimeIndex.

Notes
-----
- Files compressed with .gz or .zip are automatically decompressed
- Axivity, ActiGraph, and GENEActiv files can also use .xz or .bz2
- Processing is memory-efficient using chunked operations for large files
- Temporary files are created during parsing and cleaned up automatically
"""

import gzip
import math
import os
import pathlib
import shutil
import struct
import subprocess
import tempfile
import time
import warnings
import zipfile
from datetime import datetime
from io import BufferedIOBase, BufferedReader
from numbers import Number, Real
from typing import (
    IO,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    TypedDict,
    Union,
    cast,
)

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from actipy import matrix_reader
from actipy import processing as P

__all__ = [
    'read_device',
    'process',
    'CalibrateGravityOptions',
    'FlagNonwearOptions',
]

Info = Dict[str, Any]
Frequency = Optional[Union[int, float, bool]]
ResampleFrequency = Optional[Union[Literal['uniform'], int, float, bool]]
SampleRate = Optional[Union[int, float]]
Timestamp = Optional[Union[str, datetime]]
StreamColumns = Dict[str, NDArray[Any]]


class CalibrateGravityOptions(TypedDict, total=False):
    calib_cube: float
    calib_min_samples: int
    window: str
    stdtol: float
    stdtol_min: Optional[float]
    chunksize: int
    return_coeffs: bool


class FlagNonwearOptions(TypedDict, total=False):
    patience: str
    window: str
    stdtol: float


COMPRESSED_EXTENSIONS = (".gz", ".zip", ".xz", ".bz2")

_JAVA_STREAM_MAGIC = b'ACTIPY01'
_JAVA_STREAM_ROWS_PER_CHUNK = 8192
_JAVA_STREAM_SCHEMAS = {
    1: ('time', 'x', 'y', 'z'),
    2: ('time', 'x', 'y', 'z', 'temperature'),
    3: ('time', 'x', 'y', 'z', 'temperature', 'light'),
    6: (
        'time', 'x', 'y', 'z', 'gyro_x', 'gyro_y', 'gyro_z',
        'temperature', 'light',
    ),
}


def _validate_resample_frequency(resample_hz: object) -> None:
    if resample_hz is None or isinstance(resample_hz, bool):
        return
    if isinstance(resample_hz, str):
        if resample_hz == 'uniform':
            return
        raise ValueError(
            "resample_hz must be 'uniform', True, a positive finite number, "
            "None, or False."
        )
    if (
        not isinstance(resample_hz, Real)
        or not math.isfinite(resample_hz)
        or resample_hz <= 0
    ):
        raise ValueError(
            "resample_hz must be 'uniform', True, a positive finite number, "
            "None, or False."
        )


def read_device(input_file: str,
                lowpass_hz: Frequency = 20,
                calibrate_gravity: bool = True,
                detect_nonwear: bool = True,
                resample_hz: ResampleFrequency = 'uniform',
                start_time: Timestamp = None,
                end_time: Timestamp = None,
                skipdays: int = 0,
                cutdays: int = 0,
                start_first_complete_minute: bool = False,
                calibrate_gravity_kwargs: Optional[CalibrateGravityOptions] = None,
                flag_nonwear_kwargs: Optional[FlagNonwearOptions] = None,
                verbose: bool = True,
                *,
                sample_rate: SampleRate = None,
                csv_txyz: str = 'time,x,y,z',
                allow_pickle: bool = False,
                time_unit: Optional[str] = None,
                sort_timestamps: bool = False) -> Tuple[pd.DataFrame, Info]:
    """
    Read and process accelerometer device file.

    This is the main entry point for reading device files. It performs the full
    processing pipeline: file parsing, quality control, lowpass filtering,
    gravity calibration, nonwear detection, and resampling.

    :param input_file: Path to accelerometer file (.cwa, .gt3x, .bin), or a
        generic time series file (.csv, .pkl) with time, x, y, z data.
        Compressed files (.gz, .zip) are automatically decompressed. Axivity,
        ActiGraph, GENEActiv, CSV, and pickle files also support .xz and .bz2.
        CSV and pickle files also support legacy .lzma compression.
    :type input_file: str
    :param lowpass_hz: Cutoff frequency (Hz) for Butterworth lowpass filter.
        Defaults to 20 Hz. Pass None or False to disable filtering.
    :type lowpass_hz: int or False, optional
    :param calibrate_gravity: Whether to perform gravity calibration using the
        method of van Hees et al. 2014. Defaults to True.
    :type calibrate_gravity: bool, optional
    :param detect_nonwear: Whether to detect and flag non-wear periods (long
        stationary periods). Defaults to True.
    :type detect_nonwear: bool, optional
    :param resample_hz: Target frequency (Hz) to resample the signal. If
        "uniform", uses the device's sample rate to fix sampling errors. Pass
        None or False to disable. Defaults to "uniform".
    :type resample_hz: "uniform" or int or float or bool, optional
    :param start_time: Start time to read data (ISO format: "YYYY-MM-DD HH:MM:SS").
        Pass None to read from the beginning. Defaults to None.
    :type start_time: str or datetime, optional
    :param end_time: End time to read data (ISO format: "YYYY-MM-DD HH:MM:SS").
        Pass None to read until the end. Defaults to None.
    :type end_time: str or datetime, optional
    :param skipdays: Number of days to skip from the beginning. Defaults to 0.
    :type skipdays: int, optional
    :param cutdays: Number of days to cut from the end. Defaults to 0.
    :type cutdays: int, optional
    :param start_first_complete_minute: Whether to start data from the first
        complete minute (with 1 second tolerance). Useful for aligning data to
        minute boundaries. Defaults to False.
    :type start_first_complete_minute: bool, optional
    :param calibrate_gravity_kwargs: Additional keyword arguments for the
        calibrate_gravity function (e.g., {'stdtol_min': 0.01}). Defaults to None.
    :type calibrate_gravity_kwargs: dict, optional
    :param flag_nonwear_kwargs: Additional keyword arguments for the flag_nonwear
        function (e.g., {'patience': '60m'}). Defaults to None.
    :type flag_nonwear_kwargs: dict, optional
    :param verbose: Print progress messages. Defaults to True.
    :type verbose: bool, optional
    :param sample_rate: Positive finite sample rate (Hz) of a CSV or pickle
        input. None or 0 infers the rate from the most common timestamp
        difference, rounding rates of at least 1 Hz to the nearest integer.
        Ignored for device files. Defaults to None.
    :type sample_rate: int or float, optional
    :param csv_txyz: Comma-separated names of the CSV time, x, y and z
        columns, in that order. They are renamed to time, x, y, z. Columns
        named temperature and light are also kept if present. Ignored for
        other file types. Defaults to 'time,x,y,z'.
    :type csv_txyz: str, optional
    :param allow_pickle: Allow reading pickle files. Set to True only for files
        from trusted sources, since unpickling can execute arbitrary code.
        Defaults to False.
    :type allow_pickle: bool, optional
    :param time_unit: Unit of numeric (epoch) timestamps in a CSV or pickle
        input: 's', 'ms', 'us' or 'ns'. Numeric timestamps are rejected when
        None, so that e.g. milliseconds are never read as nanoseconds.
        Defaults to None.
    :type time_unit: str, optional
    :param sort_timestamps: Sort out-of-order CSV or pickle rows by time.
        Defaults to False, which rejects backward timestamps. Enable sorting
        only for shuffled rows with unambiguous timestamps. Convert local
        timestamps that repeat during a clock change to UTC before reading.
    :type sort_timestamps: bool, optional
    :return: A tuple (data, info) where:

        - **data** (pandas.DataFrame): Processed acceleration time-series with
          DateTimeIndex and columns for x, y, z acceleration (in g), plus
          optional temperature and light data depending on device type.
        - **info** (dict): Processing metadata including device information,
          quality metrics, calibration results, and processing parameters.
          See GLOSSARY.md for complete field descriptions.
    :rtype: tuple(pandas.DataFrame, dict)

    Examples
    --------
    Basic usage with default processing:

    >>> import actipy
    >>> data, info = actipy.read_device("sample.cwa.gz")
    >>> print(data.head())
                                 x         y         z  temperature    light
    time
    2014-05-07 13:29:50.430 -0.514     0.070     1.672        20.0    78.42
    2014-05-07 13:29:50.440 -0.234    -0.587     0.082        20.0    78.42
    ...

    With custom processing options:

    >>> data, info = actipy.read_device(
    ...     "sample.cwa.gz",
    ...     lowpass_hz=20,
    ...     calibrate_gravity=True,
    ...     detect_nonwear=True,
    ...     resample_hz=50
    ... )

    Time filtering and alignment:

    >>> data, info = actipy.read_device(
    ...     "sample.cwa.gz",
    ...     start_time="2014-05-07 18:00:00",
    ...     end_time="2014-05-09 18:00:00",
    ...     skipdays=1,
    ...     cutdays=2,
    ...     start_first_complete_minute=True
    ... )

    Custom calibration parameters:

    >>> data, info = actipy.read_device(
    ...     "sample.cwa.gz",
    ...     calibrate_gravity=True,
    ...     calibrate_gravity_kwargs={'stdtol_min': 0.01, 'calib_cube': 0.5}
    ... )

    See Also
    --------
    process : Apply processing pipeline to existing DataFrame
    actipy.processing : Individual processing functions for fine-grained control

    Notes
    -----
    - Supported formats: Axivity (.cwa), Actigraph (.gt3x), GENEActiv (.bin),
      Matrix (.bin), and generic CSV (.csv) or pandas pickle (.pkl) files
    - CSV files must have a header row; pickle files must hold a DataFrame
      with a DateTimeIndex (or a 'time' column) and columns x, y, z
    - Pickle files require allow_pickle=True
    - Processing is memory-efficient using chunked operations for large files
    - The info dict is progressively updated as each processing step completes
    - Non-wear periods are set to NaN if detect_nonwear=True
    """

    _validate_resample_frequency(resample_hz)
    timer = Timer(verbose)

    if _tabular_file_type(input_file) is not None:
        data, info = _read_tabular(
            input_file, sample_rate, csv_txyz, verbose,
            allow_pickle=allow_pickle, time_unit=time_unit,
            sort_timestamps=sort_timestamps,
        )
    else:
        data, info = _read_device(input_file, verbose)
    sample_rate = cast(float, info['SampleRate'])
    read_errors = cast(int, info['ReadErrors'])

    if start_time is not None:
        data = data.loc[cast(Any, start_time):]
    if end_time is not None:
        data = data.loc[:cast(Any, end_time)]

    if skipdays > 0:
        data = data.loc[data.index[0] + pd.Timedelta(days=skipdays):]
    if cutdays > 0:
        data = data.loc[:data.index[-1] - pd.Timedelta(days=cutdays)]

    if any((start_time is not None, end_time is not None, skipdays, cutdays)):
        data = data.copy(deep=True)
        data.index = data.index.copy(deep=True)

    # NOTE: Using process() increases data ref count by 1, which increases
    # memory. So instead we just do everything here.

    timer.start("Quality control...")
    data, info_qc = P.quality_control(data, sample_rate)
    info_qc['ReadErrors'] = (
        cast(int, info_qc['ReadErrors']) + read_errors
    )
    info.update(info_qc)
    timer.stop()

    if len(data) == 0:
        print("File is empty. No data to process.")
        return data, info

    if lowpass_hz not in (None, False):
        timer.start("Lowpass filter...")
        data, info_lowpass = P.lowpass(
            data,
            sample_rate,
            cast(float, lowpass_hz),
            _inplace=True,
        )
        info.update(info_lowpass)
        timer.stop()

    if calibrate_gravity:
        timer.start("Gravity calibration...")
        calib_kwargs: CalibrateGravityOptions = calibrate_gravity_kwargs or {}
        data, info_calib = P.calibrate_gravity(data, _inplace=True, **calib_kwargs)
        info.update(info_calib)
        timer.stop()

    if detect_nonwear:
        timer.start("Nonwear detection...")
        nonwear_kwargs: FlagNonwearOptions = flag_nonwear_kwargs or {}
        data, info_nonwear = P.flag_nonwear(data, _inplace=True, **nonwear_kwargs)
        info.update(info_nonwear)
        timer.stop()

    if resample_hz is not None and resample_hz is not False:
        timer.start("Resampling...")
        if resample_hz == 'uniform' or resample_hz is True:
            data, info_resample = P.resample(data, sample_rate, start_first_complete_minute=start_first_complete_minute)
        else:
            data, info_resample = P.resample(data, cast(float, resample_hz), start_first_complete_minute=start_first_complete_minute)
        info.update(info_resample)
        timer.stop()

    return data, info


def process(data: pd.DataFrame, sample_rate: float,
            lowpass_hz: Frequency = 20,
            calibrate_gravity: bool = True,
            detect_nonwear: bool = True,
            resample_hz: ResampleFrequency = 'uniform',
            start_first_complete_minute: bool = False,
            calibrate_gravity_kwargs: Optional[CalibrateGravityOptions] = None,
            flag_nonwear_kwargs: Optional[FlagNonwearOptions] = None,
            verbose: bool = True) -> Tuple[pd.DataFrame, Info]:
    """
    Apply processing pipeline to acceleration time-series DataFrame.

    This function applies the same processing steps as read_device() but to an
    existing pandas DataFrame. Useful for processing custom CSV files or data
    from sources not directly supported by read_device().

    :param data: A pandas.DataFrame of acceleration time-series. Must contain
        at least columns 'x', 'y', 'z' (acceleration in g) and the index must
        be a DateTimeIndex.
    :type data: pandas.DataFrame
    :param sample_rate: The data's sample rate in Hz.
    :type sample_rate: int or float
    :param lowpass_hz: Cutoff frequency (Hz) for Butterworth lowpass filter.
        Defaults to 20 Hz. Pass None or False to disable filtering.
    :type lowpass_hz: int or False, optional
    :param calibrate_gravity: Whether to perform gravity calibration using the
        method of van Hees et al. 2014. Defaults to True.
    :type calibrate_gravity: bool, optional
    :param detect_nonwear: Whether to detect and flag non-wear periods (long
        stationary periods). Defaults to True.
    :type detect_nonwear: bool, optional
    :param resample_hz: Target frequency (Hz) to resample the signal. If
        "uniform", uses the provided sample_rate to fix sampling errors. Pass
        None or False to disable. Defaults to "uniform".
    :type resample_hz: "uniform" or int or float or bool, optional
    :param start_first_complete_minute: Whether to start data from the first
        complete minute (with 1 second tolerance). Useful for aligning data to
        minute boundaries. Defaults to False.
    :type start_first_complete_minute: bool, optional
    :param calibrate_gravity_kwargs: Additional keyword arguments for the
        calibrate_gravity function (e.g., {'stdtol_min': 0.01}). Defaults to None.
    :type calibrate_gravity_kwargs: dict, optional
    :param flag_nonwear_kwargs: Additional keyword arguments for the flag_nonwear
        function (e.g., {'patience': '60m'}). Defaults to None.
    :type flag_nonwear_kwargs: dict, optional
    :param verbose: Print progress messages. Defaults to True.
    :type verbose: bool, optional
    :return: A tuple (data, info) where:

        - **data** (pandas.DataFrame): Processed acceleration time-series
        - **info** (dict): Processing metadata. See GLOSSARY.md for field descriptions.
    :rtype: tuple(pandas.DataFrame, dict)

    Examples
    --------
    Process a CSV file:

    >>> import pandas as pd
    >>> import actipy
    >>> data = pd.read_csv("custom_data.csv", parse_dates=['time'], index_col='time')
    >>> data, info = actipy.process(data, sample_rate=100)

    Apply specific processing steps:

    >>> data, info = actipy.process(
    ...     data,
    ...     sample_rate=100,
    ...     lowpass_hz=20,
    ...     calibrate_gravity=True,
    ...     detect_nonwear=False,
    ...     resample_hz=50
    ... )

    See Also
    --------
    read_device : Read and process device file in one step
    actipy.processing : Individual processing functions for more control

    Notes
    -----
    - Input data must have DateTimeIndex and columns 'x', 'y', 'z'
    - Optional columns 'temperature', 'light' are preserved if present
    - Processing is memory-efficient using chunked operations
    """

    _validate_resample_frequency(resample_hz)
    timer = Timer(verbose)

    info: Info = {}

    if lowpass_hz not in (None, False):
        timer.start("Lowpass filter...")
        data, info_lowpass = P.lowpass(data, sample_rate, cast(float, lowpass_hz))
        info.update(info_lowpass)
        timer.stop()

    if calibrate_gravity:
        timer.start("Gravity calibration...")
        calib_kwargs: CalibrateGravityOptions = (
            calibrate_gravity_kwargs or {}
        )
        data, info_calib = P.calibrate_gravity(data, **calib_kwargs)
        info.update(info_calib)
        timer.stop()

    if detect_nonwear:
        timer.start("Nonwear detection...")
        nonwear_kwargs: FlagNonwearOptions = flag_nonwear_kwargs or {}
        data, info_nonwear = P.flag_nonwear(data, **nonwear_kwargs)
        info.update(info_nonwear)
        timer.stop()

    if resample_hz is not None and resample_hz is not False:
        timer.start("Resampling...")
        if resample_hz == 'uniform' or resample_hz is True:
            data, info_resample = P.resample(data, sample_rate, start_first_complete_minute=start_first_complete_minute)
        else:
            data, info_resample = P.resample(data, cast(float, resample_hz), start_first_complete_minute=start_first_complete_minute)
        info.update(info_resample)
        timer.stop()

    return data, info


def _read_device(input_file: str, verbose: bool = True) -> Tuple[pd.DataFrame, Info]:
    """Read a device file with the Java parser and return data and metadata."""

    # Use a separate reader if the file is from a Matrix device
    if matrix_reader.is_matrix_bin_file(input_file):
        return _read_device_matrix(input_file, verbose)

    try:

        timer = Timer(verbose)

        tmpdir = tempfile.mkdtemp()

        info: Info = {}
        info['Filename'] = input_file
        info['Filesize(MB)'] = round(os.path.getsize(input_file) / (1024 * 1024), 1)

        if input_file.lower().endswith(COMPRESSED_EXTENSIONS):
            timer.start("Decompressing...")
            input_file = decompr(input_file, target_dir=tmpdir)
            timer.stop()

        info_device = get_device_info(input_file)
        info.update(info_device)

        timer.start("Reading file...")
        streamed_data, info_java = _java_read_device_stream(
            input_file, tmpdir, verbose
        )
        info.update(info_java)
        timer.stop()

        timer.start("Converting to dataframe...")
        # Each streamed field already owns a contiguous in-memory array, so
        # pandas can use it directly without another full data copy.
        data = pd.DataFrame(streamed_data, copy=False)
        data.set_index('time', inplace=True)
        timer.stop()

        return data, info

    finally:

        try:
            shutil.rmtree(tmpdir)
        except OSError as e:
            print(f"Error: {e.filename} - {e.strerror}.")


_TIME_UNITS = ('s', 'ms', 'us', 'ns')
_TABULAR_OPTIONAL_COLUMNS = ('temperature', 'light')


def _tabular_file_type(input_file: str) -> Optional[str]:
    """Return '.csv' or '.pkl' for (possibly compressed) tabular files."""

    p = pathlib.Path(input_file)
    ftype = p.suffix.lower()
    if ftype in (".gz", ".xz", ".lzma", ".bz2", ".zip"):
        ftype = pathlib.Path(p.stem).suffix.lower()
    return ftype if ftype in (".csv", ".pkl") else None


def _validate_tabular_sample_rate(sample_rate: object) -> None:
    if sample_rate is None:
        return
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, Real)
        or not math.isfinite(sample_rate)
        or sample_rate < 0
    ):
        raise ValueError("sample_rate must be None, 0, or a positive finite number.")


def _read_tabular(
    input_file: str,
    sample_rate: SampleRate = None,
    csv_txyz: str = 'time,x,y,z',
    verbose: bool = True,
    *,
    allow_pickle: bool = False,
    time_unit: Optional[str] = None,
    sort_timestamps: bool = False,
) -> Tuple[pd.DataFrame, Info]:
    """Read a CSV or pickle time series and return data and metadata."""

    _validate_tabular_sample_rate(sample_rate)
    if time_unit is not None and time_unit not in _TIME_UNITS:
        raise ValueError(
            f"time_unit must be None or one of {_TIME_UNITS}, got: {time_unit!r}"
        )
    timer = Timer(verbose)
    ftype = _tabular_file_type(input_file)
    # Pandas does not infer .lzma. Its xz reader detects both LZMA containers.
    compression: Literal["xz", "infer"] = (
        "xz" if pathlib.Path(input_file).suffix.lower() == ".lzma" else "infer"
    )

    info: Info = {}
    info['Filename'] = input_file
    info['Filesize(MB)'] = round(os.path.getsize(input_file) / (1024 * 1024), 1)
    info['Device'] = f'unknown ({ftype})'
    info['DeviceID'] = f'unknown ({ftype})'

    timer.start("Reading file...")
    if ftype == ".csv":
        data = _read_csv(input_file, csv_txyz, compression, time_unit)
    elif ftype == ".pkl":
        if allow_pickle is not True:
            raise ValueError(
                "Pickle input requires allow_pickle=True. "
                "Only enable it for files from trusted sources."
            )
        data = pd.read_pickle(input_file, compression=compression)
        if not isinstance(data, pd.DataFrame):
            raise ValueError(
                f"Pickle file must contain a pandas DataFrame, got {type(data).__name__}"
            )
        if not isinstance(data.index, pd.DatetimeIndex) and 'time' in data.columns:
            data = data.set_index('time')
            data.index = _parse_tabular_time(data.index, time_unit)
        missing = [c for c in ('x', 'y', 'z') if c not in data.columns]
        if missing:
            raise ValueError(f"Pickle DataFrame is missing columns: {missing}")
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError(
                "Pickle DataFrame must have a DateTimeIndex or a 'time' column"
            )
    else:
        raise ValueError(f"Unknown tabular file extension: {input_file}")
    data.index.name = 'time'
    data = _order_tabular_time(data, sort_timestamps)
    timer.stop()

    if sample_rate is None or sample_rate == 0:
        sample_rate = _infer_tabular_sample_rate(cast(pd.DatetimeIndex, data.index))

    info['ReadOK'] = 1
    info['ReadErrors'] = 0
    info['SampleRate'] = float(sample_rate)

    return data, info


def _read_csv(
    input_file: str,
    csv_txyz: str,
    compression: Literal["xz", "infer"],
    time_unit: Optional[str],
) -> pd.DataFrame:
    """Read x, y, z (plus temperature and light if present) from a CSV file."""

    cols = [c.strip() for c in csv_txyz.split(',')]
    if len(cols) != 4 or len(set(cols)) != 4:
        raise ValueError(
            f"csv_txyz must be 4 distinct comma-separated column names, got: '{csv_txyz}'"
        )
    tcol, xcol, ycol, zcol = cols
    optional = [c for c in _TABULAR_OPTIONAL_COLUMNS if c not in cols]
    wanted = set(cols) | set(_TABULAR_OPTIONAL_COLUMNS)
    data = pd.read_csv(
        input_file,
        usecols=lambda c: c in wanted,
        dtype=dict.fromkeys((xcol, ycol, zcol), 'f4'),
        compression=compression,
    )
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise ValueError(f"CSV file is missing columns: {missing}")
    optional = [c for c in optional if c in data.columns]
    for column in optional:
        values = data[column]
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            data[column] = values.astype('f4', copy=False)
            continue
        # CSV inference can yield booleans, including inside a mixed object
        # column. Parse their text so True and False become missing readings.
        numeric = pd.to_numeric(values.astype('string'), errors='coerce')
        if (values.notna() & numeric.isna()).any():
            warnings.warn(
                f"CSV column '{column}' contains nonnumeric readings treated as missing.",
                stacklevel=4,
            )
        data[column] = numeric.astype('f4', copy=False)
    data[tcol] = _parse_tabular_time(data[tcol], time_unit)
    data = data.set_index(tcol)
    data = data.rename(columns={xcol: 'x', ycol: 'y', zcol: 'z'})
    data = data[['x', 'y', 'z', *optional]]
    return data


def _parse_tabular_time(values: Any, time_unit: Optional[str]) -> pd.DatetimeIndex:
    """Convert timestamps to datetimes, requiring a unit for numeric values."""

    if isinstance(values.dtype, pd.CategoricalDtype):
        values = values.astype(object)
    kind = pd.api.types.infer_dtype(values, skipna=True)
    if kind in ('integer', 'floating', 'mixed-integer-float'):
        if time_unit is None:
            raise ValueError(
                "Timestamps are numeric; pass time_unit ('s', 'ms', 'us' or 'ns') "
                "to say what unit they count since 1970-01-01."
            )
        return pd.DatetimeIndex(pd.to_datetime(values, unit=time_unit))
    if kind in ('mixed', 'mixed-integer') and any(isinstance(value, Number) for value in values):
        raise ValueError("Timestamps mix numeric and nonnumeric values.")
    return pd.DatetimeIndex(pd.to_datetime(values))


def _order_tabular_time(data: pd.DataFrame, sort_timestamps: bool) -> pd.DataFrame:
    """Validate timestamps and sort only when the caller opts in."""

    if not isinstance(sort_timestamps, bool):
        raise ValueError("sort_timestamps must be True or False.")
    if data.index.is_monotonic_increasing:
        return data
    if data.index.hasnans:
        raise ValueError("Timestamps contain missing values.")
    if not sort_timestamps:
        raise ValueError(
            "Timestamps are out of order. Convert repeated local times to UTC, "
            "or pass sort_timestamps=True for shuffled rows with unambiguous timestamps."
        )
    warnings.warn("Sorting out-of-order timestamps.", stacklevel=4)
    return data.sort_index(kind='stable')


def _infer_tabular_sample_rate(t: pd.DatetimeIndex) -> float:
    """Infer the sample rate from the most common timestamp difference."""

    # Diff the datetime64 values directly so the result keeps the index's
    # resolution (ns, us, ...) instead of assuming nanosecond integers.
    tdiff = np.diff(t.to_numpy())
    tdiff = tdiff[tdiff > np.timedelta64(0)]
    if len(tdiff) == 0:
        raise ValueError(
            "Cannot infer sample rate from fewer than two distinct timestamps; "
            "pass sample_rate explicitly."
        )
    values, counts = np.unique(tdiff, return_counts=True)
    freq = pd.Timedelta(values[np.argmax(counts)])
    rate = cast(float, pd.Timedelta('1s') / freq)
    return round(rate, 0) if rate >= 1 else rate


def _read_device_matrix(input_file: str, verbose: bool = True) -> Tuple[pd.DataFrame, Info]:
    """Read a Matrix device file and return data and metadata."""
    try:

        timer = Timer(verbose)

        tmpdir = tempfile.mkdtemp()

        info: Info = {}
        info['Filename'] = input_file
        info['Filesize(MB)'] = round(os.path.getsize(input_file) / (1024 * 1024), 1)
        info['Device'] = 'Matrix'
        info['DeviceID'] = 'Matrix'

        if input_file.lower().endswith((".gz", ".zip")):
            timer.start("Decompressing...")
            input_file = decompr(input_file, target_dir=tmpdir)
            timer.stop()

        output_file = os.path.join(tmpdir, "data.csv")

        print("Reading file...")
        matrix_reader.bin2csv(input_file, output_file)
        print("Done!")

        timer.start("Converting to dataframe...")
        data = pd.read_csv(
            output_file,
            index_col='time',
            dtype={
                'x': 'f4', 'y': 'f4', 'z': 'f4',
                'gyro_x': 'f4', 'gyro_y': 'f4', 'gyro_z': 'f4',
                'body_surface_temperature': 'f4', 'ambient_temperature': 'f4',
                'heart_rate_raw': 'f4', 'heart_rate': 'f4'
            },
        )
        data.index = pd.to_datetime(data.index, unit='ms')
        # TODO:
        info['ReadOK'] = 1
        info['ReadErrors'] = 0
        info['SampleRate'] = infer_sample_rate(data.index)
        timer.stop()

        return data, info

    finally:

        try:
            shutil.rmtree(tmpdir)
        except OSError as e:
            print(f"Error: {e.filename} - {e.strerror}.")



def java_read_device(input_file: str, output_dir: str, verbose: bool = True) -> Info:
    """Call the Java reader for a supported device file."""

    java_reader = _java_reader_class(input_file)

    command: List[str] = [
        "java",
        "-XX:ParallelGCThreads=1",
        "-cp", str(pathlib.Path(__file__).parent),
        java_reader,
        "-i", input_file,
        "-o", output_dir
    ]
    if verbose:
        command.append("-v")
    subprocess.run(command, check=True)

    return _read_java_info(output_dir)


def _java_reader_class(input_file: str) -> str:
    """Select the Java parser class for a supported device file."""

    if input_file.lower().endswith('.cwa'):
        return 'AxivityReader'

    if input_file.lower().endswith('.gt3x'):
        return 'ActigraphReader'

    if input_file.lower().endswith('.bin'):
        return 'GENEActivReader'

    raise ValueError(f"Unknown file extension: {input_file}")


def _java_read_device_stream(
    input_file: str,
    output_dir: str,
    verbose: bool = True,
) -> Tuple[StreamColumns, Info]:
    """Read device columns directly from a Java parser binary stream."""

    command: List[str] = [
        "java",
        "-XX:ParallelGCThreads=1",
        "-cp", str(pathlib.Path(__file__).parent),
        _java_reader_class(input_file),
        "-i", input_file,
        "-o", output_dir,
        "--stream",
    ]
    if verbose:
        command.append("-v")

    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    if process.stdout is None:  # pragma: no cover - guaranteed by PIPE
        process.kill()
        process.wait()
        raise RuntimeError("Could not open the Java parser output stream")

    try:
        arrays = _read_java_stream_arrays(
            cast(BufferedReader, process.stdout)
        )
    except EOFError as error:
        process.stdout.close()
        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(
                return_code, command
            ) from error
        raise
    except BaseException:
        process.stdout.close()
        if process.poll() is None:
            process.kill()
        process.wait()
        raise
    else:
        process.stdout.close()
        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, command)

    return arrays, _read_java_info(output_dir)


def _read_java_stream_arrays(stream: BufferedReader) -> StreamColumns:
    """Decode the chunk framing around streamed device columns."""

    magic = _read_exact(stream, len(_JAVA_STREAM_MAGIC))
    if magic != _JAVA_STREAM_MAGIC:
        raise ValueError("Invalid Java parser stream header")
    schema_code = _read_exact(stream, 1)[0]
    try:
        fields = _JAVA_STREAM_SCHEMAS[schema_code]
    except KeyError as error:
        raise ValueError(
            f"Unsupported Java parser stream schema: {schema_code}"
        ) from error

    dtypes = {
        field: np.dtype('datetime64[ns]' if field == 'time' else 'f4')
        for field in fields
    }
    arrays = {
        field: np.empty(0, dtype=dtypes[field]) for field in fields
    }
    max_rows = np.iinfo(np.intp).max // sum(
        dtype.itemsize for dtype in dtypes.values()
    )

    rows = 0
    capacity = 0
    while True:
        chunk_rows = struct.unpack('<I', _read_exact(stream, 4))[0]
        if chunk_rows == 0:
            break
        if chunk_rows > _JAVA_STREAM_ROWS_PER_CHUNK:
            raise ValueError(
                f"Invalid Java parser stream chunk size: {chunk_rows}"
            )
        if chunk_rows > max_rows - rows:
            raise ValueError("Java parser stream is too large")
        chunk_end = rows + chunk_rows
        if chunk_end > capacity:
            capacity = min(
                max_rows,
                max(
                    chunk_end,
                    _JAVA_STREAM_ROWS_PER_CHUNK
                    if capacity == 0 else capacity * 2,
                ),
            )
            for values in arrays.values():
                values.resize(capacity, refcheck=False)
        for field in fields:
            _read_array_slice(stream, arrays[field], rows, chunk_end)
        rows = chunk_end

    for values in arrays.values():
        values.resize(rows, refcheck=False)
    return arrays


def _read_exact(stream: BufferedReader, size: int) -> bytes:
    """Read exactly ``size`` bytes or fail on a truncated parser stream."""

    chunks = bytearray(size)
    view = memoryview(chunks)
    offset = 0
    while offset < size:
        count = stream.readinto(view[offset:])
        if not count:
            raise EOFError("Java parser stream ended unexpectedly")
        offset += count
    return bytes(chunks)


def _read_array_slice(
    stream: BufferedReader,
    target: NDArray[Any],
    start: int,
    end: int,
) -> None:
    """Fill a contiguous slice of a one-dimensional NumPy array."""

    byte_view = memoryview(cast(Any, target.view(np.uint8)))
    item_size = target.dtype.itemsize
    view = byte_view[start * item_size:end * item_size]
    offset = 0
    while offset < len(view):
        count = stream.readinto(view[offset:])
        if not count:
            raise EOFError("Java parser stream ended unexpectedly")
        offset += count


def _read_java_info(output_dir: str) -> Info:
    """Load and type the metadata emitted by a Java device reader."""

    # Each line is a key:value pair.
    with open(os.path.join(output_dir, "info.txt"), 'r') as f:
        info: Info = dict(line.split(':') for line in f.read().splitlines())

    info['ReadOK'] = int(info['ReadOK'])
    info['ReadErrors'] = int(info['ReadErrors'])
    info['SampleRate'] = float(info['SampleRate'])

    return info


_STREAM_EXTENSIONS = (".gz", ".xz", ".bz2")


def _open_compressed_stream(input_file: str, ext: str) -> BufferedIOBase:
    """Open a single-stream compressed file for binary reading."""

    if ext == ".gz":
        return gzip.open(input_file, 'rb')
    if ext == ".xz":
        import lzma

        return lzma.open(input_file, 'rb')
    if ext == ".bz2":
        import bz2

        return bz2.open(input_file, 'rb')
    raise ValueError(f"Unsupported stream compression: {ext}")


def decompr(input_file: str, target_dir: str) -> str:
    """Decompress a supported archive into ``target_dir``."""

    # The Java readers accept decompressed .gz, .zip, .xz and .bz2 inputs.
    filename = os.path.basename(input_file)
    uncompr_filename = os.path.splitext(filename)[0]
    newfile = os.path.join(target_dir, uncompr_filename)

    ext = os.path.splitext(input_file)[1].lower()

    if ext in _STREAM_EXTENSIONS:
        with _open_compressed_stream(input_file, ext) as fin:
            with open(newfile, 'wb') as fout:
                shutil.copyfileobj(fin, fout)

    elif input_file.lower().endswith(".zip"):
        with zipfile.ZipFile(input_file, 'r') as f:
            f.extractall(target_dir)

    return newfile


def get_device_info(input_file: str) -> Info:
    """Return the device type and serial number for ``input_file``."""

    info: Info = {}

    if input_file.lower().endswith('.bin'):
        info['Device'] = 'GENEActiv'
        info['DeviceID'] = get_genea_id(input_file)

    elif input_file.lower().endswith('.cwa'):
        info['Device'] = 'Axivity'
        info['DeviceID'] = get_axivity_id(input_file)

    elif input_file.lower().endswith('.gt3x'):
        info['Device'] = 'Actigraph'
        info['DeviceID'] = get_gt3x_id(input_file)

    elif input_file.lower().endswith('.csv'):
        info['Device'] = 'unknown (.csv)'
        info['DeviceID'] = 'unknown (.csv)'

    else:
        raise ValueError(f"Unknown file extension: {input_file}")

    return info


def get_axivity_id(cwafile: str) -> Union[int, str]:
    """Return the serial number embedded in an Axivity file."""

    f: IO[bytes]
    if cwafile.lower().endswith('.gz'):
        f = cast(IO[bytes], gzip.open(cwafile, 'rb'))
    else:
        f = open(cwafile, 'rb')

    header = f.read(2)
    if header == b'MD':
        struct.unpack('H', f.read(2))  # block size
        struct.unpack('B', f.read(1))  # perform-clear flag
        device_id: Union[int, str] = struct.unpack('H', f.read(2))[0]
    else:
        print(f"Could not find device id for {cwafile}")
        device_id = "unknown"

    f.close()

    return device_id


def get_genea_id(binfile: str) -> str:
    """Return the serial number embedded in a GENEActiv file."""

    assert binfile.lower().endswith(".bin"), f"Cannot get device id for {binfile}"

    with open(binfile, 'r') as f:
        next(f)  # Skip the device identity line.
        device_id = next(f).split(':')[1].rstrip()  # Device Unique Serial Code field.

    return device_id


def get_gt3x_id(gt3xfile: str) -> Optional[str]:
    """Return the serial number embedded in an ActiGraph archive."""

    # ActiGraph files are ZIP containers with an info.txt member.
    assert gt3xfile.lower().endswith(".gt3x") and zipfile.is_zipfile(gt3xfile), f"Cannot get device id for {gt3xfile}"

    with zipfile.ZipFile(gt3xfile, 'r') as z:
        if 'info.txt' in z.namelist():
            with z.open('info.txt', 'r') as info_file:
                for line in info_file:
                    newline = line.decode("utf-8-sig").strip()
                    if newline.startswith("Serial Number:"):
                        return newline.split(":", 1)[1].strip()
            return None
        else:
            print("Could not find info.txt file")
            return "unknown"


def fix_nonincr_time(data: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Remove samples whose timestamps do not increase."""
    errs = (data.index.to_series().diff() <= pd.Timedelta(0)).sum()
    if errs > 0:
        print("Found non-increasing data timestamps. Fixing...")
        data = data[data.index.to_series()
                    .cummax()
                    .diff()
                    .fillna(pd.Timedelta(1))
                    > pd.Timedelta(0)]
    return data, cast(int, errs)


def infer_sample_rate(t: pd.DatetimeIndex) -> float:
    """Estimate sample rate after excluding timing outliers."""
    tdiff = t.to_series().diff()
    q1, q3 = tdiff.quantile([0.25, 0.75])
    tdiff = tdiff[(q1 <= tdiff) & (tdiff <= q3)]
    dt = tdiff.mean()
    sample_rate = pd.Timedelta('1s') / pd.Timedelta(dt)
    return cast(float, sample_rate)


class Timer:
    def __init__(self, verbose: bool = True) -> None:
        self.verbose = verbose
        self.start_time: Optional[float] = None
        self.msg: Optional[str] = None

    def start(self, msg: str = "Starting timer...") -> None:
        assert self.start_time is None, "Timer is running. Use .stop() to stop it"
        self.start_time = time.perf_counter()
        self.msg = msg
        if self.verbose:
            print(msg, end="\r")

    def stop(self) -> None:
        assert self.start_time is not None, "Timer is not running. Use .start() to start it"
        elapsed_time = time.perf_counter() - self.start_time
        if self.verbose:
            print(f"{self.msg} Done! ({elapsed_time:0.2f}s)")
        self.start_time = None
        self.msg = None
