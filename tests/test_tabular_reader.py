import sys

import numpy as np
import pandas as pd
import pytest

from actipy import read_cwa, reader


def _frame(n=6000, sample_rate=100):
    rng = np.random.default_rng(0)
    index = pd.date_range(
        "2024-01-01", periods=n, freq=pd.Timedelta(seconds=1 / sample_rate),
        name="time",
    )
    return pd.DataFrame(
        {
            "x": rng.normal(0, 0.01, n),
            "y": rng.normal(0, 0.01, n),
            "z": rng.normal(1, 0.01, n),
        },
        index=index,
    ).astype("f4")


def _read(path, **kwargs):
    return reader.read_device(
        str(path),
        lowpass_hz=None,
        calibrate_gravity=False,
        detect_nonwear=False,
        resample_hz=None,
        verbose=False,
        **kwargs,
    )


@pytest.mark.parametrize("suffix", [".csv", ".csv.gz"])
def test_read_device_reads_csv(tmp_path, suffix):
    expected = _frame()
    path = tmp_path / f"sample{suffix}"
    expected.to_csv(path)

    data, info = _read(path)

    pd.testing.assert_frame_equal(data, expected, check_freq=False)
    assert info["Device"] == "unknown (.csv)"
    assert info["SampleRate"] == 100.0
    assert info["NumTicks"] == len(expected)
    assert info["ReadErrors"] == 0


def test_read_device_reads_csv_with_custom_columns(tmp_path):
    expected = _frame()
    path = tmp_path / "sample.csv"
    expected.rename_axis("timestamp").rename(
        columns={"x": "ax", "y": "ay", "z": "az"}
    ).assign(extra=1).to_csv(path)

    data, _ = _read(path, csv_txyz="timestamp,ax,ay,az")

    pd.testing.assert_frame_equal(data, expected, check_freq=False)


def test_read_device_rejects_malformed_csv_txyz(tmp_path):
    path = tmp_path / "sample.csv"
    _frame().to_csv(path)

    with pytest.raises(ValueError, match="csv_txyz"):
        _read(path, csv_txyz="time,x,y")


@pytest.mark.parametrize("suffix", [".csv", ".pkl"])
def test_read_device_reads_legacy_lzma(tmp_path, suffix):
    lzma = pytest.importorskip("lzma")
    expected = _frame(n=100)
    path = tmp_path / f"sample{suffix}.lzma"
    with lzma.open(path, "wb", format=lzma.FORMAT_ALONE) as stream:
        if suffix == ".csv":
            stream.write(expected.to_csv().encode("utf-8"))
        else:
            expected.to_pickle(stream)

    data, info = _read(path, allow_pickle=suffix == ".pkl")

    pd.testing.assert_frame_equal(data, expected, check_freq=False)
    assert info["Device"] == f"unknown ({suffix})"


@pytest.mark.parametrize("suffix", [".pkl", ".pkl.gz"])
@pytest.mark.parametrize("options", [{}, {"allow_pickle": False}, {"allow_pickle": "true"}])
def test_read_device_rejects_pickle_without_opt_in(tmp_path, monkeypatch, suffix, options):
    path = tmp_path / f"sample{suffix}"
    path.touch()

    def unexpected_read_pickle(*args, **kwargs):
        pytest.fail("read_pickle called without explicit opt-in")

    monkeypatch.setattr(pd, "read_pickle", unexpected_read_pickle)
    with pytest.raises(ValueError, match="allow_pickle=True"):
        _read(path, **options)


@pytest.mark.parametrize("suffix", [".pkl", ".pkl.gz"])
@pytest.mark.parametrize("time_as_column", [False, True])
def test_read_device_reads_pickle(tmp_path, suffix, time_as_column):
    expected = _frame(sample_rate=50)
    path = tmp_path / f"sample{suffix}"
    (expected.reset_index() if time_as_column else expected).to_pickle(path)

    data, info = _read(path, allow_pickle=True)

    pd.testing.assert_frame_equal(data, expected, check_freq=False)
    assert info["Device"] == "unknown (.pkl)"
    assert info["SampleRate"] == 50.0


def test_read_device_uses_given_sample_rate(tmp_path):
    path = tmp_path / "sample.pkl"
    _frame().to_pickle(path)

    _, info = _read(path, sample_rate=25, allow_pickle=True)

    assert info["SampleRate"] == 25.0


@pytest.mark.parametrize("rate", [-1, float("nan"), float("inf"), True, "50"])
def test_read_device_rejects_invalid_sample_rate(tmp_path, rate):
    with pytest.raises(ValueError, match="sample_rate must be"):
        _read(tmp_path / "sample.csv", sample_rate=rate)


def test_read_device_infers_sub_hertz_sample_rate(tmp_path):
    path = tmp_path / "sample.csv"
    expected = _frame(n=10, sample_rate=0.5)
    expected.to_csv(path)

    data, info = reader.read_device(
        str(path), lowpass_hz=None, calibrate_gravity=False, detect_nonwear=False,
        sample_rate=0, verbose=False,
    )

    assert info["SampleRate"] == 0.5
    pd.testing.assert_frame_equal(data, expected, check_freq=False)


def test_read_device_runs_pipeline_on_csv(tmp_path):
    path = tmp_path / "sample.csv"
    _frame().to_csv(path)

    data, info = reader.read_device(
        str(path), calibrate_gravity=False, resample_hz=50, verbose=False,
    )

    assert info["ResampleRate"] == 50
    assert len(data) == pytest.approx(3000, abs=1)


def test_read_device_counts_duplicate_timestamps_as_read_errors(tmp_path):
    frame = _frame()
    path = tmp_path / "sample.pkl"
    pd.concat([frame, frame.iloc[:10]]).sort_index().to_pickle(path)

    data, info = _read(path, allow_pickle=True)

    # ReadErrors is reported in seconds' worth of bad samples, rounded up.
    assert info["ReadErrors"] == 1
    assert len(data) == len(frame)
    assert data.index.is_unique


def test_read_device_keeps_csv_temperature_and_light(tmp_path):
    expected = _frame().assign(temperature=np.float32(20), light=np.float32(5))
    path = tmp_path / "sample.csv"
    expected.rename_axis("timestamp").rename(
        columns={"x": "ax", "y": "ay", "z": "az"}
    ).assign(extra=1).to_csv(path)

    data, _ = _read(path, csv_txyz="timestamp,ax,ay,az")

    pd.testing.assert_frame_equal(data, expected, check_freq=False)


@pytest.mark.parametrize("temperature_step", [None, 10, 1])
@pytest.mark.parametrize("route", ["csv", "process", "pickle"])
def test_processing_preserves_xyz_with_optional_sensor_gaps(tmp_path, temperature_step, route):
    rng = np.random.default_rng(7)
    orientations = rng.normal(size=(120, 3))
    orientations /= np.linalg.norm(orientations, axis=1, keepdims=True)
    xyz = np.repeat(orientations * [1.05, 0.94, 1.04] + [0.04, -0.02, 0.03], 100, axis=0)
    index = pd.date_range("2024-01-01", periods=len(xyz), freq="100ms", name="time")
    frame = pd.DataFrame(xyz, index=index, columns=["x", "y", "z"])
    frame["temperature"] = np.nan
    if temperature_step is not None:
        frame.loc[index[::temperature_step], "temperature"] = (
            20 + np.sin(np.arange(len(xyz) // temperature_step) / 10)
        )
    frame["light"] = np.where(np.arange(len(xyz)) % 10 == 0, 5, np.nan)
    path = tmp_path / "sample.csv"
    frame.to_csv(path)

    options = {"lowpass_hz": None, "calibrate_gravity_kwargs": {"return_coeffs": True}, "verbose": False}
    if route == "csv":
        data, info = reader.read_device(str(path), **options)
    else:
        raw, _ = _read(path)
        if route == "process":
            data, info = reader.process(raw, 10, **options)
        else:
            pickle_path = tmp_path / "sample.pkl"
            raw.to_pickle(pickle_path)
            data, info = reader.read_device(str(pickle_path), allow_pickle=True, **options)

    assert info["CalibOK"] == 1
    assert ("CalibxSlopeT" in info) == (temperature_step == 1)
    assert data[["x", "y", "z"]].notna().all(axis=None)
    assert info["NumNonwearEpisodes"] == 0
    assert info["WearTime(days)"] * 86400 == pytest.approx(1199.9)
    pd.testing.assert_frame_equal(
        data[["temperature", "light"]],
        frame[["temperature", "light"]].astype("f4"),
        check_freq=False,
    )


@pytest.mark.parametrize("time_column", ["temperature", "light"])
def test_read_device_uses_csv_time_mapping_for_optional_column_name(tmp_path, time_column):
    expected = _frame(n=200)
    path = tmp_path / "sample.csv"
    expected.rename_axis(time_column).to_csv(path)

    data, _ = _read(path, csv_txyz=f"{time_column},x,y,z")

    pd.testing.assert_frame_equal(data, expected, check_freq=False)


@pytest.mark.parametrize(
    ("readings", "expected_values"),
    [
        (["off"], [np.nan]),
        (["true", "false"], [np.nan, np.nan]),
        (["true", "false", "", "5"], [np.nan, np.nan, np.nan, 5]),
    ],
)
def test_read_device_treats_nonnumeric_optional_csv_readings_as_missing(tmp_path, readings, expected_values):
    expected = _frame(n=200)
    path = tmp_path / "sample.csv"
    expected.assign(light=np.resize(readings, len(expected))).to_csv(path)

    with pytest.warns(UserWarning, match="light.*nonnumeric"):
        data, _ = _read(path)

    np.testing.assert_array_equal(data["light"], np.resize(expected_values, len(expected)))
    pd.testing.assert_frame_equal(data.drop(columns="light"), expected, check_freq=False)


def test_read_device_reports_missing_csv_columns(tmp_path):
    path = tmp_path / "sample.csv"
    _frame().to_csv(path)

    with pytest.raises(ValueError, match=r"missing columns: \['ax'\]"):
        _read(path, csv_txyz="time,ax,y,z")


@pytest.mark.parametrize("suffix", [".csv", ".pkl"])
def test_read_device_rejects_numeric_time_without_unit(tmp_path, suffix):
    frame = _frame().reset_index()
    frame["time"] = (frame["time"] - pd.Timestamp(0)) // pd.Timedelta("1ms")
    path = tmp_path / f"sample{suffix}"
    frame.to_csv(path, index=False) if suffix == ".csv" else frame.to_pickle(path)

    with pytest.raises(ValueError, match="time_unit"):
        _read(path, allow_pickle=True)


@pytest.mark.parametrize("suffix", [".csv", ".pkl"])
def test_read_device_reads_numeric_time_with_unit(tmp_path, suffix):
    expected = _frame()
    frame = expected.reset_index()
    frame["time"] = (frame["time"] - pd.Timestamp(0)) // pd.Timedelta("1ms")
    path = tmp_path / f"sample{suffix}"
    frame.to_csv(path, index=False) if suffix == ".csv" else frame.to_pickle(path)

    data, info = _read(path, allow_pickle=True, time_unit="ms")

    assert (data.index == expected.index).all()
    assert info["SampleRate"] == 100.0


def test_cli_reads_numeric_csv_time_with_unit(tmp_path, monkeypatch):
    expected = _frame(n=200)
    frame = expected.reset_index()
    frame["time"] = (frame["time"] - pd.Timestamp(0)) // pd.Timedelta("1ns")
    path = tmp_path / "sample.csv"
    frame.to_csv(path, index=False)
    monkeypatch.setattr(
        sys, "argv", ["read_cwa", str(path), "--time-unit", "ns", "-o", str(tmp_path), "--quiet"]
    )

    read_cwa.main()

    output = pd.read_csv(tmp_path / "sample" / "sample.csv.gz", index_col="time")
    output.index = pd.to_datetime(output.index)
    pd.testing.assert_frame_equal(output.astype("f4"), expected, check_freq=False)


def test_read_device_requires_and_uses_unit_for_categorical_pickle_time(tmp_path):
    expected = _frame(n=200)
    frame = expected.reset_index()
    frame["time"] = pd.Categorical((frame["time"] - pd.Timestamp(0)) // pd.Timedelta("1ms"))
    path = tmp_path / "sample.pkl"
    frame.to_pickle(path)

    with pytest.raises(ValueError, match="time_unit"):
        _read(path, allow_pickle=True)
    data, info = _read(path, allow_pickle=True, time_unit="ms")

    pd.testing.assert_frame_equal(data, expected, check_freq=False, check_index_type=False)
    assert info["SampleRate"] == 100.0


def test_read_device_rejects_mixed_numeric_and_date_pickle_time(tmp_path):
    frame = _frame(n=3).reset_index()
    frame["time"] = [1704067200000, 1704067200010, "2024-01-01"]
    path = tmp_path / "sample.pkl"
    frame.to_pickle(path)

    with pytest.raises(ValueError, match="mix numeric and nonnumeric"):
        _read(path, allow_pickle=True, time_unit="ms")


def test_read_device_rejects_invalid_time_unit(tmp_path):
    with pytest.raises(ValueError, match="time_unit must be"):
        _read(tmp_path / "sample.csv", time_unit="minutes")


def test_read_device_sorts_shuffled_csv_rows_on_request(tmp_path):
    expected = _frame(n=200)
    shuffled = expected.iloc[np.r_[0, 2:150, 1, 150:len(expected)]]
    path = tmp_path / "sample.csv"
    shuffled.to_csv(path)

    with pytest.raises(ValueError, match="Timestamps are out of order"):
        _read(path)
    with pytest.warns(UserWarning, match="Sorting out-of-order timestamps"):
        data, info = _read(path, sort_timestamps=True)

    pd.testing.assert_frame_equal(data, expected, check_freq=False)
    assert info["SampleRate"] == 100.0


def test_read_device_rejects_local_clock_rollback_by_default(tmp_path):
    index = pd.date_range(
        "2024-11-03 04:57:00", periods=7560, freq="s", tz="UTC"
    ).tz_convert("America/New_York").tz_localize(None)
    frame = _frame(n=len(index))
    frame.index = index.rename("time")
    path = tmp_path / "sample.csv"
    frame.to_csv(path)

    with pytest.raises(ValueError, match="Convert repeated local times to UTC"):
        _read(path)


def test_read_device_reports_missing_timestamp_before_sorting(tmp_path):
    frame = _frame(n=200).reset_index()
    frame.loc[170, "time"] = pd.NaT
    path = tmp_path / "sample.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Timestamps contain missing values"):
        _read(path, sort_timestamps=True)


def test_read_device_sorts_shuffled_timezone_aware_pickle(tmp_path):
    expected = _frame(n=200).tz_localize("UTC")
    shuffled = expected.iloc[np.r_[0:110, 111, 110, 112:len(expected)]]
    path = tmp_path / "sample.pkl"
    shuffled.to_pickle(path)

    with pytest.warns(UserWarning, match="Sorting out-of-order timestamps"):
        data, info = _read(path, sort_timestamps=True, sample_rate=100, allow_pickle=True)

    pd.testing.assert_frame_equal(data, expected, check_freq=False)
    assert info["SampleRate"] == 100.0
